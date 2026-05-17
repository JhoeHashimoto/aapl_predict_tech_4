"""
train.py — Coleta dados, treina o modelo LSTM e salva os artefatos.
Empresa escolhida: Apple Inc. (AAPL)
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib
import json

# ── Configurações ──────────────────────────────────────────────────────────────
SYMBOL     = "AAPL"
START_DATE = "2018-01-01"
END_DATE   = "2024-07-20"
SEQ_LEN    = 60          # janela de lookback (dias)
TEST_SPLIT = 0.2         # 20 % dos dados para teste
EPOCHS     = 80
BATCH_SIZE = 32

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# ── 1. Coleta de dados ─────────────────────────────────────────────────────────
print(f"[1/6] Baixando dados de {SYMBOL} ({START_DATE} → {END_DATE}) ...")
df = yf.download(SYMBOL, start=START_DATE, end=END_DATE)
df.to_csv(os.path.join(ARTIFACTS_DIR, "raw_data.csv"))
close = df[["Close"]].values          # apenas preço de fechamento
print(f"      {len(close)} pregões carregados.")

# ── 2. Pré-processamento ───────────────────────────────────────────────────────
print("[2/6] Normalizando e criando sequências ...")
scaler = MinMaxScaler()
close_scaled = scaler.fit_transform(close)
joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, "scaler.pkl"))  # salva scaler

def make_sequences(data, seq_len):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

X, y = make_sequences(close_scaled, SEQ_LEN)
X = X.reshape(X.shape[0], X.shape[1], 1)   # (samples, timesteps, features)

split = int(len(X) * (1 - TEST_SPLIT))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
print(f"      Treino: {len(X_train)} | Teste: {len(X_test)}")

# ── 3. Construção do modelo LSTM ───────────────────────────────────────────────
print("[3/6] Construindo modelo LSTM ...")
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(SEQ_LEN, 1)),
    Dropout(0.2),
    LSTM(64, return_sequences=False),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1),                           # saída: próximo preço normalizado
])
model.compile(optimizer="adam", loss="mean_squared_error")
model.summary()

# ── 4. Treinamento ─────────────────────────────────────────────────────────────
print("[4/6] Treinando ...")
checkpoint_path = os.path.join(ARTIFACTS_DIR, "best_model.keras")
callbacks = [
    EarlyStopping(patience=10, restore_best_weights=True, verbose=1),
    ModelCheckpoint(checkpoint_path, save_best_only=True, verbose=0),
]
history = model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1,
)

# ── 5. Avaliação ───────────────────────────────────────────────────────────────
print("[5/6] Avaliando no conjunto de teste ...")
y_pred_scaled = model.predict(X_test)
y_pred = scaler.inverse_transform(y_pred_scaled)
y_true = scaler.inverse_transform(y_test.reshape(-1, 1))

mae  = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

metrics = {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "MAPE": round(mape, 4)}
print(f"      MAE={mae:.4f}  RMSE={rmse:.4f}  MAPE={mape:.2f}%")
with open(os.path.join(ARTIFACTS_DIR, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

# ── 6. Gráfico e artefatos ─────────────────────────────────────────────────────
print("[6/6] Salvando gráfico e metadados ...")
plt.figure(figsize=(12, 5))
plt.plot(y_true, label="Real")
plt.plot(y_pred, label="Previsto")
plt.title(f"LSTM — {SYMBOL} | MAE={mae:.2f}  RMSE={rmse:.2f}  MAPE={mape:.2f}%")
plt.xlabel("Dias (conjunto de teste)")
plt.ylabel("Preço (USD)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(ARTIFACTS_DIR, "prediction_plot.png"), dpi=150)
plt.close()

# Salva metadados usados pela API
meta = {"symbol": SYMBOL, "seq_len": SEQ_LEN, "features": 1}
with open(os.path.join(ARTIFACTS_DIR, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print("\n✅ Treinamento concluído. Artefatos salvos em /artifacts/")
