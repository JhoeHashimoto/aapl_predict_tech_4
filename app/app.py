"""
Endpoints:
  GET  /health          → status da API e métricas de treino
  POST /predict         → recebe lista de preços históricos, retorna previsão
  GET  /metrics         → métricas de avaliação do modelo (MAE, RMSE, MAPE)
"""

import os
import time
import json
import logging
import numpy as np
import joblib
import psutil
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from functools import wraps

# ── Configuração de logging ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "..", "artifacts")

# ── Carrega artefatos uma única vez (startup) ─────────────────────────────────
logger.info("Carregando artefatos do modelo ...")
model  = load_model(os.path.join(ARTIFACTS_DIR, "best_model.keras"))
scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))

with open(os.path.join(ARTIFACTS_DIR, "meta.json"))    as f: meta    = json.load(f)
with open(os.path.join(ARTIFACTS_DIR, "metrics.json")) as f: metrics = json.load(f)

SEQ_LEN = meta["seq_len"]
logger.info(f"Modelo carregado — símbolo={meta['symbol']}  seq_len={SEQ_LEN}")

# ── App Flask ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

# ── DECORADOR: mede tempo de resposta ─────────────────────────────────────────
def monitor(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        result = fn(*args, **kwargs)
        elapsed = round((time.time() - t0) * 1000, 2)
        logger.info(f"{request.method} {request.path} → {elapsed} ms")
        return result
    return wrapper

# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
@monitor
def health():
    """Retorna status da API e uso de recursos."""
    proc = psutil.Process(os.getpid())
    return jsonify({
        "status":    "ok",
        "symbol":    meta["symbol"],
        "seq_len":   SEQ_LEN,
        "cpu_%":     psutil.cpu_percent(interval=0.1),
        "mem_mb":    round(proc.memory_info().rss / 1_048_576, 1),
    })


@app.route("/metrics", methods=["GET"])
@monitor
def get_metrics():
    """Retorna métricas de avaliação do modelo treinado."""
    return jsonify({"model_metrics": metrics, "symbol": meta["symbol"]})


@app.route("/predict", methods=["POST"])
@monitor
def predict():
    """
    Recebe os últimos `seq_len` preços de fechamento e retorna a previsão.

    Body JSON esperado:
        { "prices": [<float>, <float>, ...] }   ← mínimo seq_len valores

    Resposta:
        { "predicted_price": <float>, "symbol": <str>, "seq_len_used": <int> }
    """
    body = request.get_json(silent=True)
    if not body or "prices" not in body:
        return jsonify({"error": "Envie { \"prices\": [...] } no body."}), 400

    prices = body["prices"]

    # Valida quantidade de dados
    if len(prices) < SEQ_LEN:
        return jsonify({
            "error": f"São necessários pelo menos {SEQ_LEN} preços. Recebidos: {len(prices)}."
        }), 422

    # Usa apenas os últimos SEQ_LEN valores
    window = np.array(prices[-SEQ_LEN:], dtype=float).reshape(-1, 1)

    # Normaliza, faz inferência, desnormaliza
    window_scaled = scaler.transform(window)
    X = window_scaled.reshape(1, SEQ_LEN, 1)
    pred_scaled = model.predict(X, verbose=0)
    pred_price  = float(scaler.inverse_transform(pred_scaled)[0][0])

    return jsonify({
        "symbol":         meta["symbol"],
        "predicted_price": round(pred_price, 4),
        "seq_len_used":   SEQ_LEN,
    })


# ── Entry point ─────────────────────────────────────────────────────────────── é o /
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
