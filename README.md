# 📈 Stock Price Predictor — LSTM

Modelo LSTM de previsão do preço de fechamento da ação **Apple Inc. (AAPL)**

---

## Estrutura do projeto

```
stock-lstm/
├── model/
│   └── train.py          # Coleta, pré-processamento, treino e avaliação
├── app/
│   └── app.py            # API Flask (endpoints /health /predict /metrics)
├── artifacts/            # Gerado após o treino (não commitar modelos grandes)
│   ├── best_model.keras
│   ├── scaler.pkl
│   ├── meta.json
│   ├── metrics.json
│   ├── raw_data.csv
│   └── prediction_plot.png
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Passo a passo — execução local (VSCode)

### 1. Criar e ativar ambiente virtual

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 2. Instalar dependências

```bash
pip install -r requirements.txt
```

### 3. Treinar o modelo

```bash
python model/train.py
```

Ao final do treino a pasta `artifacts/` será criada com:
- `best_model.keras` — modelo salvo
- `scaler.pkl` — normalizador MinMaxScaler
- `metrics.json` — MAE, RMSE, MAPE
- `prediction_plot.png` — gráfico real vs previsto

### 4. Iniciar a API

```bash
python app/app.py
```

A API sobe em `http://localhost:5000`.

---

## Endpoints

### `GET /health`
Retorna status da API e uso de CPU/memória.

```bash
curl http://localhost:5000/health
```

### `GET /metrics`
Retorna métricas de avaliação do modelo treinado.

```bash
curl http://localhost:5000/metrics
```

### `POST /predict`
Recebe os últimos **60 preços de fechamento** e retorna a previsão do próximo dia.

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"prices": [170.5, 171.2, 169.8, ...]}'   # mínimo 60 valores
```

**Resposta:**
```json
{
  "symbol": "AAPL",
  "predicted_price": 173.42,
  "seq_len_used": 60
}
```

---

## Deploy com Docker

### Inicializar o Docker Desktop na m´quina

```bash
# Após treinar o modelo (artifacts/ deve existir):
docker-compose up --build
```

A API ficará disponível em `http://localhost:5000`.

---

## Métricas do modelo

| Métrica | Descrição |
|---------|-----------|
| MAE     | Erro absoluto médio em USD |
| RMSE    | Raiz do erro quadrático médio em USD |
| MAPE    | Erro percentual absoluto médio (%) |

---

## Monitoramento

O endpoint `/health` expõe em tempo real:
- `cpu_%` — uso de CPU do processo
- `mem_mb` — memória RAM consumida pela API

Todos os requests são logados com método, rota e tempo de resposta em ms.

---

## Tecnologias

- **TensorFlow / Keras** — modelo LSTM
- **yfinance** — coleta de dados históricos
- **scikit-learn** — normalização e métricas
- **Flask** — API RESTful
- **Docker** — containerização
