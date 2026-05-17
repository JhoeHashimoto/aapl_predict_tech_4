# 📈 Stock Price Predictor — LSTM

Modelo LSTM de previsão do preço de fechamento da ação **Apple Inc. (AAPL)**

---

# Pitch

https://youtu.be/EAL86pSjO9Y

## Estrutura do projeto

```
stock-lstm/
├── model/
│   └── train.py          # Coleta, pré-processamento, treino e avaliação
├── app/
│   └── app.py            # API Flask (endpoints /health /predict /metrics)
├── artifacts/            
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
py install 3.11
python -m pip install --upgrade pip setuptools wheel
py -3.11 -m venv venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 2. Instalar dependências

```bash
pip install -r requirements.txt
pip install "yfinance>=0.2.50" 
```

### 3. Treinar o modelo

```bash
python model/train.py
```

Ao final do treino a pasta `artifacts/` será provisionada com:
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
Recebe os últimos **60 preços de fechamento** e retorna a previsão do próximo dia. O modelo precisa do input de 60 valores, pois o SEQ_LEN fora definido dessa forma

```bash
curl -X POST http://localhost:5000/predict `
  -H "Content-Type: application/json" `
  -d '{ 
    "prices": [
      170.5,171.2,169.8,172.1,173.0,
      174.2,175.1,174.8,176.0,177.3,
      178.2,177.5,176.9,178.0,179.1,
      180.2,181.0,180.7,182.1,183.5,
      184.0,183.8,185.2,186.4,187.1,
      188.0,189.2,190.1,191.3,192.0,
      193.1,194.0,195.2,196.3,197.1,
      198.0,199.5,200.2,201.0,202.1,
      203.4,204.0,205.2,206.1,207.0,
      208.3,209.1,210.0,211.4,212.2,
      213.1,214.0,215.3,216.1,217.2,
      218.0,219.5,220.1,221.0,222.4
    ]
  }'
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

### Para iniciar o container após o build em modo iterativo

```bash
docker-compose up -d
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
