# Dockerfile — API LSTM Stock Predictor
FROM python:3.11-slim

WORKDIR /app

# Copia dependências e instala
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia código e artefatos
COPY app/      ./app/
COPY artifacts/ ./artifacts/

# Porta exposta
EXPOSE 5000

# Inicia a API
CMD ["python", "app/app.py"]
