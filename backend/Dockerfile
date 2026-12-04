FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY data/contracts ./data/contracts
# Télécharge le modèle d'embeddings et construit l'index au build : démarrage instantané.
RUN python -c "from app.main import build_store; build_store()"
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
