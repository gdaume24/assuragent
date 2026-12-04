FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY data/contracts ./data/contracts
# Le modèle d'embeddings (~220 Mo) est téléchargé au premier démarrage puis gardé en cache
# dans un volume Docker. S'il est indisponible, l'API démarre quand même en mode BM25.
ENV FASTEMBED_CACHE_PATH=/models HF_HUB_DOWNLOAD_TIMEOUT=60
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
