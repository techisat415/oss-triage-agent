FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for psycopg
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-local.txt ./
ARG LOCAL_EMBEDDINGS=false
ENV EMBEDDING_PROVIDER=gemini
RUN pip install --no-cache-dir -r requirements.txt

RUN if [ "$LOCAL_EMBEDDINGS" = "true" ]; then \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements-local.txt; fi

COPY . .

EXPOSE 8000
CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
