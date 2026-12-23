FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies first for clean Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the local BGE embedding model so Cloud Run cold starts are fast
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

# Copy project code, policies, DuckDB database, and trained LightGBM model
COPY . .

# Google Cloud Run injects PORT (default 8080)
ENV PORT=8080
EXPOSE 8080

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8080}"]
