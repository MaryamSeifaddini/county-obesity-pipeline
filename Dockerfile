# CPU-only project, so a small Python image is enough (no CUDA needed)
FROM python:3.11-slim

# Avoid .pyc files and make logs print right away (useful for Kubernetes Job logs)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# XGBoost and scikit-learn use OpenMP for multi-core training
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the project code (data is NOT copied, it lives on the PVC)
COPY . .

CMD ["python", "main.py"]
