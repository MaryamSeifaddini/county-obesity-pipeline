# County obesity pipeline - one image for every Kubernetes Job stage.
# CPU-only project, so a small Python base image is enough (no CUDA).
FROM python:3.11-slim

# No .pyc files, unbuffered output (logs appear live in `kubectl logs`),
# non-interactive matplotlib backend for saving figures in a pod.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

# OpenMP runtime used by XGBoost and scikit-learn for multi-core training
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so this layer is cached when only code changes.
# xgboost-cpu = XGBoost without the ~336 MB GPU (NCCL) library.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pipeline code. Data is NOT baked in: it lives on the PVC (/data).
COPY src/ ./src/
WORKDIR /app/src

# Each Job sets its own command (python preprocess.py, python train.py, ...).
CMD ["python", "-c", "print('Stages: preprocess.py train.py compare.py loso_cv.py benchmark.py make_figures.py')"]
