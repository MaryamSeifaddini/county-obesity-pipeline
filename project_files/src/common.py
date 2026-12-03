"""Shared settings and helpers for the county obesity pipeline.

Every stage reads and writes under DATA_DIR (on Nautilus this is the PVC,
mounted at /data). The layout is:

    $DATA_DIR/raw/         input CSV (copied once onto the PVC)
    $DATA_DIR/processed/   cleaned data + selected feature list
    $DATA_DIR/models/      fitted models (.joblib)
    $DATA_DIR/results/     metrics, tables, benchmark output
    $DATA_DIR/figures/     plots for the report
    $DATA_DIR/logs/        one log file per job run
"""
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data/obesity"))
RAW_FILE = DATA_DIR / "raw" / os.environ.get("RAW_FILE", "US_County.csv")
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"
RESULTS_DIR = DATA_DIR / "results"
FIGURES_DIR = DATA_DIR / "figures"
LOGS_DIR = DATA_DIR / "logs"

CLEAN_FILE = PROCESSED_DIR / "county_clean.csv"
FEATURES_FILE = PROCESSED_DIR / "features.json"

TARGET = "ob_prev_ad"      # adult obesity prevalence (%)
GROUP = "STATE_NAME"       # used for leave-one-state-out CV
ID_COLS = ["FIPS", "NAME", "STATE_NAME"]
SEED = int(os.environ.get("SEED", "42"))

# Models trained in the tuning stage. In a Kubernetes Indexed Job,
# JOB_COMPLETION_INDEX 0..3 picks one of these.
BASE_MODELS = ["linear", "elasticnet", "rf", "xgb"]


def n_jobs() -> int:
    """CPU cores this process may use.

    Inside a container, os.cpu_count() reports the whole node (e.g. 64-128
    cores), not the pod's CPU limit. The Job YAML passes the limit in as
    N_JOBS (via the Kubernetes downward API), so we trust that first.
    """
    value = os.environ.get("N_JOBS")
    if value:
        return max(1, int(float(value)))
    return 1


def ensure_dirs() -> None:
    for d in (PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_logger(stage: str) -> logging.Logger:
    """Log to stdout (seen by `kubectl logs`) and to a file on the PVC."""
    ensure_dirs()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    pod = os.environ.get("HOSTNAME", "local")
    log_file = LOGS_DIR / f"{stage}_{stamp}_{pod}.log"

    logger = logging.getLogger(stage)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.info("stage=%s pod=%s node=%s python=%s", stage, pod,
                os.environ.get("NODE_NAME", platform.node()), platform.python_version())
    logger.info("DATA_DIR=%s N_JOBS=%s", DATA_DIR, n_jobs())
    return logger


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def regression_metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import numpy as np
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def load_clean():
    """Return (df, features) from the preprocessing stage."""
    import pandas as pd
    if not CLEAN_FILE.exists():
        raise FileNotFoundError(f"{CLEAN_FILE} not found. Run preprocess.py first.")
    df = pd.read_csv(CLEAN_FILE)
    features = load_json(FEATURES_FILE)["selected"]
    return df, features


def cpu_info() -> dict:
    """Describe the hardware the job actually ran on (nodes differ on Nautilus)."""
    model = "unknown"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "node": os.environ.get("NODE_NAME", platform.node()),
        "cpu_model": model,
        "node_cpu_count": os.cpu_count(),
        "pod_cpu_limit": n_jobs(),
    }
