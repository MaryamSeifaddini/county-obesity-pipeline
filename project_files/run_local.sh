#!/usr/bin/env bash
# Run the whole pipeline on one machine, without Kubernetes (see SETUP.md).
# Usage:  bash run_local.sh            (uses 2 CPU cores)
#         N_JOBS=4 bash run_local.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
export DATA_DIR="${DATA_DIR:-$HERE/local_data}"
export N_JOBS="${N_JOBS:-2}"
export OMP_NUM_THREADS="$N_JOBS"
export MPLBACKEND=Agg

mkdir -p "$DATA_DIR/raw"
cp "$HERE/data/raw/US_County.csv" "$DATA_DIR/raw/US_County.csv"
cd "$HERE/src"

python preprocess.py
for i in 0 1 2 3; do JOB_COMPLETION_INDEX=$i python train.py; done
python compare.py
python loso_cv.py
for c in 1 2; do N_JOBS=$c OMP_NUM_THREADS=$c python benchmark.py; done
python make_figures.py

echo "Done. Results in $DATA_DIR/results, figures in $DATA_DIR/figures"
