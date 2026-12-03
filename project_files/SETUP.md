# SETUP.md - run the pipeline on your own machine

This guide reproduces every result **without Nautilus**, on any Linux or
macOS machine (or WSL on Windows). To run it on Nautilus as Kubernetes Jobs,
see [CLOUDSETUP.md](CLOUDSETUP.md).

## 1. Requirements

- Python **3.11**
- About 1 GB of free disk space and 4 GB of RAM
- 15-30 minutes of run time on 2 CPU cores (random-forest tuning is the slowest step)

## 2. Get the code

```bash
git clone https://gitlab.nrp-nautilus.io/mshb6/county-obesity.git
cd county-obesity/project_files
```

## 3. Create an environment with the exact package versions

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins every version (numpy 1.26.4, pandas 2.2.3,
scikit-learn 1.5.2, xgboost-cpu 2.1.1, ...). These are the same versions
used inside the Docker image, so local and cloud results match.

## 4. Run everything

```bash
bash run_local.sh              # uses 2 CPU cores
N_JOBS=4 bash run_local.sh     # or choose how many cores to use
```

`run_local.sh` runs the six stages in order, with the same scripts the
Kubernetes Jobs run:

| Stage | Script | What it does |
|---|---|---|
| 1 | `src/preprocess.py` | Cleans the data, makes the 80/20 split, selects features by VIF |
| 2 | `src/train.py` | Tunes linear regression, elastic net, random forest, XGBoost (5-fold CV) |
| 3 | `src/compare.py` | Stacked ensemble, comparison table, permutation importance |
| 4 | `src/loso_cv.py` | Leave-one-state-out CV for the best model and linear regression |
| 5 | `src/benchmark.py` | CPU scaling benchmark (locally: 1 and 2 cores) |
| 6 | `src/make_figures.py` | Figures and `results/summary.md` |

You can also run one stage at a time, for example:

```bash
cd src
export DATA_DIR=../local_data N_JOBS=2
python train.py --model xgb
```

## 5. Where the outputs go

Everything is written under `local_data/` (ignored by git):

```
local_data/
  processed/   county_clean.csv, features.json
  models/      linear/elasticnet/rf/xgb/stack .joblib
  results/     model_comparison.csv, best_model.json, summary.md,
               train/, importance/, loso/, benchmark/, preprocess/
  figures/     fig1 ... fig7 PNG files
  logs/        one log file per stage
```

## 6. Settings you can change (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `DATA_DIR` | `/data/obesity` (`local_data` in `run_local.sh`) | Root folder for all inputs and outputs |
| `N_JOBS` | 1 | CPU cores a stage may use |
| `SEED` | 42 | Random seed for the split, CV folds and models |
| `VIF_MAX` | 5 | Multicollinearity threshold in preprocessing |
| `N_ITER_RF`, `N_ITER_XGB` | 30, 40 | Random-search size for RF / XGBoost |
| `REPEATS` | 3 | Repeats per benchmark run |
| `LOSO_MODELS` | best model + linear | Comma-separated models for LOSO, e.g. `xgb,rf,linear` |

## 7. Data

`data/raw/US_County.csv` - 3,108 U.S. counties x 86 variables (CDC county
health indicators and data.mo.gov, compiled for a previous course). The target
is `ob_prev_ad`, adult obesity prevalence (%).
