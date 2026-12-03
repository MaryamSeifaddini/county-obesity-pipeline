# Predicting County-Level Obesity in the U.S.: A Reproducible Machine Learning Pipeline on Nautilus

**Maryam Seifaddini - DSA 8420 Final Project**

This project turns a single exploratory notebook (from DSA 7020, written in R)
into a containerized, reproducible pipeline that runs as Kubernetes Jobs on
the NRP Nautilus cluster. It predicts adult obesity prevalence in 3,107 U.S.
counties from socioeconomic, behavioral, demographic and environmental factors,
then asks two questions:

1. Which factors best predict county obesity, and which model does best?
2. Does a model trained on some states generalize to a state it has never
   seen (leave-one-state-out cross-validation)?

It also measures how runtime and memory change with 1, 2, 4 and 8 CPU cores.

## Repository layout

```
.gitlab-ci.yml                  CI/CD: builds the image with Kaniko on every code change
project_files/
  Dockerfile                    image: python:3.11-slim + pinned packages + src/
  requirements.txt              exact package versions
  .dockerignore, .gitignore
  src/
    common.py                   paths, logging, metrics, CPU-limit detection
    preprocess.py               Stage 1: cleaning, split, VIF feature selection
    train.py                    Stage 2: tune one model (Indexed Job picks which)
    compare.py                  Stage 3: stacked ensemble, comparison, importance
    loso_cv.py                  Stage 4: leave-one-state-out CV
    benchmark.py                Stage 5: CPU scaling benchmark
    make_figures.py             Stage 6: figures + results/summary.md
  k8s/
    00-pvc-helper-pod.yaml      copy data on/off the PVC
    01 ... 06 *.yaml            one Kubernetes Job per stage
  data/raw/US_County.csv        input data (3,108 counties x 86 variables)
  run_local.sh                  run all stages without Kubernetes
  SETUP.md                      local setup and run
  CLOUDSETUP.md                 Nautilus setup and run, step by step
  evidence/                     logs, results, figures and screenshots from the Nautilus run
  docs/                         report and AI-disclosure form
```

## Pipeline

| Stage | Kubernetes object | Resources | Output on PVC (`/data/obesity`) |
|---|---|---|---|
| 1 Preprocess | Job | 1 CPU, 2 Gi | `processed/county_clean.csv`, `features.json` |
| 2 Train | Indexed Job, 4 pods in parallel | 4 CPU, 4 Gi each | `models/*.joblib`, `results/train/` |
| 3 Compare | Job | 4 CPU, 4 Gi | `results/model_comparison.csv`, `best_model.json`, `importance/` |
| 4 LOSO CV | Job | 4 CPU, 4 Gi | `results/loso/` |
| 5 Benchmark | 4 Jobs (1/2/4/8 CPU) | 1-8 CPU, 4 Gi | `results/benchmark/` |
| 6 Figures | Job | 1 CPU, 2 Gi | `figures/`, `results/summary.md` |

## What changed compared with the original notebook

- **Hidden missing values fixed.** The raw file uses `-1` and `-99` as
  missing codes, and one county (Oglala Lakota, SD) has 0% obesity, 0%
  inactivity and 0% diabetes. These are now treated as missing, and the county
  with no valid obesity value is removed.
- **No leakage.** One fixed 80/20 split. Imputation and scaling are inside each
  model's pipeline, and VIF selection uses training rows only.
- **Reverse-causal variables removed** (diabetes, hypertension), as before.
- **Multicollinearity handled systematically.** Iterative VIF <= 5, keeping the
  five research variables (physical inactivity, education, income, food
  assistance, parks); 21 of 27 candidate features remain.
- **More models.** Linear regression, elastic net, random forest, XGBoost and a
  stacked ensemble, all tuned with 5-fold CV.
- **New evaluation.** Leave-one-state-out CV tests generalization to unseen states.
- **Cloud-native.** Containerized, built by CI/CD, run as parallel Kubernetes
  Jobs with results on a PVC, plus a CPU scaling benchmark.

## How to run

- On Nautilus: [CLOUDSETUP.md](CLOUDSETUP.md)
- On your own machine: [SETUP.md](SETUP.md)

## Results

See `evidence/results/summary.md` (written by Stage 6) and the figures in
`evidence/figures/`.
