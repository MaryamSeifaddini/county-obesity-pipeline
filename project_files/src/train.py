"""Stage 2 - tune and evaluate one model.

Which model?  --model NAME, or env MODEL, or (in a Kubernetes Indexed Job)
JOB_COMPLETION_INDEX 0..3 -> linear, elasticnet, rf, xgb.  One Indexed Job
therefore trains all four models in parallel pods.

Tuning uses 5-fold CV on the TRAINING split only (RMSE). The held-out test
split is scored once, at the end, with the best settings.
"""
import argparse
import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from common import (BASE_MODELS, MODELS_DIR, RESULTS_DIR, SEED, TARGET, cpu_info,
                    get_logger, load_clean, n_jobs, regression_metrics, save_json)

N_ITER_RF = int(os.environ.get("N_ITER_RF", "30"))
N_ITER_XGB = int(os.environ.get("N_ITER_XGB", "40"))


def make_pipeline(name: str, **params) -> Pipeline:
    """Imputer (+ scaler for linear models) + estimator. Single-threaded estimators;
    parallelism comes from running CV folds / candidates side by side."""
    steps = [("impute", SimpleImputer(strategy="median"))]
    if name == "linear":
        steps += [("scale", StandardScaler()), ("model", LinearRegression())]
    elif name == "elasticnet":
        steps += [("scale", StandardScaler()),
                  ("model", ElasticNet(max_iter=20000, random_state=SEED))]
    elif name == "rf":
        steps += [("model", RandomForestRegressor(random_state=SEED, n_jobs=1))]
    elif name == "xgb":
        steps += [("model", XGBRegressor(tree_method="hist", random_state=SEED, n_jobs=1,
                                         objective="reg:squarederror"))]
    else:
        raise ValueError(f"unknown model {name}")
    pipe = Pipeline(steps)
    if params:
        pipe.set_params(**params)
    return pipe


def search_space(name: str):
    """Return (search_kind, space)."""
    if name == "elasticnet":
        return "grid", {
            "model__alpha": np.logspace(-3, 1, 13),
            "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
        }
    if name == "rf":
        return "random", {
            "model__n_estimators": randint(200, 801),
            "model__max_depth": [None, 8, 12, 20],
            "model__min_samples_leaf": randint(1, 6),
            "model__max_features": [0.33, 0.5, 0.75, "sqrt"],
        }
    if name == "xgb":
        return "random", {
            "model__n_estimators": randint(200, 1201),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": randint(2, 8),
            "model__min_child_weight": randint(1, 8),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.5, 0.5),
            "model__reg_lambda": loguniform(0.1, 10),
        }
    return None, None


def pick_model(arg):
    if arg:
        return arg
    if os.environ.get("MODEL"):
        return os.environ["MODEL"]
    if os.environ.get("JOB_COMPLETION_INDEX") is not None:
        return BASE_MODELS[int(os.environ["JOB_COMPLETION_INDEX"])]
    raise SystemExit("choose a model with --model, MODEL or JOB_COMPLETION_INDEX")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=BASE_MODELS)
    name = pick_model(ap.parse_args().model)

    log = get_logger(f"train_{name}")
    jobs = n_jobs()
    df, features = load_clean()
    train, test = df[df.split == "train"], df[df.split == "test"]
    X_tr, y_tr = train[features], train[TARGET]
    X_te, y_te = test[features], test[TARGET]
    log.info("model=%s features=%d train=%d test=%d n_jobs=%d", name, len(features), len(X_tr), len(X_te), jobs)

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    kind, space = search_space(name)
    t0 = time.perf_counter()
    if kind is None:
        best = make_pipeline(name)
        scores = cross_val_score(best, X_tr, y_tr, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=jobs)
        cv_rmse, best_params, n_candidates = float(-scores.mean()), {}, 1
        best.fit(X_tr, y_tr)
    else:
        common = dict(cv=cv, scoring="neg_root_mean_squared_error", n_jobs=jobs, refit=True)
        if kind == "grid":
            search = GridSearchCV(make_pipeline(name), space, **common)
        else:
            n_iter = N_ITER_RF if name == "rf" else N_ITER_XGB
            search = RandomizedSearchCV(make_pipeline(name), space, n_iter=n_iter,
                                        random_state=SEED, **common)
        search.fit(X_tr, y_tr)
        best = search.best_estimator_
        cv_rmse = float(-search.best_score_)
        best_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
        n_candidates = len(search.cv_results_["params"])
        out = RESULTS_DIR / "train"
        out.mkdir(parents=True, exist_ok=True)
        cols = [c for c in search.cv_results_ if c.startswith("param_")] + ["mean_test_score", "std_test_score", "rank_test_score", "mean_fit_time"]
        pd.DataFrame(search.cv_results_)[cols].sort_values("rank_test_score").to_csv(out / f"{name}_cv_results.csv", index=False)
    seconds = time.perf_counter() - t0

    pred = best.predict(X_te)
    test_metrics = regression_metrics(y_te, pred)
    train_metrics = regression_metrics(y_tr, best.predict(X_tr))
    log.info("cv_rmse=%.3f  test: rmse=%.3f mae=%.3f r2=%.3f  (%.1fs, %d candidates x 5 folds)",
             cv_rmse, test_metrics["rmse"], test_metrics["mae"], test_metrics["r2"], seconds, n_candidates)
    log.info("best params: %s", best_params)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODELS_DIR / f"{name}.joblib")
    (RESULTS_DIR / "train").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"FIPS": test.FIPS, "STATE_NAME": test.STATE_NAME, "actual": y_te, "predicted": pred}) \
        .to_csv(RESULTS_DIR / "train" / f"{name}_test_predictions.csv", index=False)
    save_json({
        "model": name, "features": features, "best_params": best_params,
        "cv_rmse": cv_rmse, "test": test_metrics, "train": train_metrics,
        "n_candidates": n_candidates, "cv_folds": 5,
        "tuning_seconds": round(seconds, 2), "hardware": cpu_info(),
    }, RESULTS_DIR / "train" / f"{name}_metrics.json")
    log.info("done")


if __name__ == "__main__":
    main()
