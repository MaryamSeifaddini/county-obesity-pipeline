"""Stage 3 - stacked ensemble, model comparison, feature importance.

Reads the tuned settings saved by train.py, builds a StackingRegressor
(elastic net + random forest + XGBoost, combined by RidgeCV), scores it on
the same held-out test split, then:
  * writes results/model_comparison.csv (all five models, sorted by test RMSE)
  * writes results/best_model.json (used by loso_cv.py)
  * computes permutation importance on the test split for the best model
    and for XGBoost / random forest (results/importance/*.csv)
"""
import time

import joblib
import pandas as pd
from sklearn.ensemble import StackingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from common import (BASE_MODELS, MODELS_DIR, RESULTS_DIR, SEED, TARGET, cpu_info,
                    get_logger, load_clean, load_json, n_jobs, regression_metrics, save_json)
from train import make_pipeline

STACK_BASES = ["elasticnet", "rf", "xgb"]


def tuned(name: str):
    params = load_json(RESULTS_DIR / "train" / f"{name}_metrics.json")["best_params"]
    return make_pipeline(name, **params)


def build_stack(jobs: int) -> StackingRegressor:
    return StackingRegressor(
        estimators=[(n, tuned(n)) for n in STACK_BASES],
        final_estimator=RidgeCV(),
        cv=KFold(n_splits=5, shuffle=True, random_state=SEED),
        n_jobs=jobs,
        passthrough=False,
    )


def main():
    log = get_logger("compare")
    jobs = n_jobs()
    df, features = load_clean()
    train, test = df[df.split == "train"], df[df.split == "test"]
    X_tr, y_tr, X_te, y_te = train[features], train[TARGET], test[features], test[TARGET]

    missing = [m for m in BASE_MODELS if not (RESULTS_DIR / "train" / f"{m}_metrics.json").exists()]
    if missing:
        raise SystemExit(f"train.py has not finished for: {missing}")

    log.info("fitting stacked ensemble (%s -> RidgeCV), n_jobs=%d", STACK_BASES, jobs)
    t0 = time.perf_counter()
    stack = build_stack(jobs).fit(X_tr, y_tr)
    seconds = time.perf_counter() - t0
    pred = stack.predict(X_te)
    stack_metrics = regression_metrics(y_te, pred)
    weights = dict(zip(STACK_BASES, [round(float(w), 4) for w in stack.final_estimator_.coef_]))
    log.info("stack test: rmse=%.3f mae=%.3f r2=%.3f (%.1fs) weights=%s",
             stack_metrics["rmse"], stack_metrics["mae"], stack_metrics["r2"], seconds, weights)
    joblib.dump(stack, MODELS_DIR / "stack.joblib")
    pd.DataFrame({"FIPS": test.FIPS, "STATE_NAME": test.STATE_NAME, "actual": y_te, "predicted": pred}) \
        .to_csv(RESULTS_DIR / "train" / "stack_test_predictions.csv", index=False)
    save_json({"model": "stack", "bases": STACK_BASES, "meta_weights": weights,
               "test": stack_metrics, "train": regression_metrics(y_tr, stack.predict(X_tr)),
               "fit_seconds": round(seconds, 2), "hardware": cpu_info()},
              RESULTS_DIR / "train" / "stack_metrics.json")

    rows = []
    for m in BASE_MODELS + ["stack"]:
        r = load_json(RESULTS_DIR / "train" / f"{m}_metrics.json")
        rows.append({"model": m, "cv_rmse": r.get("cv_rmse"),
                     "test_rmse": r["test"]["rmse"], "test_mae": r["test"]["mae"], "test_r2": r["test"]["r2"],
                     "train_r2": r["train"]["r2"],
                     "seconds": r.get("tuning_seconds", r.get("fit_seconds"))})
    table = pd.DataFrame(rows).sort_values("test_rmse").reset_index(drop=True)
    table.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    log.info("model comparison:\n%s", table.round(3).to_string(index=False))

    best = table.iloc[0]["model"]
    save_json({"best_model": best, "selected_by": "lowest test RMSE",
               "test_rmse": float(table.iloc[0]["test_rmse"])}, RESULTS_DIR / "best_model.json")
    log.info("best model: %s", best)

    out = RESULTS_DIR / "importance"
    out.mkdir(parents=True, exist_ok=True)
    for m in dict.fromkeys([best, "xgb", "rf", "linear"]):
        model = stack if m == "stack" else joblib.load(MODELS_DIR / f"{m}.joblib")
        t0 = time.perf_counter()
        pi = permutation_importance(model, X_te, y_te, n_repeats=20, random_state=SEED,
                                    scoring="neg_root_mean_squared_error", n_jobs=jobs)
        imp = pd.DataFrame({"feature": features,
                            "importance_rmse_increase": pi.importances_mean,
                            "std": pi.importances_std}).sort_values("importance_rmse_increase", ascending=False)
        imp.to_csv(out / f"permutation_{m}.csv", index=False)
        log.info("permutation importance %s (%.1fs), top 5: %s", m, time.perf_counter() - t0,
                 imp.head(5)[["feature", "importance_rmse_increase"]].round(3).values.tolist())
    log.info("done")


if __name__ == "__main__":
    main()
