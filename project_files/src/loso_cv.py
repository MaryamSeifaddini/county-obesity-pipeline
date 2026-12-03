"""Stage 4 - leave-one-state-out (LOSO) cross-validation.

Question: does a model trained on some states generalize to a state it has
never seen?  For each of the 49 states (48 contiguous states + DC), we train
on all other states and predict every county in the held-out state.

Hyperparameters are the tuned ones from train.py (no re-tuning per fold).
The best model (results/best_model.json, override with env LOSO_MODELS) is
compared with plain linear regression as a reference. Folds run in parallel
across N_JOBS cores.

Outputs (results/loso/):
  <model>_predictions.csv   every county, out-of-state prediction
  <model>_by_state.csv      RMSE / MAE / bias per held-out state
  loso_summary.json         pooled metrics for each model
"""
import os
import time

import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_predict

from common import (GROUP, RESULTS_DIR, SEED, TARGET, cpu_info, get_logger, load_clean,
                    load_json, n_jobs, regression_metrics, save_json)
from train import make_pipeline


def model_for(name: str):
    if name == "stack":
        from compare import build_stack
        return build_stack(1)
    params = load_json(RESULTS_DIR / "train" / f"{name}_metrics.json")["best_params"]
    return make_pipeline(name, **params)


def fit_predict_fold(model, X, y, train_idx, test_idx):
    m = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
    return test_idx, m.predict(X.iloc[test_idx])


def run_loso(name, df, features, jobs, log):
    X, y, groups = df[features], df[TARGET], df[GROUP]
    model = model_for(name)
    splits = list(LeaveOneGroupOut().split(X, y, groups))
    log.info("%s: %d folds (states), n_jobs=%d", name, len(splits), jobs)
    t0 = time.perf_counter()
    results = Parallel(n_jobs=jobs)(delayed(fit_predict_fold)(model, X, y, tr, te) for tr, te in splits)
    seconds = time.perf_counter() - t0
    pred = pd.Series(index=df.index, dtype=float)
    for idx, p in results:
        pred.iloc[idx] = p

    # Same model, ordinary random 5-fold CV on the same rows: the gap between
    # this and LOSO shows how much "unseen state" costs.
    rand = cross_val_predict(model, X, y, cv=KFold(5, shuffle=True, random_state=SEED), n_jobs=jobs)

    preds = df[["FIPS", "NAME", GROUP, TARGET]].assign(predicted=pred.values, error=pred.values - y.values)
    by_state = preds.groupby(GROUP).apply(lambda g: pd.Series({
        "n_counties": len(g),
        "rmse": float(((g.error) ** 2).mean() ** 0.5),
        "mae": float(g.error.abs().mean()),
        "bias": float(g.error.mean()),          # >0 means the model over-predicts that state
        "mean_obesity": float(g[TARGET].mean()),
    }), include_groups=False).reset_index().sort_values("rmse", ascending=False)

    out = RESULTS_DIR / "loso"
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / f"{name}_predictions.csv", index=False)
    by_state.to_csv(out / f"{name}_by_state.csv", index=False)
    summary = {
        "loso": regression_metrics(y, pred),
        "random_5fold": regression_metrics(y, rand),
        "state_rmse_median": float(by_state.rmse.median()),
        "worst_states": by_state.head(5)[[GROUP, "n_counties", "rmse", "bias"]].round(3).to_dict("records"),
        "best_states": by_state.tail(5)[[GROUP, "n_counties", "rmse", "bias"]].round(3).to_dict("records"),
        "n_folds": len(splits), "seconds": round(seconds, 2),
    }
    log.info("%s LOSO: rmse=%.3f r2=%.3f | random 5-fold: rmse=%.3f r2=%.3f | %.1fs",
             name, summary["loso"]["rmse"], summary["loso"]["r2"],
             summary["random_5fold"]["rmse"], summary["random_5fold"]["r2"], seconds)
    log.info("%s worst states: %s", name, summary["worst_states"])
    return summary


def main():
    log = get_logger("loso_cv")
    jobs = n_jobs()
    df, features = load_clean()
    if os.environ.get("LOSO_MODELS"):
        names = os.environ["LOSO_MODELS"].split(",")
    else:
        best = load_json(RESULTS_DIR / "best_model.json")["best_model"]
        names = list(dict.fromkeys([best, "linear"]))
    log.info("models: %s, counties=%d, states=%d", names, len(df), df[GROUP].nunique())
    summary = {n: run_loso(n, df, features, jobs, log) for n in names}
    summary["hardware"] = cpu_info()
    save_json(summary, RESULTS_DIR / "loso" / "loso_summary.json")
    log.info("done")


if __name__ == "__main__":
    main()
