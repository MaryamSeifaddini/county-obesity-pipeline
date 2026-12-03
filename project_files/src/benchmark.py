"""Stage 5 - CPU scaling benchmark (run once per CPU count: 1, 2, 4, 8).

Fixed workload so every run does exactly the same work:
  5-fold CV on the training split for a random forest (800 trees) and an
  XGBoost model (800 rounds), repeated REPEATS times.
The estimators themselves use N_JOBS threads (the pod's CPU limit).

For each run we record wall-clock time and peak memory (RSS of this process
and its children, sampled every 50 ms with psutil), plus the node and CPU
model, because Nautilus nodes differ.

Output: results/benchmark/bench_cpu<N>.json
"""
import os
import statistics
import threading
import time

import psutil
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from common import (RESULTS_DIR, SEED, TARGET, cpu_info, get_logger, load_clean,
                    n_jobs, save_json)

REPEATS = int(os.environ.get("REPEATS", "3"))


def workloads(threads: int):
    return {
        "rf": RandomForestRegressor(n_estimators=800, max_features=0.5, min_samples_leaf=2,
                                    random_state=SEED, n_jobs=threads),
        "xgb": XGBRegressor(n_estimators=800, max_depth=6, learning_rate=0.03, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", random_state=SEED,
                            n_jobs=threads),
    }


class PeakMemory:
    """Background sampler of resident memory (MB) for this process tree."""

    def __init__(self, interval=0.05):
        self.interval, self.peak, self._stop = interval, 0.0, threading.Event()
        self.proc = psutil.Process()

    def _rss(self):
        total = self.proc.memory_info().rss
        for child in self.proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return total / 2**20

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._rss())
            time.sleep(self.interval)

    def __enter__(self):
        self.peak = self._rss()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.thread.join()


def main():
    log = get_logger("benchmark")
    threads = n_jobs()
    df, features = load_clean()
    train = df[df.split == "train"]
    X, y = train[features], train[TARGET]
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    hw = cpu_info()
    log.info("benchmark with %d CPU(s), %d repeats, hardware=%s", threads, REPEATS, hw)

    results = {}
    for name, est in workloads(threads).items():
        pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("model", est)])
        pipe.fit(X.iloc[:200], y.iloc[:200])           # warm-up (imports, thread pools)
        times, peaks, rmse = [], [], None
        for r in range(REPEATS):
            with PeakMemory() as mem:
                t0 = time.perf_counter()
                scores = cross_val_score(pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
                times.append(time.perf_counter() - t0)
            peaks.append(mem.peak)
            rmse = float(-scores.mean())
            log.info("%s repeat %d: %.2fs, peak RSS %.0f MB, cv_rmse=%.3f", name, r + 1, times[-1], peaks[-1], rmse)
        results[name] = {
            "seconds_all": [round(t, 3) for t in times],
            "seconds_median": round(statistics.median(times), 3),
            "seconds_min": round(min(times), 3),
            "peak_rss_mb": round(max(peaks), 1),
            "cv_rmse": rmse,
        }
        log.info("%s: median %.2fs, peak %.0f MB", name, results[name]["seconds_median"], results[name]["peak_rss_mb"])

    out = RESULTS_DIR / "benchmark"
    out.mkdir(parents=True, exist_ok=True)
    save_json({"cpus": threads, "repeats": REPEATS, "folds": 5, "n_train": len(X),
               "n_features": len(features), "hardware": hw, "results": results},
              out / f"bench_cpu{threads}.json")
    log.info("done")


if __name__ == "__main__":
    main()
