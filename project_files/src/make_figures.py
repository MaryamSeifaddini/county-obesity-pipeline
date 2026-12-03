"""Stage 6 - figures and summary tables for the report.

Reads everything the earlier stages wrote under results/ and saves PNGs to
figures/ plus a short results/summary.md. Any stage that has not run yet is
skipped with a warning, so this can be re-run at any time.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES_DIR, RESULTS_DIR, TARGET, get_logger, load_clean, load_json

# Reference palette (light mode)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RED, GRAY_MID = "#ec4647", "#efefef"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
LABELS = {"linear": "Linear regression", "elasticnet": "Elastic net", "rf": "Random forest",
          "xgb": "XGBoost", "stack": "Stacked ensemble"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def save(fig, name, log):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name)
    plt.close(fig)
    log.info("saved %s", FIGURES_DIR / name)


def fig_model_comparison(log):
    t = pd.read_csv(RESULTS_DIR / "model_comparison.csv").sort_values("test_rmse", ascending=False)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    y = np.arange(len(t))
    ax.barh(y, t.test_rmse, height=0.55, color=BLUE, edgecolor="white", linewidth=2)
    for yi, (rmse, r2) in enumerate(zip(t.test_rmse, t.test_r2)):
        ax.text(rmse + 0.02, yi, f"RMSE {rmse:.2f}  |  R² {r2:.2f}", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(y, [LABELS[m] for m in t.model])
    ax.set_xlim(0, t.test_rmse.max() * 1.35)
    ax.set_xlabel("Test RMSE (percentage points of obesity) - lower is better")
    ax.set_title("Model comparison on the held-out test set (n = 622 counties)", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig1_model_comparison.png", log)


def fig_pred_vs_actual(log):
    best = load_json(RESULTS_DIR / "best_model.json")["best_model"]
    p = pd.read_csv(RESULTS_DIR / "train" / f"{best}_test_predictions.csv")
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(p.actual, p.predicted, s=14, color=BLUE, alpha=0.55, edgecolor="white", linewidth=0.4)
    lo, hi = min(p.actual.min(), p.predicted.min()) - 1, max(p.actual.max(), p.predicted.max()) + 1
    ax.plot([lo, hi], [lo, hi], color=TEXT2, linewidth=1.2, linestyle="--")
    ax.text(hi - 0.5, hi - 1.2, "perfect prediction", color=TEXT2, ha="right", fontsize=8)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Actual obesity prevalence (%)", ylabel="Predicted (%)")
    ax.set_title(f"{LABELS[best]}: predicted vs actual (test set)", loc="left")
    save(fig, "fig2_pred_vs_actual.png", log)


def fig_importance(log):
    best = load_json(RESULTS_DIR / "best_model.json")["best_model"]
    imp = pd.read_csv(RESULTS_DIR / "importance" / f"permutation_{best}.csv").head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(imp.feature, imp.importance_rmse_increase, xerr=imp["std"], height=0.6, color=BLUE,
            edgecolor="white", linewidth=2, error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
    ax.set_xlabel("Increase in test RMSE when the feature is shuffled")
    ax.set_title(f"Permutation importance - {LABELS[best]} (top 12 of 21)", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig3_permutation_importance.png", log)


def fig_loso(log):
    s = load_json(RESULTS_DIR / "loso" / "loso_summary.json")
    models = [m for m in s if m != "hardware"]
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    x = np.arange(len(models))
    w = 0.36
    rand = [s[m]["random_5fold"]["rmse"] for m in models]
    loso = [s[m]["loso"]["rmse"] for m in models]
    ax.bar(x - w / 2 - 0.01, rand, w, color=BLUE, label="Random 5-fold CV", edgecolor="white", linewidth=2)
    ax.bar(x + w / 2 + 0.01, loso, w, color=ORANGE, label="Leave-one-state-out CV", edgecolor="white", linewidth=2)
    for xi, (a, b) in enumerate(zip(rand, loso)):
        ax.text(xi - w / 2, a + 0.04, f"{a:.2f}", ha="center", fontsize=9, color=TEXT)
        ax.text(xi + w / 2, b + 0.04, f"{b:.2f}", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(x, [LABELS[m] for m in models])
    ax.set_ylabel("RMSE (percentage points)")
    ax.set_ylim(0, max(loso + rand) * 1.25)
    ax.set_title("Accuracy drops when the whole state is unseen", loc="left")
    ax.legend(loc="upper left", ncols=2)
    ax.grid(axis="x", visible=False)
    save(fig, "fig4_loso_vs_random_cv.png", log)


def fig_state_bias(log):
    s = load_json(RESULTS_DIR / "loso" / "loso_summary.json")
    best = [m for m in s if m != "hardware"][0]
    b = pd.read_csv(RESULTS_DIR / "loso" / f"{best}_by_state.csv")
    b = b[b.n_counties >= 5].sort_values("bias")
    fig, ax = plt.subplots(figsize=(6.5, 8))
    colors = [RED if v > 0 else BLUE for v in b.bias]
    ax.barh(b.STATE_NAME, b.bias, color=colors, height=0.7, edgecolor="white", linewidth=1)
    ax.axvline(0, color=TEXT2, linewidth=1)
    ax.set_xlabel("Mean error when the state is held out (predicted - actual, points)")
    ax.set_title(f"Which states does {LABELS[best]} get wrong? (LOSO, states with 5+ counties)", loc="left")
    ax.text(0.98, 0.02, "red = over-predicts obesity\nblue = under-predicts", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color=TEXT2)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", visible=False)
    save(fig, "fig5_loso_state_bias.png", log)


def fig_scaling(log):
    files = sorted((RESULTS_DIR / "benchmark").glob("bench_cpu*.json"))
    if not files:
        log.warning("no benchmark results yet - skipping scaling figure")
        return None
    rows = []
    for f in files:
        d = load_json(f)
        for m, r in d["results"].items():
            rows.append({"cpus": d["cpus"], "model": m, "seconds": r["seconds_median"],
                         "peak_mb": r["peak_rss_mb"], "node": d["hardware"]["node"],
                         "cpu_model": d["hardware"]["cpu_model"]})
    t = pd.DataFrame(rows).sort_values(["model", "cpus"])
    base = t[t.cpus == t.cpus.min()].set_index("model").seconds
    t["speedup"] = t.apply(lambda r: base[r.model] / r.seconds, axis=1)
    t["efficiency"] = t.speedup / (t.cpus / t.cpus.min())
    t.to_csv(RESULTS_DIR / "benchmark" / "scaling_table.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    cpus = sorted(t.cpus.unique())
    for (m, g), color in zip(t.groupby("model"), [BLUE, ORANGE]):
        axes[0].plot(g.cpus, g.seconds, marker="o", markersize=6, linewidth=2, color=color, label=LABELS[m])
        axes[1].plot(g.cpus, g.speedup, marker="o", markersize=6, linewidth=2, color=color, label=LABELS[m])
        axes[2].plot(g.cpus, g.peak_mb, marker="o", markersize=6, linewidth=2, color=color, label=LABELS[m])
    axes[1].plot(cpus, [c / min(cpus) for c in cpus], color=TEXT2, linestyle="--", linewidth=1.2, label="Ideal (linear)")
    titles = ["Runtime (5-fold CV, median)", "Speedup vs 1 CPU", "Peak memory"]
    ylabels = ["Seconds", "Speedup (x)", "MB"]
    for ax, ti, yl in zip(axes, titles, ylabels):
        ax.set_xscale("log", base=2)
        ax.set_xticks(cpus, [str(c) for c in cpus])
        ax.minorticks_off()
        ax.set_xlabel("CPU cores in the pod")
        ax.set_ylabel(yl)
        ax.set_title(ti, loc="left")
    axes[0].set_ylim(bottom=0)
    axes[2].set_ylim(bottom=0)
    axes[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, "fig6_cpu_scaling.png", log)
    return t


def fig_correlation(log):
    df, features = load_clean()
    corr = df.loc[df.split == "train", [TARGET] + features].corr()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, GRAY_MID, RED])
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=7)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.75, label="Pearson correlation")
    ax.set_title("Correlation of obesity and the 21 selected features (training split)", loc="left")
    save(fig, "fig7_correlation_selected.png", log)


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional 'tabulate' dependency."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def write_summary(scaling, log):
    lines = ["# Results summary", ""]
    pre = load_json(RESULTS_DIR / "preprocess" / "preprocess_summary.json")
    lines += [f"- Counties after cleaning: {pre['clean_rows']} ({pre['n_train']} train / {pre['n_test']} test), "
              f"{pre['n_states']} states", f"- Features: {pre['n_selected']} of {pre['n_candidates']} candidates kept; "
              f"dropped for VIF: {', '.join(d['feature'] for d in pre['dropped_by_vif'])}", ""]
    t = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    lines += ["## Model comparison (test set)", "", md_table(t.round(3)), ""]
    s = load_json(RESULTS_DIR / "loso" / "loso_summary.json")
    lines += ["## Leave-one-state-out", ""]
    for m in [k for k in s if k != "hardware"]:
        lines.append(f"- {LABELS[m]}: LOSO RMSE {s[m]['loso']['rmse']:.3f} (R² {s[m]['loso']['r2']:.3f}) vs "
                     f"random 5-fold RMSE {s[m]['random_5fold']['rmse']:.3f} (R² {s[m]['random_5fold']['r2']:.3f})")
    if scaling is not None:
        lines += ["", "## CPU scaling", "", md_table(scaling.round(3))]
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    log.info("wrote %s", RESULTS_DIR / "summary.md")


def main():
    log = get_logger("make_figures")
    steps = [fig_model_comparison, fig_pred_vs_actual, fig_importance, fig_loso, fig_state_bias, fig_correlation]
    for step in steps:
        try:
            step(log)
        except FileNotFoundError as e:
            log.warning("skipping %s: %s", step.__name__, e)
    scaling = fig_scaling(log)
    try:
        write_summary(scaling, log)
    except FileNotFoundError as e:
        log.warning("summary incomplete: %s", e)
    log.info("done")


if __name__ == "__main__":
    main()
