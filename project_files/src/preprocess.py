"""Stage 1 - clean the raw county data and choose features.

Steps
1. Load the raw CSV (3,108 counties, 86 columns).
2. Turn hidden missing-value codes into real missing values:
   -1 and -99 are used as "missing" in several columns, and one county
   (Oglala Lakota, SD) has 0 for obesity, inactivity and diabetes.
3. Drop rows with no valid target (obesity <= 0).
4. Drop identifiers, undocumented columns, and reverse-causal variables
   (diabetes and hypertension are consequences of obesity, not causes).
5. Engineer a few rate features from raw counts (density, owner-occupancy,
   vacancy) so all candidates are on a per-county-share scale.
6. Make one fixed 80/20 train/test split (seed 42) used by every later stage.
7. Reduce multicollinearity: iteratively drop the non-protected candidate
   with the highest VIF until every non-protected VIF <= VIF_MAX (the five
   research variables in PROTECTED are always kept). VIF is computed on TRAINING rows only so
   the test set never influences feature choice.

Imputation and scaling are NOT done here. They live inside each model's
sklearn Pipeline, so they are re-fit on training folds only (no leakage).
"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor

from common import (CLEAN_FILE, FEATURES_FILE, GROUP, ID_COLS, RAW_FILE,
                    RESULTS_DIR, SEED, TARGET, get_logger, save_json)

VIF_MAX = float(os.environ.get("VIF_MAX", "5"))

# The research questions are about these variables, so they are never
# dropped by the VIF step; overlapping variables are removed around them.
PROTECTED = ["ltpia_prev", "no_college", "income", "foodstmp", "parks"]
TEST_SIZE = 0.2

# Missing-value codes found in the raw file
MISSING_CODES = [-1, -99]

# Never used as predictors
DROP_ALWAYS = [
    "OBJECTID", "STATE_FIPS", "CNTY_FIPS", "US_bnd",   # identifiers / constant
    "Value", "theme_rang",                              # undocumented map theme
    "dm_prev_ad", "htnadh_all",                          # reverse causation
]

# Candidate predictors (rates, shares, indices). Raw head-counts such as
# WHITE or AGE_25_34 are left out because they mostly measure county size.
CANDIDATES = [
    # behaviour
    "ltpia_prev",
    # education
    "no_hsdip", "no_college",
    # economic
    "income", "home_val", "GINI", "povpct", "unemploy", "foodstmp", "medicaid", "pctui",
    # household / housing
    "female_hd", "sev_housin", "AVE_HH_SZ", "owner_occ_rate", "vacancy_rate",
    # demographic
    "perc_65up", "MED_AGE", "perc_black", "perc_hisp", "perc_api", "perc_aian",
    # place / environment
    "log_pop_density", "NCHS_colla", "airqual", "parks", "UV__Wh_msq",
]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_pop_density"] = np.log1p(df["POP_SQMI"])
    df["owner_occ_rate"] = 100 * df["OWNER_OCC"] / df["HSE_UNITS"]
    df["vacancy_rate"] = 100 * df["VACANT"] / df["HSE_UNITS"]
    return df


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    Xs = (X - X.mean()) / X.std(ddof=0)
    Xs = Xs.assign(const=1.0)
    rows = [(c, variance_inflation_factor(Xs.values, i))
            for i, c in enumerate(Xs.columns) if c != "const"]
    return pd.DataFrame(rows, columns=["feature", "vif"]).sort_values("vif", ascending=False)


def select_by_vif(X: pd.DataFrame, log) -> tuple[list, list, pd.DataFrame]:
    keep = list(X.columns)
    dropped = []
    first = vif_table(X)
    while True:
        tab = vif_table(X[keep])
        tab = tab[~tab.feature.isin(PROTECTED)]
        top = tab.iloc[0]
        if top.vif <= VIF_MAX:
            break
        log.info("VIF drop: %-16s VIF=%.2f", top.feature, top.vif)
        dropped.append({"feature": top.feature, "vif": round(float(top.vif), 2)})
        keep.remove(top.feature)
    final = vif_table(X[keep])
    merged = first.rename(columns={"vif": "vif_initial"}).merge(
        final.rename(columns={"vif": "vif_final"}), on="feature", how="left")
    return keep, dropped, merged


def main():
    log = get_logger("preprocess")
    log.info("reading %s", RAW_FILE)
    raw = pd.read_csv(RAW_FILE, encoding="latin1")
    log.info("raw shape: %s", raw.shape)

    df = raw.copy()
    num_cols = df.select_dtypes("number").columns
    codes = {}
    for code in MISSING_CODES:
        hit = (df[num_cols] == code).sum()
        hit = hit[hit > 0]
        for col, n in hit.items():
            codes[f"{col} == {code}"] = int(n)
        df[num_cols] = df[num_cols].replace(code, np.nan)
    log.info("missing-value codes replaced: %s", codes)

    bad_target = df[TARGET].isna() | (df[TARGET] <= 0)
    removed = df.loc[bad_target, ["NAME", "STATE_NAME", TARGET]].to_dict("records")
    log.info("rows removed (no valid obesity value): %s", removed)
    df = df.loc[~bad_target].reset_index(drop=True)

    df = engineer(df.drop(columns=DROP_ALWAYS))
    missing = df[CANDIDATES].isna().sum()
    log.info("missing values left in candidates (imputed later inside model pipelines): %s",
             missing[missing > 0].to_dict())

    idx_train, idx_test = train_test_split(df.index, test_size=TEST_SIZE, random_state=SEED)
    df["split"] = "train"
    df.loc[idx_test, "split"] = "test"
    log.info("split: %d train / %d test, %d states", len(idx_train), len(idx_test), df[GROUP].nunique())

    X_train = df.loc[idx_train, CANDIDATES]
    X_train = X_train.fillna(X_train.median())   # VIF needs complete data
    selected, dropped, vif = select_by_vif(X_train, log)
    log.info("selected %d of %d candidates: %s", len(selected), len(CANDIDATES), selected)

    clean = df[ID_COLS + ["split", TARGET] + CANDIDATES]
    CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(CLEAN_FILE, index=False)
    save_json({"target": TARGET, "group": GROUP, "candidates": CANDIDATES,
               "selected": selected, "dropped_by_vif": dropped, "vif_max": VIF_MAX,
               "protected": PROTECTED},
              FEATURES_FILE)

    out = RESULTS_DIR / "preprocess"
    out.mkdir(parents=True, exist_ok=True)
    vif.to_csv(out / "vif_table.csv", index=False)
    corr = clean.loc[clean.split == "train", [TARGET] + selected].corr()
    corr.to_csv(out / "correlation_selected.csv")
    summary = {
        "raw_shape": list(raw.shape),
        "clean_rows": len(clean),
        "rows_removed": removed,
        "missing_codes_replaced": codes,
        "missing_after_cleaning": missing[missing > 0].to_dict(),
        "n_train": int(len(idx_train)), "n_test": int(len(idx_test)),
        "n_states": int(df[GROUP].nunique()),
        "n_candidates": len(CANDIDATES), "n_selected": len(selected),
        "selected": selected, "dropped_by_vif": dropped,
        "target_summary": clean[TARGET].describe().round(3).to_dict(),
    }
    save_json(summary, out / "preprocess_summary.json")
    log.info("wrote %s and %s", CLEAN_FILE, FEATURES_FILE)
    log.info("done")


if __name__ == "__main__":
    main()
