import argparse
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold

try:
    from catboost import CatBoostRegressor
    HAS_CAT = True
except ImportError:
    HAS_CAT = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
TRAIN_CANDIDATES = [ROOT / "data" / "train.csv", ROOT / "train.csv"]
DEFAULT_TEST_PATH = ROOT / "test.csv"
DEFAULT_OUTPUT_PATH = ROOT / "predictions.csv"

TARGET_COL = "hours_spent"
LABEL_ONLY_COLS = [TARGET_COL]
ID_COL = ["project_id"]
CAP = 140.7

AUTHOR_PRIOR_MAP = {"0": 0.0, "1-2": 1.5, "3-5": 4.0, "6+": 7.0}
AUTHOR_AGE_MAP = {"<1": 0.5, "1-2": 1.5, "3-5": 4.0, "6+": 7.0}

# (new_name, numerator, denominator) -> num / (den.fillna(0) + 1)
RATIOS = [
    ("lines_added_per_commit", "lines_added_total", "num_commits"),
    ("del_to_add_ratio", "lines_deleted_total", "lines_added_total"),
    ("active_day_ratio", "active_commit_days", "project_span_days"),
    ("commits_per_active_day", "num_commits", "active_commit_days"),
    ("max_commit_share", "max_lines_in_one_commit", "lines_added_total"),
    ("loc_per_file_calc", "lines_of_code", "num_source_files"),
    ("loc_to_added_ratio", "lines_of_code", "lines_added_total"),
    ("lines_per_active_day", "lines_added_total", "active_commit_days"),
    ("commits_per_span_day", "num_commits", "project_span_days"),
    ("readme_words_per_heading", "readme_word_count", "readme_num_headings"),
    ("files_per_dir", "num_source_files", "num_directories"),
    ("test_file_ratio", "num_test_files", "num_source_files"),
    ("deps_per_file", "num_dependencies", "num_source_files"),
    ("loc_per_commit", "lines_of_code", "num_commits"),
    ("loc_per_active_day", "lines_of_code", "active_commit_days"),
]

GIT_COLS = [
    "num_commits", "active_commit_days", "project_span_days", "lines_added_total",
    "lines_deleted_total", "churn_ratio", "median_lines_per_commit",
    "max_lines_in_one_commit", "pct_code_in_first_commit", "num_commit_authors",
    "avg_commit_msg_length", "pct_generic_commit_msgs", "num_branches", "num_merge_commits",
]
LIVE_COLS = [
    "is_mobile_responsive", "num_js_files_loaded", "num_internal_pages",
    "page_weight_kb", "load_time_ms",
]
MEDIA_COLS = ["num_image_files", "num_audio_files", "num_3d_model_files", "num_font_files"]

BOOL_TOKENS = {"true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0,
               "1": 1.0, "0": 0.0, "1.0": 1.0, "0.0": 0.0}


def coerce_bool_like(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if c in ID_COL:
            continue
        s = out[c]
        if s.dtype == bool:
            out[c] = s.astype(float)
        elif s.dtype == object or str(s.dtype) in ("str", "string"):
            vals = set(s.dropna().astype(str).str.strip().str.lower().unique())
            if vals and vals <= set(BOOL_TOKENS):
                out[c] = s.astype(object).map(
                    lambda v: np.nan if pd.isna(v) else BOOL_TOKENS[str(v).strip().lower()]
                ).astype(float)
    return out


def engineer_features(data: pd.DataFrame, excluded_cols: set) -> pd.DataFrame:
    out = coerce_bool_like(data)
    raw_cols = [c for c in out.columns if c not in excluded_cols and c not in ID_COL]

    out["na_count_row"] = out[raw_cols].isna().sum(axis=1)
    out["na_rate_row"] = out["na_count_row"] / max(len(raw_cols), 1)

    g = [c for c in GIT_COLS if c in out.columns]
    if g:
        out["git_na_count"] = out[g].isna().sum(axis=1)
    l = [c for c in LIVE_COLS if c in out.columns]
    if l:
        out["live_site_na_count"] = out[l].isna().sum(axis=1)

    for name, num, den in RATIOS:
        if num in out.columns and den in out.columns:
            out[name] = out[num] / (out[den].fillna(0) + 1.0)

    m = [c for c in MEDIA_COLS if c in out.columns]
    if m:
        total_media = out[m].fillna(0).sum(axis=1)
        out["total_media_files"] = total_media
        if "asset_size_mb" in out.columns:
            out["mb_per_media_file"] = out["asset_size_mb"] / (total_media + 1.0)

    if {"pct_code_in_first_commit", "pct_generic_commit_msgs"}.issubset(out.columns):
        out["dump_x_generic_msgs"] = (
            out["pct_code_in_first_commit"].fillna(0) * out["pct_generic_commit_msgs"].fillna(0)
        )
    if {"url_is_live", "page_weight_kb", "num_js_files_loaded"}.issubset(out.columns):
        out["live_js_density"] = (
            out["url_is_live"].fillna(0) * out["num_js_files_loaded"].fillna(0)
            / (out["page_weight_kb"].fillna(0) + 1.0)
        )

    if "stars" in out.columns:
        out["stars_capped"] = (out["stars"].fillna(0) >= 50).astype(int)
    if "forks" in out.columns:
        out["forks_capped"] = (out["forks"].fillna(0) >= 50).astype(int)
    if "num_internal_pages" in out.columns:
        out["pages_capped"] = (out["num_internal_pages"].fillna(0) >= 20).astype(int)

    if "author_prior_projects" in out.columns:
        out["author_prior_projects_num"] = (
            out["author_prior_projects"].astype(str).str.strip().map(AUTHOR_PRIOR_MAP)
        )
    if "author_account_age_years" in out.columns:
        out["author_account_age_num"] = (
            out["author_account_age_years"].astype(str).str.strip().map(AUTHOR_AGE_MAP)
        )
    if "lines_of_code" in out.columns:
        out["zero_loc_flag"] = (out["lines_of_code"].fillna(0) == 0).astype(int)

    return out


def build_features(df: pd.DataFrame, excluded_cols: set) -> pd.DataFrame:
    feat = engineer_features(df, excluded_cols)
    drop_cols = [c for c in LABEL_ONLY_COLS + ID_COL if c in feat.columns]
    return feat.drop(columns=drop_cols).copy()


def build_matrices(train_df: pd.DataFrame, test_df: pd.DataFrame):
    excluded = set(LABEL_ONLY_COLS)
    Xtr = build_features(train_df, excluded)
    Xte = build_features(test_df.drop(columns=LABEL_ONLY_COLS, errors="ignore"), excluded)
    for c in Xtr.columns:
        if c not in Xte.columns:
            Xte[c] = np.nan
    Xte = Xte[Xtr.columns]
    n = len(Xtr)

    full = pd.concat([Xtr, Xte], ignore_index=True)
    cat_cols = full.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()
    num_cols = [c for c in full.columns if c not in cat_cols]

    num = full[num_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    tree = num.copy()
    cat_df = num.copy()
    ord_df = num.copy()
    for c in cat_cols:
        s = full[c].fillna("MISSING").astype(str)
        tree[c] = s.astype("category")          # joint categories for train+test
        cat_df[c] = s
        ord_df[c] = s.astype("category").cat.codes.astype(float)
    cat_mask = [c in cat_cols for c in ord_df.columns]

    # ridge matrix: signed log, median impute (train stats), missing flags, dummies, standardize
    logn = np.sign(num) * np.log1p(np.abs(num))
    med = logn.iloc[:n].median()
    miss = num.isna().astype(float)
    miss = miss.loc[:, miss.iloc[:n].std() > 0].add_suffix("_isna")
    ridge = pd.concat([logn.fillna(med).fillna(0), miss], axis=1)
    if cat_cols:
        ridge = pd.concat(
            [ridge, pd.get_dummies(full[cat_cols].fillna("MISSING").astype(str), dtype=float)],
            axis=1,
        )
    mu, sd = ridge.iloc[:n].mean(), ridge.iloc[:n].std().replace(0, 1)
    ridge = ((ridge - mu) / sd).to_numpy()

    return {
        "n": n, "cat_cols": cat_cols, "cat_mask": cat_mask,
        "tree": tree, "cat": cat_df, "ord": ord_df, "ridge": ridge,
    }


def make_models(M, seed):
    n = M["n"]
    cat_cols = M["cat_cols"]

    def split(key, tr, va):
        X = M[key]
        if isinstance(X, pd.DataFrame):
            return X.iloc[:n].iloc[tr], X.iloc[:n].iloc[va], X.iloc[n:]
        return X[:n][tr], X[:n][va], X[n:]

    def fit_lgb(params):
        def f(tr, va, y):
            Xt, Xv, Xe = split("tree", tr, va)
            m = lgb.LGBMRegressor(n_estimators=3000, subsample_freq=1, verbose=-1,
                                  random_state=seed, n_jobs=-1, **params)
            m.fit(Xt, y[tr], eval_set=[(Xv, y[va])],
                  callbacks=[lgb.early_stopping(80, verbose=False)])
            return m.predict(Xv), m.predict(Xe)
        return f

    def fit_hgb(tr, va, y):
        Xt, Xv, Xe = split("ord", tr, va)
        m = HistGradientBoostingRegressor(
            max_iter=1500, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=25,
            l2_regularization=5.0, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=40, random_state=seed,
            categorical_features=M["cat_mask"] if any(M["cat_mask"]) else None)
        m.fit(Xt, y[tr])
        return m.predict(Xv), m.predict(Xe)

    def fit_ridge(tr, va, y):
        Xt, Xv, Xe = split("ridge", tr, va)
        m = Ridge(alpha=50.0).fit(Xt, y[tr])
        return m.predict(Xv), m.predict(Xe)

    models = {
        "lgb": fit_lgb(dict(learning_rate=0.02, num_leaves=31, min_child_samples=25,
                            subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0)),
        "lgb_small": fit_lgb(dict(learning_rate=0.02, num_leaves=7, min_child_samples=40,
                                  subsample=0.7, colsample_bytree=0.5, reg_alpha=2.0, reg_lambda=10.0)),
        "hgb": fit_hgb,
        "ridge": fit_ridge,
    }

    if HAS_CAT:
        def fit_cat(tr, va, y):
            Xt, Xv, Xe = split("cat", tr, va)
            m = CatBoostRegressor(iterations=2000, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
                                  random_seed=seed, verbose=0, thread_count=-1)
            m.fit(Xt, y[tr], cat_features=cat_cols, eval_set=(Xv, y[va]),
                  early_stopping_rounds=80, verbose=False)
            return m.predict(Xv), m.predict(Xe)
        models["cat"] = fit_cat

    if HAS_XGB:
        def fit_xgb(tr, va, y):
            Xt, Xv, Xe = split("tree", tr, va)
            m = xgb.XGBRegressor(
                n_estimators=3000, learning_rate=0.02, max_depth=4, min_child_weight=15,
                subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
                enable_categorical=True, early_stopping_rounds=80, random_state=seed,
                n_jobs=-1, tree_method="hist")
            m.fit(Xt, y[tr], eval_set=[(Xv, y[va])], verbose=False)
            return m.predict(Xv), m.predict(Xe)
        models["xgb"] = fit_xgb

    return models


def rmsle_from_log(pred_log, y_log):
    p = np.log1p(np.clip(np.expm1(pred_log), 0, CAP))
    return float(np.sqrt(np.mean((p - y_log) ** 2)))


def predict_from_dataframes(train_df, test_df, n_seeds=3, n_splits=5):
    # drop any train-only label columns automatically (anything not in test, except the target)
    extra = [c for c in train_df.columns if c not in test_df.columns and c != TARGET_COL]
    train_df = train_df.drop(columns=extra)

    M = build_matrices(train_df, test_df)
    y = train_df[TARGET_COL].clip(lower=0, upper=CAP).to_numpy()
    y_log = np.log1p(y)
    strat = pd.qcut(y_log, q=10, labels=False, duplicates="drop").astype(str)

    n, nt = M["n"], len(test_df)
    names = list(make_models(M, 0).keys())
    oof = {m: np.zeros(n) for m in names}
    te = {m: np.zeros(nt) for m in names}

    for s in range(n_seeds):
        seed = 42 + 1000 * s
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for tr, va in skf.split(np.zeros(n), strat):
            for name, fn in make_models(M, seed).items():
                pv, pt = fn(tr, va, y_log)
                oof[name][va] += pv / n_seeds
                te[name] += pt / (n_splits * n_seeds)

    for m in names:
        print(f"OOF RMSLE {m:10s}: {rmsle_from_log(oof[m], y_log):.4f}")

    A = np.column_stack([oof[m] for m in names])
    w, _ = nnls(A, y_log)
    w = w / w.sum()
    print("blend weights:", {m: round(float(x), 3) for m, x in zip(names, w)})
    print(f"OOF RMSLE BLEND     : {rmsle_from_log(A @ w, y_log):.4f}")

    blend_te = np.column_stack([te[m] for m in names]) @ w
    return np.clip(np.expm1(blend_te), 0.0, CAP)


def fallback_predict(test_df):
    feats = engineer_features(test_df.drop(columns=LABEL_ONLY_COLS, errors="ignore"),
                              set(LABEL_ONLY_COLS))
    score = np.full(len(feats), 2.2)

    def col(c):
        if c in feats.columns:
            return pd.to_numeric(feats[c], errors="coerce").fillna(0).clip(lower=0)
        return 0

    score += 0.25 * np.log1p(col("lines_of_code")) + 0.20 * np.log1p(col("num_commits"))
    score += 0.15 * np.log1p(col("active_commit_days"))
    if "zero_loc_flag" in feats.columns:
        score -= 0.30 * feats["zero_loc_flag"].to_numpy()
    preds = np.nan_to_num(np.expm1(score), nan=8.0, posinf=CAP, neginf=0.0)
    return np.clip(preds, 0.0, CAP)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=None)
    parser.add_argument("--input", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    train_path = args.train or next((p for p in TRAIN_CANDIDATES if p.exists()), None)
    test_df = pd.read_csv(args.input if args.input.exists() else DEFAULT_TEST_PATH)

    if train_path is not None and Path(train_path).exists():
        preds = predict_from_dataframes(pd.read_csv(train_path), test_df, n_seeds=args.seeds)
    else:
        print("Training file not found; using fallback predictions.")
        preds = fallback_predict(test_df)

    pd.DataFrame({
        "project_id": test_df["project_id"] if "project_id" in test_df.columns else np.arange(len(test_df)),
        TARGET_COL: preds,
    }).to_csv(args.output, index=False)
    print(f"Wrote {len(preds)} predictions to {args.output}")


if __name__ == "__main__":
    main()
