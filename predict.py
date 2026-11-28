import argparse
from pathlib import Path
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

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
DEFAULT_TRAIN_PATH = ROOT / "data" / "train.csv"
DEFAULT_TEST_PATH = ROOT / "test.csv"
DEFAULT_OUTPUT_PATH = ROOT / "predictions.csv"

TARGET_COL = "hours_spent"
LABEL_ONLY_COLS = ["hours_spent", "log_hours", "hours_bucket"]
ID_COL = ["project_id"]

AUTHOR_PRIOR_MAP = {"0": 0.0, "1-2": 1.5, "3-5": 4.0, "6+": 7.0}
AUTHOR_AGE_MAP = {"<1": 0.5, "1-2": 1.5, "3-5": 4.0, "6+": 7.0}


def engineer_features(data: pd.DataFrame, excluded_cols: set[str]) -> pd.DataFrame:
    out = data.copy()
    raw_cols = [c for c in out.columns if c not in excluded_cols and c not in ID_COL]

    out["na_count_row"] = out[raw_cols].isna().sum(axis=1)
    out["na_rate_row"] = out["na_count_row"] / max(len(raw_cols), 1)

    git_cols = [
        c
        for c in [
            "num_commits",
            "active_commit_days",
            "project_span_days",
            "lines_added_total",
            "lines_deleted_total",
            "churn_ratio",
            "median_lines_per_commit",
            "max_lines_in_one_commit",
            "pct_code_in_first_commit",
            "num_commit_authors",
            "avg_commit_msg_length",
            "pct_generic_commit_msgs",
            "num_branches",
            "num_merge_commits",
        ]
        if c in out.columns
    ]
    if git_cols:
        out["git_na_count"] = out[git_cols].isna().sum(axis=1)

    live_cols = [
        c
        for c in [
            "is_mobile_responsive",
            "num_js_files_loaded",
            "num_internal_pages",
            "page_weight_kb",
            "load_time_ms",
        ]
        if c in out.columns
    ]
    if live_cols:
        out["live_site_na_count"] = out[live_cols].isna().sum(axis=1)

    if {"lines_added_total", "num_commits"}.issubset(out.columns):
        out["lines_added_per_commit"] = out["lines_added_total"] / (
            out["num_commits"].fillna(0) + 1.0
        )
    if {"lines_deleted_total", "lines_added_total"}.issubset(out.columns):
        out["del_to_add_ratio"] = out["lines_deleted_total"] / (
            out["lines_added_total"].fillna(0) + 1.0
        )
    if {"active_commit_days", "project_span_days"}.issubset(out.columns):
        out["active_day_ratio"] = out["active_commit_days"] / (
            out["project_span_days"].fillna(0) + 1.0
        )
    if {"num_commits", "active_commit_days"}.issubset(out.columns):
        out["commits_per_active_day"] = out["num_commits"] / (
            out["active_commit_days"].fillna(0) + 1.0
        )
    if {"max_lines_in_one_commit", "lines_added_total"}.issubset(out.columns):
        out["max_commit_share"] = out["max_lines_in_one_commit"] / (
            out["lines_added_total"].fillna(0) + 1.0
        )
    if {"lines_of_code", "num_source_files"}.issubset(out.columns):
        out["loc_per_file_calc"] = out["lines_of_code"] / (
            out["num_source_files"].fillna(0) + 1.0
        )
    if {"lines_of_code", "lines_added_total"}.issubset(out.columns):
        out["loc_to_added_ratio"] = out["lines_of_code"] / (
            out["lines_added_total"].fillna(0) + 1.0
        )

    media_cols = [
        c
        for c in [
            "num_image_files",
            "num_audio_files",
            "num_3d_model_files",
            "num_font_files",
        ]
        if c in out.columns
    ]
    if media_cols:
        total_media = out[media_cols].fillna(0).sum(axis=1)
        out["total_media_files"] = total_media
        if "asset_size_mb" in out.columns:
            out["mb_per_media_file"] = out["asset_size_mb"] / (total_media + 1.0)

    if {"pct_code_in_first_commit", "pct_generic_commit_msgs"}.issubset(out.columns):
        out["dump_x_generic_msgs"] = (
            out["pct_code_in_first_commit"].fillna(0)
            * out["pct_generic_commit_msgs"].fillna(0)
        )

    if {"url_is_live", "page_weight_kb", "num_js_files_loaded"}.issubset(out.columns):
        out["live_js_density"] = (
            out["url_is_live"].fillna(0)
            * out["num_js_files_loaded"].fillna(0)
            / (out["page_weight_kb"].fillna(0) + 1.0)
        )

    if "stars" in out.columns:
        out["stars_capped"] = (out["stars"].fillna(0) >= 50).astype(int)
    if "forks" in out.columns:
        out["forks_capped"] = (out["forks"].fillna(0) >= 50).astype(int)
    if "num_internal_pages" in out.columns:
        out["pages_capped"] = (out["num_internal_pages"].fillna(0) >= 20).astype(int)

    return out


def add_author_and_zero_loc_features(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()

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


def build_features(df: pd.DataFrame, excluded_cols: set[str]) -> pd.DataFrame:
    feat = add_author_and_zero_loc_features(engineer_features(df, excluded_cols))
    drop_cols = [c for c in LABEL_ONLY_COLS + ID_COL if c in feat.columns]
    return feat.drop(columns=drop_cols).copy()


def predict_from_dataframes(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    clean_train = train_df.drop(columns=["log_hours", "hours_bucket"], errors="ignore")
    clean_test = test_df.drop(columns=["log_hours", "hours_bucket", TARGET_COL], errors="ignore")

    shared_excluded = set(LABEL_ONLY_COLS) | set(
        c for c in clean_train.columns if c not in clean_test.columns and c not in ID_COL
    )

    X_train = build_features(clean_train, shared_excluded)
    X_test = build_features(clean_test, shared_excluded)

    for col in X_train.columns:
        if col not in X_test.columns:
            X_test[col] = np.nan
    X_test = X_test[X_train.columns].copy()

    y = train_df[TARGET_COL].clip(lower=0, upper=140.7).to_numpy()
    y_log = np.log1p(y)

    if "hours_bucket" in train_df.columns and train_df["hours_bucket"].notna().all():
        strat_key = train_df["hours_bucket"].astype(str)
    else:
        strat_key = pd.qcut(y_log, q=10, labels=False, duplicates="drop").astype(str)

    cat_cols = X_train.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    X_tr_num = X_train.copy()
    X_te_num = X_test.copy()
    X_tr_num[num_cols] = X_tr_num[num_cols].replace([np.inf, -np.inf], np.nan)
    X_te_num[num_cols] = X_te_num[num_cols].replace([np.inf, -np.inf], np.nan)

    X_tr_tree = X_tr_num.copy()
    X_te_tree = X_te_num.copy()
    for c in cat_cols:
        X_tr_tree[c] = X_tr_tree[c].fillna("MISSING").astype(str).astype("category")
        X_te_tree[c] = X_te_tree[c].fillna("MISSING").astype(str).astype("category")

    X_tr_cat = X_tr_num.copy()
    X_te_cat = X_te_num.copy()
    for c in cat_cols:
        X_tr_cat[c] = X_tr_cat[c].fillna("MISSING").astype(str)
        X_te_cat[c] = X_te_cat[c].fillna("MISSING").astype(str)

    active_num_cols = [c for c in num_cols if c in X_tr_num.columns]
    active_cat_cols = [c for c in cat_cols if c in X_tr_cat.columns]

    model_names = ["lgb", "hgb", "ridge"] + (["cat"] if HAS_CAT else []) + (["xgb"] if HAS_XGB else [])
    test_log = {m: np.zeros(len(X_test), dtype=float) for m in model_names}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, strat_key)):
        hgb_transformers = [("num", "passthrough", active_num_cols)]
        if active_cat_cols:
            hgb_transformers.append((
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                ),
                active_cat_cols,
            ))
        hgb_preproc = ColumnTransformer(
            transformers=hgb_transformers,
            remainder="drop",
        )

        ridge_transformers = [(
            "num",
            Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
            ]),
            active_num_cols,
        )]
        if active_cat_cols:
            ridge_transformers.append((
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]),
                active_cat_cols,
            ))
        ridge_preproc = ColumnTransformer(
            transformers=ridge_transformers,
            remainder="drop",
        )

        hgb_kwargs = dict(
            max_iter=1500,
            learning_rate=0.03,
            max_leaf_nodes=31,
            min_samples_leaf=25,
            l2_regularization=5.0,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=40,
            random_state=42 + fold,
        )
        if active_cat_cols:
            hgb_kwargs["categorical_features"] = list(
                range(len(active_num_cols), len(active_num_cols) + len(active_cat_cols))
            )

        m_lgb = lgb.LGBMRegressor(
            n_estimators=2500,
            learning_rate=0.025,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42 + fold,
            verbose=-1,
        )
        m_lgb.fit(
            X_tr_tree.iloc[tr_idx],
            y_log[tr_idx],
            eval_set=[(X_tr_tree.iloc[va_idx], y_log[va_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        test_log["lgb"] += m_lgb.predict(X_te_tree) / skf.n_splits

        m_hgb = Pipeline([
            ("preproc", hgb_preproc),
            ("hgb", HistGradientBoostingRegressor(**hgb_kwargs)),
        ])
        m_hgb.fit(X_tr_cat.iloc[tr_idx], y_log[tr_idx])
        test_log["hgb"] += m_hgb.predict(X_te_cat) / skf.n_splits

        m_ridge = Pipeline([("preproc", ridge_preproc), ("ridge", Ridge(alpha=15.0))])
        m_ridge.fit(X_tr_num.iloc[tr_idx], y_log[tr_idx])
        test_log["ridge"] += m_ridge.predict(X_te_num) / skf.n_splits

        if HAS_CAT:
            m_cat = CatBoostRegressor(
                iterations=2500,
                learning_rate=0.03,
                depth=6,
                l2_leaf_reg=5.0,
                random_seed=42 + fold,
                verbose=0,
            )
            m_cat.fit(
                X_tr_cat.iloc[tr_idx],
                y_log[tr_idx],
                cat_features=active_cat_cols,
                eval_set=(X_tr_cat.iloc[va_idx], y_log[va_idx]),
                early_stopping_rounds=60,
                verbose=False,
            )
            test_log["cat"] += m_cat.predict(X_te_cat) / skf.n_splits

        if HAS_XGB:
            m_xgb = xgb.XGBRegressor(
                n_estimators=2500,
                learning_rate=0.025,
                max_depth=5,
                min_child_weight=15,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                enable_categorical=True,
                early_stopping_rounds=50,
                random_state=42 + fold,
                n_jobs=-1,
            )
            m_xgb.fit(
                X_tr_tree.iloc[tr_idx],
                y_log[tr_idx],
                eval_set=[(X_tr_tree.iloc[va_idx], y_log[va_idx])],
                verbose=False,
            )
            test_log["xgb"] += m_xgb.predict(X_te_tree) / skf.n_splits

    raw_weights = {"lgb": 0.358, "hgb": 0.08, "ridge": 0.054, "cat": 0.136, "xgb": 0.373}
    active_weights = {k: v for k, v in raw_weights.items() if k in test_log}
    total_w = sum(active_weights.values())
    weights = {k: v / total_w for k, v in active_weights.items()}

    blend_log = sum(weights[m] * test_log[m] for m in model_names)
    return np.clip(np.expm1(blend_log), 0.0, 140.7)


def fallback_predict(test_df: pd.DataFrame) -> np.ndarray:
    """Deterministic fallback when train.csv is unavailable in the runner."""
    clean_test = test_df.drop(
        columns=["log_hours", "hours_bucket", TARGET_COL], errors="ignore"
    )
    feats = add_author_and_zero_loc_features(
        engineer_features(clean_test, set(LABEL_ONLY_COLS))
    )

    score = np.full(len(feats), 2.2, dtype=float)  # ~8.0 hours baseline in log1p space

    if "lines_of_code" in feats.columns:
        loc = pd.to_numeric(feats["lines_of_code"], errors="coerce").fillna(0).clip(lower=0)
        score += 0.25 * np.log1p(loc)

    if "num_commits" in feats.columns:
        commits = pd.to_numeric(feats["num_commits"], errors="coerce").fillna(0).clip(lower=0)
        score += 0.20 * np.log1p(commits)

    if "active_commit_days" in feats.columns:
        days = pd.to_numeric(feats["active_commit_days"], errors="coerce").fillna(0).clip(lower=0)
        score += 0.15 * np.log1p(days)

    if "zero_loc_flag" in feats.columns:
        zero_loc = pd.to_numeric(feats["zero_loc_flag"], errors="coerce").fillna(0)
        score -= 0.30 * zero_loc

    preds = np.expm1(score)
    preds = np.nan_to_num(preds, nan=8.0, posinf=140.7, neginf=0.0)
    return np.clip(preds, 0.0, 140.7)


def main():
    parser = argparse.ArgumentParser(description="Generate hour predictions.")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--input", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    test_path = args.input if args.input.exists() else DEFAULT_TEST_PATH
    test_df = pd.read_csv(test_path)

    if args.train.exists():
        train_df = pd.read_csv(args.train)
        preds = predict_from_dataframes(train_df, test_df)
    else:
        print(f"Training file not found at {args.train}; using fallback predictions.")
        preds = fallback_predict(test_df)

    out_df = pd.DataFrame({
        "project_id": test_df["project_id"] if "project_id" in test_df.columns else np.arange(len(test_df)),
        "predicted_hours": preds,
    })
    out_df.to_csv(args.output, index=False)
    print(f"Wrote {len(out_df)} predictions to {args.output}")


if __name__ == "__main__":
    main()
