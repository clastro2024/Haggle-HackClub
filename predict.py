import os
import sys
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

CAT_COLS = [
    "commit_cadence", "framework", "has_backend", "has_ci_config", "has_custom_art",
    "has_custom_domain", "has_database", "has_dockerfile", "has_docs_folder",
    "has_license", "has_tests", "hosting_type", "is_clone_or_tutorial",
    "is_forked_from_template", "is_mobile_responsive", "is_multiplayer",
    "mentions_ai_api", "primary_language", "project_category",
    "readme_has_install_instructions", "url_is_live", "uses_game_engine",
]
BOOL_COLS = [
    "has_tests", "has_ci_config", "has_dockerfile", "has_backend",
    "has_database", "has_docs_folder", "has_license", "has_custom_domain",
]
CB_PARAMS = dict(
    iterations=950,
    learning_rate=0.028,
    depth=6,
    l2_leaf_reg=18.0,
    rsm=0.60,
    subsample=0.80,
    random_strength=1.2,
    one_hot_max_size=25,
    max_ctr_complexity=1,
    cat_features=CAT_COLS,
    allow_writing_files=False,
    verbose=0,
)
SEEDS = [11, 42, 77]


def prep(df):
    x = df.drop(columns=["project_id", "hours_spent", "log_hours", "hours_bucket"], errors="ignore").copy()
    x["author_age"] = x["author_account_age_years"].astype(str).str.strip().map({"<1": 0.5, "1-2": 1.5, "3-5": 4.0, "6+": 6.0}).fillna(1.5)
    x["author_proj"] = x["author_prior_projects"].astype(str).str.strip().map({"0": 0.0, "1-2": 1.5, "3-5": 4.0, "6+": 6.0}).fillna(0.0)
    x = x.drop(columns=["author_account_age_years", "author_prior_projects"])

    cat_set = set(CAT_COLS)
    for c in x.columns:
        if c in cat_set:
            x[c] = x[c].fillna("missing").astype(str)
        else:
            x[c] = pd.to_numeric(x[c], errors="coerce")

    x["active_day_ratio"] = x["active_commit_days"] / (x["project_span_days"] + 1)
    x["commits_per_active_day"] = x["num_commits"] / x["active_commit_days"].clip(lower=1)
    x["non_first_commit_lines"] = x["lines_added_total"] * (1.0 - x["pct_code_in_first_commit"].fillna(0.5))
    x["non_generic_commits"] = x["num_commits"] * (1.0 - x["pct_generic_commit_msgs"])
    x["rewrite_ratio"] = x["lines_added_total"] / (x["lines_of_code"] + 100.0)
    x["loc_per_file"] = x["lines_of_code"] / x["num_source_files"].clip(lower=1)
    x["eng_maturity"] = sum((x[c] == "True").astype(float) for c in BOOL_COLS)
    x["is_zero_loc"] = (x["lines_of_code"] == 0).astype(float)
    x["log_days_x_med_commit"] = np.log1p(x["active_commit_days"]) * np.log1p(x["median_lines_per_commit"])
    x["loc_per_author"] = x["lines_of_code"] / x["num_commit_authors"].clip(lower=1)

    exact_loc = (x["avg_file_length"] * x["num_source_files"]).fillna(x["lines_of_code"]).clip(lower=0)
    x["exact_loc"] = exact_loc
    x["log_exact_loc"] = np.log1p(exact_loc)
    nm = (x["num_commits"] - x["num_merge_commits"]).clip(lower=1)
    x["non_merge_commits"] = nm
    x["typical_commit_work"] = np.log1p(x["median_lines_per_commit"].clip(lower=0) * nm)

    num_cols = sorted([c for c in x.columns if c not in cat_set])
    return x[num_cols + CAT_COLS]


def fit_bundle():
    train_path = "./train.csv" if os.path.exists("./train.csv") else "./Week 1/train.csv"
    train = pd.read_csv(train_path, dtype={"project_id": str})
    X_tr = prep(train)
    y_tr = np.log1p(train["hours_spent"].to_numpy(float))
    models = [CatBoostRegressor(**CB_PARAMS, random_seed=s).fit(X_tr, y_tr) for s in SEEDS]
    b = dict(models=models, cols=list(X_tr.columns))
    joblib.dump(b, "ensemble.pkl", compress=3)
    return b


if __name__ == "__main__":
    if "--fit" in sys.argv:
        fit_bundle()
        if not os.path.exists("./test.csv"):
            raise SystemExit(0)

    test = pd.read_csv("./test.csv", dtype={"project_id": str})
    if test.empty:
        pd.DataFrame(columns=["project_id", "hours_spent"]).to_csv("predictions.csv", index=False)
    else:
        b = joblib.load("ensemble.pkl") if os.path.exists("ensemble.pkl") else fit_bundle()
        X_te = prep(test)[b["cols"]]
        z = np.mean([m.predict(X_te) for m in b["models"]], axis=0)
        pred = np.clip(np.expm1(np.clip(z, 0.0, np.log1p(140.7))), 0.1, None)
        pd.DataFrame({"project_id": test["project_id"], "hours_spent": pred}).to_csv("predictions.csv", index=False)
