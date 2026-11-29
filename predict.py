import joblib
import numpy as np
import pandas as pd

test = pd.read_csv("test.csv")
b = joblib.load("ensemble.pkl")

x = test.drop(columns=["project_id", "hours_spent", "log_hours", "hours_bucket"], errors="ignore").copy()
x["author_account_age_num"] = x["author_account_age_years"].astype(str).str.strip().map({"<1": 0.5, "1-2": 1.5, "3-5": 4.0, "6+": 6.0}).fillna(1.5)
x["author_prior_projects_num"] = x["author_prior_projects"].astype(str).str.strip().map({"0": 0.0, "1-2": 1.5, "3-5": 4.0, "6+": 6.0}).fillna(0.0)
x = x.drop(columns=["author_account_age_years", "author_prior_projects"])

for c in b["cat_base"]:
    x[c] = x[c].fillna("missing").astype(str)

x["active_day_ratio"] = x["active_commit_days"] / (x["project_span_days"] + 1)
x["commits_per_active_day"] = x["num_commits"] / x["active_commit_days"].clip(lower=1)
x["non_first_commit_lines"] = x["lines_added_total"] * (1.0 - x["pct_code_in_first_commit"].fillna(0.5))
x["non_generic_commits"] = x["num_commits"] * (1.0 - x["pct_generic_commit_msgs"])
x["rewrite_ratio"] = x["lines_added_total"] / (x["lines_of_code"] + 100.0)
x["loc_per_file"] = x["lines_of_code"] / x["num_source_files"].clip(lower=1)
bool_cols = ["has_tests", "has_ci_config", "has_dockerfile", "has_backend", "has_database", "has_docs_folder", "has_license", "has_custom_domain"]
x["eng_maturity"] = sum((x[c] == "True").astype(float) for c in bool_cols)
x["is_zero_loc"] = (x["lines_of_code"] == 0).astype(float)

x["cat_x_cadence"] = x["project_category"] + "_" + x["commit_cadence"]
x["cat_x_host"] = x["project_category"] + "_" + x["hosting_type"]
x["lang_x_fw"] = x["primary_language"] + "_" + x["framework"]

x_gbm = x[b["num_fe_all"] + b["cat_base"]].copy()
for c, cats in b["cat_levels"].items():
    x_gbm[c] = pd.Categorical(x_gbm[c].where(x_gbm[c].isin(cats)), categories=cats)

x_svr = x[b["num_fe_all"] + b["cat_all"]].copy()
for c in b["skew_num_fe"]:
    x_svr[c] = np.log1p(x_svr[c].clip(lower=0))

x_bsp = x[b["num_base_all"] + b["cat_all"]].copy()
for c in b["skew_num_base"]:
    x_bsp[c] = np.log1p(x_bsp[c].clip(lower=0))

z_lgb = np.mean([m.predict(x_gbm) for m in b["lgb_models"]], axis=0)
z_xgb = np.mean([m.predict(x_gbm) for m in b["xgb_models"]], axis=0)
z_hgb = np.mean([m.predict(x[b["num_fe_all"] + b["cat_base"]]) for m in b["hgb_models"]], axis=0)
z_svr = b["svr_pipe"].predict(x_svr)
z_bsp = b["bsp_pipe"].predict(x_bsp)

w = b["weights"]
z = w["lgb"] * z_lgb + w["xgb"] * z_xgb + w["hgb"] * z_hgb + w["svr"] * z_svr + w["bsp"] * z_bsp
pred = np.clip(np.expm1(z), 0.1, None)

pd.DataFrame({"project_id": test["project_id"], "hours_spent": pred}).to_csv("predictions.csv", index=False)
