import joblib
import numpy as np
import pandas as pd

test = pd.read_csv("./test.csv")
b = joblib.load("ensemble.pkl")

x = test.drop(columns=["project_id", "hours_spent", "log_hours", "hours_bucket"], errors="ignore").copy()
x["author_account_age_num"] = x["author_account_age_years"].astype(str).str.strip().map({"<1": 0.5, "1-2": 1.5, "3-5": 4.0, "6+": 6.0}).fillna(1.5)
x["author_prior_projects_num"] = x["author_prior_projects"].astype(str).str.strip().map({"0": 0.0, "1-2": 1.5, "3-5": 4.0, "6+": 6.0}).fillna(0.0)
x = x.drop(columns=["author_account_age_years", "author_prior_projects"])

for c in b["cat_base"]:
    x[c] = x[c].fillna("missing").astype(str)

x["log_days_x_med_commit"] = np.log1p(x["active_commit_days"]) * np.log1p(x["median_lines_per_commit"])
x["loc_per_author"] = x["lines_of_code"] / x["num_commit_authors"].clip(lower=1)

x_fe = x[b["num_fe"] + b["cat_base"]]
x_lgb = x_fe.copy()
for c, cats in b["cat_levels"].items():
    x_lgb[c] = pd.Categorical(x_lgb[c].where(x_lgb[c].isin(cats)), categories=cats)

x_bsp = x_fe.copy()
for c in b["skew_num"]:
    x_bsp[c] = np.log1p(x_bsp[c].clip(lower=0))

z_lgb = np.mean([m.predict(x_lgb) for m in b["lgb_models"]], axis=0)
z_xgb = np.mean([m.predict(x_fe) for m in b["xgb_models"]], axis=0)
z_hgb = np.mean([m.predict(x_fe) for m in b["hgb_models"]], axis=0)
z_rf = b["rf_pipe"].predict(x_fe)
z_bsp = b["bsp_pipe"].predict(x_bsp)

w = b["weights"]
z = w["lgb"] * z_lgb + w["xgb"] * z_xgb + w["hgb"] * z_hgb + w["rf"] * z_rf + w["bsp"] * z_bsp
pred = np.clip(np.expm1(z), 0.1, None)

pd.DataFrame({"project_id": test["project_id"], "hours_spent": pred}).to_csv("predictions.csv", index=False)
