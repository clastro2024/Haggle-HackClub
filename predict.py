import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def add_old_fe(df):
    x = df.copy()
    d = x["active_commit_days"].clip(lower=1)
    a = x["num_commit_authors"].clip(lower=1)
    ed = x["lines_added_total"] + x["lines_deleted_total"]
    x["commits_per_day"] = x["num_commits"] / d
    x["active_share"] = d / (1 + x["project_span_days"])
    x["added_after_first"] = x["lines_added_total"] * (1 - x["pct_code_in_first_commit"])
    x["edits"] = ed
    x["edits_per_author"] = ed / a
    x["edits_per_day"] = ed / d
    x["nonmerge_commits"] = x["num_commits"] - x["num_merge_commits"]
    x["asset_count"] = x[["num_image_files", "num_audio_files", "num_3d_model_files", "num_font_files"]].sum(axis=1, min_count=1)
    x["precise_loc"] = x["num_source_files"] * x["avg_file_length"]
    x["authored_changes"] = x["nonmerge_commits"] / a
    x["active_per_person"] = d / a
    x["typical_edited"] = x["median_lines_per_commit"] * x["num_commits"]
    x["weekend_commits"] = x["num_commits"] * x["pct_commits_weekend"]
    x["night_commits"] = x["num_commits"] * x["pct_commits_late_night"]
    x["specific_messages"] = x["num_commits"] * (1 - x["pct_generic_commit_msgs"])
    x["outside_largest"] = (ed - x["max_lines_in_one_commit"]).clip(lower=0)
    x["lifetime_per_person"] = x["project_span_days"] / (1 + a)
    x["document_density"] = x["readme_word_count"] / (1 + x["num_source_files"])
    x["activity_per_file"] = x["num_commits"] / (1 + x["num_source_files"])
    x["edited_to_source"] = ed / (1 + x["precise_loc"])
    x["words_per_heading"] = x["readme_word_count"] / (1 + x["readme_num_headings"])
    x["repo_age_per_active"] = (1 + x["project_span_days"]) / d
    return x


test = pd.read_csv("./test.csv", dtype={"project_id": str})
if test.empty:
    pd.DataFrame(columns=["project_id", "hours_spent"]).to_csv("predictions.csv", index=False)
else:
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
    bools = ["has_tests", "has_ci_config", "has_dockerfile", "has_backend", "has_database", "has_docs_folder", "has_license", "has_custom_domain"]
    x["eng_maturity"] = sum((x[c] == "True").astype(float) for c in bools)
    x["is_zero_loc"] = (x["lines_of_code"] == 0).astype(float)
    x["log_days_x_med_commit"] = np.log1p(x["active_commit_days"]) * np.log1p(x["median_lines_per_commit"])
    x["loc_per_author"] = x["lines_of_code"] / x["num_commit_authors"].clip(lower=1)

    xf = x[b["num_c"] + b["cat_base"]]
    xg = xf.copy()
    for c, cats in b["cat_levels"].items():
        xg[c] = pd.Categorical(xg[c].where(xg[c].isin(cats)), categories=cats)
    xs = xf.copy()
    for c in b["skew_num"]:
        xs[c] = np.log1p(xs[c].clip(lower=0))

    po = b["po"]
    x_po = add_old_fe(test.drop(columns=["project_id", "hours_spent", "log_hours", "hours_bucket"], errors="ignore"))
    nt, ct = x_po[po["num_po"]], po["enc"].transform(x_po[po["cat_po"]].astype("string").fillna("?"))

    km = po["kr_mat"]
    zn = km["sc"].transform(np.log1p(km["imp"].transform(nt).clip(min=0))).clip(-4, 4)
    t1 = np.column_stack([zn / km["scale_n"], ct / km["cat_den"]]).astype(np.float32)
    t2 = t1 @ km["tm"]
    z_mat = np.empty(len(test), dtype=np.float64)
    for i in range(0, len(test), 512):
        r1 = cdist(t1[i:i+512], km["t1"])
        r2 = cdist(t2[i:i+512], km["t2"])
        z_mat[i:i+512] = 0.45 * (km["mean_y"] + ((1 + r1) * np.exp(-r1)) @ km["dual1"]) + 0.55 * (km["mean_y"] + ((1 + r2) * np.exp(-r2)) @ km["dual2"])

    x_exp = np.column_stack([nt, ct])
    probs = po["gate"].predict_proba(x_exp)
    z_exp = sum(probs[:, j] * m.predict(x_exp) for j, m in enumerate(po["experts"]))

    w = b["weights"]
    z = (
        w["lgb"] * np.mean([m.predict(xg) for m in b["lgb_models"]], axis=0)
        + w["xgb_cat"] * np.mean([m.predict(xg) for m in b["xgb_cat_models"]], axis=0)
        + w["xgb_ohe"] * np.mean([m.predict(xf) for m in b["xgb_ohe_models"]], axis=0)
        + w["hgb"] * np.mean([m.predict(xf) for m in b["hgb_models"]], axis=0)
        + w["svr"] * b["svr_pipe"].predict(xs)
        + w["bsp"] * b["bsp_pipe"].predict(xs)
        + w["kr_mat"] * z_mat
        + w["reg_exp"] * z_exp
    )
    # Ship 2 slope calibration: shrink variance around test mean (b=0.85) + -0.10731 bias correction
    z_base = np.log1p(np.clip(np.expm1(np.clip(z, 0.0, np.log1p(140.7))), 0.1, None))
    z_mean = float(np.mean(z_base))
    z_cal = z_mean + 0.85 * (z_base - z_mean) - 0.10731
    pred = np.clip(np.expm1(np.clip(z_cal, 0.0, np.log1p(140.7))), 0.1, None)
    pd.DataFrame({"project_id": test["project_id"], "hours_spent": pred}).to_csv("predictions.csv", index=False)
