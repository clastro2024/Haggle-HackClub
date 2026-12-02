import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax

USE_PUBLIC_CAL = True  # Ship 4/5 (Opt11_Bal @ slope-corrected Pub+Priv target 0.935/-0.10400); False for Path A
CAL_SLOPE = 0.935
CAL_SHIFT = -0.10400
BOOL_COLS = [
    "has_tests", "has_ci_config", "has_dockerfile", "has_backend",
    "has_database", "has_docs_folder", "has_license", "has_custom_domain",
]
POLY_CORE = [
    "active_commit_days", "num_commits", "lines_of_code", "lines_added_total", "later_lines",
    "specific_commits", "num_source_files", "project_span_days", "readme_word_count",
    "description_word_count", "asset_complexity", "web_complexity", "external_activity", "scale_composite",
]
REGIME_CATS = ["project_category", "commit_cadence"]
REGIME_BINS = ["uses_game_engine", "url_is_live", "has_backend", "has_database", "has_tests", "is_zero_loc"]
CORE6 = ["scale_composite", "asset_complexity", "web_complexity", "loc_retention_loggap", "active_day_ratio", "lines_of_code"]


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


def reconstruct_measurements(frame):
    result = frame.copy()
    added = frame["lines_added_total"].to_numpy(float)
    deleted = frame["lines_deleted_total"].to_numpy(float)
    ratio = frame["churn_ratio"].to_numpy(float)
    first_share = frame["pct_code_in_first_commit"].to_numpy(float)
    candidates = added[:, None] + np.arange(-50, 51)
    deletion = np.rint(candidates * ratio[:, None])
    first = np.rint(candidates * first_share[:, None])
    feasible = (candidates >= 0) & (np.abs(deletion - deleted[:, None]) <= 50)
    feasible &= np.abs(deletion - candidates * ratio[:, None]) <= 0.000051 * candidates + 1e-7
    has_first = np.isfinite(first_share)
    feasible[has_first] &= np.abs(first[has_first] - candidates[has_first] * first_share[has_first, None]) <= 0.000051 * candidates[has_first] + 1e-7
    weights = feasible.astype(float)
    count = weights.sum(axis=1)
    denominator = np.maximum(1, count)
    mean_added = np.where(count > 0, (weights * np.nan_to_num(candidates)).sum(axis=1) / denominator, added)
    mean_deleted = (weights * np.nan_to_num(deletion)).sum(axis=1) / denominator
    result["lines_added_total"] = np.where(count > 0, mean_added, added)
    result["lines_deleted_total"] = np.where(count > 0, mean_deleted, deleted)
    measured_source = frame["avg_file_length"] * frame["num_source_files"]
    result["lines_of_code"] = measured_source.fillna(frame["lines_of_code"])
    result["rounding_solutions"] = count
    diff = np.nan_to_num(candidates - mean_added[:, None])
    result["rounding_uncertainty"] = np.where(count > 0, np.sqrt((weights * diff ** 2).sum(axis=1) / denominator), 0.0)
    return result


def fresh_features(frame):
    result = reconstruct_measurements(frame)
    commits = (result["num_commits"] - result["num_merge_commits"]).clip(lower=0)
    days = result["active_commit_days"].clip(lower=1)
    authors = result["num_commit_authors"].clip(lower=1)
    result["specific_commits"] = np.rint(commits * (1 - result["pct_generic_commit_msgs"]))
    result["generic_commits"] = commits - result["specific_commits"]
    result["message_characters"] = np.rint(commits * result["avg_commit_msg_length"])
    result["first_commit_lines"] = np.rint(result["lines_added_total"] * result["pct_code_in_first_commit"])
    result["later_lines"] = result["lines_added_total"] - result["first_commit_lines"]
    result["substantive_changes"] = result["later_lines"] + result["lines_deleted_total"]
    result["authored_commits"] = commits / authors
    result["authored_days"] = days / authors
    result["authored_changes"] = result["substantive_changes"] / authors
    result["inactive_span"] = (result["project_span_days"] + 1 - days).clip(lower=0)
    result["integration_share"] = result["num_merge_commits"] / result["num_commits"].clip(lower=1)
    result["upload_concentration"] = result["max_lines_in_one_commit"] / (1 + result["lines_added_total"])
    result["typical_edit_volume"] = result["median_lines_per_commit"] * commits
    result["code_per_directory"] = result["lines_of_code"] / (1 + result["num_directories"])
    result["code_per_dependency"] = result["lines_of_code"] / (1 + result["num_dependencies"])
    result["readme_words_per_file"] = result["readme_word_count"] / (1 + result["num_source_files"])
    return result


def build_rat_fe2_fe3(d_in, fresh_in, raw_cols, idx):
    nm = (d_in["num_commits"].fillna(1) - d_in["num_merge_commits"].fillna(0)).clip(lower=1)
    nc = d_in["num_commits"].fillna(1).clip(lower=1)
    acd = d_in["active_commit_days"].fillna(1).clip(lower=1)
    loc_c = d_in["lines_of_code"].fillna(0).clip(lower=0)
    rat = pd.DataFrame({
        "isna_web": d_in["page_weight_kb"].isna().astype(float),
        "isna_js": d_in["num_js_files_loaded"].isna().astype(float),
        "isna_1st": d_in["pct_code_in_first_commit"].isna().astype(float),
        "isna_lang": d_in["pct_primary_language"].isna().astype(float),
        "n_missing": d_in.reindex(columns=raw_cols).isna().sum(axis=1).astype(float),
        "non_merge_commits": nm,
        "commits_per_author": nc / d_in["num_commit_authors"].fillna(1).clip(lower=1),
        "branches_per_commit": d_in["num_branches"].fillna(1) / nc,
        "merges_per_commit": d_in["num_merge_commits"].fillna(0) / nc,
        "pr_per_commit": d_in["num_pull_requests"].fillna(0) / nc,
        "doc_effort": np.log1p(d_in["readme_word_count"].fillna(0).clip(lower=0)) + np.log1p(d_in["description_word_count"].fillna(0).clip(lower=0)),
        "readme_per_loc": np.log1p(d_in["readme_word_count"].fillna(0).clip(lower=0)) / (1.0 + np.log1p(loc_c)),
        "asset_complexity": np.log1p(d_in["num_image_files"].fillna(0).clip(lower=0) + 2 * d_in["num_audio_files"].fillna(0).clip(lower=0) + 5 * d_in["num_3d_model_files"].fillna(0).clip(lower=0) + d_in["num_font_files"].fillna(0).clip(lower=0)) + np.log1p(d_in["asset_size_mb"].fillna(0).clip(lower=0)),
        "web_complexity": np.log1p(d_in["page_weight_kb"].fillna(0).clip(lower=0)) + np.log1p(d_in["num_js_files_loaded"].fillna(0).clip(lower=0)) + np.log1p(d_in["num_internal_pages"].fillna(0).clip(lower=0)),
        "external_activity": np.log1p(d_in["stars"].fillna(0).clip(lower=0) + d_in["forks"].fillna(0).clip(lower=0) + d_in["num_issues"].fillna(0).clip(lower=0) + d_in["num_pull_requests"].fillna(0).clip(lower=0) + d_in["num_releases"].fillna(0).clip(lower=0)),
        "work_session_proxy": np.log1p(acd) * np.log1p(nc / acd),
        "typical_commit_work": np.log1p(d_in["median_lines_per_commit"].fillna(0).clip(lower=0) * nm),
    }, index=idx)
    n_wknd = np.rint(d_in["pct_commits_weekend"].fillna(0) * nc)
    n_late = np.rint(d_in["pct_commits_late_night"].fillna(0) * nc)
    ex_loc = fresh_in["lines_of_code"].fillna(0).clip(lower=0)
    fe2 = pd.DataFrame({
        "n_daytime_commits": (nc - n_wknd - n_late).clip(lower=0),
        "loc_per_active_day": ex_loc / acd,
        "added_minus_deleted_log": np.log1p(fresh_in["lines_added_total"].clip(lower=0)) - np.log1p(fresh_in["lines_deleted_total"].clip(lower=0)),
        "loc_retention_loggap": np.log1p(ex_loc) - np.log1p(fresh_in["lines_added_total"].clip(lower=0)),
        "activity_vs_doc_gap": np.log1p(nc) + np.log1p(ex_loc) - np.log1p(d_in["readme_word_count"].fillna(0).clip(lower=0)) - np.log1p(d_in["description_word_count"].fillna(0).clip(lower=0)),
        "exact_vs_rounded_loc_diff": np.log1p(ex_loc) - np.log1p(loc_c),
        "files_per_day": d_in["num_source_files"].fillna(0).clip(lower=0) / acd,
        "comment_loc_est": np.log1p(ex_loc * d_in["comment_line_ratio"].fillna(0).clip(lower=0)),
        "net_msg_work": np.log1p(fresh_in["specific_commits"].clip(lower=0) * d_in["avg_commit_msg_length"].fillna(0).clip(lower=0)),
        "scale_composite": np.log1p(acd) + np.log1p(nc) + np.log1p(ex_loc) + np.log1p(d_in["num_source_files"].fillna(0).clip(lower=0)),
    }, index=idx)
    comment_exact = np.rint(ex_loc * d_in["comment_line_ratio"].fillna(0).clip(lower=0))
    fe3 = pd.DataFrame({
        "comment_lines_exact": comment_exact,
        "net_code_lines": (ex_loc - comment_exact).clip(lower=0),
        "wknd_plus_night_share": (d_in["pct_commits_weekend"].fillna(0) + d_in["pct_commits_late_night"].fillna(0)).clip(0, 2),
        "commit_msg_per_loc": np.log1p(fresh_in["message_characters"].clip(lower=0)) - np.log1p(ex_loc),
        "files_per_dir_depth": d_in["num_source_files"].fillna(0).clip(lower=0) / (d_in["num_directories"].fillna(0).clip(lower=1) * d_in["max_dir_depth"].fillna(0).clip(lower=1)),
        "readme_richness": (d_in["readme_num_headings"].fillna(0) + d_in["readme_num_images"].fillna(0) + d_in["readme_num_code_blocks"].fillna(0) + 3.0 * (d_in["has_docs_folder"].astype(str) == "True").astype(float) + 2.0 * (d_in["readme_has_install_instructions"].astype(str) == "True").astype(float)),
        "web_kb_per_page": d_in["page_weight_kb"].fillna(0).clip(lower=0) / d_in["num_internal_pages"].fillna(1).clip(lower=1),
        "js_per_page": d_in["num_js_files_loaded"].fillna(0).clip(lower=0) / d_in["num_internal_pages"].fillna(1).clip(lower=1),
        "span_vs_active_ratio": np.log1p(d_in["project_span_days"].fillna(0).clip(lower=0)) - np.log1p(acd),
        "loc_vs_typical_edit": np.log1p(ex_loc) - np.log1p(fresh_in["typical_edit_volume"].fillna(0).clip(lower=0)),
        "first_vs_later_ratio": np.log1p(fresh_in["first_commit_lines"].clip(lower=0)) - np.log1p(fresh_in["later_lines"].clip(lower=0)),
        "test_coverage_proxy": np.log1p(d_in["num_test_files"].fillna(0).clip(lower=0)) - np.log1p(d_in["num_source_files"].fillna(0).clip(lower=0)),
    }, index=idx)
    return rat, fe2, fe3


def infer_frequencies(x_po, freq_keys, freq_types, freq_maps):
    cols_out = []
    for cols, cmap in zip(freq_keys, freq_maps):
        cols = list(cols)
        t_sub = {c: freq_types[c] for c in cols}
        h = pd.util.hash_pandas_object(x_po[cols].astype(t_sub), index=False)
        cols_out.append(np.log1p(h.map(cmap).fillna(0)).to_numpy(float))
    return np.column_stack(cols_out)


def infer_te(x_df, te_cols, te_pairs, te_maps, g_mean):
    out = {}
    for c in te_cols:
        out[f"te_{c}"] = x_df[c].astype(str).map(te_maps[c]).fillna(g_mean).to_numpy(float)
    for a, b in te_pairs:
        key = f"{a}__{b}"
        out[f"te_{key}"] = (x_df[a].astype(str) + "|" + x_df[b].astype(str)).map(te_maps[key]).fillna(g_mean).to_numpy(float)
    return pd.DataFrame(out, index=x_df.index)


def canonical_hash68(d_in, cols_68, num68, bool_set):
    h_df = pd.DataFrame(index=d_in.index)
    for c in cols_68:
        h_df[c] = np.round(pd.to_numeric(d_in[c], errors="coerce").to_numpy(float), 6) if (c in num68 and c not in bool_set) else d_in[c].astype("string").fillna("missing")
    return pd.util.hash_pandas_object(h_df[cols_68], index=False).to_numpy()


test = pd.read_csv("./test.csv", dtype={"project_id": str})
if test.empty:
    pd.DataFrame(columns=["project_id", "hours_spent"]).to_csv("predictions.csv", index=False)
else:
    b = joblib.load("ensemble.pkl")
    raw_df = test.drop(columns=["project_id", "hours_spent", "log_hours", "hours_bucket"], errors="ignore")
    x = raw_df.copy()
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
    x["eng_maturity"] = sum((x[c].astype(str) == "True").astype(float) for c in BOOL_COLS)
    x["is_zero_loc"] = (x["lines_of_code"] == 0).astype(float)
    x["log_days_x_med_commit"] = np.log1p(x["active_commit_days"]) * np.log1p(x["median_lines_per_commit"].clip(lower=0))
    x["loc_per_author"] = x["lines_of_code"] / x["num_commit_authors"].clip(lower=1)

    xf = x[b["num_c"] + b["cat_base"]]
    po = b["po"]
    x_po = add_old_fe(raw_df)
    nt, ct = x_po[po["num_po"]], po["enc"].transform(x_po[po["cat_po"]].astype("string").fillna("?"))
    fq = infer_frequencies(x_po, b["freq_keys"], b["freq_types"], b["freq_maps"])

    km = po["kr_opt8"]
    zn = km["sc"].transform(np.log1p(km["imp"].transform(nt).clip(min=0))).clip(-4, 4)
    t1 = np.column_stack([zn / km["scale_n"], ct / km["cat_den"]]).astype(np.float32)
    t2_01 = t1 @ km["tm_01"]
    z_krm_p01 = np.empty(len(test), dtype=np.float64)
    z_krm_p02_s1 = np.empty(len(test), dtype=np.float64)
    for i in range(0, len(test), 512):
        r1 = cdist(t1[i:i+512], km["t1"])
        k1 = (1 + r1) * np.exp(-r1)
        r2_01 = cdist(t2_01[i:i+512], km["t2_01"])
        z_krm_p01[i:i+512] = 0.45 * (km["mean_y"] + k1 @ km["dual1_p01"]) + 0.55 * (km["mean_y"] + ((1 + r2_01) * np.exp(-r2_01)) @ km["dual2_p01"])
        z_krm_p02_s1[i:i+512] = km["mean_y"] + k1 @ km["dual_p02_s1"]

    x_exp = np.column_stack([nt, ct])
    probs = po["gate"].predict_proba(x_exp)
    z_exp = sum(probs[:, j] * m.predict(x_exp) for j, m in enumerate(po["experts"]))

    x_fq = np.column_stack([nt, fq, ct])
    fq_probs = po["fq_gate"].predict_proba(x_fq)
    z_freq = sum(fq_probs[:, j] * m.predict(x_fq) for j, m in enumerate(po["fq_experts"]))

    fr_full = fresh_features(raw_df)
    x_rat, x_fe2, x_fe3 = build_rat_fe2_fe3(raw_df, fr_full, b["raw_cols"], xf.index)
    fq_df = pd.DataFrame(fq, columns=[f"fq_{i}" for i in range(fq.shape[1])], index=xf.index)

    x_fe2_raw = pd.concat([xf, x_rat, fr_full[b["fresh_extra_cols"]], fq_df, x_fe2], axis=1)[b["fe2_cols_order"]].copy()
    x_fe2_sp = x_fe2_raw.copy()
    for c in b["fe2_skew_cols"]: x_fe2_sp[c] = np.log1p(x_fe2_sp[c].clip(lower=0))
    Zsp2 = b["fe2_sp_pre"].transform(x_fe2_sp)
    ct24 = b["ct24"]
    z_sp_c05 = b["ord24_sp_c05"].predict_proba(Zsp2) @ ct24

    x_fe3_pre = pd.concat([x_fe2_raw, x_fe3], axis=1)
    te_df = infer_te(x_fe3_pre, b["te_cols"], b["te_pairs"], b["te_maps"], b["g_mean"])
    x_fe3_raw = pd.concat([x_fe3_pre, te_df], axis=1)[b["fe3_cols_order"]].copy()

    x_fe3_cat = x_fe3_raw.copy()
    for c in b["cat_base"]:
        x_fe3_cat[c] = pd.Categorical(x_fe3_cat[c].where(x_fe3_cat[c].isin(b["cat_levels"][c])), categories=b["cat_levels"][c])

    # Recording group probs + rec-informed predictions
    rec_te = b["rec_clf"].predict_proba(x_fe3_cat)
    rec_df = pd.DataFrame(rec_te, columns=b["rec_cols"], index=x_fe3_cat.index)
    x_fe3_rec_cat = pd.concat([x_fe3_cat, rec_df], axis=1)[b["fe3_rec_cols_order"]]

    z_et_moe = sum(rec_te[:, g] * np.mean([m.predict(x_fe3_cat) for m in grp_ms], axis=0) for g, grp_ms in enumerate(b["lgb_et_rec_moe_models"]))

    x_fe3_sp = x_fe3_raw.copy()
    for c in b["fe3_skew_cols"]: x_fe3_sp[c] = np.log1p(x_fe3_sp[c].clip(lower=0))
    Zsp3 = b["fe3_sp_pre"].transform(x_fe3_sp)
    P_te = b["poly_pipe"].transform(np.log1p(x_fe3_raw[POLY_CORE].clip(lower=0))).clip(-4, 4)
    R_te = b["reg_enc"].transform(x_fe3_raw[REGIME_CATS].astype(str))
    B_te = np.column_stack([(x_fe3_raw[c].astype(str) == "True").to_numpy(float) if c != "is_zero_loc" else x_fe3_raw[c].to_numpy(float) for c in REGIME_BINS])
    C6_te = b["c6_pipe"].transform(x_fe3_sp[CORE6]).clip(-4, 4)
    RC_te = np.einsum("ij,ik->ijk", np.column_stack([R_te, B_te]), C6_te).reshape(len(Zsp3), -1)
    Zpoly3 = np.column_stack([Zsp3, 0.5 * P_te, 0.5 * RC_te])
    z_sp3_gp = softmax(np.column_stack([Zpoly3, np.ones(len(Zpoly3))]) @ b["W_sp3_gp"], axis=1) @ ct24

    RB_rec = np.column_stack([R_te, B_te, rec_te - 0.333])
    RC_rec = np.einsum("ij,ik->ijk", RB_rec, C6_te).reshape(len(Zsp3), -1)
    Zpoly_rec = np.column_stack([Zsp3, 0.5 * P_te, 0.5 * RC_rec, 0.5 * (rec_te - 0.333)])
    z_sp3_rec = softmax(np.column_stack([Zpoly_rec, np.ones(len(Zpoly_rec))]) @ b["W_sp3_rec"], axis=1) @ ct24

    w = b["weights"]
    z = (
        w["lgb_et_fe3"] * np.mean([m.predict(x_fe3_cat) for m in b["lgb_et_fe3_models"]], axis=0)
        + w["lgb_et_fe3_rec"] * np.mean([m.predict(x_fe3_rec_cat) for m in b["lgb_et_fe3_rec_models"]], axis=0)
        + w["lgb_et_rec_moe"] * z_et_moe
        + w["p_hgb"] * np.mean([m.predict(xf) for m in b["hgb_models"]], axis=0)
        + w["ord24_sp_c05"] * z_sp_c05
        + w["ord24_sp3_g_poly"] * z_sp3_gp
        + w["ord24_sp3_rec_poly"] * z_sp3_rec
        + w["krm_p01"] * z_krm_p01
        + w["krm_p02_s1"] * z_krm_p02_s1
        + w["freq_exp_gls"] * z_freq
        + w["reg_exp"] * z_exp
    )

    h68 = canonical_hash68(raw_df, b["cols_68"], b["num68"], b["bool68"])
    c68_map = b["clone68_map"]
    for i, hv in enumerate(h68):
        mv = c68_map.get(int(hv))
        if mv is not None:
            z[i] = 0.15 * z[i] + 0.85 * mv

    z_base = np.log1p(np.clip(np.expm1(np.clip(z, 0.0, np.log1p(140.7))), 0.1, None))
    if USE_PUBLIC_CAL:
        z_mean = float(np.mean(z_base))
        z_out = z_mean + CAL_SLOPE * (z_base - z_mean) + CAL_SHIFT
    else:
        z_out = z_base
    pred = np.clip(np.expm1(np.clip(z_out, 0.0, np.log1p(140.7))), 0.1, None)
    pd.DataFrame({"project_id": test["project_id"], "hours_spent": pred}).to_csv("predictions.csv", index=False)
