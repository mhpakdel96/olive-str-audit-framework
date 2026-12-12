#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import f as f_dist

OUT_DIR = "results/03_phase3_stability"
os.makedirs(OUT_DIR, exist_ok=True)
CHR_SET = set(str(i) for i in range(1, 24))
YEAR_MAP = {1401: 2022, 1402: 2023, 1403: 2024}

# Load inputs
ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv")
panel_ids = ph96.loc[ph96["Group"] == "Panel", "GenoKey"].astype(str).tolist()
panel_set = set(panel_ids)

raw = pd.read_csv("data/processed/phenotype/pheno_clean_v1.0.csv")
raw = raw[raw["GenoKey"].astype(str).isin(panel_set)].copy()
raw["Year_CE"] = raw["Year"].map(YEAR_MAP)
raw = raw[raw["Year_CE"].isin([2022, 2023, 2024]) & raw["DAF"].isin([150, 180])].copy()
print(f"=== Loaded Panel Tree-Level Data: {len(raw)} obs, {raw['GenoKey'].nunique()} genotypes, {raw['TreeKey'].nunique()} trees ===", flush=True)

pcs90 = pd.read_csv("results/00_phase0_audit/loco_90/PCs_23chr.csv").set_index("IID")
depth_df = pd.read_csv("results/00_phase0_audit/P0_04_sample_depth_and_platform.csv").set_index("GenoKey")
str_mat = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0)

K90_dict = {"scaf": pd.read_csv("results/00_phase0_audit/loco_90/K_23chr_full.csv", index_col=0)}
for ch in range(1, 24):
    K90_dict[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_90/K_LOCO_chr{ch}.csv", index_col=0)

# Build target locus list: all 19 Tier-1 (mapped to core traits) + top 5 non-homopolymer Delta C18_2 loci
gate = pd.read_csv("results/02_phase2_gwas/P2_05_Phase0_Gate_Strict_STR_Table.csv")
tier1 = gate[gate["Strict_Tier1_Meff_Both"]].copy()
tier1["Core_Trait"] = tier1["Trait"].str.replace(r"_DAF(150|180)$", "", regex=True)
tier1["Source_Set"] = "Tier1_Main"

delta_hits = pd.read_csv("results/02_phase2_gwas/P2_04_STR_hits_Delta6_Panel85.csv")
delta_top = delta_hits[delta_hits["Pass_FDR_Meff_All"] & delta_hits["Is_NonHomo"]].sort_values("P").head(5).copy()
delta_top["Core_Trait"] = delta_top["Trait"]
delta_top["Source_Set"] = "Delta_C18_2_TopNonHomo"

targets = pd.concat([
    tier1[["Source_Set", "Trait", "Core_Trait", "LocusID", "CHROM", "POS", "PERIOD", "Is_Chr", "P"]],
    delta_top[["Source_Set", "Trait", "Core_Trait", "LocusID", "CHROM", "POS", "PERIOD", "Is_Chr", "P"]]
], ignore_index=True).drop_duplicates(subset=["Core_Trait", "LocusID"]).reset_index(drop=True)
print(f"Total unique (Core_Trait, LocusID) pairs for Phase 3 tree-level model: {len(targets)}", flush=True)

# Helper: exact REML for V = s_g*(Z_g K Z_g') + s_gy*(Z_gy Z_gy') + s_t*(Z_t Z_t') + s_e*I
def fit_base_reml_cov(df_sub, core_trait, K_df):
    sub = df_sub[["GenoKey", "TreeKey", "Year_CE", "DAF", core_trait]].dropna().copy().reset_index(drop=True)
    n = len(sub)
    y = sub[core_trait].values.astype(float)

    # Covariates (Year, Stage, Year x Stage with sum-to-zero contrasts + PC1-3 + Depth)
    y22 = (sub["Year_CE"] == 2022).astype(float).values - (sub["Year_CE"] == 2024).astype(float).values
    y23 = (sub["Year_CE"] == 2023).astype(float).values - (sub["Year_CE"] == 2024).astype(float).values
    st  = np.where(sub["DAF"] == 180, 0.5, -0.5)
    pcs = pcs90.loc[sub["GenoKey"].values, ["PC1", "PC2", "PC3"]].values
    dp  = depth_df.loc[sub["GenoKey"].values, "Mean_STR_DP"].values
    dp_z = (dp - np.mean(dp)) / np.std(dp)
    X0 = np.column_stack([np.ones(n), y22, y23, st, y22 * st, y23 * st, pcs, dp_z])

    # Random covariance matrices
    g_ids = sub["GenoKey"].unique().tolist()
    g_map = {g: i for i, g in enumerate(g_ids)}
    Z_g = np.zeros((n, len(g_ids)), dtype=float)
    for i, g in enumerate(sub["GenoKey"].values):
        Z_g[i, g_map[g]] = 1.0
    K_mat = K_df.loc[g_ids, g_ids].values.astype(float)
    # Ensure PSD
    ew, ev = np.linalg.eigh(K_mat)
    K_mat = (ev * np.maximum(ew, 1e-6)[None, :]) @ ev.T
    V_g = Z_g @ K_mat @ Z_g.T

    Z_gy = pd.get_dummies(sub["GenoKey"].astype(str) + "_" + sub["Year_CE"].astype(str), dtype=float).values
    V_gy = Z_gy @ Z_gy.T
    Z_t = pd.get_dummies(sub["TreeKey"].astype(str), dtype=float).values
    V_t = Z_t @ Z_t.T
    I_n = np.eye(n)

    def neg_reml(log_v):
        sg, sgy, stv, se = np.exp(log_v)
        V = sg * V_g + sgy * V_gy + stv * V_t + se * I_n
        try:
            c, low = cho_factor(V, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e12
        logdet_V = 2.0 * np.sum(np.log(np.diag(c)))
        ViX = cho_solve((c, low), X0, check_finite=False)
        Viy = cho_solve((c, low), y, check_finite=False)
        XtViX = X0.T @ ViX
        try:
            cx, lowx = cho_factor(XtViX, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e12
        logdet_XtViX = 2.0 * np.sum(np.log(np.diag(cx)))
        beta = cho_solve((cx, lowx), X0.T @ Viy, check_finite=False)
        r = y - X0 @ beta
        Vir = cho_solve((c, low), r, check_finite=False)
        return 0.5 * (logdet_V + logdet_XtViX + float(r @ Vir))

    vy = np.var(y)
    init = np.log(np.maximum([0.5*vy, 0.1*vy, 0.1*vy, 0.3*vy], 1e-5))
    res = minimize(neg_reml, init, method="L-BFGS-B", bounds=[(-12, 10)]*4)
    sg, sgy, stv, se = np.exp(res.x)
    V_hat = sg * V_g + sgy * V_gy + stv * V_t + se * I_n
    return sub, X0, y22, y23, st, V_hat, (sg, sgy, stv, se)

def gls_wald(y, X, V, test_cols):
    c, low = cho_factor(V, lower=True, check_finite=False)
    ViX = cho_solve((c, low), X, check_finite=False)
    Viy = cho_solve((c, low), y, check_finite=False)
    XtViX = X.T @ ViX
    cov_b = np.linalg.inv(XtViX)
    beta = cov_b @ (X.T @ Viy)
    r = y - X @ beta
    df_res = len(y) - X.shape[1]
    s2 = float(r @ cho_solve((c, low), r, check_finite=False)) / df_res
    cov_scaled = s2 * cov_b
    idx = np.array(test_cols, dtype=int)
    b_sub = beta[idx]
    C_sub = cov_scaled[np.ix_(idx, idx)]
    F_val = float(b_sub @ np.linalg.solve(C_sub, b_sub)) / len(idx)
    p_val = float(f_dist.sf(max(F_val, 0.0), len(idx), df_res))
    se_sub = np.sqrt(np.diag(C_sub))
    return b_sub, se_sub, F_val, p_val

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranks = np.arange(1, m + 1, dtype=float)
    q = np.minimum.accumulate((p[order] * m / ranks)[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(q, 0.0, 1.0)
    return out

# Cache base REML V_hat per (Core_Trait, gkey) so we don't refit unnecessarily
reml_cache = {}
stab_rows = []
forest_rows = []

for _, row in targets.iterrows():
    tr = row["Core_Trait"]
    loc = row["LocusID"]
    ch = str(row["CHROM"])
    gkey = ch if ch in CHR_SET else "scaf"

    cache_key = (tr, gkey)
    if cache_key not in reml_cache:
        reml_cache[cache_key] = fit_base_reml_cov(raw, tr, K90_dict[gkey])
    sub_all, X0_all, y22_all, y23_all, st_all, V_all, vcomp = reml_cache[cache_key]

    # Map STR dosage to tree-level observations
    g_series = pd.to_numeric(str_mat.loc[loc, panel_ids], errors="coerce")
    g_obs = g_series.loc[sub_all["GenoKey"].values].values
    ok = ~np.isnan(g_obs)
    sub = sub_all.loc[ok].reset_index(drop=True)
    y = sub[tr].values.astype(float)
    X0 = X0_all[ok]
    y22, y23, st = y22_all[ok], y23_all[ok], st_all[ok]
    V = V_all[np.ix_(ok, ok)]
    g = g_obs[ok]
    g_c = g - np.mean(g)

    # Carrier count audit in Panel90 (unique genotypes with non-null STR)
    g_geno = g_series.dropna().round(2)
    vc = g_geno.value_counts()
    n_geno_ok = int(len(g_geno))
    n_major = int(vc.iloc[0]) if len(vc) > 0 else 0
    n_nonmajor = n_geno_ok - n_major
    n_classes_ge5 = int((vc >= 5).sum())

    # Full interaction model: X0 + g_c + g_c*y22 + g_c*y23 + g_c*st
    p0 = X0.shape[1]
    X_full = np.column_stack([X0, g_c, g_c * y22, g_c * y23, g_c * st])
    b_main, se_main, _, p_main = gls_wald(y, X_full, V, [p0])
    _, _, F_yr, p_yr = gls_wald(y, X_full, V, [p0 + 1, p0 + 2])
    b_st, se_st, F_st, p_st = gls_wald(y, X_full, V, [p0 + 3])

    # Year-specific & Stage-specific estimates for Forest Plot
    yr_betas = {}
    for yr in [2022, 2023, 2024]:
        m_yr = (sub["Year_CE"].values == yr)
        if np.sum(m_yr) < 20 or np.var(g_c[m_yr]) < 1e-8:
            yr_betas[yr] = (np.nan, np.nan, np.nan)
            continue
        # Within-year covariates: Intercept, Stage, PC1-3, Depth, g_c
        X_yr = np.column_stack([np.ones(int(np.sum(m_yr))), st[m_yr], X0[m_yr, 6:10], g_c[m_yr]])
        by, sey, _, py = gls_wald(y[m_yr], X_yr, V[np.ix_(m_yr, m_yr)], [X_yr.shape[1] - 1])
        yr_betas[yr] = (float(by[0]), float(sey[0]), float(py))
        forest_rows.append({
            "Source_Set": row["Source_Set"], "Core_Trait": tr, "LocusID": loc,
            "PERIOD": int(row["PERIOD"]), "Stratum_Type": "Year", "Stratum": str(yr),
            "N_Obs": int(np.sum(m_yr)), "N_Geno": int(sub.loc[m_yr, "GenoKey"].nunique()),
            "BETA": round(float(by[0]), 4), "SE": round(float(sey[0]), 4), "P": float(py)
        })

    st_betas = {}
    for daf in [150, 180]:
        m_st = (sub["DAF"].values == daf)
        if np.sum(m_st) < 20 or np.var(g_c[m_st]) < 1e-8:
            st_betas[daf] = (np.nan, np.nan, np.nan)
            continue
        X_st = np.column_stack([np.ones(int(np.sum(m_st))), y22[m_st], y23[m_st], X0[m_st, 6:10], g_c[m_st]])
        bs, ses, _, ps = gls_wald(y[m_st], X_st, V[np.ix_(m_st, m_st)], [X_st.shape[1] - 1])
        st_betas[daf] = (float(bs[0]), float(ses[0]), float(ps))
        forest_rows.append({
            "Source_Set": row["Source_Set"], "Core_Trait": tr, "LocusID": loc,
            "PERIOD": int(row["PERIOD"]), "Stratum_Type": "Stage", "Stratum": f"{daf}_DAF",
            "N_Obs": int(np.sum(m_st)), "N_Geno": int(sub.loc[m_st, "GenoKey"].nunique()),
            "BETA": round(float(bs[0]), 4), "SE": round(float(ses[0]), 4), "P": float(ps)
        })

    signs_3yr = [np.sign(yr_betas[yr][0]) for yr in [2022, 2023, 2024] if pd.notna(yr_betas[yr][0])]
    same_dir_3yr = (len(signs_3yr) == 3) and (len(set(signs_3yr)) == 1)

    stab_rows.append({
        "Source_Set": row["Source_Set"], "Core_Trait": tr, "GWAS_Trait": row["Trait"],
        "LocusID": loc, "CHROM": ch, "PERIOD": int(row["PERIOD"]), "Is_Chr": bool(row["Is_Chr"]),
        "N_Obs": len(sub), "N_Geno": int(sub["GenoKey"].nunique()),
        "N_NonMajor_Carriers": n_nonmajor, "N_Classes_ge5": n_classes_ge5,
        "BETA_Main": round(float(b_main[0]), 4), "SE_Main": round(float(se_main[0]), 4), "P_Main": float(p_main),
        "F_STRxYear": round(F_yr, 3), "P_STRxYear": float(p_yr),
        "BETA_STRxStage_180vs150": round(float(b_st[0]), 4), "P_STRxStage": float(p_st),
        "BETA_2022": round(yr_betas[2022][0], 3), "BETA_2023": round(yr_betas[2023][0], 3), "BETA_2024": round(yr_betas[2024][0], 3),
        "Same_Dir_3Yr": same_dir_3yr,
        "BETA_150DAF": round(st_betas[150][0], 3), "BETA_180DAF": round(st_betas[180][0], 3)
    })

res_df = pd.DataFrame(stab_rows)
res_df["FDR_STRxYear"] = bh_fdr(res_df["P_STRxYear"].values)
res_df["FDR_STRxStage"] = bh_fdr(res_df["P_STRxStage"].values)

# Pre-defined classification
def classify(r):
    tags = []
    if r["Same_Dir_3Yr"] and (r["P_STRxYear"] >= 0.05) and (r["P_Main"] < 0.05):
        tags.append("Stable_3Yr")
    elif r["FDR_STRxYear"] < 0.05:
        tags.append("Year_Dependent")
    if r["FDR_STRxStage"] < 0.05:
        tags.append("Stage_Dependent_FDR")
    elif r["P_STRxStage"] < 0.05:
        tags.append("Stage_Nominal")
    return "+".join(tags) if tags else "Other_Unclassified"

res_df["Stability_Class"] = res_df.apply(classify, axis=1)
res_df.to_csv(os.path.join(OUT_DIR, "P3_01_TreeLevel_STR_Year_Stage_Stability.csv"), index=False)
pd.DataFrame(forest_rows).to_csv(os.path.join(OUT_DIR, "P3_02_ForestPlot_Year_Stage_Estimates.csv"), index=False)

print("\n=== PHASE 3 SUMMARY: Tree-Level Stability & Stage Interaction ===")
print(res_df["Stability_Class"].value_counts().to_string())
print("\nDetailed Table:")
cols_show = ["Source_Set", "Core_Trait", "LocusID", "PERIOD", "N_NonMajor_Carriers", "P_Main", "P_STRxYear", "P_STRxStage", "FDR_STRxStage", "Same_Dir_3Yr", "Stability_Class"]
print(res_df[cols_show].to_string(index=False))
print("\n=== Phase 3 COMPLETE ===", flush=True)
