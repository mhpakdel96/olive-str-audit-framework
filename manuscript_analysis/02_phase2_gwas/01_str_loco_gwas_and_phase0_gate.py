#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, f as f_dist

OUT_DIR = "results/02_phase2_gwas"
os.makedirs(os.path.join(OUT_DIR, "str_full"), exist_ok=True)

MEFF = 6.06
FDR_DISC = 0.05 / MEFF  # 0.0082508

CORE_8 = ["C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "SFA", "MUFA", "lnOL"]
TRAITS_24 = [t for c in CORE_8 for t in (c, f"{c}_DAF150", f"{c}_DAF180")]
DELTA_6 = ["C16_0", "C16_1", "C18_1", "C18_2", "SFA", "MUFA"]
CHR_SET = set(str(i) for i in range(1, 24))

print("=== Loading STR Matrix, Loci Info, Phenotypes & LOCO Matrices ===", flush=True)
str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_info["CHROM"] = str_info["CHROM"].astype(str)
str_info["Is_Chr"] = str_info["CHROM"].isin(CHR_SET)
str_info["Is_NonHomo"] = str_info["PERIOD"] > 1

bias_flags = pd.read_csv("results/00_phase0_audit/P0_05_platform_group_biased_STR_flags.csv.gz")
str_info = str_info.merge(
    bias_flags[["LocusID", "Abs_Miss_Diff", "Std_Shift_Z", "Flag_MissDiff_gt25pct", "Flag_Shift_gt2SD"]],
    on="LocusID", how="left"
)

str_mat_df = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0)
str_mat_df = str_mat_df.loc[str_info["LocusID"]]

ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
depth_df = pd.read_csv("results/00_phase0_audit/P0_04_sample_depth_and_platform.csv").set_index("GenoKey")
delta_df = pd.read_csv("results/01_phase1_pheno_meff_power/P1_03b_delta_genotype_means.csv").set_index("GenoKey")

def load_loco_bundle(subdir):
    K_dict = {"scaf": pd.read_csv(os.path.join(subdir, "K_23chr_full.csv"), index_col=0)}
    for ch in range(1, 24):
        K_dict[str(ch)] = pd.read_csv(os.path.join(subdir, f"K_LOCO_chr{ch}.csv"), index_col=0)
    pcs = pd.read_csv(os.path.join(subdir, "PCs_23chr.csv")).set_index("IID")
    return K_dict, pcs

K96_dict, pcs96 = load_loco_bundle("results/00_phase0_audit/loco_96")
K90_dict, pcs90 = load_loco_bundle("results/00_phase0_audit/loco_90")

# ---------------------------------------------------------
# Core EMMAX / P3D Engine (Vectorized + Exact Complete-Case Refinement)
# ---------------------------------------------------------
def fit_reml_delta(y, X, K):
    n = len(y)
    p = X.shape[1]
    eigvals, U = np.linalg.eigh(K)
    eigvals = np.maximum(eigvals, 0.0)
    Ut_y = U.T @ y
    Ut_X = U.T @ X

    def neg_reml(log_d):
        d = np.exp(log_d)
        w = 1.0 / (eigvals + d)
        XtWX = Ut_X.T @ (w[:, None] * Ut_X)
        sign, logdet_XtWX = np.linalg.slogdet(XtWX)
        if sign <= 0:
            return 1e12
        beta = np.linalg.solve(XtWX, Ut_X.T @ (w * Ut_y))
        r = Ut_y - Ut_X @ beta
        rss = float(np.sum(w * (r ** 2)))
        if rss <= 0:
            return 1e12
        logdet_V = float(np.sum(np.log(eigvals + d)))
        return 0.5 * (logdet_V + logdet_XtWX + (n - p) * np.log(rss))

    res = minimize_scalar(neg_reml, bounds=(-12, 12), method="bounded")
    delta = float(np.exp(res.x))
    h2 = 1.0 / (1.0 + delta)
    # Build V^{-1/2} = U diag((eigvals + delta)^{-1/2}) U^T
    inv_sqrt = 1.0 / np.sqrt(eigvals + delta)
    V_inv_sqrt = (U * inv_sqrt[None, :]) @ U.T
    return delta, h2, V_inv_sqrt

def exact_complete_case_gls(g_raw, y, X, K, delta):
    ok = ~np.isnan(g_raw)
    n_ok = int(np.sum(ok))
    if n_ok < 15:
        return np.nan, np.nan, np.nan, n_ok
    g = g_raw[ok]
    if np.var(g) < 1e-10:
        return np.nan, np.nan, np.nan, n_ok
    y_o = y[ok]
    X_o = np.column_stack([X[ok], g])
    K_o = K[np.ix_(ok, ok)]
    V = K_o + delta * np.eye(n_ok)
    try:
        ViX = np.linalg.solve(V, X_o)
        Viy = np.linalg.solve(V, y_o)
        XtViX = X_o.T @ ViX
        cov_b = np.linalg.inv(XtViX)
        beta_all = cov_b @ (X_o.T @ Viy)
        r = y_o - X_o @ beta_all
        s2 = float(r @ np.linalg.solve(V, r)) / (n_ok - X_o.shape[1])
        b = float(beta_all[-1])
        se = float(np.sqrt(max(s2 * cov_b[-1, -1], 1e-30)))
        t2 = (b / se) ** 2
        pval = float(f_dist.sf(t2, 1, n_ok - X_o.shape[1]))
        return b, se, pval, n_ok
    except np.linalg.LinAlgError:
        return np.nan, np.nan, np.nan, n_ok

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(np.sum(ok))
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranks = np.arange(1, m + 1, dtype=float)
    q_ord = np.minimum.accumulate((pv[order] * m / ranks)[::-1])[::-1]
    q_ord = np.clip(q_ord, 0.0, 1.0)
    q_ok = np.empty(m, dtype=float)
    q_ok[order] = q_ord
    q[ok] = q_ok
    return q

# Group locus indices by LOCO group ('1'..'23' and 'scaf')
loco_groups = {}
for ch in range(1, 24):
    idx = np.where(str_info["CHROM"].values == str(ch))[0]
    if len(idx) > 0:
        loco_groups[str(ch)] = idx
scaf_idx = np.where(~str_info["Is_Chr"].values)[0]
if len(scaf_idx) > 0:
    loco_groups["scaf"] = scaf_idx

def run_str_loco_scan(scan_name, sample_ids, pheno_df, traits, K_dict, pcs_df, include_depth=False, save_full=False):
    print(f"\n================ RUNNING SCAN: {scan_name} (N_max={len(sample_ids)}, depth={include_depth}) ================", flush=True)
    G_all = str_mat_df[sample_ids].apply(pd.to_numeric, errors="coerce").values  # (L, N)
    n_loci = G_all.shape[0]
    nonhomo_mask = str_info["Is_NonHomo"].values

    summary_rows = []
    all_sig_rows = []

    for tr in traits:
        y_series = pheno_df.loc[sample_ids, tr].dropna()
        obs_ids = y_series.index.tolist()
        obs_idx = [sample_ids.index(s) for s in obs_ids]
        y = y_series.values.astype(float)
        n_obs = len(y)

        X_cols = [np.ones(n_obs), pcs_df.loc[obs_ids, ["PC1", "PC2", "PC3"]].values]
        if include_depth:
            dp = depth_df.loc[obs_ids, "Mean_STR_DP"].values
            dp_z = (dp - np.mean(dp)) / np.std(dp)
            X_cols.append(dp_z[:, None])
        X = np.column_stack(X_cols)
        df_resid = n_obs - X.shape[1] - 1

        betas = np.full(n_loci, np.nan)
        ses = np.full(n_loci, np.nan)
        pvals = np.full(n_loci, np.nan)
        n_used = np.zeros(n_loci, dtype=int)
        h2_scaf = np.nan

        for gkey, l_idx in loco_groups.items():
            K_sub = K_dict[gkey].loc[obs_ids, obs_ids].values.astype(float)
            delta, h2, V_is = fit_reml_delta(y, X, K_sub)
            if gkey == "scaf":
                h2_scaf = h2

            # Rotate y and X
            y_t = V_is @ y
            X_t = V_is @ X
            Q, _ = np.linalg.qr(X_t)
            y_res = y_t - Q @ (Q.T @ y_t)
            yty = float(y_res @ y_res)

            # Fast vectorized pass with mean imputation
            G_sub = G_all[l_idx][:, obs_idx]  # (m_g, n_obs)
            miss_mask = np.isnan(G_sub)
            n_ok_vec = n_obs - np.sum(miss_mask, axis=1)
            row_means = np.nanmean(G_sub, axis=1)
            G_imp = np.where(miss_mask, row_means[:, None], G_sub)

            G_t = G_imp @ V_is.T  # (m_g, n_obs)
            G_res = G_t - (G_t @ Q) @ Q.T
            gtg = np.sum(G_res ** 2, axis=1)
            gty = G_res @ y_res

            valid = (gtg > 1e-10) & (n_ok_vec >= 15)
            b_fast = np.full(len(l_idx), np.nan)
            se_fast = np.full(len(l_idx), np.nan)
            p_fast = np.full(len(l_idx), np.nan)

            b_v = gty[valid] / gtg[valid]
            rss_v = np.maximum(yty - (gty[valid] ** 2) / gtg[valid], 1e-12)
            se_v = np.sqrt((rss_v / df_resid) / gtg[valid])
            t2_v = (b_v / se_v) ** 2
            p_v = f_dist.sf(t2_v, 1, df_resid)

            b_fast[valid] = b_v
            se_fast[valid] = se_v
            p_fast[valid] = p_v

            # Exact complete-case GLS refinement for all P < 1e-3
            refine_pos = np.where(valid & (p_fast < 1e-3))[0]
            for rp in refine_pos:
                if np.any(miss_mask[rp]):
                    b_ex, se_ex, p_ex, n_ex = exact_complete_case_gls(G_sub[rp], y, X, K_sub, delta)
                    b_fast[rp], se_fast[rp], p_fast[rp], n_ok_vec[rp] = b_ex, se_ex, p_ex, n_ex

            betas[l_idx] = b_fast
            ses[l_idx] = se_fast
            pvals[l_idx] = p_fast
            n_used[l_idx] = n_ok_vec

        # FDR calculations: All STRs and Non-Homopolymer STRs
        q_all = bh_fdr(pvals)
        q_nonhomo = np.full(n_loci, np.nan)
        q_nonhomo[nonhomo_mask] = bh_fdr(pvals[nonhomo_mask])

        # Genomic inflation factor (lambda_GC)
        ok_p = pvals[~np.isnan(pvals)]
        lam_gc = float(np.median(chi2.isf(np.clip(ok_p, 1e-300, 1.0), df=1)) / chi2.ppf(0.5, df=1))
        m_tested = int(len(ok_p))
        m_nh = int(np.sum(~np.isnan(pvals[nonhomo_mask])))
        p_sw_all = 0.05 / (m_tested * MEFF)
        p_sw_nh = 0.05 / (m_nh * MEFF)

        n_fdr05 = int(np.sum(q_all < 0.05))
        n_fdr_meff = int(np.sum(q_all < FDR_DISC))
        n_sw = int(np.sum(pvals < p_sw_all))
        n_nh_fdr05 = int(np.sum(q_nonhomo < 0.05))
        n_nh_fdr_meff = int(np.sum(q_nonhomo < FDR_DISC))
        n_nh_sw = int(np.sum(pvals[nonhomo_mask] < p_sw_nh))

        summary_rows.append({
            "Scan": scan_name, "Trait": tr, "N_obs": n_obs, "h2_23chr": round(h2_scaf, 3),
            "Lambda_GC": round(lam_gc, 3), "m_tested": m_tested,
            "All_FDR05": n_fdr05, "All_FDR_Meff": n_fdr_meff, "All_StudyWide": n_sw,
            "NonHomo_FDR05": n_nh_fdr05, "NonHomo_FDR_Meff": n_nh_fdr_meff, "NonHomo_StudyWide": n_nh_sw
        })
        print(f"  [{tr:14s}] n={n_obs} h2={h2_scaf:.2f} lam={lam_gc:.3f} | All: FDR<.05={n_fdr05:2d}, FDR/Meff={n_fdr_meff:2d}, SW={n_sw:2d} | NonHomo: FDR<.05={n_nh_fdr05:2d}, FDR/Meff={n_nh_fdr_meff:2d}", flush=True)

        # Save suggestive/significant hits (q_all < 0.05 or q_nonhomo < 0.05 or P < 1e-4)
        keep_hit = (q_all < 0.05) | (q_nonhomo < 0.05) | (pvals < 1e-5)
        if np.any(keep_hit):
            hit_df = str_info.loc[keep_hit, ["LocusID", "CHROM", "POS", "RU", "PERIOD", "Is_Chr", "Is_NonHomo", "CallRate", "PopVar_RepLen", "Flag_MissDiff_gt25pct", "Flag_Shift_gt2SD"]].copy()
            hit_df.insert(0, "Trait", tr)
            hit_df.insert(0, "Scan", scan_name)
            hit_df["N_used"] = n_used[keep_hit]
            hit_df["BETA"] = betas[keep_hit]
            hit_df["SE"] = ses[keep_hit]
            hit_df["P"] = pvals[keep_hit]
            hit_df["FDR_All"] = q_all[keep_hit]
            hit_df["FDR_NonHomo"] = q_nonhomo[keep_hit]
            hit_df["Pass_FDR_Meff_All"] = q_all[keep_hit] < FDR_DISC
            hit_df["Pass_SW_All"] = pvals[keep_hit] < p_sw_all
            hit_df["Pass_FDR_Meff_NonHomo"] = q_nonhomo[keep_hit] < FDR_DISC
            all_sig_rows.append(hit_df)

        if save_full:
            full_df = pd.DataFrame({
                "LocusID": str_info["LocusID"].values,
                "BETA": np.round(betas, 5), "SE": np.round(ses, 5),
                "P": pvals, "FDR_All": q_all
            })
            full_df.to_csv(os.path.join(OUT_DIR, "str_full", f"{scan_name}_{tr}.tsv.gz"), sep="\t", index=False, compression="gzip")

    sum_df = pd.DataFrame(summary_rows)
    hits_df = pd.concat(all_sig_rows, ignore_index=True) if all_sig_rows else pd.DataFrame()
    return sum_df, hits_df

# 1. Primary N=96 LOCO-GWAS (save full summary stats for Manhattan/QQ/Fine-mapping)
s96_ids = ph96.index.astype(str).tolist()
sum_96, hits_96 = run_str_loco_scan("N96_LOCO", s96_ids, ph96, TRAITS_24, K96_dict, pcs96, include_depth=False, save_full=True)

# 2. Sensitivity 1: Panel N=90 (100% BGISEQ, 3-yr Minudasht) + Depth covariate
s90_ids = ph96.index[ph96["Group"] == "Panel"].astype(str).tolist()
sum_90, hits_90 = run_str_loco_scan("Panel90_LOCO_Depth", s90_ids, ph96, TRAITS_24, K90_dict, pcs90, include_depth=True, save_full=False)

# 3. Ripening Dynamics: Delta(180-150) on 6 passing traits (N=85 Panel)
s85_ids = [s for s in s90_ids if s in delta_df.index]
sum_d6, hits_d6 = run_str_loco_scan("Delta_Panel85_LOCO_Depth", s85_ids, delta_df, DELTA_6, K90_dict, pcs90, include_depth=True, save_full=False)

# Save summary tables
pd.concat([sum_96, sum_90, sum_d6], ignore_index=True).to_csv(os.path.join(OUT_DIR, "P2_01_STR_LOCO_GWAS_summary.csv"), index=False)
hits_96.to_csv(os.path.join(OUT_DIR, "P2_02_STR_hits_N96_LOCO.csv"), index=False)
hits_90.to_csv(os.path.join(OUT_DIR, "P2_03_STR_hits_Panel90_LOCO_Depth.csv"), index=False)
hits_d6.to_csv(os.path.join(OUT_DIR, "P2_04_STR_hits_Delta6_Panel85.csv"), index=False)

# ---------------------------------------------------------
# PHASE 0 GATE CROSS-CHECK & INDEPENDENT REGION CLUMPING (±50 kb)
# ---------------------------------------------------------
print("\n========================================================")
print("PHASE 0 GATE REPORT: STRICT STR SET & REGION SUMMARY")
print("========================================================", flush=True)

def clump_regions(df, window_bp=50000):
    if len(df) == 0:
        return pd.DataFrame()
    d = df.sort_values("P").copy()
    assigned = np.full(len(d), -1, dtype=int)
    reg_id = 0
    chroms = d["CHROM"].values
    poss = d["POS"].values
    for i in range(len(d)):
        if assigned[i] != -1:
            continue
        reg_id += 1
        assigned[i] = reg_id
        same = (assigned == -1) & (chroms == chroms[i]) & (np.abs(poss - poss[i]) <= window_bp)
        assigned[same] = reg_id
    d["Region_ID"] = [f"R{r:03d}" for r in assigned]
    return d

sig96_fdr05 = hits_96[hits_96["FDR_All"] < 0.05].copy()
sig96_meff = hits_96[hits_96["Pass_FDR_Meff_All"]].copy()
sig90_fdr05 = hits_90[hits_90["FDR_All"] < 0.05].copy()
sig90_meff = hits_90[hits_90["Pass_FDR_Meff_All"]].copy()

# Merge N96 FDR<0.05 hits with Panel90 P-values for sensitivity audit
p90_lookup = hits_90.set_index(["Trait", "LocusID"])[["BETA", "P", "FDR_All", "Pass_FDR_Meff_All"]].rename(
    columns={"BETA": "BETA_P90", "P": "P_P90", "FDR_All": "FDR_P90", "Pass_FDR_Meff_All": "Pass_Meff_P90"}
)
gate_df = sig96_fdr05.set_index(["Trait", "LocusID"]).join(p90_lookup, how="left").reset_index()
gate_df["Same_Dir_P90"] = np.sign(gate_df["BETA"]) == np.sign(gate_df["BETA_P90"])
gate_df["Strict_Tier1_Meff_Both"] = gate_df["Pass_FDR_Meff_All"] & (gate_df["P_P90"] < 1e-4) & gate_df["Same_Dir_P90"]
gate_df["Strict_NonHomo"] = gate_df["Strict_Tier1_Meff_Both"] & gate_df["Is_NonHomo"]

gate_clumped = clump_regions(gate_df, window_bp=50000)
gate_clumped.to_csv(os.path.join(OUT_DIR, "P2_05_Phase0_Gate_Strict_STR_Table.csv"), index=False)

print(f"N=96 LOCO | Per-trait FDR<0.05       : {len(sig96_fdr05)} associations | {sig96_fdr05['LocusID'].nunique()} unique loci | {clump_regions(sig96_fdr05)['Region_ID'].nunique() if len(sig96_fdr05) else 0} regions (±50kb)")
print(f"N=96 LOCO | Discovery FDR<0.05/Meff  : {len(sig96_meff)} associations | {sig96_meff['LocusID'].nunique()} unique loci | {clump_regions(sig96_meff)['Region_ID'].nunique() if len(sig96_meff) else 0} regions (±50kb)")
print(f"  -> On Chr 1-23 vs Scaffolds (FDR/Meff): Chr={sig96_meff['Is_Chr'].sum()} | Scaf={(~sig96_meff['Is_Chr']).sum()}")
print(f"  -> Non-homopolymers (FDR/Meff in N96) : {sig96_meff['Is_NonHomo'].sum()} associations ({sig96_meff.loc[sig96_meff['Is_NonHomo'], 'LocusID'].nunique()} unique loci)")
print(f"Panel90+Depth | Per-trait FDR<0.05   : {len(sig90_fdr05)} associations | {sig90_fdr05['LocusID'].nunique()} unique loci")
print(f"Panel90+Depth | Discovery FDR/Meff   : {len(sig90_meff)} associations | {sig90_meff['LocusID'].nunique()} unique loci")
print(f"STRICT TIER-1 (N96 FDR/Meff + Panel90 P<1e-4 + same dir): {gate_df['Strict_Tier1_Meff_Both'].sum()} associations ({gate_df.loc[gate_df['Strict_Tier1_Meff_Both'], 'LocusID'].nunique()} unique loci)")
print(f"STRICT NON-HOMOPOLYMER (Tier-1 & Period 2-6): {gate_df['Strict_NonHomo'].sum()} associations ({gate_df.loc[gate_df['Strict_NonHomo'], 'LocusID'].nunique()} unique loci)")
print(f"Delta(180-150) 6 traits | Per-trait FDR<0.05: {(hits_d6['FDR_All']<0.05).sum() if len(hits_d6) else 0} | FDR/Meff: {hits_d6['Pass_FDR_Meff_All'].sum() if len(hits_d6) else 0}")

print("\n=== Top 15 Independent Regions (N96 LOCO, FDR < 0.05/Meff) ===")
if len(sig96_meff) > 0:
    c_meff = clump_regions(sig96_meff, window_bp=50000)
    reg_sum = c_meff.groupby("Region_ID").agg(
        Lead_Locus=("LocusID", "first"), CHROM=("CHROM", "first"), POS=("POS", "first"),
        PERIOD=("PERIOD", "first"), Is_Chr=("Is_Chr", "first"),
        Min_P=("P", "min"), Min_FDR=("FDR_All", "min"),
        N_Traits=("Trait", "nunique"), Traits=("Trait", lambda x: ",".join(sorted(set(x))))
    ).sort_values("Min_P")
    reg_sum.to_csv(os.path.join(OUT_DIR, "P2_06_STR_Independent_Regions_Meff.csv"))
    print(reg_sum.head(15).to_string())

print("\n=== Phase 0 Gate & Phase 2A STR Scan COMPLETE ===", flush=True)
