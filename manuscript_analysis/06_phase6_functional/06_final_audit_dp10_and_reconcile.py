#!/usr/bin/env python3
import os, glob, gzip
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import f as f_dist, pearsonr, spearmanr

OUT_DIR = "results/06b_revisions"
CHR_SET = set(str(i) for i in range(1, 24))

ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()
depth_df = pd.read_csv("results/00_phase0_audit/P0_04_sample_depth_and_platform.csv").set_index("GenoKey")

str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_info["CHROM"] = str_info["CHROM"].astype(str)
str_info["POS"] = str_info["POS"].astype(int)
str_info["gkey"] = np.where(str_info["CHROM"].isin(CHR_SET), str_info["CHROM"], "scaf")
str_mat = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0).loc[str_info["LocusID"], samples_96]

K96 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0).loc[samples_96, samples_96]}
for ch in range(1, 24):
    K96[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_96/K_LOCO_chr{ch}.csv", index_col=0).loc[samples_96, samples_96]
ew96, ev96 = np.linalg.eigh(K96["scaf"].values)
pcs96 = pd.DataFrame(ev96[:, -3:][:, ::-1], index=samples_96, columns=["PC1", "PC2", "PC3"])

clean_all = pd.read_csv(os.path.join(OUT_DIR, "R1_02_Clean_Tier1_STR_Cge5.csv"))
clean_t1 = clean_all[clean_all["Robust_Panel90"]].copy().reset_index(drop=True)
uniq_loci = clean_t1["LocusID"].unique().tolist()
loc_to_row = pd.Series(str_info.index.values, index=str_info["LocusID"]).to_dict()

def exact_gls_single(g_vec, y, X, K):
    ok = ~np.isnan(g_vec) & ~np.isnan(y) & np.all(~np.isnan(X), axis=1)
    if np.sum(ok) < 15:
        return np.nan, np.nan, 0, 0
    gv = g_vec[ok]
    v_rnd = np.round(gv, 2)
    _, cnts = np.unique(v_rnd, return_counts=True)
    n_carr = int(len(v_rnd) - cnts.max())
    if np.std(gv) < 1e-8 or n_carr < 2:
        return np.nan, np.nan, int(np.sum(ok)), n_carr
    yv, Xv, Kv = y[ok], X[ok], K[np.ix_(ok, ok)]
    nn, pp = len(yv), Xv.shape[1]
    ew, U = np.linalg.eigh(Kv); ew = np.maximum(ew, 0.0)
    Uty, UtX = U.T @ yv, U.T @ Xv
    def nr(ld):
        d = np.exp(ld); w = 1.0/(ew + d)
        XtWX = UtX.T @ (w[:, None] * UtX)
        s, ldt = np.linalg.slogdet(XtWX)
        if s <= 0: return 1e12
        b = np.linalg.solve(XtWX, UtX.T @ (w * Uty))
        rss = float(np.sum(w * (Uty - UtX @ b)**2))
        return 0.5*(np.sum(np.log(ew+d)) + ldt + (nn-pp)*np.log(max(rss, 1e-12)))
    d = float(np.exp(minimize_scalar(nr, bounds=(-12, 12), method="bounded").x))
    Vis = (U * (1.0/np.sqrt(ew + d))[None, :]) @ U.T
    Q, _ = np.linalg.qr(Vis @ Xv)
    P_res = Vis - Q @ (Q.T @ Vis)
    y_rot = P_res @ yv; g_rot = P_res @ gv
    gtg = float(g_rot @ g_rot)
    if gtg < 1e-10: return np.nan, np.nan, nn, n_carr
    gty = float(g_rot @ y_rot)
    beta = gty / gtg
    r0 = float(y_rot @ y_rot); r1 = max(r0 - (gty*gty)/gtg, 1e-12)
    df = nn - pp - 1
    p_val = float(f_dist.sf(max(((r0 - r1)/(r1/df)), 0.0), 1, df))
    return beta, p_val, nn, n_carr

# =========================================================
# [1] Per-Sample Locus DP & FT Extraction + DP>=10 / DP>=8 / DP-Covariate GWAS
# =========================================================
print("=== [1] Allelic Dropout & DP >= 10 Sensitivity Audit (All 15 Clean Tier-1 Loci) ===", flush=True)
target_coords = {(str(str_info.loc[loc_to_row[l], "CHROM"]), str(str_info.loc[loc_to_row[l], "POS"])): l for l in uniq_loci}
target_prefixes = tuple(set(c + "\t" for c, _ in target_coords.keys()))
vcf_map = {os.path.basename(v).replace(".vcf.gz", ""): v for v in glob.glob("data/raw/str_vcf/*.vcf.gz")}

def parse_dp(samp):
    vpath = vcf_map.get(samp)
    out = {}
    if not vpath: return samp, out
    with gzip.open(vpath, "rt") as fh:
        for line in fh:
            if line[0] == "#" or not line.startswith(target_prefixes): continue
            p = line.rstrip("\n").split("\t")
            lid = target_coords.get((p[0], p[1]))
            if lid:
                d = dict(zip(p[8].split(":"), p[9].split(":")))
                dp_val = int(d["DP"]) if d.get("DP", ".").isdigit() else np.nan
                out[lid] = (dp_val, d.get("FT", "."), d.get("REPLEN", "."))
    return samp, out

dp_mat = pd.DataFrame(np.nan, index=uniq_loci, columns=samples_96)
ft_mat = pd.DataFrame("", index=uniq_loci, columns=samples_96)
rl_mat = pd.DataFrame("", index=uniq_loci, columns=samples_96)
with ProcessPoolExecutor(max_workers=4) as ex:
    for samp, fdict in ex.map(parse_dp, samples_96):
        for lid, (dpv, ftv, rlv) in fdict.items():
            dp_mat.loc[lid, samp] = dpv
            ft_mat.loc[lid, samp] = ftv
            rl_mat.loc[lid, samp] = rlv

dp_rows = []
for _, row in clean_t1.iterrows():
    tr, lid = row["Trait"], row["LocusID"]
    gk = str_info.loc[loc_to_row[lid], "gkey"]
    ys = ph96[tr].dropna(); oids = ys.index.tolist()
    yv = ys.values.astype(float)
    X3 = np.column_stack([np.ones(len(oids)), pcs96.loc[oids].values])
    Kv = K96[gk].loc[oids, oids].values

    g_raw = pd.to_numeric(str_mat.loc[lid, oids], errors="coerce").values.astype(float)
    dp_loc = dp_mat.loc[lid, oids].values.astype(float)
    dp_samp = depth_df.loc[oids, "Mean_STR_DP"].values.astype(float)

    ok_c = ~np.isnan(g_raw) & ~np.isnan(dp_loc)
    r_loc, p_loc = pearsonr(g_raw[ok_c], dp_loc[ok_c]) if ok_c.sum() >= 10 else (np.nan, np.nan)
    ok_s = ~np.isnan(g_raw) & ~np.isnan(dp_samp)
    r_smp, p_smp = pearsonr(g_raw[ok_s], dp_samp[ok_s]) if ok_s.sum() >= 10 else (np.nan, np.nan)

    # GWAS adjusted for locus DP
    dp_z = np.where(np.isnan(dp_loc), np.nanmean(dp_loc), dp_loc)
    dp_z = (dp_z - np.mean(dp_z)) / max(np.std(dp_z), 1e-6)
    X_dp = np.column_stack([X3, dp_z])
    b_adj, p_adj, n_adj, c_adj = exact_gls_single(g_raw, yv, X_dp, Kv)

    # GWAS restricted to DP >= 8 and DP >= 10
    g_dp8  = np.where(dp_loc >= 8,  g_raw, np.nan)
    g_dp10 = np.where(dp_loc >= 10, g_raw, np.nan)
    b8,  p8,  n8,  c8  = exact_gls_single(g_dp8,  yv, X3, Kv)
    b10, p10, n10, c10 = exact_gls_single(g_dp10, yv, X3, Kv)

    dp_rows.append({
        "Trait": tr, "LocusID": lid, "Mean_DP": round(float(np.nanmean(dp_loc)), 1),
        "r_Dosage_LocusDP": round(float(r_loc), 3), "P_Dosage_LocusDP": round(float(p_loc), 4),
        "r_Dosage_SampleDP": round(float(r_smp), 3),
        "P_All": row["P_96"], "BETA_All": row["BETA_96"],
        "P_Adj_LocusDP": p_adj,
        "N_DP8": n8, "C_DP8": c8, "BETA_DP8": round(b8, 3) if pd.notna(b8) else np.nan, "P_DP8": p8,
        "N_DP10": n10, "C_DP10": c10, "BETA_DP10": round(b10, 3) if pd.notna(b10) else np.nan, "P_DP10": p10,
    })

dp_audit = pd.DataFrame(dp_rows)
dp_audit.to_csv(os.path.join(OUT_DIR, "R8_01_Depth_Dropout_and_DP10_Sensitivity.csv"), index=False)
print(dp_audit[["Trait", "LocusID", "Mean_DP", "r_Dosage_LocusDP", "P_Dosage_LocusDP", "P_All", "P_Adj_LocusDP", "N_DP10", "C_DP10", "BETA_DP10", "P_DP10"]].to_string(index=False), flush=True)

# =========================================================
# [2] Unified Clean Tier-1 Master Summary (Exact SuSiE PIP + GW R2)
# =========================================================
print("\n=== [2] Unified Clean Tier-1 Master Table (17 Associations, 15 Unique Loci) ===", flush=True)
fm_old = pd.read_csv("results/04_phase4_independence/P4_01_Joint_FineMapping_SuSiE_and_Stepwise.csv")
fm_new = pd.read_csv(os.path.join(OUT_DIR, "R7_03_Phase4_SuSiE_5_16811562_and_lnOL180.csv"))
fm_all = pd.concat([
    fm_old[["Trait", "LocusID", "Unif_LeadSTR_PIP", "Bal_LeadSTR_PIP", "P_Cond_Stepwise"]],
    fm_new[["Trait", "LocusID", "Unif_LeadSTR_PIP", "Bal_LeadSTR_PIP", "P_Cond_Stepwise"]]
], ignore_index=True).drop_duplicates(["Trait", "LocusID"], keep="last")

gw_r2 = pd.read_csv(os.path.join(OUT_DIR, "R4_Tier1_GenomeWide_MaxR2_Check.csv"))
m = clean_t1.merge(fm_all, on=["Trait", "LocusID"], how="left").merge(gw_r2[["LocusID", "Max_R2_SameContig", "Max_R2_OtherContig_GW"]], on="LocusID", how="left")
m["Max_R2_GW"] = m[["Max_R2_SameContig", "Max_R2_OtherContig_GW"]].max(axis=1)
m.to_csv(os.path.join(OUT_DIR, "R8_02_Clean_Tier1_Unified_Master.csv"), index=False)

n_pip90_all = m.drop_duplicates("LocusID")["Unif_LeadSTR_PIP"].ge(0.90).sum()
n_not_tag = m.drop_duplicates("LocusID")["Max_R2_GW"].lt(0.50).sum()
n_both = m.drop_duplicates("LocusID").query("Max_R2_GW < 0.50 and Unif_LeadSTR_PIP >= 0.90").shape[0]
print(f"Unique Clean Tier-1 loci: {m['LocusID'].nunique()} (17 associations)")
print(f"  SuSiE Unif PIP >= 0.90 (all): {n_pip90_all} unique loci ({(m['Unif_LeadSTR_PIP']>=0.90).sum()} associations)")
print(f"  Not strongly tagged GW (Max R2 < 0.50): {n_not_tag} unique loci")
print(f"  Both Max R2 < 0.50 AND SuSiE Unif PIP >= 0.90: {n_both} unique loci")
print(m[["Trait", "LocusID", "PERIOD", "Carriers_Trait", "Max_R2_GW", "Unif_LeadSTR_PIP", "P_Cond_Stepwise"]].to_string(index=False), flush=True)

# =========================================================
# [3] Mari (CI4) & Shengeh (G2A) STR Dosage + DP for Key Candidate Genes
# =========================================================
print("\n=== [3] Mari (CI4) & Shengeh (G2A) STR Dosages & Depths for Clean Tier-1 Loci ===", flush=True)
ms_loci = []
for lid in uniq_loci:
    ms_loci.append({
        "LocusID": lid,
        "Mari_CI4_Dosage": str_mat.loc[lid, "CI4"], "Mari_CI4_DP": dp_mat.loc[lid, "CI4"], "Mari_CI4_REPLEN": rl_mat.loc[lid, "CI4"],
        "Shengeh_G2A_Dosage": str_mat.loc[lid, "G2A"], "Shengeh_G2A_DP": dp_mat.loc[lid, "G2A"], "Shengeh_G2A_REPLEN": rl_mat.loc[lid, "G2A"],
    })
ms_df = pd.DataFrame(ms_loci)
ms_df.to_csv(os.path.join(OUT_DIR, "R8_03_Mari_Shengeh_STR_Dosage_and_DP.csv"), index=False)
print(ms_df.to_string(index=False), flush=True)

# =========================================================
# [4] Reconcile SNP Region Count (166 vs 145; 1592 vs 1417)
# =========================================================
print("\n=== [4] Reconciling SNP Region Counts (Per-Trait Sum vs Pooled Across 24 Traits) ===", flush=True)
snp_df = pd.read_csv("results/02_phase2_gwas/P2_08_SNP_LOCO_hits_FDR05_and_1e6.csv.gz", low_memory=False)
snp_df["CHROM"] = snp_df["CHROM"].astype(str); snp_df["POS"] = snp_df["POS"].astype(int)
def clump(df_h, win=50000):
    regs = []
    for ch, grp in df_h.groupby("CHROM"):
        ps = np.sort(grp["POS"].unique())
        s, e = ps[0], ps[0]
        for p in ps[1:]:
            if p - e <= win: e = p
            else: regs.append((ch, s, e)); s, e = p, p
        regs.append((ch, s, e))
    return len(regs)
for label, sub in [("Discovery (Pass_FDR_Meff)", snp_df[snp_df["Pass_FDR_Meff"]==True]), ("Per-trait FDR < 0.05", snp_df[snp_df["FDR"]<0.05])]:
    pooled = clump(sub, 50000)
    per_tr = sum(clump(g, 50000) for _, g in sub.groupby("Trait"))
    print(f"  {label}: Pooled across 24 traits = {pooled} regions | Sum of per-trait clumped regions = {per_tr}")

# =========================================================
# [5] Inspect Phase 5 CV0 & Small-Panel Curve Confidence Intervals
# =========================================================
print("\n=== [5] Phase 5 CV0 & Small-Panel Curve 95% CIs ===", flush=True)
p5_files = sorted(glob.glob("results/05_phase5_prediction/*.csv"))
for f in p5_files:
    print("  Found P5:", os.path.basename(f))
for f in p5_files:
    bn = os.path.basename(f)
    if "cv0" in bn.lower() and "cv00" not in bn.lower():
        df0 = pd.read_csv(f)
        print(f"\n--- {bn} ---")
        print(df0.to_string(index=False))
    if "panel" in bn.lower() or "size" in bn.lower() or "small" in bn.lower():
        dfp = pd.read_csv(f)
        print(f"\n--- {bn} (columns={dfp.columns.tolist()}, shape={dfp.shape}) ---")
        print(dfp.head(20).to_string(index=False))

# =========================================================
# [6] Recompute Off-Diagonal Correlation r(K_SNP, K_STR) on New N=96 Matrices
# =========================================================
print("\n=== [6] Recomputing K_SNP vs K_STR Off-Diagonal Correlation (N=96, 139,556 STRs) ===", flush=True)
G_all = str_mat.apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
# Carrier >= 5 mask
c96 = np.array([len(np.round(r[~np.isnan(r)], 2)) - np.unique(np.round(r[~np.isnan(r)], 2), return_counts=True)[1].max() for r in G_all])
G_c5 = G_all[c96 >= 5]
rm = np.nanmean(G_c5, axis=1, keepdims=True)
G_c5 = np.where(np.isnan(G_c5), rm, G_c5)
sd = G_c5.std(axis=1, keepdims=True)
G_c5 = G_c5[sd[:, 0] > 1e-6]
Z_str = (G_c5 - G_c5.mean(axis=1, keepdims=True)) / G_c5.std(axis=1, keepdims=True)
K_str = (Z_str.T @ Z_str) / Z_str.shape[0]
K_snp = K96["scaf"].values

iu = np.triu_indices(len(samples_96), k=1)
r_p, _ = pearsonr(K_snp[iu], K_str[iu])
r_s, _ = spearmanr(K_snp[iu], K_str[iu])
print(f"  Off-diagonal correlation K_SNP (23chr pruned) vs K_STR (139,556 C>=5 STRs): Pearson r = {r_p:.4f}, Spearman rho = {r_s:.4f}")
