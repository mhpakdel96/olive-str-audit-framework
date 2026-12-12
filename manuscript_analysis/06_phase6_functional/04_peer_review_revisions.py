#!/usr/bin/env python3
import os
import gzip
import glob
import zipfile
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import f as f_dist, chi2, rankdata, norm

OUT_DIR = "results/06b_revisions"
os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(42)

MEFF_LIJI = 6.06
MEFF_NYHOLT = 15.09
CORE_8 = ["C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "SFA", "MUFA", "lnOL"]
TRAITS_24 = [t for c in CORE_8 for t in (c, f"{c}_DAF150", f"{c}_DAF180")]
CHR_SET = set(str(i) for i in range(1, 24))
VCF_SNP = "data/processed/snp/olive_96_imputed_maf05.vcf.gz"
GFF_PATH = "data/raw/reference/Farga_OE9_annotation.sorted.gff.gz"
MARI_SHENGEH_XLSX = "/cfs/earth/scratch/xpkk/Olive_Oil_Project/data/raw/rnaseq/Count_matrix_Mari_Shengeh.xlsx"
GT_MAP = {"0|0": 0.0, "0/0": 0.0, "0|1": 1.0, "1|0": 1.0, "0/1": 1.0, "1/0": 1.0, "1|1": 2.0, "1/1": 2.0}

# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranks = np.arange(1, m + 1, dtype=float)
    q = np.minimum.accumulate((p[order] * m / ranks)[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(q, 0.0, 1.0)
    return out

def get_gls_projection(y, X, K):
    n, p = len(y), X.shape[1]
    ew, U = np.linalg.eigh(K)
    ew = np.maximum(ew, 0.0)
    Uty, UtX = U.T @ y, U.T @ X
    def neg_reml(log_d):
        d = np.exp(log_d)
        w = 1.0 / (ew + d)
        XtWX = UtX.T @ (w[:, None] * UtX)
        s, ld = np.linalg.slogdet(XtWX)
        if s <= 0: return 1e12
        b = np.linalg.solve(XtWX, UtX.T @ (w * Uty))
        r = Uty - UtX @ b
        rss = float(np.sum(w * r * r))
        if rss <= 0: return 1e12
        return 0.5 * (float(np.sum(np.log(ew + d))) + ld + (n - p) * np.log(rss))
    res = minimize_scalar(neg_reml, bounds=(-12, 12), method="bounded")
    delta = float(np.exp(res.x))
    V_is = (U * (1.0 / np.sqrt(ew + delta))[None, :]) @ U.T
    Xt = V_is @ X
    Q, _ = np.linalg.qr(Xt)
    P_res = V_is - Q @ (Q.T @ V_is)
    y_rot = P_res @ y
    rss0 = float(y_rot @ y_rot)
    return P_res, y_rot, rss0, n - p - 1

def exact_gls_single(g_vec, y, X, K):
    ok = ~np.isnan(g_vec)
    if np.sum(ok) < 20:
        return np.nan, np.nan, np.nan
    gv = g_vec[ok]
    if np.std(gv) < 1e-8:
        return np.nan, np.nan, np.nan
    P_res, y_rot, rss0, df = get_gls_projection(y[ok], X[ok], K[np.ix_(ok, ok)])
    g_rot = P_res @ gv
    gtg = float(g_rot @ g_rot)
    if gtg < 1e-10:
        return np.nan, np.nan, np.nan
    gty = float(g_rot @ y_rot)
    beta = gty / gtg
    rss1 = max(rss0 - (gty * gty) / gtg, 1e-12)
    f_val = ((rss0 - rss1) / 1.0) / (rss1 / df)
    p_val = float(f_dist.sf(max(f_val, 0.0), 1, df))
    pve = (rss0 - rss1) / rss0 * 100.0
    return beta, p_val, pve

def count_nonmajor_carriers(G_sub):
    # G_sub: (M, N_obs), may contain NaN
    M = G_sub.shape[0]
    out = np.zeros(M, dtype=int)
    for i in range(M):
        v = G_sub[i]
        v = np.round(v[~np.isnan(v)], 2)
        if len(v) > 0:
            _, cnts = np.unique(v, return_counts=True)
            out[i] = len(v) - int(cnts.max())
    return out

def lambda_gc(pvals):
    p = np.asarray(pvals, dtype=float)
    p = p[(~np.isnan(p)) & (p > 0) & (p <= 1)]
    return float(np.median(chi2.isf(p, df=1)) / chi2.ppf(0.5, df=1))

# ---------------------------------------------------------
# 0. Load Core Data
# ---------------------------------------------------------
print("=== [0] Loading Phenotypes, STR Matrix, Kinship Matrices & PCs ===", flush=True)
ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()
panel_90 = ph96.index[ph96["Group"] == "Panel"].astype(str).tolist()

str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_info["CHROM"] = str_info["CHROM"].astype(str)
str_info["POS"] = str_info["POS"].astype(int)
str_info["gkey"] = np.where(str_info["CHROM"].isin(CHR_SET), str_info["CHROM"], "scaf")

str_mat_df = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0).loc[str_info["LocusID"], samples_96]
G_str_raw = str_mat_df.apply(pd.to_numeric, errors="coerce").values.astype(np.float64)

K96 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0).loc[samples_96, samples_96]}
K90 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_90/K_23chr_full.csv", index_col=0).loc[panel_90, panel_90]}
for ch in range(1, 24):
    K96[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_96/K_LOCO_chr{ch}.csv", index_col=0).loc[samples_96, samples_96]
    K90[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_90/K_LOCO_chr{ch}.csv", index_col=0).loc[panel_90, panel_90]

# Compute exact PC1..PC5 from K_23chr_full
ew96, ev96 = np.linalg.eigh(K96["scaf"].values)
pcs96_5 = pd.DataFrame(ev96[:, -5:][:, ::-1], index=samples_96, columns=["PC1", "PC2", "PC3", "PC4", "PC5"])
ew90, ev90 = np.linalg.eigh(K90["scaf"].values)
pcs90_5 = pd.DataFrame(ev90[:, -5:][:, ::-1], index=panel_90, columns=["PC1", "PC2", "PC3", "PC4", "PC5"])
depth_df = pd.read_csv("results/00_phase0_audit/P0_04_sample_depth_and_platform.csv").set_index("GenoKey")

# Pre-filter indices by N_NonMajor_Carriers >= 5 in N=96
carriers_96 = count_nonmajor_carriers(G_str_raw)
str_info["Carriers_96"] = carriers_96
keep_96_mask = carriers_96 >= 5
print(f"Pre-GWAS carrier filter (Carriers_96 >= 5): {keep_96_mask.sum():,} / {len(str_info):,} STRs retained.", flush=True)

# ---------------------------------------------------------
# 1. Re-run STR LOCO-GWAS (Carriers >= 5 per trait) + Nyholt Sensitivity + Panel90 Sensitivity
# ---------------------------------------------------------
print("\n=== [1] Re-running STR LOCO-GWAS (Pre-GWAS Filter: Carriers >= 5) ===", flush=True)
gkey_groups = {}
for gk, grp in str_info[keep_96_mask].groupby("gkey"):
    gkey_groups[gk] = grp.index.values

all_hits = []
summary_rows = []

for tr in TRAITS_24:
    ys = ph96[tr].dropna()
    obs_ids = ys.index.astype(str).tolist()
    obs_idx = np.array([samples_96.index(s) for s in obs_ids], dtype=int)
    y = ys.values.astype(float)
    X3 = np.column_stack([np.ones(len(obs_ids)), pcs96_5.loc[obs_ids, ["PC1", "PC2", "PC3"]].values])

    # Per-trait carrier count >= 5
    G_tr = G_str_raw[:, obs_idx]
    c_tr = count_nonmajor_carriers(G_tr)

    p_vec = np.ones(len(str_info), dtype=float)
    b_vec = np.zeros(len(str_info), dtype=float)
    tested_mask = np.zeros(len(str_info), dtype=bool)

    for gk, idx_all in gkey_groups.items():
        idx_ok = idx_all[c_tr[idx_all] >= 5]
        if len(idx_ok) == 0:
            continue
        tested_mask[idx_ok] = True
        K_sub = K96[gk].loc[obs_ids, obs_ids].values
        P_res, y_rot, rss0, df = get_gls_projection(y, X3, K_sub)

        G_sub = G_tr[idx_ok].copy()
        rm = np.nanmean(G_sub, axis=1, keepdims=True)
        G_imp = np.where(np.isnan(G_sub), rm, G_sub)
        G_rot = G_imp @ P_res.T
        gtg = np.sum(G_rot * G_rot, axis=1)
        gty = G_rot @ y_rot
        valid = gtg > 1e-10
        rss1 = np.where(valid, np.maximum(rss0 - (gty * gty) / np.where(valid, gtg, 1.0), 1e-12), rss0)
        f_vals = np.where(valid, ((rss0 - rss1) / 1.0) / (rss1 / df), 0.0)
        p_vec[idx_ok] = f_dist.sf(np.maximum(f_vals, 0.0), 1, df)
        b_vec[idx_ok] = np.where(valid, gty / np.where(valid, gtg, 1.0), 0.0)

    # Exact non-missing GLS recomputation for all loci with approx P < 1e-4
    cand_idx = np.where(tested_mask & (p_vec < 1e-4))[0]
    pve_map = {}
    for i in cand_idx:
        gk = str_info.loc[i, "gkey"]
        K_sub = K96[gk].loc[obs_ids, obs_ids].values
        be, pe, pvee = exact_gls_single(G_tr[i], y, X3, K_sub)
        if pd.notna(pe):
            b_vec[i], p_vec[i], pve_map[i] = be, pe, pvee

    t_idx = np.where(tested_mask)[0]
    q_vals = bh_fdr(p_vec[t_idx])
    q_full = np.ones(len(str_info), dtype=float)
    q_full[t_idx] = q_vals

    lam = lambda_gc(p_vec[t_idx])
    n_fdr05 = int(np.sum(q_vals < 0.05))
    n_liji  = int(np.sum(q_vals < (0.05 / MEFF_LIJI)))
    n_nyh   = int(np.sum(q_vals < (0.05 / MEFF_NYHOLT)))
    summary_rows.append({
        "Trait": tr, "N": len(obs_ids), "M_Tested_Cge5": len(t_idx),
        "Lambda_GC_PC3": round(lam, 3),
        "FDR_005": n_fdr05, "FDR_LiJi_6.06": n_liji, "FDR_Nyholt_15.09": n_nyh
    })

    # Collect all loci passing Li-Ji threshold for Panel90 sensitivity check
    hit_idx = t_idx[q_vals < (0.05 / MEFF_LIJI)]
    if len(hit_idx) > 0:
        # Panel90 sensitivity (N<=90, PC1-3 + Depth)
        ys90 = ph96.loc[panel_90, tr].dropna()
        ids90 = ys90.index.astype(str).tolist()
        idx90 = np.array([samples_96.index(s) for s in ids90], dtype=int)
        y90 = ys90.values.astype(float)
        dp90 = depth_df.loc[ids90, "Mean_STR_DP"].values
        dp90_z = (dp90 - np.mean(dp90)) / np.std(dp90)
        X90 = np.column_stack([np.ones(len(ids90)), pcs90_5.loc[ids90, ["PC1", "PC2", "PC3"]].values, dp90_z])

        for i in hit_idx:
            gk = str_info.loc[i, "gkey"]
            K90_sub = K90[gk].loc[ids90, ids90].values
            b90, p90, _ = exact_gls_single(G_str_raw[i, idx90], y90, X90, K90_sub)
            c90 = int(count_nonmajor_carriers(G_str_raw[i:i+1, idx90])[0])
            same_dir = bool(pd.notna(b90) and np.sign(b90) == np.sign(b_vec[i]))
            # Panel90 FDR approximation: P90 < 0.05 / (len(t_idx) / rank) or P90 < 1e-4 & same_dir
            all_hits.append({
                "Trait": tr, "LocusID": str_info.loc[i, "LocusID"],
                "CHROM": str_info.loc[i, "CHROM"], "POS": int(str_info.loc[i, "POS"]),
                "PERIOD": int(str_info.loc[i, "PERIOD"]), "RU": str_info.loc[i, "RU"],
                "Is_Chr": str_info.loc[i, "CHROM"] in CHR_SET,
                "Carriers_Trait": int(c_tr[i]), "Carriers_Panel90": c90,
                "BETA_96": round(b_vec[i], 4), "P_96": p_vec[i], "FDR_96": q_full[i],
                "PVE_Pct": round(pve_map.get(i, np.nan), 2),
                "Pass_Nyholt": bool(q_full[i] < (0.05 / MEFF_NYHOLT)),
                "BETA_Panel90": round(b90, 4) if pd.notna(b90) else np.nan,
                "P_Panel90": p90, "Same_Dir_Panel90": same_dir,
                "Robust_Panel90": bool(same_dir and pd.notna(p90) and p90 < 1e-4 and c90 >= 5)
            })

sum_df = pd.DataFrame(summary_rows)
hits_df = pd.DataFrame(all_hits).sort_values("P_96").reset_index(drop=True)
sum_df.to_csv(os.path.join(OUT_DIR, "R1_01_STR_GWAS_Cge5_Summary.csv"), index=False)
hits_df.to_csv(os.path.join(OUT_DIR, "R1_02_Clean_Tier1_STR_Cge5.csv"), index=False)

tier1_clean = hits_df[hits_df["Robust_Panel90"]].copy().reset_index(drop=True)
uniq_clean_loci = tier1_clean["LocusID"].unique().tolist()
n_nonhomo_clean = tier1_clean.drop_duplicates("LocusID")["PERIOD"].gt(1).sum()
print(f"Clean Tier-1 (Carriers>=5 in Trait & Panel90 + Robust_Panel90): {len(tier1_clean)} associations, {len(uniq_clean_loci)} unique loci ({n_nonhomo_clean} non-homopolymer, {len(uniq_clean_loci)-n_nonhomo_clean} homopolymer)")
print(f"Pass Nyholt (Meff=15.09) within Clean Tier-1: {tier1_clean['Pass_Nyholt'].sum()} associations ({tier1_clean[tier1_clean['Pass_Nyholt']]['LocusID'].nunique()} unique loci)")
print(tier1_clean[["Trait", "LocusID", "PERIOD", "Carriers_Trait", "P_96", "FDR_96", "Pass_Nyholt", "P_Panel90"]].to_string(index=False), flush=True)

# ---------------------------------------------------------
# 2. Delta C18_2 Audit (Carriers >= 5, with/without IC74, and INT)
# ---------------------------------------------------------
print("\n=== [2] Auditing Delta C18_2 (Carriers >= 5: Raw vs No-IC74 vs INT) ===", flush=True)
d_df = pd.read_csv("results/01_phase1_pheno_meff_power/P1_03b_delta_genotype_means.csv").set_index("GenoKey")
delta_rows = []
for mode in ["Raw_N85", "No_IC74_N84", "INT_N85"]:
    s = d_df["C18_2"].dropna().copy()
    if mode == "No_IC74_N84":
        s = s.drop(index="IC74", errors="ignore")
    elif mode == "INT_N85":
        r = rankdata(s.values)
        s = pd.Series(norm.ppf((r - 0.5) / len(r)), index=s.index)
    ids = [g for g in s.index.astype(str) if g in panel_90]
    idx = np.array([samples_96.index(g) for g in ids], dtype=int)
    y = s.loc[ids].values.astype(float)
    X3 = np.column_stack([np.ones(len(ids)), pcs90_5.loc[ids, ["PC1", "PC2", "PC3"]].values])
    G_d = G_str_raw[:, idx]
    c_d = count_nonmajor_carriers(G_d)

    p_d = np.ones(len(str_info), dtype=float)
    t_mask = np.zeros(len(str_info), dtype=bool)
    for gk, idx_all in gkey_groups.items():
        idx_ok = idx_all[c_d[idx_all] >= 5]
        if len(idx_ok) == 0:
            continue
        t_mask[idx_ok] = True
        K_sub = K90[gk].loc[ids, ids].values
        P_res, y_rot, rss0, df = get_gls_projection(y, X3, K_sub)
        G_sub = G_d[idx_ok]
        rm = np.nanmean(G_sub, axis=1, keepdims=True)
        G_rot = np.where(np.isnan(G_sub), rm, G_sub) @ P_res.T
        gtg = np.sum(G_rot * G_rot, axis=1)
        gty = G_rot @ y_rot
        valid = gtg > 1e-10
        rss1 = np.where(valid, np.maximum(rss0 - (gty * gty) / np.where(valid, gtg, 1.0), 1e-12), rss0)
        f_vals = np.where(valid, ((rss0 - rss1) / 1.0) / (rss1 / df), 0.0)
        p_d[idx_ok] = f_dist.sf(np.maximum(f_vals, 0.0), 1, df)

    pv = p_d[t_mask]
    qv = bh_fdr(pv)
    delta_rows.append({
        "Mode": mode, "N": len(ids), "M_Tested_Cge5": len(pv),
        "Lambda_GC": round(lambda_gc(pv), 3),
        "Min_P": float(np.min(pv)),
        "Hits_FDR005": int(np.sum(qv < 0.05)),
        "Hits_FDR_Meff6.06": int(np.sum(qv < 0.05 / MEFF_LIJI))
    })
delta_audit_df = pd.DataFrame(delta_rows)
delta_audit_df.to_csv(os.path.join(OUT_DIR, "R2_Delta_C18_2_Outlier_and_Carrier_Audit.csv"), index=False)
print(delta_audit_df.to_string(index=False), flush=True)

# ---------------------------------------------------------
# 3. PC1-PC5 Sensitivity for Lambda_GC (Pruned 639k SNPs & 139k STRs on Core 8 Traits)
# ---------------------------------------------------------
print("\n=== [3] PC1-PC3 vs PC1-PC5 Lambda_GC Sensitivity (Core 8 Traits) ===", flush=True)
def read_plink_bed(prefix, target_samples):
    fam = pd.read_csv(prefix + ".fam", sep=r"\s+", header=None, names=["FID", "IID", "P", "M", "S", "PH"])
    n_samp = len(fam)
    n_snps = sum(1 for _ in open(prefix + ".bim"))
    bytes_per_snp = (n_samp + 3) // 4
    with open(prefix + ".bed", "rb") as fh:
        assert fh.read(3) == b"\x6c\x1b\x01"
        raw = np.frombuffer(fh.read(), dtype=np.uint8).reshape(n_snps, bytes_per_snp)
    lut = np.array([0.0, np.nan, 1.0, 2.0], dtype=np.float32)
    geno = np.empty((n_snps, n_samp), dtype=np.float32)
    for b in range(4):
        idx = np.arange(b, n_samp, 4)
        geno[:, idx] = lut[(raw[:, :len(idx)] >> (2 * b)) & 0x03]
    fam_ids = fam["IID"].astype(str).tolist()
    geno = geno[:, [fam_ids.index(s) for s in target_samples]]
    if np.isnan(geno).any():
        gm = np.nanmean(geno, axis=1, keepdims=True)
        geno = np.where(np.isnan(geno), gm, geno)
    return geno

G_snp_pruned = read_plink_bed("results/00_phase0_audit/snp_96_chr1_23_pruned", samples_96)
bim_ch = pd.read_csv("results/00_phase0_audit/snp_96_chr1_23_pruned.bim", sep="\t", header=None, usecols=[0])[0].astype(str).values
snp_ch_idx = {str(ch): np.where(bim_ch == str(ch))[0] for ch in range(1, 24)}

pc_rows = []
for tr in CORE_8:
    ys = ph96[tr].dropna()
    obs_ids = ys.index.astype(str).tolist()
    obs_idx = np.array([samples_96.index(s) for s in obs_ids], dtype=int)
    y = ys.values.astype(float)
    row_out = {"Trait": tr, "N": len(obs_ids)}
    for npc in [3, 5]:
        X_pc = np.column_stack([np.ones(len(obs_ids)), pcs96_5.loc[obs_ids, [f"PC{k}" for k in range(1, npc+1)]].values])
        # Pruned SNP LOCO lambda
        p_snp_all = np.ones(G_snp_pruned.shape[0], dtype=float)
        for ch in range(1, 24):
            idx_c = snp_ch_idx[str(ch)]
            P_res, y_rot, rss0, df = get_gls_projection(y, X_pc, K96[str(ch)].loc[obs_ids, obs_ids].values)
            G_rot = G_snp_pruned[idx_c][:, obs_idx] @ P_res.T
            gtg = np.sum(G_rot * G_rot, axis=1)
            gty = G_rot @ y_rot
            valid = gtg > 1e-8
            rss1 = np.where(valid, np.maximum(rss0 - (gty * gty) / np.where(valid, gtg, 1.0), 1e-12), rss0)
            p_snp_all[idx_c] = f_dist.sf(np.maximum(np.where(valid, ((rss0 - rss1) / (rss1 / df)), 0.0), 0.0), 1, df)
        row_out[f"SNP_Lam_PC{npc}"] = round(lambda_gc(p_snp_all), 3)

        # STR LOCO lambda (Cge5)
        p_str_all = []
        for gk, idx_all in gkey_groups.items():
            P_res, y_rot, rss0, df = get_gls_projection(y, X_pc, K96[gk].loc[obs_ids, obs_ids].values)
            G_sub = G_str_raw[idx_all][:, obs_idx]
            rm = np.nanmean(G_sub, axis=1, keepdims=True)
            G_rot = np.where(np.isnan(G_sub), rm, G_sub) @ P_res.T
            gtg = np.sum(G_rot * G_rot, axis=1)
            gty = G_rot @ y_rot
            valid = gtg > 1e-10
            rss1 = np.where(valid, np.maximum(rss0 - (gty * gty) / np.where(valid, gtg, 1.0), 1e-12), rss0)
            p_str_all.append(f_dist.sf(np.maximum(np.where(valid, ((rss0 - rss1) / (rss1 / df)), 0.0), 0.0), 1, df))
        row_out[f"STR_Lam_PC{npc}"] = round(lambda_gc(np.concatenate(p_str_all)), 3)
    pc_rows.append(row_out)

pc_df = pd.DataFrame(pc_rows)
pc_df.to_csv(os.path.join(OUT_DIR, "R3_PC3_vs_PC5_Lambda_Sensitivity.csv"), index=False)
print(pc_df.to_string(index=False), flush=True)

# ---------------------------------------------------------
# 4. Genome-Wide Max R2 Scan for Clean Tier-1 STRs vs All 12.68M SNPs (Trans/Other-Contig Check)
# ---------------------------------------------------------
print(f"\n=== [4] Genome-Wide Max R2 Scan for {len(uniq_clean_loci)} Clean Tier-1 STRs vs 12.68M SNPs ===", flush=True)
loc_to_row = pd.Series(str_info.index.values, index=str_info["LocusID"]).to_dict()
t1_indices = [loc_to_row[l] for l in uniq_clean_loci]
t1_chroms  = [str(str_info.loc[i, "CHROM"]) for i in t1_indices]
G_t1_raw   = G_str_raw[t1_indices]  # (K, 96)
t1_means   = np.nanmean(G_t1_raw, axis=1, keepdims=True)
G_t1_imp   = np.where(np.isnan(G_t1_raw), t1_means, G_t1_raw)
G_t1_c     = G_t1_imp - np.mean(G_t1_imp, axis=1, keepdims=True)
G_t1_u     = (G_t1_c / np.linalg.norm(G_t1_c, axis=1, keepdims=True)).astype(np.float32)

K_t1 = len(uniq_clean_loci)
max_r2_same = np.zeros(K_t1, dtype=np.float64)
best_snp_same = [""] * K_t1
max_r2_other = np.zeros(K_t1, dtype=np.float64)
best_snp_other = [""] * K_t1

with gzip.open(VCF_SNP, "rt") as fh:
    for line in fh:
        if line.startswith("#CHROM"):
            vcf_samples = line.rstrip("\n").split("\t")[9:]
            break
sample_col_idx = [9 + vcf_samples.index(s) for s in samples_96]

proc = subprocess.Popen(["gzip", "-dc", VCF_SNP], stdout=subprocess.PIPE, text=True, bufsize=1024*1024)
meta_buf, g_buf = [], []
n_read = 0

def flush_gw_chunk(m_buf, g_b):
    G_s = np.asarray(g_b, dtype=np.float32)
    G_s -= np.mean(G_s, axis=1, keepdims=True)
    nrm = np.linalg.norm(G_s, axis=1, keepdims=True)
    ok = nrm[:, 0] > 1e-6
    if not np.any(ok): return
    G_su = G_s[ok] / nrm[ok]
    m_ok = [m_buf[i] for i in range(len(m_buf)) if ok[i]]
    R2 = (G_su @ G_t1_u.T) ** 2  # (n_snp, K_t1)
    ch_arr = np.array([x[0] for x in m_ok])
    for k in range(K_t1):
        same_m = (ch_arr == t1_chroms[k])
        if np.any(same_m):
            j = int(np.argmax(np.where(same_m, R2[:, k], -1.0)))
            if R2[j, k] > max_r2_same[k]:
                max_r2_same[k] = float(R2[j, k])
                best_snp_same[k] = f"{m_ok[j][0]}:{m_ok[j][1]}"
        oth_m = ~same_m
        if np.any(oth_m):
            j = int(np.argmax(np.where(oth_m, R2[:, k], -1.0)))
            if R2[j, k] > max_r2_other[k]:
                max_r2_other[k] = float(R2[j, k])
                best_snp_other[k] = f"{m_ok[j][0]}:{m_ok[j][1]}"

for line in proc.stdout:
    if line[0] == "#": continue
    p = line.rstrip("\n").split("\t")
    meta_buf.append((p[0], p[1]))
    g_buf.append([GT_MAP.get(p[i][:3], 0.0) for i in sample_col_idx])
    n_read += 1
    if len(g_buf) >= 10000:
        flush_gw_chunk(meta_buf, g_buf)
        meta_buf.clear(); g_buf.clear()
        if n_read % 4000000 == 0:
            print(f"  Genome-wide R2 scan: {n_read:,} SNPs...", flush=True)
if g_buf:
    flush_gw_chunk(meta_buf, g_buf)
proc.wait()

gw_r2_df = pd.DataFrame({
    "LocusID": uniq_clean_loci,
    "CHROM": t1_chroms,
    "Is_Scaffold": [c not in CHR_SET for c in t1_chroms],
    "Max_R2_SameContig": np.round(max_r2_same, 4),
    "Best_SNP_SameContig": best_snp_same,
    "Max_R2_OtherContig_GW": np.round(max_r2_other, 4),
    "Best_SNP_OtherContig_GW": best_snp_other,
    "Trans_Tag_Flag_R2ge05": max_r2_other >= 0.50
})
gw_r2_df.to_csv(os.path.join(OUT_DIR, "R4_Tier1_GenomeWide_MaxR2_Check.csv"), index=False)
print(gw_r2_df.to_string(index=False), flush=True)

# ---------------------------------------------------------
# 5. Read-Level QC Metrics from Raw STR VCFs (data/raw/str_vcf/*.vcf.gz)
# ---------------------------------------------------------
print("\n=== [5] Extracting Read-Level QC from Raw STR VCFs for Clean Tier-1 Loci ===", flush=True)
target_coords = {(str(str_info.loc[i, "CHROM"]), str(str_info.loc[i, "POS"])): str_info.loc[i, "LocusID"] for i in t1_indices}
target_chrom_prefixes = tuple(set(c + "\t" for c, _ in target_coords.keys()))

vcf_files = sorted(glob.glob("data/raw/str_vcf/*.vcf.gz"))
sample_to_vcf = {os.path.basename(v).replace(".vcf.gz", ""): v for v in vcf_files}
matched_vcfs = [(s, sample_to_vcf[s]) for s in samples_96 if s in sample_to_vcf]
print(f"Matched raw STR VCFs: {len(matched_vcfs)} / {len(samples_96)} samples.", flush=True)

def parse_one_vcf(args):
    samp, vpath = args
    found = {}
    with gzip.open(vpath, "rt") as fh:
        for line in fh:
            if line[0] == "#" or not line.startswith(target_chrom_prefixes):
                continue
            p = line.rstrip("\n").split("\t")
            key = (p[0], p[1])
            if key in target_coords:
                lid = target_coords[key]
                fmt = p[8].split(":")
                vals = p[9].split(":")
                d = dict(zip(fmt, vals))
                found[lid] = (d.get("GT", "."), d.get("FT", "."), d.get("DP", "."), d.get("REPLEN", "."), d.get("FREQS", "."))
    return samp, found

qc_store = {l: [] for l in uniq_clean_loci}
with ProcessPoolExecutor(max_workers=4) as ex:
    for samp, fdict in ex.map(parse_one_vcf, matched_vcfs):
        for lid, tup in fdict.items():
            qc_store[lid].append(tup)

qc_rows = []
for lid in uniq_clean_loci:
    recs = qc_store[lid]
    n_found = len(recs)
    n_pass = sum(1 for r in recs if r[1] == "PASS")
    dps = [int(r[2]) for r in recs if r[2].isdigit()]
    replens = []
    for r in recs:
        if r[3] != "." and r[1] == "PASS":
            replens.extend([x for x in r[3].split(",") if x != "."])
    # Top 4 allele lengths summary
    if replens:
        vc = pd.Series(replens).value_counts().head(4)
        al_str = "; ".join([f"{k}({v})" for k, v in vc.items()])
    else:
        al_str = ""
    # Missingness in final GWAS matrix
    miss_pct = float(np.isnan(G_str_raw[loc_to_row[lid]]).mean() * 100.0)
    qc_rows.append({
        "LocusID": lid,
        "PERIOD": int(str_info.loc[loc_to_row[lid], "PERIOD"]),
        "RU": str_info.loc[loc_to_row[lid], "RU"],
        "N_VCF_Present": n_found,
        "Pct_FT_PASS": round(n_pass / len(matched_vcfs) * 100.0, 1) if matched_vcfs else np.nan,
        "GWAS_Missing_Pct": round(miss_pct, 1),
        "Mean_DP": round(float(np.mean(dps)), 1) if dps else np.nan,
        "Median_DP": round(float(np.median(dps)), 1) if dps else np.nan,
        "Top_Allele_Lengths_PASS": al_str
    })
qc_df = pd.DataFrame(qc_rows)
qc_df.to_csv(os.path.join(OUT_DIR, "R5_Tier1_ReadLevel_STR_QC.csv"), index=False)
print(qc_df.to_string(index=False), flush=True)

# ---------------------------------------------------------
# 6. Exonic-Length TPM (6-Tissue Atlas + Mari vs. Shengeh) & Clean Tier-1 Permutation
# ---------------------------------------------------------
print("\n=== [6] Recomputing Exonic-Length TPM (6-Tissue + Mari/Shengeh) & Clean Tier-1 Permutation ===", flush=True)
mrna_to_gene = {}
exon_intervals = {}
genes_list = []

with gzip.open(GFF_PATH, "rt") as fh:
    for line in fh:
        if line.startswith("#") or not line.strip(): continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 9: continue
        ft = p[2]
        if ft == "gene":
            kv = dict(x.split("=", 1) for x in p[8].split(";") if "=" in x)
            gid = kv.get("ID", "").replace("gene:", "")
            genes_list.append((p[0], int(p[3]), int(p[4]), gid))
        elif ft in ("mRNA", "transcript"):
            kv = dict(x.split("=", 1) for x in p[8].split(";") if "=" in x)
            mid = kv.get("ID", "")
            par = kv.get("Parent", "").replace("gene:", "").split(",")[0]
            mrna_to_gene[mid] = par
            mrna_to_gene[mid.replace("transcript:", "").replace("mRNA:", "")] = par
        elif ft == "exon":
            kv = dict(x.split("=", 1) for x in p[8].split(";") if "=" in x)
            par_raw = kv.get("Parent", "").split(",")[0]
            gid = mrna_to_gene.get(par_raw, par_raw.replace("gene:", ""))
            exon_intervals.setdefault(gid, []).append((int(p[3]), int(p[4])))

def merged_len(iv_list):
    if not iv_list: return np.nan
    iv_list.sort()
    tot = 0
    cs, ce = iv_list[0]
    for s, e in iv_list[1:]:
        if s <= ce + 1:
            ce = max(ce, e)
        else:
            tot += ce - cs + 1
            cs, ce = s, e
    tot += ce - cs + 1
    return tot

exon_len_map = {gid: merged_len(ivs) for gid, ivs in exon_intervals.items()}
genes_df = pd.DataFrame(genes_list, columns=["CHROM", "Start", "End", "GeneID"])
genes_df["Exon_Length_bp"] = genes_df["GeneID"].map(exon_len_map).fillna(genes_df["End"] - genes_df["Start"] + 1)
print(f"Computed non-overlapping exonic length for {len(exon_len_map):,} / {len(genes_df):,} genes (median={genes_df['Exon_Length_bp'].median():.0f} bp).", flush=True)

# Read 6-tissue ODS sheet 'All'
ns = {"table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0", "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0"}
with zipfile.ZipFile("data/raw/Count_All_Tissue.ods", "r") as z:
    root = ET.fromstring(z.read("content.xml"))
all_sh = [sh for sh in root.findall(".//table:table", ns) if sh.attrib.get(f"{{{ns['table']}}}name") == "All"][0]
rows = []
for row in all_sh.findall("table:table-row", ns):
    vals = []
    for cell in row.findall("table:table-cell", ns):
        rep = int(cell.attrib.get(f"{{{ns['table']}}}number-columns-repeated", "1"))
        ps = ["".join(p.itertext()) for p in cell.findall("text:p", ns)]
        v = " ".join(ps).strip() if ps else ""
        if rep > 20 and v == "": break
        vals.extend([v] * rep)
    if len(vals) >= 7 and vals[0] != "":
        rows.append(vals[:7])
c6 = pd.DataFrame(rows[1:], columns=rows[0])
tissues = ["Fruit", "Flower", "Leaf", "Stem", "Meristem", "Root"]
c6["Gene_ID"] = c6["Gene_ID"].astype(str).str.strip()
ex_len_lookup = dict(zip(genes_df["GeneID"], genes_df["Exon_Length_bp"]))
c6["Exon_kb"] = c6["Gene_ID"].map(ex_len_lookup).fillna(1000.0) / 1000.0
tpm6 = pd.DataFrame({"Gene_ID": c6["Gene_ID"]})
for t in tissues:
    rpk = pd.to_numeric(c6[t], errors="coerce").fillna(0.0).values / c6["Exon_kb"].values
    tpm6[t] = rpk / np.sum(rpk) * 1e6
tpm6.to_csv(os.path.join(OUT_DIR, "R6_01_Farga_OE9_6Tissue_Exonic_TPM.csv.gz"), index=False, compression="gzip")
fruit_tpm_ex = dict(zip(tpm6["Gene_ID"], tpm6["Fruit"]))

# Read Mari vs. Shengeh RNA-seq counts (Sheet2) & compute Exonic TPM + log2FC
ms_raw = pd.read_excel(MARI_SHENGEH_XLSX, sheet_name="Sheet2")
ms_raw.columns = ["Gene_ID", "Mari_Count", "Shengeh_Count"]
ms_raw["Gene_ID"] = ms_raw["Gene_ID"].astype(str).str.strip()
ms_raw["Exon_kb"] = ms_raw["Gene_ID"].map(ex_len_lookup).fillna(1000.0) / 1000.0
for col, outc in [("Mari_Count", "Mari_TPM"), ("Shengeh_Count", "Shengeh_TPM")]:
    rpk = pd.to_numeric(ms_raw[col], errors="coerce").fillna(0.0).values / ms_raw["Exon_kb"].values
    ms_raw[outc] = rpk / np.sum(rpk) * 1e6
ms_raw["log2FC_Mari_vs_Shengeh"] = np.log2((ms_raw["Mari_TPM"] + 1.0) / (ms_raw["Shengeh_TPM"] + 1.0))
ms_raw.to_csv(os.path.join(OUT_DIR, "R6_02_Mari_vs_Shengeh_Exonic_TPM.csv.gz"), index=False, compression="gzip")
ms_map = ms_raw.set_index("Gene_ID")[["Mari_TPM", "Shengeh_TPM", "log2FC_Mari_vs_Shengeh"]]

# Map clean Tier-1 ±50kb genes & report updated Exonic TPM + Mari/Shengeh log2FC
old_win = pd.read_csv("results/06_phase6_functional/P6_04_Tier1_78_Window50kb_Genes_Full_Annotation.csv")
clean_win = old_win[old_win["LocusID"].isin(set(uniq_clean_loci))].copy()
clean_win["Fruit_Exonic_TPM"] = clean_win["GeneID"].map(fruit_tpm_ex).round(2)
clean_win["Mari_Exonic_TPM"] = clean_win["GeneID"].map(ms_map["Mari_TPM"]).round(2)
clean_win["Shengeh_Exonic_TPM"] = clean_win["GeneID"].map(ms_map["Shengeh_TPM"]).round(2)
clean_win["log2FC_Mari_vs_Shengeh"] = clean_win["GeneID"].map(ms_map["log2FC_Mari_vs_Shengeh"]).round(3)
clean_win.to_csv(os.path.join(OUT_DIR, "R6_03_Clean_Tier1_Window50kb_Genes_ExonicTPM_MariShengeh.csv"), index=False)

print("\nTop Clean Tier-1 Candidate Genes (Exonic TPM & Mari vs Shengeh RNA-seq):")
top_c = clean_win.sort_values("Fruit_Exonic_TPM", ascending=False).head(15)
print(top_c[["LocusID", "Traits", "GeneID", "Dist_bp", "Fruit_Exonic_TPM", "Mari_Exonic_TPM", "Shengeh_Exonic_TPM", "log2FC_Mari_vs_Shengeh"]].to_string(index=False), flush=True)

print("\nClean Tier-1 Genes with |log2FC(Mari/Shengeh)| >= 1.0 and max(Mari,Shengeh) >= 5 TPM:")
de_like = clean_win[(clean_win["log2FC_Mari_vs_Shengeh"].abs() >= 1.0) & (clean_win[["Mari_Exonic_TPM", "Shengeh_Exonic_TPM"]].max(axis=1) >= 5.0)].sort_values("log2FC_Mari_vs_Shengeh", key=abs, ascending=False)
print(de_like[["LocusID", "Traits", "GeneID", "Dist_bp", "Fruit_Exonic_TPM", "Mari_Exonic_TPM", "Shengeh_Exonic_TPM", "log2FC_Mari_vs_Shengeh", "Full_Annotation"]].to_string(index=False), flush=True)

# Re-run 1,000x Stratified Permutation Test on Clean Tier-1 (Exonic Fruit TPM)
genes_by_ch = {}
for ch, grp in genes_df.groupby("CHROM"):
    g = grp.sort_values("Start").reset_index(drop=True)
    genes_by_ch[str(ch)] = (g["Start"].values, g["End"].values, g["GeneID"].values)

str_sub = str_info[keep_96_mask].reset_index(drop=True)
n_dist = np.full(len(str_sub), 1_000_000, dtype=np.int64)
w50 = [[] for _ in range(len(str_sub))]
for ch, grp in str_sub.groupby("CHROM"):
    if str(ch) not in genes_by_ch: continue
    st, en, gids = genes_by_ch[str(ch)]
    idxs, poss = grp.index.values, grp["POS"].values
    ins = np.searchsorted(st, poss)
    for k, (ri, p) in enumerate(zip(idxs, poss)):
        lo_n, hi_n = max(0, ins[k]-15), min(len(st), ins[k]+5)
        d = np.where((p >= st[lo_n:hi_n]) & (p <= en[lo_n:hi_n]), 0, np.minimum(np.abs(p - st[lo_n:hi_n]), np.abs(p - en[lo_n:hi_n])))
        n_dist[ri] = int(np.min(d))
        lo_w, hi_w = np.searchsorted(st, p - 150000, "left"), np.searchsorted(st, p + 50000, "right")
        ov = (st[lo_w:hi_w] <= p + 50000) & (en[lo_w:hi_w] >= p - 50000)
        if np.any(ov): w50[ri] = gids[lo_w:hi_w][ov].tolist()

str_sub["Stratum"] = np.where(str_sub["PERIOD"] == 1, "Homo", "NonHomo") + "_" + pd.cut(n_dist, bins=[-1, 0, 5000, 20000, 50000, 10_000_000], labels=["Genic", "0-5kb", "5-20kb", "20-50kb", ">50kb"]).astype(str)
sub_lookup = pd.Series(str_sub.index.values, index=str_sub["LocusID"]).to_dict()
pools = {s: grp.index.values for s, grp in str_sub.groupby("Stratum")}
clean_idx = [sub_lookup[l] for l in uniq_clean_loci if l in sub_lookup]

def med_fruit(indices):
    gs = set()
    for i in indices: gs.update(w50[i])
    vals = [fruit_tpm_ex[g] for g in gs if g in fruit_tpm_ex]
    return float(np.median(vals)) if vals else np.nan, len(vals)

obs_m, obs_ng = med_fruit(clean_idx)
st_cnt = str_sub.loc[clean_idx, "Stratum"].value_counts().to_dict()
rng = np.random.default_rng(2026)
pm = np.array([med_fruit([x for st, c in st_cnt.items() for x in rng.choice(pools[st], c, replace=False)])[0] for _ in range(1000)])
emp_p = (1 + int(np.sum(pm >= obs_m))) / 1001.0
print(f"\nClean Tier-1 ({len(clean_idx)} loci, {obs_ng} genes in ±50kb) Exonic Fruit TPM Permutation:")
print(f"  Obs Median = {obs_m:.2f} TPM | Null Median = {np.nanmedian(pm):.2f} TPM | Emp P = {emp_p:.4f}")
print("\n=== ALL PEER-REVIEW REVISIONS COMPLETE ===", flush=True)
