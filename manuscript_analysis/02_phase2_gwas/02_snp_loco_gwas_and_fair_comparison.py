#!/usr/bin/env python3
import os
import subprocess
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, f as f_dist

OUT_DIR = "results/02_phase2_gwas"
BCFTOOLS = "/cfs/earth/scratch/xpkk/tools/bin/bcftools"
VCF_96 = "data/processed/snp/olive_96_imputed_maf05.vcf.gz"
MEFF = 6.06
FDR_DISC = 0.05 / MEFF

CORE_8 = ["C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "SFA", "MUFA", "lnOL"]
TRAITS_24 = [t for c in CORE_8 for t in (c, f"{c}_DAF150", f"{c}_DAF180")]
CHR_SET = set(str(i) for i in range(1, 24))

ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()

# Verify VCF sample order directly via gzip (no bcftools/libgsl dependency)
import gzip
vcf_samples = None
with gzip.open(VCF_96, "rt") as _fh:
    for _line in _fh:
        if _line.startswith("#CHROM"):
            vcf_samples = _line.rstrip("\n").split("\t")[9:]
            break
sample_col_idx = [9 + vcf_samples.index(s) for s in samples_96]
print(f"=== Loaded {len(samples_96)} matched samples from VCF ({len(vcf_samples)} total) ===", flush=True)

# Load 23-Chr LOCO kinship matrices & PCs
K_dict = {"scaf": pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0)}
for ch in range(1, 24):
    K_dict[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_96/K_LOCO_chr{ch}.csv", index_col=0)
pcs96 = pd.read_csv("results/00_phase0_audit/loco_96/PCs_23chr.csv").set_index("IID")

def fit_reml_transform(y, X, K):
    n, p = len(y), X.shape[1]
    eigvals, U = np.linalg.eigh(K)
    eigvals = np.maximum(eigvals, 0.0)
    Ut_y, Ut_X = U.T @ y, U.T @ X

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
        return 0.5 * (float(np.sum(np.log(eigvals + d))) + logdet_XtWX + (n - p) * np.log(rss))

    res = minimize_scalar(neg_reml, bounds=(-12, 12), method="bounded")
    delta = float(np.exp(res.x))
    V_is = (U * (1.0 / np.sqrt(eigvals + delta))[None, :]) @ U.T
    y_t = V_is @ y
    X_t = V_is @ X
    Q, _ = np.linalg.qr(X_t)
    y_res = y_t - Q @ (Q.T @ y_t)
    yty = float(y_res @ y_res)
    # Projection matrix P_mat = (I - Q Q^T) V^{-1/2}
    P_mat = V_is - Q @ (Q.T @ V_is)
    return P_mat, y_res, yty, n - p - 1, delta

# Precompute (P_mat, y_res, yty, df) per LOCO group and trait
print("=== Precomputing LOCO GLS Projections for 24 Traits ===", flush=True)
trait_obs = {}
for tr in TRAITS_24:
    ys = ph96[tr].dropna()
    obs_ids = ys.index.tolist()
    obs_idx = np.array([samples_96.index(s) for s in obs_ids], dtype=int)
    X = np.column_stack([np.ones(len(obs_ids)), pcs96.loc[obs_ids, ["PC1", "PC2", "PC3"]].values])
    trait_obs[tr] = (obs_ids, obs_idx, ys.values.astype(float), X)

# Group traits by identical observation mask to accelerate matrix multiplication
obs_groups = {}
for tr in TRAITS_24:
    key = tuple(trait_obs[tr][1].tolist())
    obs_groups.setdefault(key, []).append(tr)
print(f"Unique trait missingness patterns: {len(obs_groups)} (sizes: {[len(v) for v in obs_groups.values()]})", flush=True)

loco_proj = {}
for gkey in [str(i) for i in range(1, 24)] + ["scaf"]:
    loco_proj[gkey] = {}
    for tr in TRAITS_24:
        obs_ids, obs_idx, y, X = trait_obs[tr]
        K_sub = K_dict[gkey].loc[obs_ids, obs_ids].values.astype(float)
        loco_proj[gkey][tr] = fit_reml_transform(y, X, K_sub)

# ---------------------------------------------------------
# 1. Stream 12.68M SNPs via bcftools query & Run LOCO EMMAX
# ---------------------------------------------------------
print("\n=== [1] Streaming 12.68M SNPs for Matched LOCO-GWAS across 24 Traits ===", flush=True)
# Track exact m_tested, histogram of chi2 (for exact lambda_GC), and all P < 1e-4 hits (exact BH-FDR)
m_tested = {tr: 0 for tr in TRAITS_24}
# Count how many SNPs have chi2 > median(chi2_1) or use fine bins for median chi2
chi2_bins = np.linspace(0.0, 5.0, 5001)
chi2_hist = {tr: np.zeros(len(chi2_bins), dtype=np.int64) for tr in TRAITS_24}
hits_list = {tr: [] for tr in TRAITS_24}

# Fast GT parser lookup table
GT_MAP = {"0|0": 0.0, "0/0": 0.0, "0|1": 1.0, "1|0": 1.0, "0/1": 1.0, "1/0": 1.0, "1|1": 2.0, "1/1": 2.0}

def process_chunk(gkey, meta_rows, G_chunk):
    # G_chunk: (M, 96) float32
    M = G_chunk.shape[0]
    chrom_arr = [r[0] for r in meta_rows]
    pos_arr = [r[1] for r in meta_rows]
    for tr in TRAITS_24:
        _, obs_idx, _, _ = trait_obs[tr]
        P_mat, y_res, yty, df_res, _ = loco_proj[gkey][tr]
        G_sub = G_chunk[:, obs_idx]  # (M, n_obs)
        G_res = G_sub @ P_mat.T
        gtg = np.sum(G_res * G_res, axis=1)
        valid = gtg > 1e-8
        n_v = int(np.sum(valid))
        if n_v == 0:
            continue
        m_tested[tr] += n_v
        gty = G_res[valid] @ y_res
        b_v = gty / gtg[valid]
        rss_v = np.maximum(yty - (gty * gty) / gtg[valid], 1e-12)
        se_v = np.sqrt((rss_v / df_res) / gtg[valid])
        f_v = (b_v / se_v) ** 2
        p_v = f_dist.sf(f_v, 1, df_res)

        # Update chi2 histogram for lambda_GC (use chi2_1 equivalent from p_v or f_v directly; for df~91, chi2.isf(p) ~ f)
        bin_idx = np.clip((f_v * 1000.0).astype(np.int64), 0, len(chi2_bins) - 1)
        np.add.at(chi2_hist[tr], bin_idx, 1)

        # Keep all P < 1e-4 (guarantees exact BH-FDR for q < 0.05)
        keep = np.where(p_v < 1e-4)[0]
        if len(keep) > 0:
            v_indices = np.where(valid)[0][keep]
            r2_v = np.clip((gty[keep] * gty[keep]) / (gtg[valid][keep] * yty), 0.0, 1.0)
            for k_i, orig_i in enumerate(v_indices):
                hits_list[tr].append((
                    chrom_arr[orig_i], pos_arr[orig_i],
                    float(b_v[keep[k_i]]), float(se_v[keep[k_i]]),
                    float(p_v[keep[k_i]]), float(r2_v[k_i])
                ))

CHUNK_SIZE = 20000
cmd = ["gzip", "-dc", VCF_96]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1024*1024)

cur_gkey = None
meta_buf = []
g_buf = []
total_parsed = 0

for line in proc.stdout:
    if line[0] == "#":
        continue
    parts = line.rstrip("\n").split("\t")
    ch = parts[0]
    pos = int(parts[1])
    gkey = ch if ch in CHR_SET else "scaf"
    if cur_gkey is not None and gkey != cur_gkey and len(g_buf) > 0:
        process_chunk(cur_gkey, meta_buf, np.asarray(g_buf, dtype=np.float32))
        meta_buf.clear()
        g_buf.clear()
    cur_gkey = gkey
    row = [GT_MAP.get(parts[i][:3], 0.0) for i in sample_col_idx]
    meta_buf.append((ch, pos))
    g_buf.append(row)
    total_parsed += 1
    if len(g_buf) >= CHUNK_SIZE:
        process_chunk(cur_gkey, meta_buf, np.asarray(g_buf, dtype=np.float32))
        meta_buf.clear()
        g_buf.clear()
        if total_parsed % 2000000 == 0:
            print(f"  Processed {total_parsed:,} SNPs...", flush=True)

if len(g_buf) > 0:
    process_chunk(cur_gkey, meta_buf, np.asarray(g_buf, dtype=np.float32))
proc.wait()
print(f"Finished streaming {total_parsed:,} SNPs.", flush=True)

# Compute exact BH-FDR, Study-Wide hits & lambda_GC per trait
snp_sum_rows = []
snp_sig_frames = []
for tr in TRAITS_24:
    m_t = m_tested[tr]
    # Median F-stat -> exact lambda_GC
    cdf = np.cumsum(chi2_hist[tr])
    med_bin = int(np.searchsorted(cdf, m_t / 2.0))
    med_f = med_bin / 1000.0
    df_res = trait_obs[tr][2].shape[0] - 5
    med_p = float(f_dist.sf(med_f, 1, df_res))
    lam_gc = float(chi2.isf(max(med_p, 1e-300), df=1) / chi2.ppf(0.5, df=1))

    p_sw = 0.05 / (m_t * MEFF)
    p_bonf = 0.05 / m_t
    df_h = pd.DataFrame(hits_list[tr], columns=["CHROM", "POS", "BETA", "SE", "P", "PVE_R2"])
    if len(df_h) > 0:
        df_h = df_h.sort_values("P").reset_index(drop=True)
        ranks = np.arange(1, len(df_h) + 1, dtype=float)
        # Exact BH-FDR using total m_t
        q_vals = np.minimum.accumulate((df_h["P"].values * m_t / ranks)[::-1])[::-1]
        df_h["FDR"] = np.clip(q_vals, 0.0, 1.0)
        df_h["Pass_FDR_Meff"] = df_h["FDR"] < FDR_DISC
        df_h["Pass_SW"] = df_h["P"] < p_sw
        df_h["Pass_Bonf"] = df_h["P"] < p_bonf
        df_h["Is_Chr"] = df_h["CHROM"].astype(str).isin(CHR_SET)
        df_h.insert(0, "Trait", tr)

        n_fdr05 = int((df_h["FDR"] < 0.05).sum())
        n_fdr_meff = int(df_h["Pass_FDR_Meff"].sum())
        n_sw = int(df_h["Pass_SW"].sum())
        n_bonf = int(df_h["Pass_Bonf"].sum())

        sig_keep = df_h[(df_h["FDR"] < 0.05) | (df_h["P"] < 1e-6)].copy()
        if len(sig_keep) > 0:
            snp_sig_frames.append(sig_keep)
    else:
        n_fdr05 = n_fdr_meff = n_sw = n_bonf = 0

    snp_sum_rows.append({
        "Trait": tr, "N_obs": len(trait_obs[tr][0]), "m_SNPs": m_t,
        "Lambda_GC": round(lam_gc, 3),
        "SNP_FDR05": n_fdr05, "SNP_FDR_Meff": n_fdr_meff,
        "SNP_Bonf": n_bonf, "SNP_StudyWide": n_sw
    })
    print(f"  [SNP - {tr:14s}] lam={lam_gc:.3f} | FDR<.05={n_fdr05:4d}, FDR/Meff={n_fdr_meff:4d}, Bonf={n_bonf:3d}, SW={n_sw:3d}", flush=True)

snp_sum_df = pd.DataFrame(snp_sum_rows)
snp_sum_df.to_csv(os.path.join(OUT_DIR, "P2_07_SNP_LOCO_GWAS_summary.csv"), index=False)
snp_sig_df = pd.concat(snp_sig_frames, ignore_index=True) if snp_sig_frames else pd.DataFrame()
snp_sig_df.to_csv(os.path.join(OUT_DIR, "P2_08_SNP_LOCO_hits_FDR05_and_1e6.csv.gz"), index=False, compression="gzip")

# ---------------------------------------------------------
# 2. Fair 3-Level Comparison: STR vs SNP (Identical Thresholds)
# ---------------------------------------------------------
print("\n=== [2] Fair 3-Level STR vs. SNP Comparison (Identical Thresholds) ===", flush=True)
str_hits = pd.read_csv(os.path.join(OUT_DIR, "P2_02_STR_hits_N96_LOCO.csv"), low_memory=False)
str_hits["CHROM"] = str_hits["CHROM"].astype(str)

def clump_df(df, window_bp=50000):
    if len(df) == 0:
        return pd.DataFrame()
    d = df.sort_values("P").reset_index(drop=True).copy()
    reg = np.full(len(d), -1, dtype=int)
    rid = 0
    ch = d["CHROM"].values
    po = d["POS"].values
    for i in range(len(d)):
        if reg[i] != -1:
            continue
        rid += 1
        reg[i] = rid
        m = (reg == -1) & (ch == ch[i]) & (np.abs(po - po[i]) <= window_bp)
        reg[m] = rid
    d["Region_ID"] = reg
    return d.groupby("Region_ID").agg(
        CHROM=("CHROM", "first"), Lead_POS=("POS", "first"),
        Min_P=("P", "min"), Lead_Trait=("Trait", "first"),
        N_Traits=("Trait", "nunique"), Traits=("Trait", lambda x: ",".join(sorted(set(x))))
    ).reset_index()

comp_rows = []
for tier_name, str_sub, snp_sub in [
    ("Discovery (FDR < 0.05/Meff)",
     str_hits[str_hits["Pass_FDR_Meff_All"]],
     snp_sig_df[snp_sig_df["Pass_FDR_Meff"]] if len(snp_sig_df) else pd.DataFrame()),
    ("Per-trait FDR < 0.05",
     str_hits[str_hits["FDR_All"] < 0.05],
     snp_sig_df[snp_sig_df["FDR"] < 0.05] if len(snp_sig_df) else pd.DataFrame()),
    ("Study-Wide FWER (0.05 / m*Meff)",
     str_hits[str_hits["Pass_SW_All"]],
     snp_sig_df[snp_sig_df["Pass_SW"]] if len(snp_sig_df) else pd.DataFrame()),
]:
    r_str = clump_df(str_sub, 50000)
    r_snp = clump_df(snp_sub, 50000)
    n_str_reg, n_snp_reg = len(r_str), len(r_snp)
    overlap_str = 0
    for _, rs in r_str.iterrows():
        if len(r_snp) > 0:
            hit = r_snp[(r_snp["CHROM"] == rs["CHROM"]) & (np.abs(r_snp["Lead_POS"] - rs["Lead_POS"]) <= 50000)]
            if len(hit) > 0:
                overlap_str += 1
    comp_rows.append({
        "Threshold_Tier": tier_name,
        "STR_Associations": len(str_sub), "STR_Regions_50kb": n_str_reg,
        "SNP_Associations": len(snp_sub), "SNP_Regions_50kb": n_snp_reg,
        "STR_Regions_Overlapping_SNP_50kb": overlap_str,
        "STR_Exclusive_Regions": n_str_reg - overlap_str,
        "STR_Exclusive_Pct": round((n_str_reg - overlap_str) / n_str_reg * 100, 1) if n_str_reg > 0 else np.nan
    })

comp_df = pd.DataFrame(comp_rows)
comp_df.to_csv(os.path.join(OUT_DIR, "P2_09_Fair_STR_vs_SNP_Region_Comparison.csv"), index=False)
print(comp_df.to_string(index=False), flush=True)

# ---------------------------------------------------------
# 3. Complementary STR Models: Quadratic Dosage & Omnibus (n>=5) + Best Fig3C Locus
# ---------------------------------------------------------
print("\n=== [3] Complementary STR Models (Quadratic & Omnibus n>=5) on Tier-1 Loci ===", flush=True)
str_mat = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0)
gate_df = pd.read_csv(os.path.join(OUT_DIR, "P2_05_Phase0_Gate_Strict_STR_Table.csv"))
tier1 = gate_df[gate_df["Strict_Tier1_Meff_Both"]].sort_values("P").copy()

comp_mod_rows = []
for _, row in tier1.iterrows():
    tr, loc, ch = row["Trait"], row["LocusID"], str(row["CHROM"])
    gkey = ch if ch in CHR_SET else "scaf"
    obs_ids, _, y, X = trait_obs[tr]
    K_sub = K_dict[gkey].loc[obs_ids, obs_ids].values.astype(float)
    _, _, _, _, delta = loco_proj[gkey][tr]

    g_raw = pd.to_numeric(str_mat.loc[loc, obs_ids], errors="coerce").values
    ok = ~np.isnan(g_raw)
    g = g_raw[ok]
    y_o = y[ok]
    X_o = X[ok]
    V = K_sub[np.ix_(ok, ok)] + delta * np.eye(int(np.sum(ok)))
    L = np.linalg.cholesky(V)
    Vi = np.linalg.inv(L)
    yt = Vi @ y_o
    Xt = Vi @ X_o

    # Linear model
    g_c = g - np.mean(g)
    X_lin = np.column_stack([Xt, Vi @ g_c])
    b_lin, *_ = np.linalg.lstsq(X_lin, yt, rcond=None)
    rss_lin = float(np.sum((yt - X_lin @ b_lin) ** 2))
    # Null model (covariates only)
    b_null, *_ = np.linalg.lstsq(Xt, yt, rcond=None)
    rss_null = float(np.sum((yt - Xt @ b_null) ** 2))
    pve_lin = (rss_null - rss_lin) / rss_null

    # Quadratic model (g + g^2)
    X_quad = np.column_stack([X_lin, Vi @ (g_c ** 2)])
    b_quad, *_ = np.linalg.lstsq(X_quad, yt, rcond=None)
    rss_quad = float(np.sum((yt - X_quad @ b_quad) ** 2))
    df_quad = len(yt) - X_quad.shape[1]
    f_quad = ((rss_lin - rss_quad) / 1.0) / (rss_quad / df_quad) if rss_quad > 0 else 0.0
    p_quad = float(f_dist.sf(max(f_quad, 0.0), 1, df_quad))

    # Omnibus model on rounded dosage classes with n >= 5 (rare pooled into 'Other' if n>=5 else dropped)
    g_rd = np.round(g, 2)
    vals, cnts = np.unique(g_rd, return_counts=True)
    n_ge5 = int(np.sum(cnts >= 5))
    major_vals = set(vals[cnts >= 5])
    labels = np.array([str(v) if v in major_vals else "OTHER" for v in g_rd])
    if np.sum(labels == "OTHER") < 5:
        keep_om = labels != "OTHER"
    else:
        keep_om = np.ones(len(labels), dtype=bool)
    labs_k = labels[keep_om]
    uniq_k = np.unique(labs_k)
    if len(uniq_k) >= 2:
        D = pd.get_dummies(labs_k, drop_first=True, dtype=float).values
        V_om = K_sub[np.ix_(ok, ok)][np.ix_(keep_om, keep_om)] + delta * np.eye(int(np.sum(keep_om)))
        Vi_om = np.linalg.inv(np.linalg.cholesky(V_om))
        yt_om = Vi_om @ y_o[keep_om]
        Xt_om = Vi_om @ X_o[keep_om]
        X_full_om = np.column_stack([Xt_om, Vi_om @ D])
        b0, *_ = np.linalg.lstsq(Xt_om, yt_om, rcond=None)
        b1, *_ = np.linalg.lstsq(X_full_om, yt_om, rcond=None)
        rss0 = float(np.sum((yt_om - Xt_om @ b0) ** 2))
        rss1 = float(np.sum((yt_om - X_full_om @ b1) ** 2))
        df1 = D.shape[1]
        df2 = len(yt_om) - X_full_om.shape[1]
        f_om = ((rss0 - rss1) / df1) / (rss1 / df2) if (rss1 > 0 and df2 > 0) else 0.0
        p_om = float(f_dist.sf(max(f_om, 0.0), df1, df2))
    else:
        p_om, df1 = np.nan, 0

    comp_mod_rows.append({
        "Trait": tr, "LocusID": loc, "PERIOD": int(row["PERIOD"]),
        "Is_Chr": bool(row["Is_Chr"]), "P_Linear": row["P"],
        "PVE_Linear_Pct": round(pve_lin * 100, 1),
        "P_Quadratic_Add": p_quad,
        "N_Classes_ge5": n_ge5, "Omnibus_df": df1, "P_Omnibus": p_om
    })

cm_df = pd.DataFrame(comp_mod_rows)
cm_df.to_csv(os.path.join(OUT_DIR, "P2_10_Tier1_STR_Quadratic_and_Omnibus.csv"), index=False)
print(cm_df.to_string(index=False), flush=True)
print("\n=== Phase 2B Complete ===", flush=True)
