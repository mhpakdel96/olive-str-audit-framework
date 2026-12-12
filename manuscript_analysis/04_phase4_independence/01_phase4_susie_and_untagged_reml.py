#!/usr/bin/env python3
import os
import gzip
import subprocess
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2, f as f_dist

OUT_DIR = "results/04_phase4_independence"
os.makedirs(OUT_DIR, exist_ok=True)

VCF_96 = "data/processed/snp/olive_96_imputed_maf05.vcf.gz"
MEFF = 6.06
CORE_8 = ["C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "SFA", "MUFA", "lnOL"]
TRAITS_24 = [t for c in CORE_8 for t in (c, f"{c}_DAF150", f"{c}_DAF180")]
CHR_SET = set(str(i) for i in range(1, 24))
GT_MAP = {"0|0": 0.0, "0/0": 0.0, "0|1": 1.0, "1|0": 1.0, "0/1": 1.0, "1/0": 1.0, "1|1": 2.0, "1/1": 2.0}

# ---------------------------------------------------------
# 0. Load Metadata, Phenotypes, STR Matrix, Contig Lengths & LOCO K
# ---------------------------------------------------------
print("=== [0] Loading Data for Phase 4 ===", flush=True)
ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()
N96 = len(samples_96)

fai = pd.read_csv("data/raw/reference/Farga_OE9_genome.fasta.fai", sep="\t", header=None,
                  names=["Name", "Length", "Offset", "LineBases", "LineWidth"])
contig_len = dict(zip(fai["Name"].astype(str), fai["Length"].astype(int)))

str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_info["CHROM"] = str_info["CHROM"].astype(str)
str_info["POS"] = str_info["POS"].astype(int)

str_mat_df = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0)
str_mat_df = str_mat_df.loc[str_info["LocusID"], samples_96]
G_str_raw = str_mat_df.apply(pd.to_numeric, errors="coerce").values.astype(np.float32)

# Standardize STRs (mean-imputed) for fast cis-LD calculation
str_means = np.nanmean(G_str_raw, axis=1)
G_str_imp = np.where(np.isnan(G_str_raw), str_means[:, None], G_str_raw)
G_str_c = G_str_imp - np.mean(G_str_imp, axis=1, keepdims=True)
str_norms = np.linalg.norm(G_str_c, axis=1, keepdims=True)
G_str_unit = np.where(str_norms > 1e-8, G_str_c / np.where(str_norms > 1e-8, str_norms, 1.0), 0.0).astype(np.float32)

# Group STR indices by contig
str_by_contig = {}
for ch, grp in str_info.groupby("CHROM"):
    idx = grp.index.values
    pos = grp["POS"].values
    order = np.argsort(pos)
    str_by_contig[ch] = (idx[order], pos[order])

# Target Tier-1 loci (19 trait-locus pairs)
gate = pd.read_csv("results/02_phase2_gwas/P2_05_Phase0_Gate_Strict_STR_Table.csv")
tier1 = gate[gate["Strict_Tier1_Meff_Both"]].sort_values("P").reset_index(drop=True)
tier1["CHROM"] = tier1["CHROM"].astype(str)
tier1["POS"] = tier1["POS"].astype(int)

# Unique locus windows (±250 kb)
uniq_loci = tier1[["LocusID", "CHROM", "POS"]].drop_duplicates().reset_index(drop=True)
win_by_contig = {}
win_snps_meta = {loc: [] for loc in uniq_loci["LocusID"]}
win_snps_geno = {loc: [] for loc in uniq_loci["LocusID"]}
for _, r in uniq_loci.iterrows():
    ch, pos, loc = r["CHROM"], int(r["POS"]), r["LocusID"]
    s_bp = max(1, pos - 250000)
    e_bp = min(contig_len.get(ch, pos + 250000), pos + 250000)
    win_by_contig.setdefault(ch, []).append((loc, s_bp, e_bp))

# Read VCF sample mapping
with gzip.open(VCF_96, "rt") as fh:
    for line in fh:
        if line.startswith("#CHROM"):
            vcf_samples = line.rstrip("\n").split("\t")[9:]
            break
sample_col_idx = [9 + vcf_samples.index(s) for s in samples_96]

# ---------------------------------------------------------
# 1. Single-Pass VCF Stream: Extract ±250kb Window SNPs & Max Cis-R2 (±50kb) for All 145,836 STRs
# ---------------------------------------------------------
print("=== [1] Single-Pass VCF Stream (12.68M SNPs): Window Extraction + Genome-Wide STR Cis-LD (±50kb) ===", flush=True)
max_cis_r2 = np.zeros(len(str_info), dtype=np.float32)

def flush_ld_chunk(ch, pos_list, g_list):
    if ch not in str_by_contig or len(pos_list) == 0:
        return
    str_idx_all, str_pos_all = str_by_contig[ch]
    p_min = pos_list[0] - 50000
    p_max = pos_list[-1] + 50000
    lo = np.searchsorted(str_pos_all, p_min, side="left")
    hi = np.searchsorted(str_pos_all, p_max, side="right")
    if lo >= hi:
        return
    s_idx = str_idx_all[lo:hi]
    s_pos = str_pos_all[lo:hi]

    G_snp = np.asarray(g_list, dtype=np.float32)
    G_snp = G_snp - np.mean(G_snp, axis=1, keepdims=True)
    norms = np.linalg.norm(G_snp, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-6
    if not np.any(valid):
        return
    G_snp_u = G_snp[valid] / norms[valid]
    snp_pos = np.asarray(pos_list, dtype=np.int64)[valid]

    # Correlation matrix: (n_snp, n_str_sub)
    R = G_snp_u @ G_str_unit[s_idx].T
    dist_ok = np.abs(snp_pos[:, None] - s_pos[None, :]) <= 50000
    R2 = np.where(dist_ok, R * R, 0.0)
    chunk_max = np.max(R2, axis=0)
    max_cis_r2[s_idx] = np.maximum(max_cis_r2[s_idx], chunk_max)

CHUNK_SZ = 5000
proc = subprocess.Popen(["gzip", "-dc", VCF_96], stdout=subprocess.PIPE, text=True, bufsize=1024*1024)
cur_ch = None
pos_buf, g_buf = [], []
n_snps_read = 0

for line in proc.stdout:
    if line[0] == "#":
        continue
    parts = line.rstrip("\n").split("\t")
    ch = parts[0]
    pos = int(parts[1])
    has_str = ch in str_by_contig
    has_win = ch in win_by_contig
    if not has_str and not has_win:
        continue

    if cur_ch is not None and ch != cur_ch and len(g_buf) > 0:
        flush_ld_chunk(cur_ch, pos_buf, g_buf)
        pos_buf.clear()
        g_buf.clear()
    cur_ch = ch

    row = [GT_MAP.get(parts[i][:3], 0.0) for i in sample_col_idx]
    if has_win:
        for loc, s_bp, e_bp in win_by_contig[ch]:
            if s_bp <= pos <= e_bp:
                win_snps_meta[loc].append((f"{ch}:{pos}", pos))
                win_snps_geno[loc].append(row)
    if has_str:
        pos_buf.append(pos)
        g_buf.append(row)
        if len(g_buf) >= CHUNK_SZ:
            flush_ld_chunk(cur_ch, pos_buf, g_buf)
            pos_buf.clear()
            g_buf.clear()

    n_snps_read += 1
    if n_snps_read % 3000000 == 0:
        print(f"  Streamed {n_snps_read:,} SNPs...", flush=True)

if len(g_buf) > 0:
    flush_ld_chunk(cur_ch, pos_buf, g_buf)
proc.wait()
print(f"Finished single-pass VCF stream ({n_snps_read:,} relevant SNPs processed).", flush=True)

# Save genome-wide STR cis-LD table
ld_df = str_info[["LocusID", "CHROM", "POS", "PERIOD"]].copy()
ld_df["Max_Cis_SNP_R2_50kb"] = np.round(max_cis_r2, 4)
ld_df["Is_Untagged_R2lt02"] = max_cis_r2 < 0.20
ld_df.to_csv(os.path.join(OUT_DIR, "P4_00_STR_max_cis_SNP_R2_50kb.csv.gz"), index=False, compression="gzip")
print(f"STR Tagging Summary (±50kb): Total={len(ld_df):,} | Untagged (max r2 < 0.20)={ld_df['Is_Untagged_R2lt02'].sum():,} ({ld_df['Is_Untagged_R2lt02'].mean()*100:.1f}%) | Median max r2={np.median(max_cis_r2):.3f}", flush=True)

# ---------------------------------------------------------
# 2. PHASE 4A: Joint Fine-Mapping (SuSiE IBSS on GLS-Rotated Data) & Stepwise Multi-SNP Conditional
# ---------------------------------------------------------
print("\n=== [2] Phase 4A: Joint SNP+STR Fine-Mapping (SuSiE IBSS) & Stepwise Conditional ===", flush=True)
K96_dict = {"scaf": pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0)}
for ch in range(1, 24):
    K96_dict[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_96/K_LOCO_chr{ch}.csv", index_col=0)
pcs96 = pd.read_csv("results/00_phase0_audit/loco_96/PCs_23chr.csv").set_index("IID")

def get_gls_rotation(y, X, K):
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
    return V_is, delta

def ser_fit(X, r, s2, pi, d_xtx):
    # Single-Effect Regression (Wang et al. 2020) with empirical Bayes prior variance V
    xtr = X.T @ r
    betahat = xtr / d_xtx
    shat2 = s2 / d_xtx
    log_pi = np.log(np.maximum(pi, 1e-300))

    def neg_lbf_sum(log_V):
        V = np.exp(log_V)
        lbf = 0.5 * (np.log(shat2 / (V + shat2)) + (betahat ** 2) * (1.0 / shat2 - 1.0 / (V + shat2)))
        z = log_pi + lbf
        m = np.max(z)
        return -(m + np.log(np.sum(np.exp(z - m))))

    # Check V=0 (null) vs optimized V
    opt = minimize_scalar(neg_lbf_sum, bounds=(-10, 4), method="bounded")
    V_opt = float(np.exp(opt.x))
    if -opt.fun <= 0.0:
        V_opt = 0.0
        alpha = pi.copy()
        mu1 = np.zeros_like(betahat)
        mu2 = np.zeros_like(betahat)
        return alpha, mu1, mu2, V_opt

    lbf = 0.5 * (np.log(shat2 / (V_opt + shat2)) + (betahat ** 2) * (1.0 / shat2 - 1.0 / (V_opt + shat2)))
    z = log_pi + lbf
    z -= np.max(z)
    w = np.exp(z)
    alpha = w / np.sum(w)
    post_var = 1.0 / (1.0 / V_opt + 1.0 / shat2)
    mu1 = (post_var / shat2) * betahat
    mu2 = post_var + mu1 ** 2
    return alpha, mu1, mu2, V_opt

def run_susie_ibss(X, y, pi, L=5, max_iter=150, tol=1e-4, coverage=0.95, min_purity=0.5):
    n, p = X.shape
    y = y - np.mean(y)
    # Standardize columns of X
    X_std = X - np.mean(X, axis=0, keepdims=True)
    sd = np.std(X_std, axis=0, ddof=0)
    X_std = X_std / np.where(sd > 1e-8, sd, 1.0)
    d_xtx = np.sum(X_std ** 2, axis=0)

    s2 = float(np.var(y))
    alpha = np.zeros((L, p))
    mu1 = np.zeros((L, p))
    mu2 = np.zeros((L, p))
    V_l = np.zeros(L)
    Xr = np.zeros(n)

    for it in range(max_iter):
        alpha_old = alpha.copy()
        for l in range(L):
            Xr_l = X_std @ (alpha[l] * mu1[l])
            Xr -= Xr_l
            r_l = y - Xr
            a_l, m1_l, m2_l, v_l = ser_fit(X_std, r_l, s2, pi, d_xtx)
            alpha[l], mu1[l], mu2[l], V_l[l] = a_l, m1_l, m2_l, v_l
            Xr += X_std @ (alpha[l] * mu1[l])
        # Update residual variance s2
        er2 = float(np.sum((y - Xr) ** 2))
        var_term = 0.0
        for l in range(L):
            b_l = alpha[l] * mu1[l]
            xb_l = X_std @ b_l
            var_term += float(np.sum(d_xtx * alpha[l] * mu2[l]) - np.sum(xb_l ** 2))
        s2 = max((er2 + max(var_term, 0.0)) / n, 1e-6 * float(np.var(y)))
        if np.max(np.abs(alpha - alpha_old)) < tol:
            break

    # PIPs: 1 - prod_l (1 - alpha_lj)
    pip = 1.0 - np.prod(1.0 - alpha, axis=0)

    # Extract 95% Credible Sets with purity >= min_purity
    cs_list = []
    for l in range(L):
        if V_l[l] <= 1e-8:
            continue
        order = np.argsort(alpha[l])[::-1]
        csum = np.cumsum(alpha[l, order])
        k = int(np.searchsorted(csum, coverage)) + 1
        cs_idx = order[:min(k, p)]
        if len(cs_idx) == 1:
            purity = 1.0
        else:
            sub_idx = cs_idx[:min(len(cs_idx), 80)]
            C = np.abs(np.corrcoef(X_std[:, sub_idx], rowvar=False))
            purity = float(np.min(C))
        if purity >= min_purity:
            cs_list.append((cs_idx, float(csum[min(k, p) - 1]), purity))
    return pip, cs_list

def prune_collinear_snps(G_snps, r2_thresh=0.99):
    # Fast greedy collapse of nearly identical SNPs (r2 > 0.99)
    m = G_snps.shape[1]
    if m <= 1:
        return np.arange(m)
    Xc = G_snps - np.mean(G_snps, axis=0, keepdims=True)
    sd = np.std(Xc, axis=0)
    keep_var = np.where(sd > 1e-6)[0]
    if len(keep_var) <= 1:
        return keep_var
    Xu = Xc[:, keep_var] / (sd[keep_var] * np.sqrt(G_snps.shape[0]))
    kept = []
    # Process in local order (consecutive SNPs are most likely to have r2>0.99)
    kept_vecs = []
    for i in range(len(keep_var)):
        v = Xu[:, i]
        if len(kept_vecs) > 0:
            # Check against last 50 kept SNPs (sufficient for r2>0.99 collapse)
            recent = np.column_stack(kept_vecs[-50:])
            if np.max((v @ recent) ** 2) > r2_thresh:
                continue
        kept.append(keep_var[i])
        kept_vecs.append(v)
    return np.array(kept, dtype=int)

fm_rows = []
for _, row in tier1.iterrows():
    tr, loc, ch, pos = row["Trait"], row["LocusID"], row["CHROM"], int(row["POS"])
    gkey = ch if ch in CHR_SET else "scaf"
    c_len = contig_len.get(ch, pos + 250000)
    clipped = (pos - 250000 < 1) or (pos + 250000 > c_len)

    ys = ph96[tr].dropna()
    obs_ids = ys.index.tolist()
    obs_idx = np.array([samples_96.index(s) for s in obs_ids], dtype=int)
    y = ys.values.astype(float)
    X_cov = np.column_stack([np.ones(len(obs_ids)), pcs96.loc[obs_ids, ["PC1", "PC2", "PC3"]].values])
    K_sub = K96_dict[gkey].loc[obs_ids, obs_ids].values.astype(float)
    V_is, delta = get_gls_rotation(y, X_cov, K_sub)

    # Residualize covariates in GLS-rotated space: P_res = (I - Q Q^T) V^{-1/2}
    Xt = V_is @ X_cov
    Q, _ = np.linalg.qr(Xt)
    P_res = V_is - Q @ (Q.T @ V_is)
    y_rot = P_res @ y

    # Window STRs (±250kb on same contig)
    str_idx_all, str_pos_all = str_by_contig[ch]
    w_str_mask = (str_pos_all >= pos - 250000) & (str_pos_all <= pos + 250000)
    w_str_idx = str_idx_all[w_str_mask]
    w_str_ids = str_info.loc[w_str_idx, "LocusID"].values.tolist()
    G_w_str = G_str_raw[w_str_idx][:, obs_idx].T  # (n_obs, n_str)
    # Impute missing STR dosages with trait-subset column mean for joint fine-mapping
    col_m = np.nanmean(G_w_str, axis=0)
    G_w_str = np.where(np.isnan(G_w_str), col_m[None, :], G_w_str)
    # Keep polymorphic STRs
    str_keep = np.std(G_w_str, axis=0) > 1e-6
    G_w_str = G_w_str[:, str_keep]
    w_str_ids = [w_str_ids[i] for i in range(len(w_str_ids)) if str_keep[i]]
    n_str_w = len(w_str_ids)
    lead_str_col = w_str_ids.index(loc) if loc in w_str_ids else -1

    # Window SNPs (±250kb)
    n_snp_raw = len(win_snps_geno[loc])
    if n_snp_raw > 0:
        G_w_snp_raw = np.asarray(win_snps_geno[loc], dtype=np.float64)[:, obs_idx].T  # (n_obs, n_snp)
        kept_s = prune_collinear_snps(G_w_snp_raw, r2_thresh=0.99)
        G_w_snp = G_w_snp_raw[:, kept_s]
        snp_ids_w = [win_snps_meta[loc][i][0] for i in kept_s]
    else:
        G_w_snp = np.empty((len(obs_ids), 0))
        snp_ids_w = []
    n_snp_p99 = G_w_snp.shape[1]

    # Joint rotated matrix: [STRs | SNPs]
    X_joint = np.hstack([G_w_str, G_w_snp])
    X_joint_rot = P_res @ X_joint
    p_tot = X_joint_rot.shape[1]

    # Run SuSiE under Uniform & Balanced Priors
    pi_unif = np.full(p_tot, 1.0 / p_tot)
    if n_str_w > 0 and n_snp_p99 > 0:
        pi_bal = np.concatenate([np.full(n_str_w, 0.5 / n_str_w), np.full(n_snp_p99, 0.5 / n_snp_p99)])
    else:
        pi_bal = pi_unif.copy()

    pip_u, cs_u = run_susie_ibss(X_joint_rot, y_rot, pi_unif, L=5)
    pip_b, cs_b = run_susie_ibss(X_joint_rot, y_rot, pi_bal, L=5)

    sum_pip_str_u = float(np.sum(pip_u[:n_str_w]))
    sum_pip_snp_u = float(np.sum(pip_u[n_str_w:]))
    lead_pip_u = float(pip_u[lead_str_col]) if lead_str_col >= 0 else np.nan
    top_u_type = "STR" if int(np.argmax(pip_u)) < n_str_w else "SNP"
    cs_u_has_str = any(np.any(cs[0] < n_str_w) for cs in cs_u)
    cs_u_str_only = any(np.all(cs[0] < n_str_w) for cs in cs_u)

    sum_pip_str_b = float(np.sum(pip_b[:n_str_w]))
    sum_pip_snp_b = float(np.sum(pip_b[n_str_w:]))
    lead_pip_b = float(pip_b[lead_str_col]) if lead_str_col >= 0 else np.nan
    top_b_type = "STR" if int(np.argmax(pip_b)) < n_str_w else "SNP"
    cs_b_has_str = any(np.any(cs[0] < n_str_w) for cs in cs_b)

    # Complementary Forward Stepwise Multi-SNP Conditional (up to 5 SNPs with P < 0.01)
    p_cond_step = np.nan
    n_step_snps = 0
    max_r2_lead_snp = 0.0
    if lead_str_col >= 0:
        g_lead_rot = X_joint_rot[:, lead_str_col]
        if n_snp_p99 > 0:
            X_s_rot = X_joint_rot[:, n_str_w:]
            # Max r2 between lead STR and any window SNP
            r_ls = np.corrcoef(G_w_str[:, lead_str_col], G_w_snp, rowvar=False)[0, 1:]
            max_r2_lead_snp = float(np.nanmax(r_ls ** 2))
            # Stepwise SNP selection
            sel = []
            cur_y = y_rot.copy()
            for step in range(5):
                # Residualize currently selected SNPs from y_rot and candidate SNPs
                if sel:
                    Xs_sel = X_s_rot[:, sel]
                    Qs, _ = np.linalg.qr(Xs_sel)
                    y_s = y_rot - Qs @ (Qs.T @ y_rot)
                    X_cand = X_s_rot - Qs @ (Qs.T @ X_s_rot)
                else:
                    y_s = y_rot
                    X_cand = X_s_rot
                gtg = np.sum(X_cand ** 2, axis=0)
                gty = X_cand.T @ y_s
                valid_c = gtg > 1e-8
                if sel:
                    valid_c[sel] = False
                if not np.any(valid_c):
                    break
                df_c = len(y_rot) - X_cov.shape[1] - len(sel) - 1
                rss0 = float(y_s @ y_s)
                rss1 = np.maximum(rss0 - (gty[valid_c] ** 2) / gtg[valid_c], 1e-12)
                f_vals = ((rss0 - rss1) / 1.0) / (rss1 / df_c)
                best_local = int(np.argmax(f_vals))
                best_p = float(f_dist.sf(f_vals[best_local], 1, df_c))
                if best_p < 0.01:
                    sel.append(int(np.where(valid_c)[0][best_local]))
                else:
                    break
            n_step_snps = len(sel)
            # Test lead STR conditional on selected SNPs
            if sel:
                Xs_sel = X_s_rot[:, sel]
                Qs, _ = np.linalg.qr(Xs_sel)
                y_c = y_rot - Qs @ (Qs.T @ y_rot)
                g_c = g_lead_rot - Qs @ (Qs.T @ g_lead_rot)
            else:
                y_c, g_c = y_rot, g_lead_rot
            df_fin = len(y_rot) - X_cov.shape[1] - n_step_snps - 1
            gtg_f = float(g_c @ g_c)
            if gtg_f > 1e-8:
                rss0 = float(y_c @ y_c)
                rss1 = max(rss0 - (float(g_c @ y_c) ** 2) / gtg_f, 1e-12)
                f_fin = ((rss0 - rss1) / 1.0) / (rss1 / df_fin)
                p_cond_step = float(f_dist.sf(max(f_fin, 0.0), 1, df_fin))

    fm_rows.append({
        "Trait": tr, "LocusID": loc, "CHROM": ch, "PERIOD": int(row["PERIOD"]),
        "Window_Clipped": clipped, "N_Win_STR": n_str_w, "N_Win_SNP_Raw": n_snp_raw, "N_Win_SNP_Pruned99": n_snp_p99,
        "Max_R2_LeadSTR_CisSNP": round(max_r2_lead_snp, 3),
        "P_Marginal": row["P"], "N_Stepwise_SNPs": n_step_snps, "P_Cond_Stepwise": p_cond_step,
        "Unif_LeadSTR_PIP": round(lead_pip_u, 4), "Unif_SumPIP_STR": round(sum_pip_str_u, 3),
        "Unif_SumPIP_SNP": round(sum_pip_snp_u, 3), "Unif_N_CS95": len(cs_u),
        "Unif_CS_Has_STR": cs_u_has_str, "Unif_CS_STR_Only": cs_u_str_only, "Unif_TopType": top_u_type,
        "Bal_LeadSTR_PIP": round(lead_pip_b, 4), "Bal_SumPIP_STR": round(sum_pip_str_b, 3),
        "Bal_SumPIP_SNP": round(sum_pip_snp_b, 3), "Bal_N_CS95": len(cs_b),
        "Bal_CS_Has_STR": cs_b_has_str, "Bal_TopType": top_b_type
    })

fm_df = pd.DataFrame(fm_rows)
fm_df.to_csv(os.path.join(OUT_DIR, "P4_01_Joint_FineMapping_SuSiE_and_Stepwise.csv"), index=False)
cols_p = ["Trait", "LocusID", "PERIOD", "N_Win_STR", "N_Win_SNP_Pruned99", "Max_R2_LeadSTR_CisSNP",
          "N_Stepwise_SNPs", "P_Cond_Stepwise", "Unif_LeadSTR_PIP", "Unif_SumPIP_STR", "Unif_CS_Has_STR",
          "Bal_LeadSTR_PIP", "Bal_SumPIP_STR", "Bal_TopType"]
print(fm_df[cols_p].to_string(index=False), flush=True)

# ---------------------------------------------------------
# 3. PHASE 4B: Untagged STR Kernel (max r2 < 0.20) & Two-Kernel REML
# ---------------------------------------------------------
print("\n=== [3] Phase 4B: Untagged STR Kernel (r2 < 0.20) & Two-Kernel REML ===", flush=True)
untagged_mask = max_cis_r2 < 0.20
G_unt = G_str_imp[untagged_mask]  # (M_unt, 96)
mu_u = np.mean(G_unt, axis=1, keepdims=True)
sd_u = np.std(G_unt, axis=1, keepdims=True)
ok_u = sd_u[:, 0] > 1e-6
Z_u = (G_unt[ok_u] - mu_u[ok_u]) / sd_u[ok_u]
K_unt = (Z_u.T @ Z_u) / Z_u.shape[0]
K_unt_df = pd.DataFrame(K_unt, index=samples_96, columns=samples_96)
K_unt_df.to_csv(os.path.join(OUT_DIR, "K_STR_untagged_r2lt02_96x96.csv"))

K_snp_full = K96_dict["scaf"].loc[samples_96, samples_96].values.astype(float)
tri = np.triu_indices(N96, k=1)
r_kernels = float(np.corrcoef(K_snp_full[tri], K_unt[tri])[0, 1])
print(f"Untagged STR Kernel built from {Z_u.shape[0]:,} STRs (max cis r2 < 0.20).")
print(f"Off-diagonal correlation r(K_SNP_23chr, K_STR_untagged) = {r_kernels:.4f} (down from 0.9891!)", flush=True)

def fit_reml_2kernel(y, X, K1, K2):
    n, p = len(y), X.shape[1]
    I_n = np.eye(n)
    def neg_reml_2k(params):
        s1, s2, se = np.exp(params)
        V = s1 * K1 + s2 * K2 + se * I_n
        try:
            c, low = cho_factor(V, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e12
        ldV = 2.0 * np.sum(np.log(np.diag(c)))
        ViX = cho_solve((c, low), X, check_finite=False)
        Viy = cho_solve((c, low), y, check_finite=False)
        XtViX = X.T @ ViX
        try:
            cx, lowx = cho_factor(XtViX, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e12
        ldX = 2.0 * np.sum(np.log(np.diag(cx)))
        b = cho_solve((cx, lowx), X.T @ Viy, check_finite=False)
        r = y - X @ b
        return 0.5 * (ldV + ldX + float(r @ cho_solve((c, low), r, check_finite=False)))

    def neg_reml_1k(params):
        s1, se = np.exp(params)
        V = s1 * K1 + se * I_n
        try:
            c, low = cho_factor(V, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e12
        ldV = 2.0 * np.sum(np.log(np.diag(c)))
        ViX = cho_solve((c, low), X, check_finite=False)
        Viy = cho_solve((c, low), y, check_finite=False)
        XtViX = X.T @ ViX
        try:
            cx, lowx = cho_factor(XtViX, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e12
        ldX = 2.0 * np.sum(np.log(np.diag(cx)))
        b = cho_solve((cx, lowx), X.T @ Viy, check_finite=False)
        r = y - X @ b
        return 0.5 * (ldV + ldX + float(r @ cho_solve((c, low), r, check_finite=False)))

    vy = float(np.var(y))
    res1 = minimize(neg_reml_1k, np.log([0.6*vy, 0.4*vy]), method="L-BFGS-B", bounds=[(-14, 10)]*2)
    res2 = minimize(neg_reml_2k, np.log([0.5*vy, 0.1*vy, 0.4*vy]), method="L-BFGS-B", bounds=[(-14, 10)]*3)

    s1_0, se_0 = np.exp(res1.x)
    s1, s2, se = np.exp(res2.x)
    tot = s1 + s2 + se
    h2_tot = (s1 + s2) / tot
    h2_snp = s1 / tot
    h2_str_unt = s2 / tot

    # Approximate SE of h2_tot from 1-kernel profile curvature (reliable at N=96)
    def prof_h2(h2_val):
        h2_c = np.clip(h2_val, 1e-4, 0.9999)
        return neg_reml_1k(np.log([h2_c * vy, (1.0 - h2_c) * vy]))
    h2_1k = s1_0 / (s1_0 + se_0)
    eps = 0.01
    if eps < h2_1k < 1.0 - eps:
        f0 = prof_h2(h2_1k)
        f_p = prof_h2(h2_1k + eps)
        f_m = prof_h2(h2_1k - eps)
        curv = (f_p - 2.0 * f0 + f_m) / (eps ** 2)
        se_h2 = float(1.0 / np.sqrt(curv)) if curv > 0 else np.nan
    else:
        se_h2 = np.nan

    lrt = max(0.0, 2.0 * (res1.fun - res2.fun))
    p_lrt = 0.5 * float(chi2.sf(lrt, df=1)) if lrt > 1e-6 else 1.0
    p_meff = min(1.0, p_lrt * MEFF)
    return h2_tot, se_h2, h2_snp, h2_str_unt, lrt, p_lrt, p_meff

reml_rows = []
for tr in TRAITS_24:
    ys = ph96[tr].dropna()
    obs_ids = ys.index.tolist()
    y = ys.values.astype(float)
    X = np.column_stack([np.ones(len(obs_ids)), pcs96.loc[obs_ids, ["PC1", "PC2", "PC3"]].values])
    K1 = K96_dict["scaf"].loc[obs_ids, obs_ids].values.astype(float)
    K2 = K_unt_df.loc[obs_ids, obs_ids].values.astype(float)
    h2_t, se_h, h2_s, h2_u, lrt, p_l, p_m = fit_reml_2kernel(y, X, K1, K2)
    reml_rows.append({
        "Trait": tr, "N": len(obs_ids),
        "h2_Total": round(h2_t, 3), "SE_h2": round(se_h, 3) if pd.notna(se_h) else np.nan,
        "h2_SNP_23chr": round(h2_s, 3), "h2_STR_Untagged": round(h2_u, 3),
        "LRT_UntaggedSTR": round(lrt, 3), "P_LRT": round(p_l, 4), "P_LRT_Meff": round(p_m, 4)
    })

reml_df = pd.DataFrame(reml_rows)
reml_df.to_csv(os.path.join(OUT_DIR, "P4_02_TwoKernel_REML_UntaggedSTR.csv"), index=False)
print(reml_df.to_string(index=False), flush=True)
print("\n=== Phase 4 COMPLETE ===", flush=True)
