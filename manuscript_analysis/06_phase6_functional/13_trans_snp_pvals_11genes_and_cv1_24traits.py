#!/usr/bin/env python3
import os, gzip, subprocess
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import f as f_dist, pearsonr

OUT_DIR = "results/06b_revisions"
VCF_SNP = "data/processed/snp/olive_96_imputed_maf05.vcf.gz"
CHR_SET = set(str(i) for i in range(1, 24))
CORE_8 = ["C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "SFA", "MUFA", "lnOL"]
TRAITS_24 = [t for c in CORE_8 for t in (c, f"{c}_DAF150", f"{c}_DAF180")]
GT_MAP = {"0|0": 0.0, "0/0": 0.0, "0|1": 1.0, "1|0": 1.0, "0/1": 1.0, "1/0": 1.0, "1|1": 2.0, "1/1": 2.0}

ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()
panel_90 = ph96.index[ph96["Group"] == "Panel"].astype(str).tolist()

K96 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0).loc[samples_96, samples_96]}
for ch in range(1, 24):
    K96[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_96/K_LOCO_chr{ch}.csv", index_col=0).loc[samples_96, samples_96]
K90_full = pd.read_csv("results/00_phase0_audit/loco_90/K_23chr_full.csv", index_col=0).loc[panel_90, panel_90]

ew96, ev96 = np.linalg.eigh(K96["scaf"].values)
pcs96 = pd.DataFrame(ev96[:, -3:][:, ::-1], index=samples_96, columns=["PC1", "PC2", "PC3"])

def get_gls_proj(y, X, K):
    n, p = len(y), X.shape[1]
    ew, U = np.linalg.eigh(K); ew = np.maximum(ew, 0.0)
    Uty, UtX = U.T @ y, U.T @ X
    def nr(ld):
        d = np.exp(ld); w = 1.0 / (ew + d)
        XtWX = UtX.T @ (w[:, None] * UtX)
        s, ldt = np.linalg.slogdet(XtWX)
        if s <= 0: return 1e12
        b = np.linalg.solve(XtWX, UtX.T @ (w * Uty))
        rss = float(np.sum(w * (Uty - UtX @ b) ** 2))
        return 0.5 * (float(np.sum(np.log(ew + d))) + ldt + (n - p) * np.log(max(rss, 1e-12)))
    d = float(np.exp(minimize_scalar(nr, bounds=(-12, 12), method="bounded").x))
    Vis = (U * (1.0 / np.sqrt(ew + d))[None, :]) @ U.T
    Q, _ = np.linalg.qr(Vis @ X)
    P_res = Vis - Q @ (Q.T @ Vis)
    y_rot = P_res @ y
    return P_res, y_rot, float(y_rot @ y_rot), n - p - 1

def exact_gls_1var(gv, y, X, K):
    ok = ~np.isnan(gv) & ~np.isnan(y) & np.all(~np.isnan(X), axis=1)
    P_res, y_rot, r0, df = get_gls_proj(y[ok], X[ok], K[np.ix_(ok, ok)])
    g_rot = P_res @ gv[ok]; gtg = float(g_rot @ g_rot)
    gty = float(g_rot @ y_rot); beta = gty / gtg
    r1 = max(r0 - (gty * gty) / gtg, 1e-12)
    return beta, float(f_dist.sf(max((r0 - r1) / (r1 / df), 0.0), 1, df))

# =========================================================
# [1] Exact LOCO-GLS P-value of Distant Trans-Tagging SNPs (Best_SNP_Other)
#     & Conditional P of STR given Best_SNP_Other
# =========================================================
print("=== [1] Distant Trans-Tagging SNP (Best_SNP_Other) GWAS P-values & Conditional Test ===", flush=True)
aud = pd.read_csv(os.path.join(OUT_DIR, "R10_04_Targeted_Lipid_Hits_Uniform_Audit.csv"))
str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
G_raw = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0).loc[str_info["LocusID"], samples_96].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
DP_mat = np.load(os.path.join(OUT_DIR, "R9_00_STR_DP_matrix_145836x96.npz"))["DP"]
G_dp5 = np.where(DP_mat >= 5, G_raw, np.nan)
loc_to_row = pd.Series(str_info.index.values, index=str_info["LocusID"]).to_dict()

with gzip.open(VCF_SNP, "rt") as fh:
    for line in fh:
        if line.startswith("#CHROM"):
            vcf_s = line.rstrip("\n").split("\t")[9:]; break
scol = [9 + vcf_s.index(s) for s in samples_96]

want_snps = {}
for _, r in aud.iterrows():
    for col in ("Best_SNP_Same", "Best_SNP_Other"):
        sid = str(r[col])
        ch, pos = sid.rsplit(":", 1)
        want_snps[(ch, pos)] = None

use_tabix = os.path.exists(VCF_SNP + ".tbi") or os.path.exists(VCF_SNP + ".csi")
if use_tabix:
    for (ch, pos) in list(want_snps.keys()):
        out = subprocess.check_output(["tabix", VCF_SNP, f"{ch}:{pos}-{pos}"], text=True)
        for line in out.splitlines():
            p = line.split("\t")
            if p[0] == ch and p[1] == pos:
                want_snps[(ch, pos)] = np.array([GT_MAP.get(p[i][:3], 0.0) for i in scol], dtype=float)
                break
else:
    prefixes = tuple(sorted({f"{ch}\t" for ch, _ in want_snps.keys()}))
    proc = subprocess.Popen(["gzip", "-dc", VCF_SNP], stdout=subprocess.PIPE, text=True, bufsize=1024*1024)
    for line in proc.stdout:
        if line[0] == "#" or not line.startswith(prefixes): continue
        p = line.rstrip("\n").split("\t", 3)
        if (p[0], p[1]) in want_snps:
            fp = line.rstrip("\n").split("\t")
            want_snps[(p[0], p[1])] = np.array([GT_MAP.get(fp[i][:3], 0.0) for i in scol], dtype=float)
    proc.wait()

trans_rows = []
for _, r in aud.iterrows():
    tr, lid, gid = r["Trait"], r["LocusID"], r["GeneID"]
    ys = ph96[tr].dropna(); oids = ys.index.tolist()
    oidx = np.array([samples_96.index(s) for s in oids])
    yv = ys.values.astype(float)
    X3 = np.column_stack([np.ones(len(oids)), pcs96.loc[oids].values])

    # STR marginal P (DP>=5)
    g_str = G_dp5[loc_to_row[lid], oidx]
    str_ch = str(str_info.loc[loc_to_row[lid], "CHROM"])
    str_gk = str_ch if str_ch in CHR_SET else "scaf"
    _, p_str = exact_gls_1var(g_str, yv, X3, K96[str_gk].loc[oids, oids].values)

    # Distant trans-tagging SNP marginal P (using its own LOCO K)
    sid_oth = str(r["Best_SNP_Other"])
    och, opos = sid_oth.rsplit(":", 1)
    ogk = och if och in CHR_SET else "scaf"
    g_oth = want_snps[(och, opos)][oidx]
    b_oth, p_oth = exact_gls_1var(g_oth, yv, X3, K96[ogk].loc[oids, oids].values)

    # Conditional P of STR given distant trans-tagging SNP
    X_cond = np.column_stack([X3, g_oth])
    _, p_str_cond_oth = exact_gls_1var(g_str, yv, X_cond, K96[str_gk].loc[oids, oids].values)

    # Conditional P of distant SNP given STR (on non-missing STR samples)
    ok_s = ~np.isnan(g_str)
    X_cond_s = np.column_stack([X3[ok_s], g_str[ok_s]])
    _, p_oth_cond_str = exact_gls_1var(g_oth[ok_s], yv[ok_s], X_cond_s, K96[ogk].loc[oids, oids].values[np.ix_(ok_s, ok_s)])

    trans_rows.append({
        "Trait": tr, "LocusID": lid, "GeneID": gid,
        "P_STR_DP5": p_str,
        "Best_SNP_Other": sid_oth, "Max_R2_Other": r["Max_R2_OtherContig_GW"],
        "P_Best_SNP_Other": p_oth,
        "P_STR_cond_OtherSNP": p_str_cond_oth,
        "P_OtherSNP_cond_STR": p_oth_cond_str
    })

t_df = pd.DataFrame(trans_rows)
t_df.to_csv(os.path.join(OUT_DIR, "R12_01_TransTag_SNP_Pvals_and_Conditional.csv"), index=False)
print(t_df.to_string(index=False), flush=True)

# =========================================================
# [2] Full Annotation of All 11 Unique Genes Found by Targeted SNP GWAS
# =========================================================
print("\n=== [2] All 11 Unique Genes Passing Targeted SNP Li-Ji (with BioMart & Fruit TPM) ===", flush=True)
snp11 = pd.read_csv(os.path.join(OUT_DIR, "R11_01_Targeted_SNP_LiJi_GeneHits.csv"))
panel73 = pd.read_csv(os.path.join(OUT_DIR, "R10_01b_Prespecified_Fruit_Lipid_GenePanel.csv")).set_index("GeneID")

best_per_gene = snp11.sort_values("P").groupby("GeneID", as_index=False).first().sort_values("P").reset_index(drop=True)
best_per_gene["N_Traits_LiJi"] = [int((snp11["GeneID"] == g).sum()) for g in best_per_gene["GeneID"]]
best_per_gene["Fruit_TPM"] = [panel73.loc[g, "Fruit_Exonic_TPM"] if g in panel73.index else np.nan for g in best_per_gene["GeneID"]]
best_per_gene["Annotation"] = [panel73.loc[g, "Annotation"] if g in panel73.index else "" for g in best_per_gene["GeneID"]]
best_per_gene.to_csv(os.path.join(OUT_DIR, "R12_02_Targeted_SNP_11Genes_Annotated.csv"), index=False)

for _, r in best_per_gene.iterrows():
    print(f"• {r['GeneID']} [{r['Pathway_Step']}] | Best={r['Trait']} ({r['CHROM']}:{r['POS']}, dist={r['Dist_bp']}bp, P={r['P']:.2e}, Nyholt={r['Pass_Nyholt']}, nTraits={r['N_Traits_LiJi']}) | Fruit={r['Fruit_TPM']} TPM")
    print(f"    {str(r['Annotation'])[:150]}")

# =========================================================
# [3] Full 24-Trait CV1 (5-fold x 20 repeats) with DP>=5 STR (77,883 STRs)
#     Primary: N <= 96 | Sensitivity: Panel90 (N <= 90)
# =========================================================
print("\n=== [3] 24-Trait CV1 (5-fold x 20) with Primary DP>=5 STR (77,883 STRs): N<=96 (Primary) vs N<=90 (Sensitivity) ===", flush=True)
miss_ok = np.isnan(G_dp5).mean(axis=1) <= 0.20
c_ok = np.array([len(np.round(r[~np.isnan(r)], 2)) - np.unique(np.round(r[~np.isnan(r)], 2), return_counts=True)[1].max() if np.any(~np.isnan(r)) else 0 for r in G_dp5]) >= 5
G_keep = G_dp5[miss_ok & c_ok]
rm = np.nanmean(G_keep, axis=1, keepdims=True)
G_imp = np.where(np.isnan(G_keep), rm, G_keep)
sd = G_imp.std(axis=1, keepdims=True)
G_imp = G_imp[sd[:, 0] > 1e-6]
Z_dp5 = (G_imp - G_imp.mean(axis=1, keepdims=True)) / G_imp.std(axis=1, keepdims=True)
K_str_96 = pd.DataFrame((Z_dp5.T @ Z_dp5) / Z_dp5.shape[0], index=samples_96, columns=samples_96)
K_str_90 = K_str_96.loc[panel_90, panel_90]
K_snp_96 = K96["scaf"]

def gblup_predict(K_tr, K_te_tr, y_tr):
    n = len(y_tr); X = np.ones((n, 1))
    ew, U = np.linalg.eigh(K_tr); ew = np.maximum(ew, 0.0)
    Uty = U.T @ y_tr; Utx = U.T @ X
    def nr(ld):
        d = np.exp(ld); w = 1.0 / (ew + d)
        xwx = float(np.sum(w * (Utx[:, 0] ** 2)))
        if xwx <= 0: return 1e12
        mu = float(np.sum(w * Utx[:, 0] * Uty)) / xwx
        rss = float(np.sum(w * (Uty - Utx[:, 0] * mu) ** 2))
        return 0.5 * (float(np.sum(np.log(ew + d))) + np.log(xwx) + (n - 1) * np.log(max(rss, 1e-12)))
    d = float(np.exp(minimize_scalar(nr, bounds=(-10, 10), method="bounded").x))
    w = 1.0 / (ew + d)
    mu = float(np.sum(w * Utx[:, 0] * Uty)) / float(np.sum(w * (Utx[:, 0] ** 2)))
    alpha = U @ (w * (Uty - Utx[:, 0] * mu))
    return mu + K_te_tr @ alpha

def run_cv1_24(sample_list, K_snp_df, K_str_df, label):
    rng = np.random.default_rng(2025)
    rows = []
    for tr in TRAITS_24:
        ys = ph96.loc[sample_list, tr].dropna()
        ids = ys.index.tolist(); y = ys.values.astype(float); n = len(ids)
        Ks = K_snp_df.loc[ids, ids].values; Kt = K_str_df.loc[ids, ids].values
        rs_l, rt_l = [], []
        ay, aps, apt = [], [], []
        for _ in range(20):
            folds = np.array_split(rng.permutation(n), 5)
            ps, pt = np.zeros(n), np.zeros(n)
            for te in folds:
                tr_i = np.setdiff1d(np.arange(n), te)
                ps[te] = gblup_predict(Ks[np.ix_(tr_i, tr_i)], Ks[np.ix_(te, tr_i)], y[tr_i])
                pt[te] = gblup_predict(Kt[np.ix_(tr_i, tr_i)], Kt[np.ix_(te, tr_i)], y[tr_i])
            rs_l.append(pearsonr(y, ps)[0]); rt_l.append(pearsonr(y, pt)[0])
            ay.append(y); aps.append(ps); apt.append(pt)
        ay_c, aps_c, apt_c = np.concatenate(ay), np.concatenate(aps), np.concatenate(apt)
        # Paired bootstrap CI (500 draws)
        b_rng = np.random.default_rng(42)
        diffs = np.array([
            np.corrcoef(ay_c[idx], apt_c[idx])[0, 1] - np.corrcoef(ay_c[idx], aps_c[idx])[0, 1]
            for idx in (b_rng.integers(0, len(ay_c), len(ay_c)) for _ in range(500))
        ])
        lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
        verd = "Equivalent_CI95" if (lo > -0.05 and hi < 0.05) else ("STR_Higher" if lo > 0 else ("SNP_Higher" if hi < 0 else "Inconclusive"))
        rows.append({
            "Cohort": label, "Trait": tr, "N": n,
            "r_SNP": round(float(np.mean(rs_l)), 4), "r_STR_DP5": round(float(np.mean(rt_l)), 4),
            "Delta_r": round(float(np.mean(rt_l) - np.mean(rs_l)), 4),
            "CI95_Lo": round(lo, 4), "CI95_Hi": round(hi, 4), "Verdict": verd
        })
    df = pd.DataFrame(rows)
    print(f"\n--- CV1 Summary ({label}, 24 traits, DP>=5 77,883 STRs) ---")
    print(f"Verdict counts: {df['Verdict'].value_counts().to_dict()}")
    print(f"Mean r_SNP = {df['r_SNP'].mean():.4f} | Mean r_STR_DP5 = {df['r_STR_DP5'].mean():.4f} | Mean Delta_r = {df['Delta_r'].mean():.4f} (range {df['Delta_r'].min():.4f} to {df['Delta_r'].max():.4f})")
    return df

cv1_96 = run_cv1_24(samples_96, K_snp_96, K_str_96, "N96_Primary")
cv1_90 = run_cv1_24(panel_90, K90_full, K_str_90, "Panel90_Sensitivity")
cv1_all = pd.concat([cv1_96, cv1_90], ignore_index=True)
cv1_all.to_csv(os.path.join(OUT_DIR, "R12_03_CV1_24traits_DP5_N96_and_Panel90.csv"), index=False)
print("\n--- Per-Trait CV1 (N<=96 Primary) ---")
print(cv1_96.to_string(index=False), flush=True)
