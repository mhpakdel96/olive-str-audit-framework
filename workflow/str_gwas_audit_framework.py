#!/usr/bin/env python3
"""
Uniform STR-GWAS Auditing & Genomic Prediction Benchmarking Framework (v1.0.0)

Implements the standardized five-stage auditing funnel for short-read STR-GWAS:
  1. Per-call depth QC masking (default primary DP >= 5; miss <= 20%; carriers >= 5)
  2. Multi-trait LOCO-GLS association scan with Li-Ji & Nyholt M_eff FDR control
  3. Genome-wide cis/trans SNP tagging audit (Max r^2_other >= 0.50 -> Invalid PIP)
  4. Multi-depth robustness verification (DP >= 8 and DP >= 10; C >= 5 & P < 1e-4)
  5. Genomic prediction equivalence benchmark (GBLUP CV1 with TOST +/-0.05 95% CI)
"""
import argparse, os
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import f as f_dist, pearsonr

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.clip(q, 0.0, 1.0)
    return out

def compute_meff(pheno_df):
    """Compute Li-Ji (2005) and Nyholt (2004) effective number of independent traits."""
    R = pheno_df.corr().values
    eig = np.maximum(np.linalg.eigvalsh(R), 0.0)
    meff_liji = float(np.sum((eig >= 1.0).astype(float) + (eig - np.floor(eig))))
    M = len(eig)
    meff_nyholt = float(1.0 + (M - 1.0) * (1.0 - np.var(eig, ddof=1) / M)) if M > 1 else 1.0
    return meff_liji, meff_nyholt

def build_grm(G_mat):
    """Locus-mean imputation followed by standardization and VanRaden-style GRM."""
    rm = np.nanmean(G_mat, axis=1, keepdims=True)
    G_imp = np.where(np.isnan(G_mat), rm, G_mat)
    sd = G_imp.std(axis=1, keepdims=True)
    G_imp = G_imp[sd[:, 0] > 1e-8]
    Z = (G_imp - G_imp.mean(axis=1, keepdims=True)) / G_imp.std(axis=1, keepdims=True)
    return (Z.T @ Z) / Z.shape[0]

def get_gls_proj(y, X, K):
    n, p = len(y), X.shape[1]
    ew, U = np.linalg.eigh(K)
    ew = np.maximum(ew, 0.0)
    Uty, UtX = U.T @ y, U.T @ X
    def neg_reml(ld):
        d = np.exp(ld); w = 1.0 / (ew + d)
        XtWX = UtX.T @ (w[:, None] * UtX)
        s, ldt = np.linalg.slogdet(XtWX)
        if s <= 0:
            return 1e12
        b = np.linalg.solve(XtWX, UtX.T @ (w * Uty))
        rss = float(np.sum(w * (Uty - UtX @ b) ** 2))
        return 0.5 * (float(np.sum(np.log(ew + d))) + ldt + (n - p) * np.log(max(rss, 1e-12)))
    d = float(np.exp(minimize_scalar(neg_reml, bounds=(-12, 12), method="bounded").x))
    Vis = (U * (1.0 / np.sqrt(ew + d))[None, :]) @ U.T
    Q, _ = np.linalg.qr(Vis @ X)
    P_res = Vis - Q @ (Q.T @ Vis)
    y_rot = P_res @ y
    return P_res, y_rot, float(y_rot @ y_rot), n - p - 1

def gls_1var(g, y, X, K):
    ok = ~np.isnan(g) & ~np.isnan(y)
    P_res, y_rot, r0, df = get_gls_proj(y[ok], X[ok], K[np.ix_(ok, ok)])
    gr = P_res @ g[ok]
    gtg = float(gr @ gr)
    if gtg <= 1e-10:
        return 0.0, 1.0
    gty = float(gr @ y_rot)
    r1 = max(r0 - (gty * gty) / gtg, 1e-12)
    return gty / gtg, float(f_dist.sf(max((r0 - r1) / (r1 / df), 0.0), 1, df))

def count_carriers(row):
    v = np.round(row[~np.isnan(row)], 2)
    if len(v) == 0:
        return 0
    return int(len(v) - np.unique(v, return_counts=True)[1].max())

def gblup_predict(K_tr, K_te_tr, y_tr):
    n = len(y_tr); X = np.ones((n, 1))
    ew, U = np.linalg.eigh(K_tr); ew = np.maximum(ew, 0.0)
    Uty, Utx = U.T @ y_tr, U.T @ X
    def nr(ld):
        d = np.exp(ld); w = 1.0 / (ew + d)
        xwx = float(np.sum(w * (Utx[:, 0] ** 2)))
        if xwx <= 0:
            return 1e12
        mu = float(np.sum(w * Utx[:, 0] * Uty)) / xwx
        rss = float(np.sum(w * (Uty - Utx[:, 0] * mu) ** 2))
        return 0.5 * (float(np.sum(np.log(ew + d))) + np.log(xwx) + (n - 1) * np.log(max(rss, 1e-12)))
    d = float(np.exp(minimize_scalar(nr, bounds=(-10, 10), method="bounded").x))
    w = 1.0 / (ew + d)
    mu = float(np.sum(w * Utx[:, 0] * Uty)) / float(np.sum(w * (Utx[:, 0] ** 2)))
    alpha = U @ (w * (Uty - Utx[:, 0] * mu))
    return mu + K_te_tr @ alpha

def main():
    ap = argparse.ArgumentParser(description="Uniform STR-GWAS Auditing & GP Benchmarking Framework")
    ap.add_argument("--str-geno", required=True, help="STR dosage matrix CSV (rows=LocusID, cols=samples)")
    ap.add_argument("--str-dp",   required=True, help="STR per-call depth matrix CSV (same shape as str-geno)")
    ap.add_argument("--str-info", required=True, help="STR metadata CSV (LocusID, CHROM, POS, PERIOD)")
    ap.add_argument("--snp-geno", required=True, help="SNP dosage matrix CSV (rows=SNP_ID, cols=samples)")
    ap.add_argument("--snp-info", required=True, help="SNP metadata CSV (SNP_ID, CHROM, POS)")
    ap.add_argument("--pheno",    required=True, help="Phenotype CSV (index=SampleID, cols=traits)")
    ap.add_argument("--out-dir",  required=True, help="Output directory")
    ap.add_argument("--min-dp",   type=int,   default=5,    help="Primary per-call DP cutoff (default: 5)")
    ap.add_argument("--max-miss", type=float, default=0.20, help="Max missingness after DP masking (default: 0.20)")
    ap.add_argument("--min-carriers", type=int, default=5,  help="Min minor-allele carriers (default: 5)")
    ap.add_argument("--trans-r2", type=float, default=0.50, help="Trans-contig SNP tagging threshold (default: 0.50)")
    ap.add_argument("--gp-repeats", type=int, default=10,   help="CV1 5-fold repeats (default: 10)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    pheno = pd.read_csv(args.pheno, index_col=0)
    samples = pheno.index.astype(str).tolist()
    traits = pheno.columns.tolist()

    str_info = pd.read_csv(args.str_info)
    str_info["CHROM"] = str_info["CHROM"].astype(str)
    G_str_raw = pd.read_csv(args.str_geno, index_col=0).loc[str_info["LocusID"], samples].values.astype(float)
    DP_str    = pd.read_csv(args.str_dp,   index_col=0).loc[str_info["LocusID"], samples].values.astype(float)

    snp_info = pd.read_csv(args.snp_info)
    snp_info["CHROM"] = snp_info["CHROM"].astype(str)
    G_snp    = pd.read_csv(args.snp_geno, index_col=0).loc[snp_info["SNP_ID"], samples].values.astype(float)

    # Stage 1: Depth QC attrition & Primary masking
    attr_rows = []
    for dp_thr in [1, 3, 5, 8, 10]:
        Gm = np.where(DP_str >= dp_thr, G_str_raw, np.nan)
        ok = (np.isnan(Gm).mean(axis=1) <= args.max_miss) & np.array([count_carriers(r) >= args.min_carriers for r in Gm])
        attr_rows.append({"PerCall_DP": f"DP>={dp_thr}", "Testable_STRs": int(ok.sum()),
                          "Retained_Pct": round(100.0 * ok.sum() / len(str_info), 1)})
    pd.DataFrame(attr_rows).to_csv(os.path.join(args.out_dir, "01_depth_qc_attrition.tsv"), sep="\t", index=False)

    G_dp_prim = np.where(DP_str >= args.min_dp, G_str_raw, np.nan)
    keep_mask = (np.isnan(G_dp_prim).mean(axis=1) <= args.max_miss) & np.array([count_carriers(r) >= args.min_carriers for r in G_dp_prim])
    print(f"[Stage 1] Primary DP>={args.min_dp} retained {keep_mask.sum()} / {len(str_info)} STRs.", flush=True)

    # Build GRMs & PCs
    K_snp = build_grm(G_snp)
    K_str = build_grm(G_dp_prim[keep_mask])
    iu = np.triu_indices(len(samples), k=1)
    r_kin, _ = pearsonr(K_snp[iu], K_str[iu])
    print(f"[Kinship] K_SNP vs K_STR (DP>={args.min_dp}) Pearson r = {r_kin:.4f}", flush=True)

    _, ev = np.linalg.eigh(K_snp)
    X_pcs = np.column_stack([np.ones(len(samples)), ev[:, -3:][:, ::-1]])

    # LOCO GRMs per chromosome
    chroms = sorted(c for c in snp_info["CHROM"].unique() if not c.startswith("SCAF") and not c.startswith("CACTIH"))
    K_loco = {"scaf": K_snp}
    for ch in chroms:
        m = (snp_info["CHROM"].values != ch)
        K_loco[ch] = build_grm(G_snp[m]) if m.sum() > 10 else K_snp

    # Stage 2: Multi-trait LOCO-GLS scan
    meff_liji, meff_nyholt = compute_meff(pheno)
    print(f"[Stage 2] Traits={len(traits)} | M_eff Li-Ji={meff_liji:.2f}, Nyholt={meff_nyholt:.2f}", flush=True)
    keep_idx = np.where(keep_mask)[0]

    audit_rows = []
    for tr in traits:
        y = pheno[tr].values.astype(float)
        pvals = np.ones(len(keep_idx))
        betas = np.zeros(len(keep_idx))
        for j, ri in enumerate(keep_idx):
            ch = str_info.loc[ri, "CHROM"]
            K_use = K_loco.get(ch, K_loco["scaf"])
            betas[j], pvals[j] = gls_1var(G_dp_prim[ri], y, X_pcs, K_use)
        qvals = bh_fdr(pvals)

        # Stage 3 & 4: Uniform audit on all Li-Ji discoveries
        hits = np.where(qvals < 0.05 / meff_liji)[0]
        for j in hits:
            ri = keep_idx[j]
            lid = str_info.loc[ri, "LocusID"]
            ch  = str_info.loc[ri, "CHROM"]
            K_use = K_loco.get(ch, K_loco["scaf"])

            g_obs = G_dp_prim[ri]
            ok = ~np.isnan(g_obs)
            gc = g_obs[ok] - g_obs[ok].mean()
            gu = gc / max(np.linalg.norm(gc), 1e-8)
            Gs_ok = G_snp[:, ok] - G_snp[:, ok].mean(axis=1, keepdims=True)
            Gs_ok_u = Gs_ok / np.maximum(np.linalg.norm(Gs_ok, axis=1, keepdims=True), 1e-8)
            r2_all = (Gs_ok_u @ gu) ** 2
            same_m = (snp_info["CHROM"].values == ch)
            max_r2_same  = float(r2_all[same_m].max())  if np.any(same_m)  else 0.0
            max_r2_other = float(r2_all[~same_m].max()) if np.any(~same_m) else 0.0

            g8  = np.where(DP_str[ri] >= 8,  G_str_raw[ri], np.nan)
            g10 = np.where(DP_str[ri] >= 10, G_str_raw[ri], np.nan)
            c8, c10 = count_carriers(g8), count_carriers(g10)
            p8  = gls_1var(g8,  y, X_pcs, K_use)[1] if c8  >= args.min_carriers else np.nan
            p10 = gls_1var(g10, y, X_pcs, K_use)[1] if c10 >= args.min_carriers else np.nan

            if max_r2_other >= args.trans_r2:
                verdict = "Excluded_TransTagged_InvalidPIP"
            elif c8 < args.min_carriers or pd.isna(p8) or p8 >= 1e-4:
                verdict = "Excluded_DepthSensitive_DP8"
            elif c10 < args.min_carriers or pd.isna(p10) or p10 >= 1e-4:
                verdict = "Survives_DP8_Sensitive_DP10"
            else:
                verdict = "Survives_All_Audit_Rules"

            audit_rows.append({
                "Trait": tr, "LocusID": lid, "CHROM": ch, "PERIOD": int(str_info.loc[ri, "PERIOD"]),
                "Carriers_Prim": count_carriers(g_obs), "BETA": round(betas[j], 4),
                "P_Prim": pvals[j], "FDR_Prim": qvals[j], "Pass_Nyholt": bool(qvals[j] < 0.05 / meff_nyholt),
                "Max_r2_Same": round(max_r2_same, 4), "Max_r2_Other": round(max_r2_other, 4),
                "C_DP8": c8, "P_DP8": p8, "C_DP10": c10, "P_DP10": p10,
                "Uniform_Audit_Verdict": verdict
            })

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(os.path.join(args.out_dir, "02_uniform_gwas_audit.tsv"), sep="\t", index=False)
    print(f"[Stage 3-4] Audited {len(audit_df)} Li-Ji trait-locus hits.", flush=True)
    if len(audit_df):
        print(audit_df[["Trait", "LocusID", "P_Prim", "Max_r2_Other", "P_DP8", "P_DP10", "Uniform_Audit_Verdict"]].to_string(index=False))

    # Stage 5: Genomic Prediction Equivalence (CV1 5-fold x repeats, TOST +/-0.05)
    rng = np.random.default_rng(2025)
    gp_rows = []
    n = len(samples)
    for tr in traits:
        y = pheno[tr].values.astype(float)
        rs_l, rt_l, ay, aps, apt = [], [], [], [], []
        for _ in range(args.gp_repeats):
            folds = np.array_split(rng.permutation(n), 5)
            ps, pt = np.zeros(n), np.zeros(n)
            for te in folds:
                tr_i = np.setdiff1d(np.arange(n), te)
                ps[te] = gblup_predict(K_snp[np.ix_(tr_i, tr_i)], K_snp[np.ix_(te, tr_i)], y[tr_i])
                pt[te] = gblup_predict(K_str[np.ix_(tr_i, tr_i)], K_str[np.ix_(te, tr_i)], y[tr_i])
            rs_l.append(pearsonr(y, ps)[0]); rt_l.append(pearsonr(y, pt)[0])
            ay.append(y); aps.append(ps); apt.append(pt)
        ay_c, aps_c, apt_c = np.concatenate(ay), np.concatenate(aps), np.concatenate(apt)
        brng = np.random.default_rng(42)
        diffs = np.array([
            np.corrcoef(ay_c[idx], apt_c[idx])[0, 1] - np.corrcoef(ay_c[idx], aps_c[idx])[0, 1]
            for idx in (brng.integers(0, len(ay_c), len(ay_c)) for _ in range(400))
        ])
        lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
        verd = "Equivalent_TOST_pm005" if (lo > -0.05 and hi < 0.05) else "Outside_TOST"
        gp_rows.append({
            "Trait": tr, "r_SNP": round(float(np.mean(rs_l)), 4), "r_STR": round(float(np.mean(rt_l)), 4),
            "Delta_r": round(float(np.mean(rt_l) - np.mean(rs_l)), 4),
            "CI95_Lo": round(lo, 4), "CI95_Hi": round(hi, 4), "Verdict": verd
        })
    gp_df = pd.DataFrame(gp_rows)
    gp_df.to_csv(os.path.join(args.out_dir, "03_genomic_prediction_cv1.tsv"), sep="\t", index=False)
    print("\n[Stage 5] Genomic Prediction CV1 Benchmark:", flush=True)
    print(gp_df.to_string(index=False))
    print(f"\n=== AUDIT FRAMEWORK COMPLETE -> {args.out_dir} ===", flush=True)

if __name__ == "__main__":
    main()
