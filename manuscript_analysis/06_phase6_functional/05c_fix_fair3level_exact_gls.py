#!/usr/bin/env python3
import os, glob
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import f as f_dist

OUT_DIR = "results/06b_revisions"
MEFF = 6.06
CORE_8 = ["C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "SFA", "MUFA", "lnOL"]
TRAITS_24 = [t for c in CORE_8 for t in (c, f"{c}_DAF150", f"{c}_DAF180")]
CHR_SET = set(str(i) for i in range(1, 24))

ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()
str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_info["CHROM"] = str_info["CHROM"].astype(str)
str_info["POS"] = str_info["POS"].astype(int)
str_info["gkey"] = np.where(str_info["CHROM"].isin(CHR_SET), str_info["CHROM"], "scaf")
G_str_raw = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0).loc[str_info["LocusID"], samples_96].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)

K96 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0).loc[samples_96, samples_96]}
for ch in range(1, 24):
    K96[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_96/K_LOCO_chr{ch}.csv", index_col=0).loc[samples_96, samples_96]
ew96, ev96 = np.linalg.eigh(K96["scaf"].values)
pcs96 = pd.DataFrame(ev96[:, -3:][:, ::-1], index=samples_96, columns=["PC1", "PC2", "PC3"])

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float); m = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * m / np.arange(1, m+1))[::-1])[::-1]
    out = np.empty(m); out[o] = np.clip(q, 0.0, 1.0); return out

def count_c(G):
    out = np.zeros(G.shape[0], dtype=int)
    for i in range(G.shape[0]):
        v = np.round(G[i][~np.isnan(G[i])], 2)
        if len(v): _, c = np.unique(v, return_counts=True); out[i] = len(v) - int(c.max())
    return out

def get_p_res(yv, Xv, Kv):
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
    y_rot = P_res @ yv
    return P_res, y_rot, float(y_rot @ y_rot), nn - pp - 1

def exact_p(gv, yv, Xv, Kv):
    ok = ~np.isnan(gv)
    if np.sum(ok) < 20 or np.std(gv[ok]) < 1e-8: return 1.0
    P_res, y_rot, r0, df = get_p_res(yv[ok], Xv[ok], Kv[np.ix_(ok, ok)])
    gr = P_res @ gv[ok]; gtg = float(gr @ gr)
    if gtg < 1e-10: return 1.0
    r1 = max(r0 - (float(gr @ y_rot)**2)/gtg, 1e-12)
    return float(f_dist.sf(max((r0 - r1)/(r1/df), 0.0), 1, df))

def clump(df_h, win=50000):
    regs = []
    if len(df_h) == 0: return regs
    for ch, grp in df_h.groupby("CHROM"):
        ps = np.sort(grp["POS"].astype(int).unique())
        s, e = ps[0], ps[0]
        for p in ps[1:]:
            if p - e <= win: e = p
            else: regs.append((str(ch), int(s), int(e))); s, e = p, p
        regs.append((str(ch), int(s), int(e)))
    return regs

c96 = count_c(G_str_raw)
gkey_g = {gk: grp.index.values for gk, grp in str_info[c96 >= 5].groupby("gkey")}
str_fdr05, str_disc, str_sw = [], [], []

for tr in TRAITS_24:
    ys = ph96[tr].dropna(); oids = ys.index.tolist(); oidx = np.array([samples_96.index(s) for s in oids])
    yv = ys.values.astype(float); Xc = np.column_stack([np.ones(len(oids)), pcs96.loc[oids].values])
    Gt = G_str_raw[:, oidx]; ct = count_c(Gt)
    pv = np.ones(len(str_info)); tm = np.zeros(len(str_info), dtype=bool)
    for gk, ia in gkey_g.items():
        iok = ia[ct[ia] >= 5]
        if not len(iok): continue
        tm[iok] = True
        P_res, y_rot, r0, df = get_p_res(yv, Xc, K96[gk].loc[oids, oids].values)
        Gs = Gt[iok]; rm = np.nanmean(Gs, 1, keepdims=True); Gr = np.where(np.isnan(Gs), rm, Gs) @ P_res.T
        gtg = np.sum(Gr*Gr, 1); gty = Gr @ y_rot; ok = gtg > 1e-10
        r1 = np.where(ok, np.maximum(r0 - gty**2/np.where(ok, gtg, 1.0), 1e-12), r0)
        pv[iok] = f_dist.sf(np.maximum(np.where(ok, (r0 - r1)/(r1/df), 0.0), 0.0), 1, df)
    # Exact non-missing GLS for approx P < 1e-4 (identical to 06b)
    for i in np.where(tm & (pv < 1e-4))[0]:
        pv[i] = exact_p(Gt[i], yv, Xc, K96[str_info.loc[i, "gkey"]].loc[oids, oids].values)
    ti = np.where(tm)[0]; qv = bh_fdr(pv[ti]); sw_thr = 0.05 / (len(ti) * MEFF)
    for mask_l, bucket in [(qv < 0.05, str_fdr05), (qv < 0.05/MEFF, str_disc), (pv[ti] < sw_thr, str_sw)]:
        for i in ti[mask_l]:
            bucket.append({"Trait": tr, "CHROM": str(str_info.loc[i, "CHROM"]), "POS": int(str_info.loc[i, "POS"])})

snp_df = pd.read_csv("results/02_phase2_gwas/P2_08_SNP_LOCO_hits_FDR05_and_1e6.csv.gz", low_memory=False)
snp_df["CHROM"] = snp_df["CHROM"].astype(str); snp_df["POS"] = snp_df["POS"].astype(int)

fair_rows = []
for name, s_list, snp_sub in [
    ("Discovery (FDR < 0.05/Meff)", str_disc, snp_df[snp_df["Pass_FDR_Meff"] == True]),
    ("Per-trait FDR < 0.05", str_fdr05, snp_df[snp_df["FDR"] < 0.05]),
    ("Study-Wide FWER (0.05 / m*Meff)", str_sw, snp_df[snp_df["Pass_SW"] == True]),
]:
    df_s = pd.DataFrame(s_list)
    r_str = clump(df_s, 50000); r_snp = clump(snp_sub, 50000)
    ov = sum(1 for ch, s1, e1 in r_str if any(c2 == ch and s1 - 50000 <= e2 and e1 + 50000 >= s2 for c2, s2, e2 in r_snp))
    excl = len(r_str) - ov
    fair_rows.append({
        "Threshold_Tier": name,
        "STR_Associations_Cge5_ExactGLS": len(df_s), "STR_Regions_50kb": len(r_str),
        "SNP_Associations": len(snp_sub), "SNP_Regions_50kb": len(r_snp),
        "STR_Overlapping_SNP_50kb": ov, "STR_Exclusive_Regions": excl,
        "STR_Exclusive_Pct": round(excl / len(r_str) * 100.0, 1) if len(r_str) else 0.0
    })

out_df = pd.DataFrame(fair_rows)
out_df.to_csv(os.path.join(OUT_DIR, "R7_04_Fair_3Level_STR_Cge5_vs_SNP.csv"), index=False)
print(out_df.to_string(index=False))
