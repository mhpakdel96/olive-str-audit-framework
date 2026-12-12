#!/usr/bin/env python3
import os, gzip, subprocess
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import f as f_dist, pearsonr, spearmanr

OUT_DIR = "results/06b_revisions"
os.makedirs(OUT_DIR, exist_ok=True)

MEFF_LIJI = 6.06
MEFF_NYHOLT = 15.09
CORE_8 = ["C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "SFA", "MUFA", "lnOL"]
TRAITS_24 = [t for c in CORE_8 for t in (c, f"{c}_DAF150", f"{c}_DAF180")]
CHR_SET = set(str(i) for i in range(1, 24))
YEAR_MAP = {1401: 2022, 1402: 2023, 1403: 2024}
VCF_SNP = "data/processed/snp/olive_96_imputed_maf05.vcf.gz"
GT_MAP = {"0|0": 0.0, "0/0": 0.0, "0|1": 1.0, "1|0": 1.0, "0/1": 1.0, "1/0": 1.0, "1|1": 2.0, "1/1": 2.0}

# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float); m = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m); out[o] = np.clip(q, 0.0, 1.0); return out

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

def gblup_predict(K_tr, K_te_tr, y_tr):
    n = len(y_tr)
    X = np.ones((n, 1))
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

def boot_diff_ci(y, p_snp, p_str, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        if np.std(y[idx]) < 1e-10 or np.std(p_snp[idx]) < 1e-10 or np.std(p_str[idx]) < 1e-10:
            diffs[b] = np.nan
        else:
            diffs[b] = np.corrcoef(y[idx], p_str[idx])[0, 1] - np.corrcoef(y[idx], p_snp[idx])[0, 1]
    diffs = diffs[~np.isnan(diffs)]
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    if lo > -0.05 and hi < 0.05:
        verdict = "Equivalent_CI95"
    elif lo > 0:
        verdict = "STR_Higher_CI95"
    elif hi < 0:
        verdict = "SNP_Higher_CI95"
    else:
        verdict = "Inconclusive_NoDiff"
    return lo, hi, verdict

# ---------------------------------------------------------
# 0. Load Core Data
# ---------------------------------------------------------
ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()
panel_90 = ph96.index[ph96["Group"] == "Panel"].astype(str).tolist()

K96 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0).loc[samples_96, samples_96]}
K90 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_90/K_23chr_full.csv", index_col=0).loc[panel_90, panel_90]}
for ch in range(1, 24):
    K96[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_96/K_LOCO_chr{ch}.csv", index_col=0).loc[samples_96, samples_96]
    K90[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_90/K_LOCO_chr{ch}.csv", index_col=0).loc[panel_90, panel_90]

ew96, ev96 = np.linalg.eigh(K96["scaf"].values)
pcs96 = pd.DataFrame(ev96[:, -3:][:, ::-1], index=samples_96, columns=["PC1", "PC2", "PC3"])

# ---------------------------------------------------------
# [1] Targeted Hypothesis-Driven SNP LOCO-GWAS on Same 73 Fruit Lipid Genes (±50 kb)
# ---------------------------------------------------------
print("=== [1] Targeted Hypothesis-Driven SNP LOCO-GWAS (Same 73 Fruit Lipid Genes, ±50 kb) ===", flush=True)
cand_fruit = pd.read_csv(os.path.join(OUT_DIR, "R10_01b_Prespecified_Fruit_Lipid_GenePanel.csv"))
cand_fruit["CHROM"] = cand_fruit["CHROM"].astype(str)

# Build merged ±50 kb query intervals per chromosome/scaffold
win_by_ch = {}
for _, r in cand_fruit.iterrows():
    win_by_ch.setdefault(r["CHROM"], []).append((max(1, int(r["Start"]) - 50000), int(r["End"]) + 50000, r["GeneID"], r["Pathway_Step"], int(r["Start"]), int(r["End"])))

with gzip.open(VCF_SNP, "rt") as fh:
    for line in fh:
        if line.startswith("#CHROM"):
            vcf_s = line.rstrip("\n").split("\t")[9:]; break
scol = [9 + vcf_s.index(s) for s in samples_96]

use_tabix = os.path.exists(VCF_SNP + ".tbi") or os.path.exists(VCF_SNP + ".csi")
snp_meta, snp_geno = [], []
seen_snps = set()

if use_tabix:
    for ch, ivs in win_by_ch.items():
        # merge overlapping query intervals for tabix
        s_ivs = sorted([(a, b) for a, b, *_ in ivs])
        merged = [s_ivs[0]]
        for a, b in s_ivs[1:]:
            if a <= merged[-1][1]: merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else: merged.append((a, b))
        for a, b in merged:
            try:
                out = subprocess.check_output(["tabix", VCF_SNP, f"{ch}:{a}-{b}"], text=True)
            except subprocess.CalledProcessError:
                continue
            for line in out.splitlines():
                p = line.split("\t")
                pos = int(p[1])
                key = (ch, pos)
                if key in seen_snps: continue
                seen_snps.add(key)
                # nearest gene in this chrom
                best_g, best_d, best_st = None, 10**9, ""
                for _, _, gid, stp, gs, ge in ivs:
                    d = 0 if (gs <= pos <= ge) else min(abs(pos - gs), abs(pos - ge))
                    if d < best_d: best_d, best_g, best_st = d, gid, stp
                if best_d <= 50000:
                    snp_meta.append((ch, pos, ch if ch in CHR_SET else "scaf", best_g, best_st, best_d))
                    snp_geno.append([GT_MAP.get(p[i][:3], 0.0) for i in scol])
else:
    ch_prefixes = tuple(sorted({f"{ch}\t" for ch in win_by_ch.keys()}))
    proc = subprocess.Popen(["gzip", "-dc", VCF_SNP], stdout=subprocess.PIPE, text=True, bufsize=1024*1024)
    for line in proc.stdout:
        if line[0] == "#" or not line.startswith(ch_prefixes): continue
        p = line.rstrip("\n").split("\t")
        ch, pos = p[0], int(p[1])
        ivs = win_by_ch.get(ch)
        if not ivs: continue
        best_g, best_d, best_st = None, 10**9, ""
        for _, _, gid, stp, gs, ge in ivs:
            d = 0 if (gs <= pos <= ge) else min(abs(pos - gs), abs(pos - ge))
            if d < best_d: best_d, best_g, best_st = d, gid, stp
        if best_d <= 50000:
            snp_meta.append((ch, pos, ch if ch in CHR_SET else "scaf", best_g, best_st, best_d))
            snp_geno.append([GT_MAP.get(p[i][:3], 0.0) for i in scol])
    proc.wait()

snp_info = pd.DataFrame(snp_meta, columns=["CHROM", "POS", "gkey", "GeneID", "Pathway_Step", "Dist_bp"])
G_snp = np.asarray(snp_geno, dtype=np.float64)
M_SNP = len(snp_info)
print(f"Extracted {M_SNP:,} SNPs within ±50 kb of {snp_info['GeneID'].nunique()} / {len(cand_fruit)} fruit lipid genes.", flush=True)
print(f"Targeted SNP Bonferroni (0.05 / m*Meff_LiJi): P < {0.05 / (M_SNP * MEFF_LIJI):.2e}", flush=True)

gkey_snp = {gk: grp.index.values for gk, grp in snp_info.groupby("gkey")}
snp_hits_liji = []
key_genes = {"OE9A120045": "KAS", "OE9A046773": "ACCase", "OE9A119597": "DGAT1"}
key_gene_best = []
tot_fdr05, tot_liji, tot_nyh, tot_sw = 0, 0, 0, 0

for tr in TRAITS_24:
    ys = ph96[tr].dropna(); oids = ys.index.astype(str).tolist()
    oidx = np.array([samples_96.index(s) for s in oids], dtype=int)
    yv = ys.values.astype(float)
    X3 = np.column_stack([np.ones(len(oids)), pcs96.loc[oids].values])

    pv = np.ones(M_SNP, dtype=float)
    bv = np.zeros(M_SNP, dtype=float)
    for gk, ia in gkey_snp.items():
        P_res, y_rot, r0, df = get_gls_proj(yv, X3, K96[gk].loc[oids, oids].values)
        Gr = G_snp[ia][:, oidx] @ P_res.T
        gtg = np.sum(Gr * Gr, axis=1); gty = Gr @ y_rot; ok = gtg > 1e-10
        r1 = np.where(ok, np.maximum(r0 - (gty * gty) / np.where(ok, gtg, 1.0), 1e-12), r0)
        pv[ia] = f_dist.sf(np.maximum(np.where(ok, (r0 - r1) / (r1 / df), 0.0), 0.0), 1, df)
        bv[ia] = np.where(ok, gty / np.where(ok, gtg, 1.0), 0.0)

    qv = bh_fdr(pv)
    sw_thr = 0.05 / (M_SNP * MEFF_LIJI)
    tot_fdr05 += int(np.sum(qv < 0.05))
    tot_liji  += int(np.sum(qv < 0.05 / MEFF_LIJI))
    tot_nyh   += int(np.sum(qv < 0.05 / MEFF_NYHOLT))
    tot_sw    += int(np.sum(pv < sw_thr))

    # Collect Li-Ji hits (best SNP per gene per trait)
    li_idx = np.where(qv < 0.05 / MEFF_LIJI)[0]
    if len(li_idx):
        sub_h = snp_info.iloc[li_idx].copy()
        sub_h["Trait"] = tr; sub_h["BETA"] = bv[li_idx]; sub_h["P"] = pv[li_idx]; sub_h["FDR_Targeted"] = qv[li_idx]
        sub_h["Pass_Nyholt"] = qv[li_idx] < (0.05 / MEFF_NYHOLT)
        sub_h["Pass_Bonf_SW"] = pv[li_idx] < sw_thr
        snp_hits_liji.append(sub_h.sort_values("P").groupby("GeneID", as_index=False).first())

    # Track best SNP in the 3 key genes specifically
    for gid, gname in key_genes.items():
        gi = snp_info.index[snp_info["GeneID"] == gid].values
        if not len(gi): continue
        bi = gi[int(np.argmin(pv[gi]))]
        key_gene_best.append({
            "Trait": tr, "Gene": gname, "GeneID": gid, "Best_SNP": f"{snp_info.loc[bi, 'CHROM']}:{snp_info.loc[bi, 'POS']}",
            "Dist_bp": int(snp_info.loc[bi, "Dist_bp"]), "P_SNP": pv[bi], "FDR_Targeted_SNP": qv[bi],
            "Pass_FDR05": bool(qv[bi] < 0.05), "Pass_LiJi": bool(qv[bi] < 0.05 / MEFF_LIJI),
            "Pass_Nyholt": bool(qv[bi] < 0.05 / MEFF_NYHOLT), "Pass_Bonf_SW": bool(pv[bi] < sw_thr)
        })

print(f"Targeted SNP summary across 24 traits: FDR<0.05 = {tot_fdr05:,} | Li-Ji = {tot_liji:,} | Nyholt = {tot_nyh:,} | Study-Wide Bonf = {tot_sw:,}", flush=True)
if snp_hits_liji:
    liji_df = pd.concat(snp_hits_liji, ignore_index=True).sort_values("P")
    liji_df.to_csv(os.path.join(OUT_DIR, "R11_01_Targeted_SNP_LiJi_GeneHits.csv"), index=False)
    print(f"Unique genes passing Targeted SNP Li-Ji (FDR < 0.00825): {liji_df['GeneID'].nunique()} genes ({len(liji_df)} gene-trait pairs)")
    print(liji_df.head(15)[["Trait", "GeneID", "Pathway_Step", "CHROM", "POS", "Dist_bp", "P", "FDR_Targeted", "Pass_Nyholt", "Pass_Bonf_SW"]].to_string(index=False), flush=True)
else:
    print("No SNPs passed Targeted Li-Ji threshold.", flush=True)

kg_df = pd.DataFrame(key_gene_best).sort_values("P_SNP")
kg_df.to_csv(os.path.join(OUT_DIR, "R11_02_Targeted_SNP_Best_in_KAS_ACCase_DGAT1.csv"), index=False)
print("\n--- Best Targeted SNP in KAS (OE9A120045), ACCase (OE9A046773), and DGAT1 (OE9A119597) ---")
print(kg_df.groupby("Gene", as_index=False).first().to_string(index=False), flush=True)
print("\n--- Specific Trait Matches for KAS (C16_0_DAF180/C16_0), ACCase (C16_1_DAF150), DGAT1 (C18_2_DAF150) ---")
print(kg_df[kg_df["Trait"].isin(["C16_0_DAF180", "C16_0", "C16_1_DAF150", "C18_2_DAF150"])].to_string(index=False), flush=True)

# Check Genome-Wide SNP hits file (P2_08) for KAS, ACCase, DGAT1
p2_snp = pd.read_csv("results/02_phase2_gwas/P2_08_SNP_LOCO_hits_FDR05_and_1e6.csv.gz", low_memory=False)
p2_snp["CHROM"] = p2_snp["CHROM"].astype(str); p2_snp["POS"] = p2_snp["POS"].astype(int)
print("\n--- Check Genome-Wide SNP Hits (P2_08) within ±50 kb of KAS, ACCase, DGAT1 (for SNP Paper Consistency) ---")
for gid, gname in key_genes.items():
    gr = cand_fruit[cand_fruit["GeneID"] == gid].iloc[0]
    sub = p2_snp[(p2_snp["CHROM"] == str(gr["CHROM"])) & (p2_snp["POS"] >= int(gr["Start"]) - 50000) & (p2_snp["POS"] <= int(gr["End"]) + 50000)]
    print(f"  {gname} ({gid}, {gr['CHROM']}:{gr['Start']}-{gr['End']}): {len(sub)} GW-SNP rows in P2_08 | Pass_FDR_Meff={int(sub['Pass_FDR_Meff'].sum()) if len(sub) else 0} | Min P={sub['P'].min() if len(sub) else 'None'}")

# ---------------------------------------------------------
# [2] 3-Year Stability REML (2022-2024) for 3 Genome-Wide DP>=5 Surviving Loci
# ---------------------------------------------------------
print("\n=== [2] 3-Year Tree-Level Stability REML for 3 Genome-Wide DP>=5 Surviving Loci ===", flush=True)
str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_info["CHROM"] = str_info["CHROM"].astype(str); str_info["POS"] = str_info["POS"].astype(int)
G_raw = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0).loc[str_info["LocusID"], samples_96].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
DP_mat = np.load(os.path.join(OUT_DIR, "R9_00_STR_DP_matrix_145836x96.npz"))["DP"]
G_dp5 = np.where(DP_mat >= 5, G_raw, np.nan)
loc_to_row = pd.Series(str_info.index.values, index=str_info["LocusID"]).to_dict()

raw = pd.read_csv("data/processed/phenotype/pheno_clean_v1.0.csv")
raw = raw[raw["GenoKey"].astype(str).isin(set(panel_90))].copy()
raw["Year_CE"] = raw["Year"].map(YEAR_MAP)
raw = raw[raw["Year_CE"].isin([2022, 2023, 2024]) & raw["DAF"].isin([150, 180])].copy()
if "lnOL" not in raw.columns: raw["lnOL"] = np.log(raw["C18_1"] / raw["C18_2"])
pcs90 = pd.read_csv("results/00_phase0_audit/loco_90/PCs_23chr.csv").set_index("IID")
depth_df = pd.read_csv("results/00_phase0_audit/P0_04_sample_depth_and_platform.csv").set_index("GenoKey")

gw_targets = [
    ("C16_1", "CACTIH010007321.1:21599", "scaf"),
    ("SFA",   "5:5911015",               "5"),
    ("SFA",   "3:31314311",              "3"),
]

p3_rows = []
for ctr, loc, gk in gw_targets:
    ri = loc_to_row[loc]
    g_ser = pd.Series(G_dp5[ri], index=samples_96).loc[panel_90]
    sub = raw[["GenoKey", "TreeKey", "Year_CE", "DAF", ctr]].dropna().copy().reset_index(drop=True)
    g_obs = g_ser.loc[sub["GenoKey"].values].values
    sub = sub.loc[~np.isnan(g_obs)].reset_index(drop=True)
    g = g_obs[~np.isnan(g_obs)]; g_c = g - g.mean()
    y = sub[ctr].values.astype(float); n = len(sub)

    y22 = (sub["Year_CE"] == 2022).astype(float).values - (sub["Year_CE"] == 2024).astype(float).values
    y23 = (sub["Year_CE"] == 2023).astype(float).values - (sub["Year_CE"] == 2024).astype(float).values
    st  = np.where(sub["DAF"] == 180, 0.5, -0.5)
    dp  = depth_df.loc[sub["GenoKey"].values, "Mean_STR_DP"].values
    X0  = np.column_stack([np.ones(n), y22, y23, st, y22*st, y23*st, pcs90.loc[sub["GenoKey"].values, ["PC1","PC2","PC3"]].values, (dp - dp.mean())/dp.std()])

    g_ids = sub["GenoKey"].unique().tolist(); g_map = {k: i for i, k in enumerate(g_ids)}
    Z_g = np.zeros((n, len(g_ids)))
    for i, k in enumerate(sub["GenoKey"].values): Z_g[i, g_map[k]] = 1.0
    Km = K90[gk].loc[g_ids, g_ids].values
    ew, ev = np.linalg.eigh(Km)
    V_g = Z_g @ ((ev * np.maximum(ew, 1e-6)[None, :]) @ ev.T) @ Z_g.T
    Z_gy = pd.get_dummies(sub["GenoKey"].astype(str) + "_" + sub["Year_CE"].astype(str), dtype=float).values
    V_gy = Z_gy @ Z_gy.T
    Z_t  = pd.get_dummies(sub["TreeKey"].astype(str), dtype=float).values
    V_t  = Z_t @ Z_t.T
    I_n  = np.eye(n)

    def neg_reml(lv):
        sg, sgy, stv, se = np.exp(lv)
        V = sg*V_g + sgy*V_gy + stv*V_t + se*I_n
        try: c, low = cho_factor(V, lower=True, check_finite=False)
        except np.linalg.LinAlgError: return 1e12
        ViX = cho_solve((c, low), X0, check_finite=False); Viy = cho_solve((c, low), y, check_finite=False)
        try: cx, lowx = cho_factor(X0.T @ ViX, lower=True, check_finite=False)
        except np.linalg.LinAlgError: return 1e12
        b = cho_solve((cx, lowx), X0.T @ Viy, check_finite=False); r = y - X0 @ b
        return 0.5*(2*np.sum(np.log(np.diag(c))) + 2*np.sum(np.log(np.diag(cx))) + float(r @ cho_solve((c, low), r, check_finite=False)))

    vy = np.var(y)
    res = minimize(neg_reml, np.log(np.maximum([0.5*vy, 0.1*vy, 0.1*vy, 0.3*vy], 1e-5)), method="L-BFGS-B", bounds=[(-12, 10)]*4)
    sg, sgy, stv, se = np.exp(res.x)
    V_hat = sg*V_g + sgy*V_gy + stv*V_t + se*I_n

    def gls_wald(yv, Xv, Vv, cols):
        c, low = cho_factor(Vv, lower=True, check_finite=False)
        ViX = cho_solve((c, low), Xv, check_finite=False)
        cov_b = np.linalg.inv(Xv.T @ ViX)
        b = cov_b @ (Xv.T @ cho_solve((c, low), yv, check_finite=False))
        r = yv - Xv @ b; df_r = len(yv) - Xv.shape[1]
        s2 = float(r @ cho_solve((c, low), r, check_finite=False)) / df_r
        C = s2 * cov_b; idx = np.array(cols, dtype=int)
        bs, Cs = b[idx], C[np.ix_(idx, idx)]
        Fv = float(bs @ np.linalg.solve(Cs, bs)) / len(idx)
        return bs, float(f_dist.sf(max(Fv, 0.0), len(idx), df_r))

    p0 = X0.shape[1]
    Xf = np.column_stack([X0, g_c, g_c*y22, g_c*y23, g_c*st])
    bm, pm = gls_wald(y, Xf, V_hat, [p0])
    _, pyr = gls_wald(y, Xf, V_hat, [p0+1, p0+2])
    _, pst = gls_wald(y, Xf, V_hat, [p0+3])

    yr_b = {}
    for yr in [2022, 2023, 2024]:
        m = (sub["Year_CE"].values == yr)
        Xyr = np.column_stack([np.ones(int(m.sum())), st[m], X0[m, 6:10], g_c[m]])
        by, _ = gls_wald(y[m], Xyr, V_hat[np.ix_(m, m)], [Xyr.shape[1]-1])
        yr_b[yr] = round(float(by[0]), 4)

    st_b = {}
    for daf in [150, 180]:
        m = (sub["DAF"].values == daf)
        Xst = np.column_stack([np.ones(int(m.sum())), y22[m], y23[m], X0[m, 6:10], g_c[m]])
        bs, _ = gls_wald(y[m], Xst, V_hat[np.ix_(m, m)], [Xst.shape[1]-1])
        st_b[daf] = round(float(bs[0]), 4)

    p3_rows.append({
        "Core_Trait": ctr, "LocusID": loc, "N_Obs": n, "N_Geno": sub["GenoKey"].nunique(),
        "BETA_Main": round(float(bm[0]), 4), "P_Main": pm,
        "P_STRxYear": pyr, "P_STRxStage": pst,
        "BETA_2022": yr_b[2022], "BETA_2023": yr_b[2023], "BETA_2024": yr_b[2024],
        "Same_Dir_3Yr": len({np.sign(yr_b[yr]) for yr in [2022, 2023, 2024]}) == 1,
        "BETA_150DAF": st_b[150], "BETA_180DAF": st_b[180]
    })

p3_df = pd.DataFrame(p3_rows)
p3_df.to_csv(os.path.join(OUT_DIR, "R11_03_Phase3_Stability_3_GW_DP5_Loci.csv"), index=False)
print(p3_df.to_string(index=False), flush=True)

# ---------------------------------------------------------
# [3] Genomic Prediction (CV1, CV00, Leave-One-Cluster-Out) & K_STR_DP5 Correlation (77,883 STRs)
# ---------------------------------------------------------
print("\n=== [3] Genomic Prediction with Primary DP>=5 STR Set (77,883 STRs) ===", flush=True)
miss_ok = np.isnan(G_dp5).mean(axis=1) <= 0.20
c_ok = np.array([len(np.round(r[~np.isnan(r)], 2)) - np.unique(np.round(r[~np.isnan(r)], 2), return_counts=True)[1].max() if np.any(~np.isnan(r)) else 0 for r in G_dp5]) >= 5
G_keep = G_dp5[miss_ok & c_ok]
# Explicit locus-mean imputation after DP>=5 masking
rm = np.nanmean(G_keep, axis=1, keepdims=True)
G_imp = np.where(np.isnan(G_keep), rm, G_keep)
sd = G_imp.std(axis=1, keepdims=True)
G_imp = G_imp[sd[:, 0] > 1e-6]
Z_dp5 = (G_imp - G_imp.mean(axis=1, keepdims=True)) / G_imp.std(axis=1, keepdims=True)
K_str_96 = (Z_dp5.T @ Z_dp5) / Z_dp5.shape[0]

iu96 = np.triu_indices(len(samples_96), k=1)
r_k96, _ = pearsonr(K96["scaf"].values[iu96], K_str_96[iu96])
rho_k96, _ = spearmanr(K96["scaf"].values[iu96], K_str_96[iu96])
print(f"K_SNP (639,796 pruned SNPs) vs K_STR_DP5 ({Z_dp5.shape[0]:,} STRs; ratio {639796/Z_dp5.shape[0]:.2f}x): Pearson r = {r_k96:.4f}, Spearman rho = {rho_k96:.4f}", flush=True)

# Extract Panel90 submatrices
p90_idx = np.array([samples_96.index(s) for s in panel_90])
K_str_90 = pd.DataFrame(K_str_96[np.ix_(p90_idx, p90_idx)], index=panel_90, columns=panel_90)
K_snp_90 = K90["scaf"]
clusters = pd.read_csv("results/05_phase5_gp/P5_00_Panel90_Genetic_Clusters_K4.csv").set_index("GenoKey")["Cluster_K4"]

gp_rows = []
# (a) CV1: 5-fold CV x 20 repeats on Panel90
rng = np.random.default_rng(2025)
for tr in CORE_8:
    ys = ph96.loc[panel_90, tr].dropna()
    ids = ys.index.tolist(); y = ys.values.astype(float); n = len(ids)
    Ks = K_snp_90.loc[ids, ids].values; Kt = K_str_90.loc[ids, ids].values
    r_s_list, r_t_list = [], []
    all_y, all_ps, all_pt = [], [], []
    for rep in range(20):
        perm = rng.permutation(n)
        folds = np.array_split(perm, 5)
        ps_rep, pt_rep = np.zeros(n), np.zeros(n)
        for te in folds:
            tr_i = np.setdiff1d(np.arange(n), te)
            ps_rep[te] = gblup_predict(Ks[np.ix_(tr_i, tr_i)], Ks[np.ix_(te, tr_i)], y[tr_i])
            pt_rep[te] = gblup_predict(Kt[np.ix_(tr_i, tr_i)], Kt[np.ix_(te, tr_i)], y[tr_i])
        r_s_list.append(pearsonr(y, ps_rep)[0]); r_t_list.append(pearsonr(y, pt_rep)[0])
        all_y.append(y); all_ps.append(ps_rep); all_pt.append(pt_rep)
    diffs = np.array(r_t_list) - np.array(r_s_list)
    # Paired bootstrap across 20 repeats (mean) + pooled prediction bootstrap
    lo, hi, verd = boot_diff_ci(np.concatenate(all_y), np.concatenate(all_ps), np.concatenate(all_pt), n_boot=500)
    gp_rows.append({
        "Scenario": "CV1_5x20", "Trait": tr, "N": n,
        "r_SNP": round(float(np.mean(r_s_list)), 4), "r_STR_DP5": round(float(np.mean(r_t_list)), 4),
        "Delta_r": round(float(np.mean(diffs)), 4), "CI95_Lo": round(lo, 4), "CI95_Hi": round(hi, 4), "Verdict": verd
    })

# (b) CV00: Train 2022-2023 on 4/5 genotypes, test 2024 on held-out 1/5 genotypes (5-fold x 20 repeats)
for tr in CORE_8:
    y2223 = raw[raw["Year_CE"].isin([2022, 2023])].groupby("GenoKey")[tr].mean().dropna()
    y2024 = raw[raw["Year_CE"] == 2024].groupby("GenoKey")[tr].mean().dropna()
    ids = sorted(set(y2223.index).intersection(set(y2024.index)))
    n = len(ids); ytr_all = y2223.loc[ids].values; yte_all = y2024.loc[ids].values
    Ks = K_snp_90.loc[ids, ids].values; Kt = K_str_90.loc[ids, ids].values
    r_s_list, r_t_list = [], []
    all_y, all_ps, all_pt = [], [], []
    for rep in range(20):
        perm = rng.permutation(n); folds = np.array_split(perm, 5)
        ps_rep, pt_rep = np.zeros(n), np.zeros(n)
        for te in folds:
            tr_i = np.setdiff1d(np.arange(n), te)
            ps_rep[te] = gblup_predict(Ks[np.ix_(tr_i, tr_i)], Ks[np.ix_(te, tr_i)], ytr_all[tr_i])
            pt_rep[te] = gblup_predict(Kt[np.ix_(tr_i, tr_i)], Kt[np.ix_(te, tr_i)], ytr_all[tr_i])
        r_s_list.append(pearsonr(yte_all, ps_rep)[0]); r_t_list.append(pearsonr(yte_all, pt_rep)[0])
        all_y.append(yte_all); all_ps.append(ps_rep); all_pt.append(pt_rep)
    lo, hi, verd = boot_diff_ci(np.concatenate(all_y), np.concatenate(all_ps), np.concatenate(all_pt), n_boot=500)
    gp_rows.append({
        "Scenario": "CV00_NewGeno24", "Trait": tr, "N": n,
        "r_SNP": round(float(np.mean(r_s_list)), 4), "r_STR_DP5": round(float(np.mean(r_t_list)), 4),
        "Delta_r": round(float(np.mean(r_t_list) - np.mean(r_s_list)), 4), "CI95_Lo": round(lo, 4), "CI95_Hi": round(hi, 4), "Verdict": verd
    })

# (c) Leave-One-Cluster-Out (K=4)
for tr in CORE_8:
    ys = ph96.loc[panel_90, tr].dropna(); ids = ys.index.tolist(); y = ys.values.astype(float); n = len(ids)
    cl = clusters.loc[ids].values
    Ks = K_snp_90.loc[ids, ids].values; Kt = K_str_90.loc[ids, ids].values
    ps, pt = np.zeros(n), np.zeros(n)
    for k in sorted(np.unique(cl)):
        te = np.where(cl == k)[0]; tr_i = np.where(cl != k)[0]
        ps[te] = gblup_predict(Ks[np.ix_(tr_i, tr_i)], Ks[np.ix_(te, tr_i)], y[tr_i])
        pt[te] = gblup_predict(Kt[np.ix_(tr_i, tr_i)], Kt[np.ix_(te, tr_i)], y[tr_i])
    rs, rt = float(pearsonr(y, ps)[0]), float(pearsonr(y, pt)[0])
    lo, hi, verd = boot_diff_ci(y, ps, pt, n_boot=1000)
    gp_rows.append({
        "Scenario": "LeaveOneClusterOut", "Trait": tr, "N": n,
        "r_SNP": round(rs, 4), "r_STR_DP5": round(rt, 4),
        "Delta_r": round(rt - rs, 4), "CI95_Lo": round(lo, 4), "CI95_Hi": round(hi, 4), "Verdict": verd
    })

gp_df = pd.DataFrame(gp_rows)
gp_df.to_csv(os.path.join(OUT_DIR, "R11_04_Genomic_Prediction_DP5_77883STRs.csv"), index=False)
print(gp_df.to_string(index=False), flush=True)
print("\n=== ALL FINAL RECONCILIATION ANALYSES COMPLETE ===", flush=True)
