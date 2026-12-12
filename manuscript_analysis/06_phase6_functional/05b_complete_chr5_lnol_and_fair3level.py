#!/usr/bin/env python3
import os, glob, gzip, subprocess
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import f as f_dist

OUT_DIR = "results/06b_revisions"
MEFF = 6.06
CORE_8 = ["C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "SFA", "MUFA", "lnOL"]
TRAITS_24 = [t for c in CORE_8 for t in (c, f"{c}_DAF150", f"{c}_DAF180")]
CHR_SET = set(str(i) for i in range(1, 24))
YEAR_MAP = {1401: 2022, 1402: 2023, 1403: 2024}
VCF_SNP = "data/processed/snp/olive_96_imputed_maf05.vcf.gz"
GT_MAP = {"0|0": 0.0, "0/0": 0.0, "0|1": 1.0, "1|0": 1.0, "0/1": 1.0, "1/0": 1.0, "1|1": 2.0, "1/1": 2.0}

ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()
panel_90 = ph96.index[ph96["Group"] == "Panel"].astype(str).tolist()

str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_info["CHROM"] = str_info["CHROM"].astype(str)
str_info["POS"] = str_info["POS"].astype(int)
str_info["gkey"] = np.where(str_info["CHROM"].isin(CHR_SET), str_info["CHROM"], "scaf")
str_mat = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0).loc[str_info["LocusID"], samples_96]
G_str_raw = str_mat.apply(pd.to_numeric, errors="coerce").values.astype(np.float64)

K96 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0).loc[samples_96, samples_96]}
for ch in range(1, 24):
    K96[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_96/K_LOCO_chr{ch}.csv", index_col=0).loc[samples_96, samples_96]
pcs96 = pd.read_csv("results/00_phase0_audit/loco_96/PCs_23chr.csv").set_index("IID")

# =========================================================
# [1] PHASE 3: Tree-Level Stability REML for 5:16811562 (C18_2)
# =========================================================
print("=== [1] Phase 3 Tree-Level Stability REML for 5:16811562 (C18_2) ===", flush=True)
raw = pd.read_csv("data/processed/phenotype/pheno_clean_v1.0.csv")
raw = raw[raw["GenoKey"].astype(str).isin(set(panel_90))].copy()
raw["Year_CE"] = raw["Year"].map(YEAR_MAP)
raw = raw[raw["Year_CE"].isin([2022, 2023, 2024]) & raw["DAF"].isin([150, 180])].copy()
pcs90 = pd.read_csv("results/00_phase0_audit/loco_90/PCs_23chr.csv").set_index("IID")
depth_df = pd.read_csv("results/00_phase0_audit/P0_04_sample_depth_and_platform.csv").set_index("GenoKey")
K90_ch5 = pd.read_csv("results/00_phase0_audit/loco_90/K_LOCO_chr5.csv", index_col=0)

sub = raw[["GenoKey", "TreeKey", "Year_CE", "DAF", "C18_2"]].dropna().copy().reset_index(drop=True)
g_ser = pd.to_numeric(str_mat.loc["5:16811562", panel_90], errors="coerce")
g_obs = g_ser.loc[sub["GenoKey"].values].values
sub = sub.loc[~np.isnan(g_obs)].reset_index(drop=True)
g = g_obs[~np.isnan(g_obs)]
g_c = g - np.mean(g)
y = sub["C18_2"].values.astype(float)
n = len(sub)

y22 = (sub["Year_CE"] == 2022).astype(float).values - (sub["Year_CE"] == 2024).astype(float).values
y23 = (sub["Year_CE"] == 2023).astype(float).values - (sub["Year_CE"] == 2024).astype(float).values
st  = np.where(sub["DAF"] == 180, 0.5, -0.5)
dp  = depth_df.loc[sub["GenoKey"].values, "Mean_STR_DP"].values
X0  = np.column_stack([np.ones(n), y22, y23, st, y22*st, y23*st, pcs90.loc[sub["GenoKey"].values, ["PC1","PC2","PC3"]].values, (dp - dp.mean())/dp.std()])

g_ids = sub["GenoKey"].unique().tolist()
g_map = {k: i for i, k in enumerate(g_ids)}
Z_g = np.zeros((n, len(g_ids)))
for i, k in enumerate(sub["GenoKey"].values): Z_g[i, g_map[k]] = 1.0
Km = K90_ch5.loc[g_ids, g_ids].values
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
    ViX = cho_solve((c, low), X0, check_finite=False)
    Viy = cho_solve((c, low), y, check_finite=False)
    try: cx, lowx = cho_factor(X0.T @ ViX, lower=True, check_finite=False)
    except np.linalg.LinAlgError: return 1e12
    b = cho_solve((cx, lowx), X0.T @ Viy, check_finite=False)
    r = y - X0 @ b
    return 0.5 * (2*np.sum(np.log(np.diag(c))) + 2*np.sum(np.log(np.diag(cx))) + float(r @ cho_solve((c, low), r, check_finite=False)))

vy = np.var(y)
res = minimize(neg_reml, np.log(np.maximum([0.5*vy, 0.1*vy, 0.1*vy, 0.3*vy], 1e-5)), method="L-BFGS-B", bounds=[(-12, 10)]*4)
sg, sgy, stv, se = np.exp(res.x)
V_hat = sg*V_g + sgy*V_gy + stv*V_t + se*I_n

def gls_wald(yv, Xv, Vv, cols):
    c, low = cho_factor(Vv, lower=True, check_finite=False)
    ViX = cho_solve((c, low), Xv, check_finite=False)
    cov_b = np.linalg.inv(Xv.T @ ViX)
    b = cov_b @ (Xv.T @ cho_solve((c, low), yv, check_finite=False))
    r = yv - Xv @ b
    df_r = len(yv) - Xv.shape[1]
    s2 = float(r @ cho_solve((c, low), r, check_finite=False)) / df_r
    C = s2 * cov_b
    idx = np.array(cols, dtype=int)
    bs, Cs = b[idx], C[np.ix_(idx, idx)]
    Fv = float(bs @ np.linalg.solve(Cs, bs)) / len(idx)
    return bs, np.sqrt(np.diag(Cs)), Fv, float(f_dist.sf(max(Fv, 0.0), len(idx), df_r))

p0 = X0.shape[1]
Xf = np.column_stack([X0, g_c, g_c*y22, g_c*y23, g_c*st])
bm, sem, _, pm = gls_wald(y, Xf, V_hat, [p0])
_, _, Fyr, pyr = gls_wald(y, Xf, V_hat, [p0+1, p0+2])
bst, sest, Fst, pst = gls_wald(y, Xf, V_hat, [p0+3])

yr_b = {}
for yr in [2022, 2023, 2024]:
    m = (sub["Year_CE"].values == yr)
    Xyr = np.column_stack([np.ones(int(m.sum())), st[m], X0[m, 6:10], g_c[m]])
    by, sey, _, py = gls_wald(y[m], Xyr, V_hat[np.ix_(m, m)], [Xyr.shape[1]-1])
    yr_b[yr] = (round(float(by[0]), 4), round(float(sey[0]), 4), float(py))

st_b = {}
for daf in [150, 180]:
    m = (sub["DAF"].values == daf)
    Xst = np.column_stack([np.ones(int(m.sum())), y22[m], y23[m], X0[m, 6:10], g_c[m]])
    bs, ses, _, ps = gls_wald(y[m], Xst, V_hat[np.ix_(m, m)], [Xst.shape[1]-1])
    st_b[daf] = (round(float(bs[0]), 4), round(float(ses[0]), 4), float(ps))

same3 = len({np.sign(yr_b[yr][0]) for yr in [2022, 2023, 2024]}) == 1
p3_row = pd.DataFrame([{
    "Core_Trait": "C18_2", "LocusID": "5:16811562", "N_Obs": n, "N_Geno": sub["GenoKey"].nunique(),
    "BETA_Main": round(float(bm[0]), 4), "SE_Main": round(float(sem[0]), 4), "P_Main": pm,
    "P_STRxYear": pyr, "BETA_STRxStage": round(float(bst[0]), 4), "P_STRxStage": pst,
    "BETA_2022": yr_b[2022][0], "BETA_2023": yr_b[2023][0], "BETA_2024": yr_b[2024][0],
    "Same_Dir_3Yr": same3, "BETA_150DAF": st_b[150][0], "BETA_180DAF": st_b[180][0]
}])
p3_row.to_csv(os.path.join(OUT_DIR, "R7_02_Phase3_Stability_5_16811562.csv"), index=False)
print(p3_row.to_string(index=False), flush=True)

# =========================================================
# [2] PHASE 4: Joint SuSiE & Stepwise Conditional for (C18_2_DAF150, 5:16811562) & (lnOL_DAF180, 20:1419891)
# =========================================================
print("\n=== [2] Phase 4 Joint SuSiE for (C18_2_DAF150, 5:16811562) & (lnOL_DAF180, 20:1419891) ===", flush=True)
targets_p4 = [("C18_2_DAF150", "5:16811562", "5", 16811562), ("lnOL_DAF180", "20:1419891", "20", 1419891)]
win_snps = {loc: [] for _, loc, _, _ in targets_p4}

with gzip.open(VCF_SNP, "rt") as fh:
    for line in fh:
        if line.startswith("#CHROM"):
            vcf_s = line.rstrip("\n").split("\t")[9:]
            break
col_idx = [9 + vcf_s.index(s) for s in samples_96]

use_tabix = os.path.exists(VCF_SNP + ".tbi") or os.path.exists(VCF_SNP + ".csi")
if use_tabix:
    for _, loc, ch, pos in targets_p4:
        reg = f"{ch}:{max(1, pos-250000)}-{pos+250000}"
        out = subprocess.check_output(["tabix", VCF_SNP, reg], text=True)
        for line in out.splitlines():
            p = line.split("\t")
            win_snps[loc].append([GT_MAP.get(p[i][:3], 0.0) for i in col_idx])
else:
    proc = subprocess.Popen(["gzip", "-dc", VCF_SNP], stdout=subprocess.PIPE, text=True, bufsize=1024*1024)
    for line in proc.stdout:
        if line[0] == "#": continue
        if not (line.startswith("5\t") or line.startswith("20\t")): continue
        p = line.rstrip("\n").split("\t")
        ch, pos = p[0], int(p[1])
        for _, loc, tch, tpos in targets_p4:
            if ch == tch and abs(pos - tpos) <= 250000:
                win_snps[loc].append([GT_MAP.get(p[i][:3], 0.0) for i in col_idx])
    proc.wait()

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
    return Vis - Q @ (Q.T @ Vis)

def prune99(G):
    Xc = G - G.mean(0, keepdims=True); sd = Xc.std(0)
    kv = np.where(sd > 1e-6)[0]
    Xu = Xc[:, kv] / (sd[kv] * np.sqrt(G.shape[0]))
    kept, kvecs = [], []
    for i in range(len(kv)):
        v = Xu[:, i]
        if kvecs and np.max((v @ np.column_stack(kvecs[-50:]))**2) > 0.99:
            continue
        kept.append(kv[i]); kvecs.append(v)
    return np.array(kept, dtype=int)

def run_susie(X, yv, pi, L=5):
    nn, pp = X.shape
    yv = yv - yv.mean()
    Xs = X - X.mean(0, keepdims=True); sd = Xs.std(0)
    Xs = Xs / np.where(sd > 1e-8, sd, 1.0)
    dx = np.sum(Xs**2, axis=0)
    s2 = float(np.var(yv)); alpha = np.zeros((L, pp)); mu1 = np.zeros((L, pp)); mu2 = np.zeros((L, pp)); Xr = np.zeros(nn)
    log_pi = np.log(np.maximum(pi, 1e-300))
    for _ in range(150):
        ao = alpha.copy()
        for l in range(L):
            Xr -= Xs @ (alpha[l]*mu1[l])
            rl = yv - Xr
            bh = (Xs.T @ rl) / dx; sh2 = s2 / dx
            def nlbf(lv):
                V = np.exp(lv)
                lbf = 0.5*(np.log(sh2/(V+sh2)) + bh**2*(1/sh2 - 1/(V+sh2)))
                z = log_pi + lbf; m = z.max()
                return -(m + np.log(np.sum(np.exp(z - m))))
            opt = minimize_scalar(nlbf, bounds=(-10, 4), method="bounded")
            if -opt.fun <= 0:
                alpha[l], mu1[l], mu2[l] = pi.copy(), 0.0, 0.0
            else:
                V = float(np.exp(opt.x))
                lbf = 0.5*(np.log(sh2/(V+sh2)) + bh**2*(1/sh2 - 1/(V+sh2)))
                z = log_pi + lbf; z -= z.max(); w = np.exp(z); alpha[l] = w/w.sum()
                pv = 1.0/(1/V + 1/sh2); mu1[l] = (pv/sh2)*bh; mu2[l] = pv + mu1[l]**2
            Xr += Xs @ (alpha[l]*mu1[l])
        vt = sum(float(np.sum(dx*alpha[l]*mu2[l]) - np.sum((Xs@(alpha[l]*mu1[l]))**2)) for l in range(L))
        s2 = max((float(np.sum((yv-Xr)**2)) + max(vt, 0.0))/nn, 1e-6*float(np.var(yv)))
        if np.max(np.abs(alpha - ao)) < 1e-4: break
    return 1.0 - np.prod(1.0 - alpha, axis=0)

p4_rows = []
for tr, loc, ch, pos in targets_p4:
    ys = ph96[tr].dropna(); oids = ys.index.tolist(); oidx = np.array([samples_96.index(s) for s in oids])
    yv = ys.values.astype(float)
    Xc = np.column_stack([np.ones(len(oids)), pcs96.loc[oids, ["PC1","PC2","PC3"]].values])
    P_res = get_p_res(yv, Xc, K96[ch].loc[oids, oids].values)
    y_rot = P_res @ yv

    w_str_idx = str_info.index[(str_info["CHROM"] == ch) & (np.abs(str_info["POS"] - pos) <= 250000)].values
    w_str_ids = str_info.loc[w_str_idx, "LocusID"].tolist()
    Gs = G_str_raw[w_str_idx][:, oidx].T
    Gs = np.where(np.isnan(Gs), np.nanmean(Gs, axis=0, keepdims=True), Gs)
    keep = Gs.std(0) > 1e-6; Gs = Gs[:, keep]; w_str_ids = [w_str_ids[i] for i in range(len(w_str_ids)) if keep[i]]
    lead_col = w_str_ids.index(loc); n_str = len(w_str_ids)

    Gn_raw = np.asarray(win_snps[loc], dtype=np.float64)[:, oidx].T
    Gn = Gn_raw[:, prune99(Gn_raw)]; n_snp = Gn.shape[1]
    Xj_rot = P_res @ np.hstack([Gs, Gn])
    pt = Xj_rot.shape[1]

    pip_u = run_susie(Xj_rot, y_rot, np.full(pt, 1.0/pt))
    pip_b = run_susie(Xj_rot, y_rot, np.concatenate([np.full(n_str, 0.5/n_str), np.full(n_snp, 0.5/n_snp)]))

    # Stepwise 5-SNP conditional
    Xs_rot = Xj_rot[:, n_str:]; gl_rot = Xj_rot[:, lead_col]
    sel = []
    for _ in range(5):
        if sel:
            Qs, _ = np.linalg.qr(Xs_rot[:, sel])
            ys_c = y_rot - Qs @ (Qs.T @ y_rot); Xc_c = Xs_rot - Qs @ (Qs.T @ Xs_rot)
        else:
            ys_c, Xc_c = y_rot, Xs_rot
        gtg = np.sum(Xc_c**2, 0); gty = Xc_c.T @ ys_c; ok = gtg > 1e-8
        if sel: ok[sel] = False
        dfc = len(y_rot) - Xc.shape[1] - len(sel) - 1; r0 = float(ys_c @ ys_c)
        r1 = np.maximum(r0 - gty[ok]**2/gtg[ok], 1e-12)
        fv = ((r0 - r1)/(r1/dfc)); bj = int(np.argmax(fv))
        if f_dist.sf(fv[bj], 1, dfc) < 0.01: sel.append(int(np.where(ok)[0][bj]))
        else: break
    if sel:
        Qs, _ = np.linalg.qr(Xs_rot[:, sel])
        yc = y_rot - Qs @ (Qs.T @ y_rot); gc = gl_rot - Qs @ (Qs.T @ gl_rot)
    else:
        yc, gc = y_rot, gl_rot
    dff = len(y_rot) - Xc.shape[1] - len(sel) - 1; r0 = float(yc @ yc)
    r1 = max(r0 - (float(gc @ yc)**2)/float(gc @ gc), 1e-12)
    p_cond = float(f_dist.sf(((r0 - r1)/(r1/dff)), 1, dff))

    p4_rows.append({
        "Trait": tr, "LocusID": loc, "N_Win_STR": n_str, "N_Win_SNP_Pruned99": n_snp,
        "N_Stepwise_SNPs": len(sel), "P_Cond_Stepwise": p_cond,
        "Unif_LeadSTR_PIP": round(float(pip_u[lead_col]), 4), "Unif_SumPIP_STR": round(float(pip_u[:n_str].sum()), 3),
        "Bal_LeadSTR_PIP": round(float(pip_b[lead_col]), 4), "Bal_SumPIP_STR": round(float(pip_b[:n_str].sum()), 3)
    })

p4_df = pd.DataFrame(p4_rows)
p4_df.to_csv(os.path.join(OUT_DIR, "R7_03_Phase4_SuSiE_5_16811562_and_lnOL180.csv"), index=False)
print(p4_df.to_string(index=False), flush=True)

# =========================================================
# [3] Updated Fair 3-Level STR (Carriers >= 5) vs. SNP Comparison
# =========================================================
print("\n=== [3] Updating Fair 3-Level STR (Carriers >= 5) vs. SNP Comparison ===", flush=True)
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

def clump_regions(df_hits, win=50000):
    regs = []
    if len(df_hits) == 0: return regs
    for ch, grp in df_hits.groupby("CHROM"):
        ps = np.sort(grp["POS"].astype(int).unique())
        s, e = ps[0], ps[0]
        for p in ps[1:]:
            if p - e <= win: e = p
            else: regs.append((str(ch), int(s), int(e))); s, e = p, p
        regs.append((str(ch), int(s), int(e)))
    return regs

# Recompute 3-tier STR hits under Carriers >= 5 across 24 traits
c96 = count_c(G_str_raw)
gkey_g = {gk: grp.index.values for gk, grp in str_info[c96 >= 5].groupby("gkey")}
str_fdr05, str_disc, str_sw = [], [], []
for tr in TRAITS_24:
    ys = ph96[tr].dropna(); oids = ys.index.tolist(); oidx = np.array([samples_96.index(s) for s in oids])
    yv = ys.values.astype(float); Xc = np.column_stack([np.ones(len(oids)), pcs96.loc[oids, ["PC1","PC2","PC3"]].values])
    Gt = G_str_raw[:, oidx]; ct = count_c(Gt)
    pv = np.ones(len(str_info)); tm = np.zeros(len(str_info), dtype=bool)
    for gk, ia in gkey_g.items():
        iok = ia[ct[ia] >= 5]
        if not len(iok): continue
        tm[iok] = True
        P_res = get_p_res(yv, Xc, K96[gk].loc[oids, oids].values); y_rot = P_res @ yv; r0 = float(y_rot @ y_rot); df = len(oids) - 5
        Gs = Gt[iok]; rm = np.nanmean(Gs, 1, keepdims=True); Gr = np.where(np.isnan(Gs), rm, Gs) @ P_res.T
        gtg = np.sum(Gr*Gr, 1); gty = Gr @ y_rot; ok = gtg > 1e-10
        r1 = np.where(ok, np.maximum(r0 - gty**2/np.where(ok, gtg, 1.0), 1e-12), r0)
        pv[iok] = f_dist.sf(np.maximum(np.where(ok, (r0 - r1)/(r1/df), 0.0), 0.0), 1, df)
    ti = np.where(tm)[0]; qv = bh_fdr(pv[ti]); sw_thr = 0.05 / (len(ti) * MEFF)
    for mask_l, bucket in [(qv < 0.05, str_fdr05), (qv < 0.05/MEFF, str_disc), (pv[ti] < sw_thr, str_sw)]:
        sel_i = ti[mask_l]
        for i in sel_i:
            bucket.append({"Trait": tr, "CHROM": str(str_info.loc[i, "CHROM"]), "POS": int(str_info.loc[i, "POS"])})

# Load saved Phase 2B SNP hits table
snp_hit_files = sorted(glob.glob("results/02_phase2_gwas/*SNP*hits*.csv*") + glob.glob("results/02_phase2_gwas/*snp*hits*.csv*"))
print("Found Phase 2B SNP hits file(s):", snp_hit_files)
snp_df = pd.read_csv(snp_hit_files[0], low_memory=False)
snp_df["CHROM"] = snp_df["CHROM"].astype(str)
snp_df["POS"] = snp_df["POS"].astype(int)

# Identify boolean/tier columns in SNP hits table
fdr_col = [c for c in snp_df.columns if "fdr" in c.lower() and "meff" not in c.lower() and "pass" not in c.lower()]
p_col   = [c for c in snp_df.columns if c.upper() in ("P", "P_VAL", "PVAL")]
print("SNP table columns:", snp_df.columns.tolist())

snp_fdr05 = snp_df[snp_df[fdr_col[0]] < 0.05] if fdr_col else snp_df
snp_disc  = snp_df[snp_df[fdr_col[0]] < (0.05 / MEFF)] if fdr_col else snp_df
snp_sw    = snp_df[snp_df[p_col[0]] < (0.05 / (12677998 * MEFF))] if p_col else snp_df.head(0)

fair_rows = []
for name, s_list, snp_sub in [
    ("Discovery (FDR < 0.05/Meff)", str_disc, snp_disc),
    ("Per-trait FDR < 0.05", str_fdr05, snp_fdr05),
    ("Study-Wide FWER (0.05 / m*Meff)", str_sw, snp_sw),
]:
    df_s = pd.DataFrame(s_list)
    r_str = clump_regions(df_s, 50000)
    r_snp = clump_regions(snp_sub, 50000)
    ov = 0
    for ch, s1, e1 in r_str:
        if any(c2 == ch and (s1 - 50000 <= e2) and (e1 + 50000 >= s2) for c2, s2, e2 in r_snp):
            ov += 1
    excl = len(r_str) - ov
    fair_rows.append({
        "Threshold_Tier": name,
        "STR_Associations_Cge5": len(df_s), "STR_Regions_50kb": len(r_str),
        "SNP_Associations": len(snp_sub), "SNP_Regions_50kb": len(r_snp),
        "STR_Regions_Overlapping_SNP_50kb": ov, "STR_Exclusive_Regions": excl,
        "STR_Exclusive_Pct": round(excl / len(r_str) * 100.0, 1) if len(r_str) else 0.0
    })

fair_df = pd.DataFrame(fair_rows)
fair_df.to_csv(os.path.join(OUT_DIR, "R7_04_Fair_3Level_STR_Cge5_vs_SNP.csv"), index=False)
print(fair_df.to_string(index=False), flush=True)
print("\n=== ALL SUPPLEMENTAL CHECKS COMPLETE ===", flush=True)
