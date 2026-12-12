#!/usr/bin/env python3
import os, gzip, subprocess
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import f as f_dist

OUT_DIR = "results/06b_revisions"
VCF_SNP = "data/processed/snp/olive_96_imputed_maf05.vcf.gz"
CHR_SET = set(str(i) for i in range(1, 24))
YEAR_MAP = {1401: 2022, 1402: 2023, 1403: 2024}
GT_MAP = {"0|0": 0.0, "0/0": 0.0, "0|1": 1.0, "1|0": 1.0, "0/1": 1.0, "1/0": 1.0, "1|1": 2.0, "1/1": 2.0}

TARGETS = [
    ("C16_0_DAF180", "C16_0", "19:16089527",               "19",                16089527, "OE9A120045"),
    ("C16_1_DAF150", "C16_1", "CACTIH010007609.1:155431",  "CACTIH010007609.1", 155431,   "OE9A046773"),
    ("C18_2_DAF150", "C18_2", "21:12157293",               "21",                12157293, "OE9A119597"),
]

# ---------------------------------------------------------
# 0. Exact Gene Annotation & Expression (6-Tissue + Mari/Shengeh)
# ---------------------------------------------------------
print("=== [0] Exact Gene Annotations & Expression for 3 Targeted Lipid Hits ===", flush=True)
cand_df = pd.read_csv(os.path.join(OUT_DIR, "R10_01b_Prespecified_Fruit_Lipid_GenePanel.csv")).set_index("GeneID")
tpm6 = pd.read_csv(os.path.join(OUT_DIR, "R6_01_Farga_OE9_6Tissue_Exonic_TPM.csv.gz")).set_index("Gene_ID")
ms   = pd.read_csv(os.path.join(OUT_DIR, "R6_02_Mari_vs_Shengeh_Exonic_TPM.csv.gz")).set_index("Gene_ID")
tissues = ["Fruit", "Flower", "Leaf", "Stem", "Meristem", "Root"]

for tr, ctr, lid, ch, pos, gid in TARGETS:
    ann = cand_df.loc[gid, "Annotation"] if gid in cand_df.index else ""
    step = cand_df.loc[gid, "Pathway_Step"] if gid in cand_df.index else ""
    ftpm = round(float(tpm6.loc[gid, "Fruit"]), 2) if gid in tpm6.index else np.nan
    top_t = str(tpm6.loc[gid, tissues].idxmax()) if gid in tpm6.index else ""
    mtpm = round(float(ms.loc[gid, "Mari_TPM"]), 2) if gid in ms.index else np.nan
    stpm = round(float(ms.loc[gid, "Shengeh_TPM"]), 2) if gid in ms.index else np.nan
    print(f"• {lid} ({tr}) -> {gid} [{step}] | Fruit={ftpm} TPM (Top={top_t}) | Mari={mtpm}, Shengeh={stpm}")
    print(f"    {ann}")

# ---------------------------------------------------------
# 1. Load Core Matrices
# ---------------------------------------------------------
ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()
panel_90 = ph96.index[ph96["Group"] == "Panel"].astype(str).tolist()
str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_info["CHROM"] = str_info["CHROM"].astype(str); str_info["POS"] = str_info["POS"].astype(int)
G_raw = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0).loc[str_info["LocusID"], samples_96].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
DP_mat = np.load(os.path.join(OUT_DIR, "R9_00_STR_DP_matrix_145836x96.npz"))["DP"]
G_dp5 = np.where(DP_mat >= 5, G_raw, np.nan)

K96 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0).loc[samples_96, samples_96]}
for ch in ["19", "21"]:
    K96[ch] = pd.read_csv(f"results/00_phase0_audit/loco_96/K_LOCO_chr{ch}.csv", index_col=0).loc[samples_96, samples_96]
ew, ev = np.linalg.eigh(K96["scaf"].values)
pcs96 = pd.DataFrame(ev[:, -3:][:, ::-1], index=samples_96, columns=["PC1", "PC2", "PC3"])

# ---------------------------------------------------------
# 2. Genome-Wide Max R2 Scan (All 12.68M SNPs) + Extract ±250kb Window SNPs in Single Pass
# ---------------------------------------------------------
print("\n=== [1] Genome-Wide Max R2 Scan (12.68M SNPs) & ±250 kb Window Extraction ===", flush=True)
loc_to_row = pd.Series(str_info.index.values, index=str_info["LocusID"]).to_dict()
t_loci = [x[2] for x in TARGETS]
t_chs  = [x[3] for x in TARGETS]
t_poss = [x[4] for x in TARGETS]
t_idx  = [loc_to_row[l] for l in t_loci]

Gt_raw = G_dp5[t_idx]
Gt_imp = np.where(np.isnan(Gt_raw), np.nanmean(Gt_raw, axis=1, keepdims=True), Gt_raw)
Gt_c   = Gt_imp - Gt_imp.mean(axis=1, keepdims=True)
Gt_u   = (Gt_c / np.linalg.norm(Gt_c, axis=1, keepdims=True)).astype(np.float32)

K_t = len(TARGETS)
mr_same = np.zeros(K_t); bs_same = [""] * K_t
mr_oth  = np.zeros(K_t); bs_oth  = [""] * K_t
win_snps = {l: [] for l in t_loci}

with gzip.open(VCF_SNP, "rt") as fh:
    for line in fh:
        if line.startswith("#CHROM"):
            vcf_s = line.rstrip("\n").split("\t")[9:]; break
scol = [9 + vcf_s.index(s) for s in samples_96]

proc = subprocess.Popen(["gzip", "-dc", VCF_SNP], stdout=subprocess.PIPE, text=True, bufsize=1024*1024)
mbuf, gbuf = [], []

def flush_chunk(mb, gb):
    Gs = np.asarray(gb, dtype=np.float32)
    Gs -= Gs.mean(1, keepdims=True)
    nrm = np.linalg.norm(Gs, axis=1, keepdims=True)
    ok = nrm[:, 0] > 1e-6
    if not np.any(ok): return
    Gsu = Gs[ok] / nrm[ok]
    mok = [mb[i] for i in range(len(mb)) if ok[i]]
    R2 = (Gsu @ Gt_u.T) ** 2
    cha = np.array([x[0] for x in mok])
    for k in range(K_t):
        sm = (cha == t_chs[k])
        if np.any(sm):
            j = int(np.argmax(np.where(sm, R2[:, k], -1.0)))
            if R2[j, k] > mr_same[k]: mr_same[k], bs_same[k] = float(R2[j, k]), f"{mok[j][0]}:{mok[j][1]}"
        om = ~sm
        if np.any(om):
            j = int(np.argmax(np.where(om, R2[:, k], -1.0)))
            if R2[j, k] > mr_oth[k]: mr_oth[k], bs_oth[k] = float(R2[j, k]), f"{mok[j][0]}:{mok[j][1]}"

for line in proc.stdout:
    if line[0] == "#": continue
    p = line.rstrip("\n").split("\t")
    ch, pos_s = p[0], p[1]
    gv = [GT_MAP.get(p[i][:3], 0.0) for i in scol]
    for k in range(K_t):
        if ch == t_chs[k] and abs(int(pos_s) - t_poss[k]) <= 250000:
            win_snps[t_loci[k]].append(gv)
    mbuf.append((ch, pos_s)); gbuf.append(gv)
    if len(gbuf) >= 10000:
        flush_chunk(mbuf, gbuf); mbuf.clear(); gbuf.clear()
if gbuf: flush_chunk(mbuf, gbuf)
proc.wait()

# ---------------------------------------------------------
# 3. Joint SuSiE & Stepwise 5-SNP Conditional Test
# ---------------------------------------------------------
print("\n=== [2] Joint SuSiE & Stepwise Conditional Test (DP>=5) ===", flush=True)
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
        if kvecs and np.max((v @ np.column_stack(kvecs[-50:]))**2) > 0.99: continue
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
            Xr -= Xs @ (alpha[l]*mu1[l]); rl = yv - Xr
            bh = (Xs.T @ rl) / dx; sh2 = s2 / dx
            def nlbf(lv):
                V = np.exp(lv); lbf = 0.5*(np.log(sh2/(V+sh2)) + bh**2*(1/sh2 - 1/(V+sh2)))
                z = log_pi + lbf; m = z.max(); return -(m + np.log(np.sum(np.exp(z - m))))
            opt = minimize_scalar(nlbf, bounds=(-10, 4), method="bounded")
            if -opt.fun <= 0: alpha[l], mu1[l], mu2[l] = pi.copy(), 0.0, 0.0
            else:
                V = float(np.exp(opt.x)); lbf = 0.5*(np.log(sh2/(V+sh2)) + bh**2*(1/sh2 - 1/(V+sh2)))
                z = log_pi + lbf; z -= z.max(); w = np.exp(z); alpha[l] = w/w.sum()
                pv = 1.0/(1/V + 1/sh2); mu1[l] = (pv/sh2)*bh; mu2[l] = pv + mu1[l]**2
            Xr += Xs @ (alpha[l]*mu1[l])
        vt = sum(float(np.sum(dx*alpha[l]*mu2[l]) - np.sum((Xs@(alpha[l]*mu1[l]))**2)) for l in range(L))
        s2 = max((float(np.sum((yv-Xr)**2)) + max(vt, 0.0))/nn, 1e-6*float(np.var(yv)))
        if np.max(np.abs(alpha - ao)) < 1e-4: break
    return 1.0 - np.prod(1.0 - alpha, axis=0)

audit_rows = []
for k, (tr, ctr, loc, ch, pos, gid) in enumerate(TARGETS):
    ys = ph96[tr].dropna(); oids = ys.index.tolist(); oidx = np.array([samples_96.index(s) for s in oids])
    gk = ch if ch in CHR_SET else "scaf"
    Xc = np.column_stack([np.ones(len(oids)), pcs96.loc[oids].values])
    P_res = get_p_res(ys.values.astype(float), Xc, K96[gk].loc[oids, oids].values)
    y_rot = P_res @ ys.values.astype(float)

    w_idx = str_info.index[(str_info["CHROM"] == ch) & (np.abs(str_info["POS"] - pos) <= 250000)].values
    w_ids = str_info.loc[w_idx, "LocusID"].tolist()
    Gs = G_dp5[w_idx][:, oidx].T
    keep_m = np.isnan(Gs).mean(0) <= 0.25
    Gs = Gs[:, keep_m]; w_ids = [w_ids[i] for i in range(len(w_ids)) if keep_m[i]]
    Gs = np.where(np.isnan(Gs), np.nanmean(Gs, 0, keepdims=True), Gs)
    keep_v = Gs.std(0) > 1e-6; Gs = Gs[:, keep_v]; w_ids = [w_ids[i] for i in range(len(w_ids)) if keep_v[i]]
    lead_c = w_ids.index(loc); n_str = len(w_ids)

    Gn_raw = np.asarray(win_snps[loc], dtype=np.float64)[:, oidx].T
    Gn = Gn_raw[:, prune99(Gn_raw)]; n_snp = Gn.shape[1]
    Xj_rot = P_res @ np.hstack([Gs, Gn]); pt = Xj_rot.shape[1]

    pip_u = run_susie(Xj_rot, y_rot, np.full(pt, 1.0/pt))
    pip_b = run_susie(Xj_rot, y_rot, np.concatenate([np.full(n_str, 0.5/n_str), np.full(n_snp, 0.5/n_snp)]))

    # Stepwise 5-SNP conditional
    Xs_rot = Xj_rot[:, n_str:]; gl_rot = Xj_rot[:, lead_c]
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

    pip_valid = "Invalid_TransTagged_R2>=0.5" if mr_oth[k] >= 0.50 else "Valid_NoTransTag"
    audit_rows.append({
        "Trait": tr, "LocusID": loc, "GeneID": gid,
        "N_Win_STR": n_str, "N_Win_SNP": n_snp,
        "Max_R2_SameContig": round(mr_same[k], 4), "Best_SNP_Same": bs_same[k],
        "Max_R2_OtherContig_GW": round(mr_oth[k], 4), "Best_SNP_Other": bs_oth[k],
        "PIP_Validity": pip_valid,
        "Unif_LeadSTR_PIP": round(float(pip_u[lead_c]), 4),
        "Bal_LeadSTR_PIP": round(float(pip_b[lead_c]), 4),
        "N_Stepwise_SNPs": len(sel), "P_Cond_Stepwise": p_cond
    })

aud_df = pd.DataFrame(audit_rows)
aud_df.to_csv(os.path.join(OUT_DIR, "R10_04_Targeted_Lipid_Hits_Uniform_Audit.csv"), index=False)
print(aud_df[["Trait", "LocusID", "GeneID", "Max_R2_SameContig", "Max_R2_OtherContig_GW", "PIP_Validity", "Unif_LeadSTR_PIP", "Bal_LeadSTR_PIP", "P_Cond_Stepwise"]].to_string(index=False), flush=True)

# ---------------------------------------------------------
# 4. 3-Year Stability REML (2022-2024) for 3 Targeted Lipid Hits
# ---------------------------------------------------------
print("\n=== [3] 3-Year Tree-Level Stability REML (2022-2024) ===", flush=True)
raw = pd.read_csv("data/processed/phenotype/pheno_clean_v1.0.csv")
raw = raw[raw["GenoKey"].astype(str).isin(set(panel_90))].copy()
raw["Year_CE"] = raw["Year"].map(YEAR_MAP)
raw = raw[raw["Year_CE"].isin([2022, 2023, 2024]) & raw["DAF"].isin([150, 180])].copy()
pcs90 = pd.read_csv("results/00_phase0_audit/loco_90/PCs_23chr.csv").set_index("IID")
depth_df = pd.read_csv("results/00_phase0_audit/P0_04_sample_depth_and_platform.csv").set_index("GenoKey")
K90 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_90/K_23chr_full.csv", index_col=0)}
for ch in ["19", "21"]:
    K90[ch] = pd.read_csv(f"results/00_phase0_audit/loco_90/K_LOCO_chr{ch}.csv", index_col=0)

p3_rows = []
for tr, ctr, loc, ch, pos, gid in TARGETS:
    gk = ch if ch in CHR_SET else "scaf"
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

    p3_rows.append({
        "Core_Trait": ctr, "LocusID": loc, "GeneID": gid, "N_Obs": n,
        "BETA_Main": round(float(bm[0]), 4), "P_Main": pm,
        "P_STRxYear": pyr, "P_STRxStage": pst,
        "BETA_2022": yr_b[2022], "BETA_2023": yr_b[2023], "BETA_2024": yr_b[2024],
        "Same_Dir_3Yr": len({np.sign(yr_b[yr]) for yr in [2022, 2023, 2024]}) == 1
    })

p3_df = pd.DataFrame(p3_rows)
p3_df.to_csv(os.path.join(OUT_DIR, "R10_05_Targeted_Lipid_Hits_3Yr_Stability.csv"), index=False)
print(p3_df.to_string(index=False), flush=True)
print("\n=== TARGETED LIPID HITS UNIFORM AUDIT COMPLETE ===", flush=True)
