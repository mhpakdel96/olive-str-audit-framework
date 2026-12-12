#!/usr/bin/env python3
import os, gzip, subprocess
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import f as f_dist

OUT_DIR = "results/06b_revisions"
VCF_SNP = "data/processed/snp/olive_96_imputed_maf05.vcf.gz"
GT_MAP = {"0|0": 0.0, "0/0": 0.0, "0|1": 1.0, "1|0": 1.0, "0/1": 1.0, "1/0": 1.0, "1|1": 2.0, "1/1": 2.0}

ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()
str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_info["CHROM"] = str_info["CHROM"].astype(str); str_info["POS"] = str_info["POS"].astype(int)
G_raw = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0).loc[str_info["LocusID"], samples_96].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
DP_mat = np.load(os.path.join(OUT_DIR, "R9_00_STR_DP_matrix_145836x96.npz"))["DP"]
G_dp5 = np.where(DP_mat >= 5, G_raw, np.nan)

K_full = pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0).loc[samples_96, samples_96].values
ew, ev = np.linalg.eigh(K_full)
pcs96 = pd.DataFrame(ev[:, -3:][:, ::-1], index=samples_96, columns=["PC1", "PC2", "PC3"])

targets = [("SFA_DAF150", "5:5911015", "5", 5911015), ("SFA_DAF150", "3:31314311", "3", 31314311), ("C16_1_DAF150", "7:2641067", "7", 2641067)]
win_snps = {loc: [] for _, loc, _, _ in targets}

with gzip.open(VCF_SNP, "rt") as fh:
    for line in fh:
        if line.startswith("#CHROM"):
            vcf_s = line.rstrip("\n").split("\t")[9:]; break
col_idx = [9 + vcf_s.index(s) for s in samples_96]

use_tabix = os.path.exists(VCF_SNP + ".tbi") or os.path.exists(VCF_SNP + ".csi")
if use_tabix:
    for _, loc, ch, pos in targets:
        out = subprocess.check_output(["tabix", VCF_SNP, f"{ch}:{max(1, pos-250000)}-{pos+250000}"], text=True)
        for line in out.splitlines():
            p = line.split("\t")
            win_snps[loc].append([GT_MAP.get(p[i][:3], 0.0) for i in col_idx])
else:
    proc = subprocess.Popen(["gzip", "-dc", VCF_SNP], stdout=subprocess.PIPE, text=True, bufsize=1024*1024)
    for line in proc.stdout:
        if line[0] == "#" or not (line.startswith("5\t") or line.startswith("3\t") or line.startswith("7\t")): continue
        p = line.rstrip("\n").split("\t")
        ch, pos = p[0], int(p[1])
        for _, loc, tch, tpos in targets:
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

u5 = pd.read_csv(os.path.join(OUT_DIR, "R9_03_Uniform_Audit_DP5_Hits.csv"))
rows = []
for tr, loc, ch, pos in targets:
    ys = ph96[tr].dropna(); oids = ys.index.tolist(); oidx = np.array([samples_96.index(s) for s in oids])
    K_loco = pd.read_csv(f"results/00_phase0_audit/loco_96/K_LOCO_chr{ch}.csv", index_col=0).loc[oids, oids].values
    Xc = np.column_stack([np.ones(len(oids)), pcs96.loc[oids].values])
    P_res = get_p_res(ys.values.astype(float), Xc, K_loco)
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

    r_same = float(u5.loc[u5["LocusID"] == loc, "Max_R2_SameContig"].iloc[0])
    r_oth  = float(u5.loc[u5["LocusID"] == loc, "Max_R2_OtherContig_GW"].iloc[0])
    rows.append({
        "Trait": tr, "LocusID": loc, "N_Win_STR": n_str, "N_Win_SNP": n_snp,
        "Max_R2_SameContig": r_same, "Max_R2_OtherContig_GW": r_oth,
        "Unif_LeadSTR_PIP": round(float(pip_u[lead_c]), 4),
        "Bal_LeadSTR_PIP": round(float(pip_b[lead_c]), 4)
    })

res_df = pd.DataFrame(rows)
res_df.to_csv(os.path.join(OUT_DIR, "R9_06_SuSiE_New_DP5_Loci.csv"), index=False)
print(res_df.to_string(index=False))
