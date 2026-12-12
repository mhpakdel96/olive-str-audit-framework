#!/usr/bin/env python3
import os, glob, gzip, subprocess
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import f as f_dist, chi2, pearsonr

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
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.clip(q, 0.0, 1.0)
    return out

def count_carriers(G_sub):
    M = G_sub.shape[0]
    out = np.zeros(M, dtype=np.int32)
    for i in range(M):
        v = G_sub[i]
        v = np.round(v[~np.isnan(v)], 2)
        if len(v):
            _, cnts = np.unique(v, return_counts=True)
            out[i] = len(v) - int(cnts.max())
    return out

def lambda_gc(pvals):
    p = np.asarray(pvals, dtype=float)
    p = p[(~np.isnan(p)) & (p > 0) & (p <= 1)]
    return float(np.median(chi2.isf(p, df=1)) / chi2.ppf(0.5, df=1))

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

def exact_gls_single(gv, y, X, K):
    ok = ~np.isnan(gv) & ~np.isnan(y) & np.all(~np.isnan(X), axis=1)
    nn = int(np.sum(ok))
    if nn < 15:
        return np.nan, np.nan, nn, 0
    g_ok = gv[ok]
    v_rnd = np.round(g_ok, 2)
    _, cnts = np.unique(v_rnd, return_counts=True)
    nc = int(len(v_rnd) - cnts.max())
    if np.std(g_ok) < 1e-8 or nc < 2:
        return np.nan, np.nan, nn, nc
    P_res, y_rot, r0, df = get_gls_proj(y[ok], X[ok], K[np.ix_(ok, ok)])
    g_rot = P_res @ g_ok
    gtg = float(g_rot @ g_rot)
    if gtg < 1e-10:
        return np.nan, np.nan, nn, nc
    gty = float(g_rot @ y_rot)
    beta = gty / gtg
    r1 = max(r0 - (gty * gty) / gtg, 1e-12)
    pv = float(f_dist.sf(max((r0 - r1) / (r1 / df), 0.0), 1, df))
    return beta, pv, nn, nc

# ---------------------------------------------------------
# 0. Load Core Data
# ---------------------------------------------------------
print("=== [0] Loading Core Data ===", flush=True)
ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()
panel_90 = ph96.index[ph96["Group"] == "Panel"].astype(str).tolist()
depth_df = pd.read_csv("results/00_phase0_audit/P0_04_sample_depth_and_platform.csv").set_index("GenoKey")

str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_info["CHROM"] = str_info["CHROM"].astype(str)
str_info["POS"] = str_info["POS"].astype(int)
str_info["gkey"] = np.where(str_info["CHROM"].isin(CHR_SET), str_info["CHROM"], "scaf")
M_TOT = len(str_info)

str_mat_df = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0).loc[str_info["LocusID"], samples_96]
G_raw = str_mat_df.apply(pd.to_numeric, errors="coerce").values.astype(np.float64)

K96 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0).loc[samples_96, samples_96]}
K90 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_90/K_23chr_full.csv", index_col=0).loc[panel_90, panel_90]}
for ch in range(1, 24):
    K96[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_96/K_LOCO_chr{ch}.csv", index_col=0).loc[samples_96, samples_96]
    K90[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_90/K_LOCO_chr{ch}.csv", index_col=0).loc[panel_90, panel_90]

ew96, ev96 = np.linalg.eigh(K96["scaf"].values)
pcs96 = pd.DataFrame(ev96[:, -3:][:, ::-1], index=samples_96, columns=["PC1", "PC2", "PC3"])
ew90, ev90 = np.linalg.eigh(K90["scaf"].values)
pcs90 = pd.DataFrame(ev90[:, -3:][:, ::-1], index=panel_90, columns=["PC1", "PC2", "PC3"])

# ---------------------------------------------------------
# 1. Extract Full 145,836 x 96 Per-Call DP Matrix from Raw STR VCFs
# ---------------------------------------------------------
dp_cache = os.path.join(OUT_DIR, "R9_00_STR_DP_matrix_145836x96.npz")
if os.path.exists(dp_cache):
    print("\n=== [1] Loading Cached 145,836 x 96 DP Matrix ===", flush=True)
    DP_mat = np.load(dp_cache)["DP"]
else:
    print("\n=== [1] Extracting Full 145,836 x 96 Per-Call DP Matrix from 96 Raw STR VCFs ===", flush=True)
    coord_to_idx = {(c, str(p)): i for i, (c, p) in enumerate(zip(str_info["CHROM"].values, str_info["POS"].values))}
    vcf_map = {os.path.basename(v).replace(".vcf.gz", ""): v for v in glob.glob("data/raw/str_vcf/*.vcf.gz")}

    def read_sample_dp(samp):
        arr = np.zeros(M_TOT, dtype=np.int16)
        vpath = vcf_map.get(samp)
        if not vpath:
            return samp, arr
        with gzip.open(vpath, "rt") as fh:
            for line in fh:
                if line[0] == "#":
                    continue
                p = line.rstrip("\n").split("\t", 10)
                idx = coord_to_idx.get((p[0], p[1]))
                if idx is not None:
                    # FORMAT is GT:FT:CN:DP:FREQS:REPLEN
                    vals = p[9].split(":")
                    if len(vals) >= 4 and vals[1] == "PASS" and vals[3].isdigit():
                        arr[idx] = min(int(vals[3]), 32000)
        return samp, arr

    DP_mat = np.zeros((M_TOT, len(samples_96)), dtype=np.int16)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for j, (samp, arr) in enumerate(ex.map(read_sample_dp, samples_96)):
            DP_mat[:, j] = arr
            if (j + 1) % 24 == 0:
                print(f"  Parsed {j + 1} / {len(samples_96)} raw STR VCFs...", flush=True)
    np.savez_compressed(dp_cache, DP=DP_mat)
    print(f"Saved DP matrix to {dp_cache}", flush=True)

for thr in [1, 3, 5, 8, 10]:
    G_tmp = np.where(DP_mat >= thr, G_raw, np.nan)
    miss_ok = np.isnan(G_tmp).mean(axis=1) <= 0.20
    c_ok = count_carriers(G_tmp) >= 5
    nh = (str_info["PERIOD"].values > 1)
    print(f"  QC summary (Per-call DP>={thr:2d}, Miss<=20%, Carriers>=5): Total={(miss_ok & c_ok).sum():,} / {M_TOT:,} | Non-homo={(miss_ok & c_ok & nh).sum():,}", flush=True)

# ---------------------------------------------------------
# 2. Run Full 24-Trait Genome-Wide STR LOCO-GWAS under DP>=5 (Primary) and DP>=8 (Strict)
# ---------------------------------------------------------
def run_gw_str_gwas(dp_thr, tag):
    print(f"\n=== [2-{tag}] Running Full 24-Trait Genome-Wide STR LOCO-GWAS (Per-Call DP>={dp_thr}, Miss<=20%, Carriers>=5) ===", flush=True)
    G_filt = np.where(DP_mat >= dp_thr, G_raw, np.nan)
    miss_96 = np.isnan(G_filt).mean(axis=1)
    c_96 = count_carriers(G_filt)
    keep_96 = (miss_96 <= 0.20) & (c_96 >= 5)
    gkey_groups = {gk: grp.index.values for gk, grp in str_info[keep_96].groupby("gkey")}
    print(f"  Retained loci for GWAS: {keep_96.sum():,} (Non-homo: {(keep_96 & (str_info['PERIOD'].values > 1)).sum():,})", flush=True)

    sum_rows, hit_rows = [], []
    for tr in TRAITS_24:
        ys = ph96[tr].dropna(); oids = ys.index.astype(str).tolist()
        oidx = np.array([samples_96.index(s) for s in oids], dtype=int)
        yv = ys.values.astype(float)
        X3 = np.column_stack([np.ones(len(oids)), pcs96.loc[oids].values])

        Gt = G_filt[:, oidx]
        ct = count_carriers(Gt)
        mt = np.isnan(Gt).mean(axis=1)

        pv = np.ones(M_TOT, dtype=float)
        bv = np.zeros(M_TOT, dtype=float)
        tmask = np.zeros(M_TOT, dtype=bool)

        for gk, ia in gkey_groups.items():
            iok = ia[(ct[ia] >= 5) & (mt[ia] <= 0.20)]
            if not len(iok): continue
            tmask[iok] = True
            P_res, y_rot, r0, df = get_gls_proj(yv, X3, K96[gk].loc[oids, oids].values)
            Gs = Gt[iok]
            rm = np.nanmean(Gs, axis=1, keepdims=True)
            Gr = np.where(np.isnan(Gs), rm, Gs) @ P_res.T
            gtg = np.sum(Gr * Gr, axis=1); gty = Gr @ y_rot; ok = gtg > 1e-10
            r1 = np.where(ok, np.maximum(r0 - (gty * gty) / np.where(ok, gtg, 1.0), 1e-12), r0)
            pv[iok] = f_dist.sf(np.maximum(np.where(ok, (r0 - r1) / (r1 / df), 0.0), 0.0), 1, df)
            bv[iok] = np.where(ok, gty / np.where(ok, gtg, 1.0), 0.0)

        # Exact non-missing GLS for approx P < 1e-4
        for i in np.where(tmask & (pv < 1e-4))[0]:
            be, pe, _, _ = exact_gls_single(Gt[i], yv, X3, K96[str_info.loc[i, "gkey"]].loc[oids, oids].values)
            if pd.notna(pe):
                bv[i], pv[i] = be, pe

        ti = np.where(tmask)[0]
        qv = bh_fdr(pv[ti])
        qfull = np.ones(M_TOT, dtype=float); qfull[ti] = qv
        sw_thr = 0.05 / (len(ti) * MEFF_LIJI)

        sum_rows.append({
            "Trait": tr, "N": len(oids), "M_Tested": len(ti),
            "Lambda_GC": round(lambda_gc(pv[ti]), 3),
            "FDR_005": int(np.sum(qv < 0.05)),
            "FDR_LiJi_6.06": int(np.sum(qv < 0.05 / MEFF_LIJI)),
            "FDR_Nyholt_15.09": int(np.sum(qv < 0.05 / MEFF_NYHOLT)),
            "StudyWide_FWER": int(np.sum(pv[ti] < sw_thr))
        })

        # Sensitivity Panel90 + Depth for all Discovery (Li-Ji) hits
        h_idx = ti[qv < (0.05 / MEFF_LIJI)]
        if len(h_idx):
            ys90 = ph96.loc[panel_90, tr].dropna(); ids90 = ys90.index.astype(str).tolist()
            idx90 = np.array([samples_96.index(s) for s in ids90], dtype=int)
            y90 = ys90.values.astype(float)
            dp90 = depth_df.loc[ids90, "Mean_STR_DP"].values
            X90 = np.column_stack([np.ones(len(ids90)), pcs90.loc[ids90].values, (dp90 - dp90.mean()) / dp90.std()])

            for i in h_idx:
                gk = str_info.loc[i, "gkey"]
                b90, p90, n90, c90 = exact_gls_single(G_filt[i, idx90], y90, X90, K90[gk].loc[ids90, ids90].values)
                same_dir = bool(pd.notna(b90) and np.sign(b90) == np.sign(bv[i]))
                robust_p90 = bool(same_dir and pd.notna(p90) and p90 < 1e-4 and c90 >= 5)

                # Uniform Depth Audit at DP>=8 and DP>=10 (Pre-specified rule: Carriers>=5 & P<1e-4)
                g8  = np.where(DP_mat[i, oidx] >= 8,  G_raw[i, oidx], np.nan)
                g10 = np.where(DP_mat[i, oidx] >= 10, G_raw[i, oidx], np.nan)
                _, p8,  n8,  c8  = exact_gls_single(g8,  yv, X3, K96[gk].loc[oids, oids].values)
                _, p10, n10, c10 = exact_gls_single(g10, yv, X3, K96[gk].loc[oids, oids].values)

                def depth_status(c, p):
                    if c < 5: return "Underpowered_C<5"
                    return "Depth_Robust_P<1e-4" if (pd.notna(p) and p < 1e-4) else "Depth_Sensitive_Fail"

                hit_rows.append({
                    "Trait": tr, "LocusID": str_info.loc[i, "LocusID"],
                    "CHROM": str_info.loc[i, "CHROM"], "POS": int(str_info.loc[i, "POS"]),
                    "PERIOD": int(str_info.loc[i, "PERIOD"]), "RU": str_info.loc[i, "RU"],
                    "Mean_DP": round(float(DP_mat[i, oidx][DP_mat[i, oidx] > 0].mean()), 1) if np.any(DP_mat[i, oidx] > 0) else 0.0,
                    "Miss_Pct": round(float(mt[i] * 100.0), 1),
                    "Carriers_96": int(ct[i]), "BETA_96": round(bv[i], 4), "P_96": pv[i], "FDR_96": qfull[i],
                    "Pass_Nyholt": bool(qfull[i] < 0.05 / MEFF_NYHOLT),
                    "Pass_SW": bool(pv[i] < sw_thr),
                    "Carriers_P90": c90, "P_P90": p90, "Robust_P90": robust_p90,
                    "N_DP8": n8, "C_DP8": c8, "P_DP8": p8, "Status_DP8": depth_status(c8, p8),
                    "N_DP10": n10, "C_DP10": c10, "P_DP10": p10, "Status_DP10": depth_status(c10, p10),
                })

    s_df = pd.DataFrame(sum_rows)
    h_df = pd.DataFrame(hit_rows).sort_values("P_96").reset_index(drop=True) if hit_rows else pd.DataFrame()
    s_df.to_csv(os.path.join(OUT_DIR, f"R9_01_GWAS_Summary_{tag}.csv"), index=False)
    h_df.to_csv(os.path.join(OUT_DIR, f"R9_02_Discovery_Hits_{tag}.csv"), index=False)
    print(f"  [{tag}] Total Discovery (Li-Ji): {len(h_df)} assoc | Robust_P90: {h_df['Robust_P90'].sum() if len(h_df) else 0} | Pass Nyholt: {h_df['Pass_Nyholt'].sum() if len(h_df) else 0} | Study-Wide: {s_df['StudyWide_FWER'].sum()}", flush=True)
    if len(h_df):
        print(h_df[["Trait", "LocusID", "PERIOD", "Mean_DP", "Carriers_96", "P_96", "FDR_96", "Pass_Nyholt", "Robust_P90", "Status_DP8", "Status_DP10"]].to_string(index=False), flush=True)
    return s_df, h_df

sum_dp5, hits_dp5 = run_gw_str_gwas(5, "DP5")
sum_dp8, hits_dp8 = run_gw_str_gwas(8, "DP8")

# ---------------------------------------------------------
# 3. Genome-Wide Max R2 Scan for Any Newly Discovered DP>=5 Loci + Uniform Audit Table
# ---------------------------------------------------------
print("\n=== [3] Uniform Trans-Tagging (Max R2_GW >= 0.50 -> PIP Invalid) & Unified Audit Table ===", flush=True)
old_r2 = pd.read_csv(os.path.join(OUT_DIR, "R4_Tier1_GenomeWide_MaxR2_Check.csv"))
r2_lookup = old_r2.set_index("LocusID").to_dict(orient="index")

dp5_loci = hits_dp5["LocusID"].unique().tolist() if len(hits_dp5) else []
dp8_loci = hits_dp8["LocusID"].unique().tolist() if len(hits_dp8) else []
new_loci = [l for l in sorted(set(dp5_loci + dp8_loci)) if l not in r2_lookup]

if new_loci:
    print(f"Scanning {len(new_loci)} newly discovered DP-filtered loci against 12.68M SNPs: {new_loci}", flush=True)
    loc_to_row = pd.Series(str_info.index.values, index=str_info["LocusID"]).to_dict()
    n_idx = [loc_to_row[l] for l in new_loci]
    n_ch = [str(str_info.loc[i, "CHROM"]) for i in n_idx]
    Gn_raw = np.where(DP_mat[n_idx] >= 5, G_raw[n_idx], np.nan)
    Gn_imp = np.where(np.isnan(Gn_raw), np.nanmean(Gn_raw, axis=1, keepdims=True), Gn_raw)
    Gn_c = Gn_imp - Gn_imp.mean(axis=1, keepdims=True)
    Gn_u = (Gn_c / np.linalg.norm(Gn_c, axis=1, keepdims=True)).astype(np.float32)

    K_n = len(new_loci)
    mr_same = np.zeros(K_n); bs_same = [""] * K_n
    mr_oth  = np.zeros(K_n); bs_oth  = [""] * K_n

    with gzip.open(VCF_SNP, "rt") as fh:
        for line in fh:
            if line.startswith("#CHROM"):
                vcf_s = line.rstrip("\n").split("\t")[9:]
                break
    scol = [9 + vcf_s.index(s) for s in samples_96]

    proc = subprocess.Popen(["gzip", "-dc", VCF_SNP], stdout=subprocess.PIPE, text=True, bufsize=1024*1024)
    mbuf, gbuf = [], []
    def flush_new(mb, gb):
        Gs = np.asarray(gb, dtype=np.float32)
        Gs -= Gs.mean(1, keepdims=True)
        nrm = np.linalg.norm(Gs, axis=1, keepdims=True)
        ok = nrm[:, 0] > 1e-6
        if not np.any(ok): return
        Gsu = Gs[ok] / nrm[ok]
        mok = [mb[i] for i in range(len(mb)) if ok[i]]
        R2 = (Gsu @ Gn_u.T) ** 2
        cha = np.array([x[0] for x in mok])
        for k in range(K_n):
            sm = (cha == n_ch[k])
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
        mbuf.append((p[0], p[1]))
        gbuf.append([GT_MAP.get(p[i][:3], 0.0) for i in scol])
        if len(gbuf) >= 10000:
            flush_new(mbuf, gbuf); mbuf.clear(); gbuf.clear()
    if gbuf: flush_new(mbuf, gbuf)
    proc.wait()

    for k, lid in enumerate(new_loci):
        r2_lookup[lid] = {
            "Max_R2_SameContig": round(mr_same[k], 4), "Best_SNP_SameContig": bs_same[k],
            "Max_R2_OtherContig_GW": round(mr_oth[k], 4), "Best_SNP_OtherContig_GW": bs_oth[k],
            "Trans_Tag_Flag_R2ge05": mr_oth[k] >= 0.50
        }

# Apply uniform rule to the previous 15-locus Clean Tier-1 (No-DP-filter sensitivity) AND the new DP>=5 hits
fm_all = pd.concat([
    pd.read_csv("results/04_phase4_independence/P4_01_Joint_FineMapping_SuSiE_and_Stepwise.csv")[["Trait", "LocusID", "Unif_LeadSTR_PIP", "P_Cond_Stepwise"]],
    pd.read_csv(os.path.join(OUT_DIR, "R7_03_Phase4_SuSiE_5_16811562_and_lnOL180.csv"))[["Trait", "LocusID", "Unif_LeadSTR_PIP", "P_Cond_Stepwise"]]
], ignore_index=True).drop_duplicates(["Trait", "LocusID"], keep="last")

def attach_uniform_audit(df_in, out_name):
    if len(df_in) == 0:
        return df_in
    df = df_in.merge(fm_all, on=["Trait", "LocusID"], how="left")
    df["Max_R2_SameContig"] = [r2_lookup.get(l, {}).get("Max_R2_SameContig", np.nan) for l in df["LocusID"]]
    df["Max_R2_OtherContig_GW"] = [r2_lookup.get(l, {}).get("Max_R2_OtherContig_GW", np.nan) for l in df["LocusID"]]
    df["Max_R2_GW"] = df[["Max_R2_SameContig", "Max_R2_OtherContig_GW"]].max(axis=1)
    # UNIFORM RULE: If Max_R2_OtherContig_GW >= 0.50, in-window PIP is UNINTERPRETABLE (Trans-Tagged)
    df["PIP_Validity"] = np.where(df["Max_R2_OtherContig_GW"] >= 0.50, "Invalid_TransTagged_R2>=0.5", "Valid_NoTransTag")
    df["Passes_All_Strict_Rules"] = (
        df["Robust_P90"] &
        (df["Max_R2_GW"] < 0.50) &
        (df["PIP_Validity"] == "Valid_NoTransTag") &
        (df["Unif_LeadSTR_PIP"].fillna(0) >= 0.90) &
        (df["Status_DP8"] == "Depth_Robust_P<1e-4")
    )
    df.to_csv(os.path.join(OUT_DIR, out_name), index=False)
    return df

if len(hits_dp5):
    u5 = attach_uniform_audit(hits_dp5, "R9_03_Uniform_Audit_DP5_Hits.csv")
    print("\n--- Uniform Audit Summary on DP >= 5 Discovery Hits ---")
    print(u5[["Trait", "LocusID", "PERIOD", "Carriers_96", "P_96", "Max_R2_OtherContig_GW", "Unif_LeadSTR_PIP", "PIP_Validity", "Status_DP8", "Status_DP10", "Passes_All_Strict_Rules"]].to_string(index=False), flush=True)

# Also apply identical uniform table to the 17 No-DP-Filter Clean Tier-1 hits for direct comparison
old_m = pd.read_csv(os.path.join(OUT_DIR, "R8_02_Clean_Tier1_Unified_Master.csv"))
old_dp = pd.read_csv(os.path.join(OUT_DIR, "R8_01_Depth_Dropout_and_DP10_Sensitivity.csv"))[["Trait", "LocusID", "N_DP8", "C_DP8", "P_DP8", "N_DP10", "C_DP10", "P_DP10"]]
old_u = old_m.merge(old_dp, on=["Trait", "LocusID"], how="left")
old_u["Status_DP8"] = np.where(old_u["C_DP8"] < 5, "Underpowered_C<5", np.where(old_u["P_DP8"] < 1e-4, "Depth_Robust_P<1e-4", "Depth_Sensitive_Fail"))
old_u["Status_DP10"] = np.where(old_u["C_DP10"] < 5, "Underpowered_C<5", np.where(old_u["P_DP10"] < 1e-4, "Depth_Robust_P<1e-4", "Depth_Sensitive_Fail"))
old_u["PIP_Validity"] = np.where(old_u["Max_R2_OtherContig_GW"] >= 0.50, "Invalid_TransTagged_R2>=0.5", "Valid_NoTransTag")
old_u["Passes_All_Strict_Rules"] = (
    (old_u["Max_R2_GW"] < 0.50) & (old_u["PIP_Validity"] == "Valid_NoTransTag") &
    (old_u["Unif_LeadSTR_PIP"] >= 0.90) & (old_u["Status_DP8"] == "Depth_Robust_P<1e-4")
)
old_u.to_csv(os.path.join(OUT_DIR, "R9_04_Uniform_Audit_NoDPFilter_17Hits.csv"), index=False)
print("\n--- Uniform Audit Summary on Unfiltered (No-DP-Filter) 17 Clean Tier-1 Hits ---")
print(f"Valid PIP (>=0.90 AND No Trans-Tag R2<0.50): {old_u[(old_u['PIP_Validity']=='Valid_NoTransTag') & (old_u['Unif_LeadSTR_PIP']>=0.90)]['LocusID'].nunique()} unique loci")
print(f"Passes ALL Strict Rules (No Trans-Tag + PIP>=0.90 + DP>=8 Robust C>=5 & P<1e-4): {old_u[old_u['Passes_All_Strict_Rules']]['LocusID'].nunique()} unique loci -> {old_u[old_u['Passes_All_Strict_Rules']]['LocusID'].unique().tolist()}", flush=True)

# ---------------------------------------------------------
# 4. CV0 Marker-Free Baseline (2022-2023 Genotype Mean vs SNP vs STR)
# ---------------------------------------------------------
print("\n=== [4] CV0 Marker-Free Baseline (2022-2023 Phenotype Mean vs GBLUP_Identity vs SNP vs STR) ===", flush=True)
raw = pd.read_csv("data/processed/phenotype/pheno_clean_v1.0.csv")
raw = raw[raw["GenoKey"].astype(str).isin(set(panel_90))].copy()
raw["Year_CE"] = raw["Year"].map(YEAR_MAP)
raw = raw[raw["Year_CE"].isin([2022, 2023, 2024]) & raw["DAF"].isin([150, 180])].copy()
if "lnOL" not in raw.columns and "C18_1" in raw.columns and "C18_2" in raw.columns:
    raw["lnOL"] = np.log(raw["C18_1"] / raw["C18_2"])

p52 = pd.read_csv("results/05_phase5_gp/P5_02_CV0_CV00_LOCOCluster_TOST.csv")
cv0_df = p52[p52["Scenario"] == "CV0_2223to24"].set_index("Trait")

cv0_rows = []
for tr in CORE_8:
    if tr not in raw.columns:
        continue
    tr_2223 = raw[raw["Year_CE"].isin([2022, 2023])].groupby("GenoKey")[tr].mean().dropna()
    tr_2024 = raw[raw["Year_CE"] == 2024].groupby("GenoKey")[tr].mean().dropna()
    common = sorted(set(tr_2223.index).intersection(set(tr_2024.index)))
    y_train = tr_2223.loc[common].values
    y_test  = tr_2024.loc[common].values
    # Marker-free baseline 1: Raw 2022-2023 genotype mean (identical to shrunken GBLUP with K=I since linear scaling preserves Pearson r)
    r_base, _ = pearsonr(y_train, y_test)
    r_snp = float(cv0_df.loc[tr, "r_SNP"]) if tr in cv0_df.index else np.nan
    r_str = float(cv0_df.loc[tr, "r_STR"]) if tr in cv0_df.index else np.nan
    cv0_rows.append({
        "Trait": tr, "N_Common": len(common),
        "r_Baseline_2223Mean_or_KeqI": round(float(r_base), 4),
        "r_SNP": round(r_snp, 4), "r_STR": round(r_str, 4),
        "Gain_SNP_over_Baseline": round(r_snp - float(r_base), 4),
        "Gain_STR_over_Baseline": round(r_str - float(r_base), 4),
    })

cv0_out = pd.DataFrame(cv0_rows)
cv0_out.to_csv(os.path.join(OUT_DIR, "R9_05_CV0_MarkerFree_Baseline_Comparison.csv"), index=False)
print(cv0_out.to_string(index=False), flush=True)
print("\n=== ALL GENOME-WIDE DP QC & UNIFORM AUDIT TASKS COMPLETE ===", flush=True)
