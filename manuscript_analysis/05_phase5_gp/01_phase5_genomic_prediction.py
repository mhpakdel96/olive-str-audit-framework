#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

OUT_DIR = "results/05_phase5_gp"
os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(42)

CORE_8 = ["C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "SFA", "MUFA", "lnOL"]
TRAITS_24 = [t for c in CORE_8 for t in (c, f"{c}_DAF150", f"{c}_DAF180")]
YEAR_MAP = {1401: 2022, 1402: 2023, 1403: 2024}

# ---------------------------------------------------------
# 0. Load Phenotypes, Kinship Matrices, STR & Pruned SNP Genotypes
# ---------------------------------------------------------
print("=== [0] Loading Data for Phase 5 Genomic Prediction ===", flush=True)
ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()
panel_90 = ph96.index[ph96["Group"] == "Panel"].astype(str).tolist()

K_snp_96 = pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0).loc[samples_96, samples_96]

# Load STR matrix (145,836 x 96) & build K_STR_all and K_STR_nonhomo
str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_mat_df = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0).loc[str_info["LocusID"], samples_96]
G_str_raw = str_mat_df.apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
row_m = np.nanmean(G_str_raw, axis=1, keepdims=True)
G_str_imp = np.where(np.isnan(G_str_raw), row_m, G_str_raw)

def make_kernel_from_matrix(G):
    # G: (M, N)
    mu = np.mean(G, axis=1, keepdims=True)
    sd = np.std(G, axis=1, keepdims=True)
    ok = sd[:, 0] > 1e-6
    Z = (G[ok] - mu[ok]) / sd[ok]
    K = (Z.T @ Z) / float(Z.shape[0])
    return K.astype(np.float64)

K_str_96 = pd.DataFrame(make_kernel_from_matrix(G_str_imp), index=samples_96, columns=samples_96)
nonhomo_idx = np.where(str_info["PERIOD"].values > 1)[0]
K_str_nh_96 = pd.DataFrame(make_kernel_from_matrix(G_str_imp[nonhomo_idx]), index=samples_96, columns=samples_96)
print(f"Built K_STR_all ({G_str_imp.shape[0]:,} loci) and K_STR_nonhomo ({len(nonhomo_idx):,} loci).", flush=True)

# Pure-NumPy PLINK .bed reader for 639,796 LD-pruned 23-chr SNPs
def read_plink_bed(prefix, target_samples):
    fam = pd.read_csv(prefix + ".fam", sep=r"\s+", header=None, names=["FID", "IID", "P", "M", "S", "PH"])
    n_samp = len(fam)
    n_snps = sum(1 for _ in open(prefix + ".bim"))
    bytes_per_snp = (n_samp + 3) // 4
    with open(prefix + ".bed", "rb") as fh:
        magic = fh.read(3)
        assert magic == b"\x6c\x1b\x01", "Not a SNP-major PLINK .bed file"
        raw = np.frombuffer(fh.read(), dtype=np.uint8).reshape(n_snps, bytes_per_snp)
    # Decode 2-bit genotypes: 00->0, 01->NaN(1.0), 10->1, 11->2
    lut = np.array([0.0, np.nan, 1.0, 2.0], dtype=np.float32)
    geno = np.empty((n_snps, n_samp), dtype=np.float32)
    for b in range(4):
        idx = np.arange(b, n_samp, 4)
        vals = (raw[:, :len(idx)] >> (2 * b)) & 0x03
        geno[:, idx] = lut[vals]
    # Reorder to target_samples
    fam_ids = fam["IID"].astype(str).tolist()
    col_ord = [fam_ids.index(s) for s in target_samples]
    geno = geno[:, col_ord]
    # Mean-impute any rare missing values
    if np.isnan(geno).any():
        gm = np.nanmean(geno, axis=1, keepdims=True)
        geno = np.where(np.isnan(geno), gm, geno)
    return geno

G_snp_pruned = read_plink_bed("results/00_phase0_audit/snp_96_chr1_23_pruned", samples_96)
print(f"Loaded LD-pruned 23-chr SNP matrix: {G_snp_pruned.shape} (SNPs x Samples)", flush=True)

# ---------------------------------------------------------
# 1. Close-Relative Grouping (for Leakage-Free Grouped Folds) & K=4 Clusters
# ---------------------------------------------------------
def build_relative_groups(K_df, thresh=0.55):
    ids = K_df.index.tolist()
    mat = K_df.values
    diag = np.diag(mat)
    Kn = mat / np.sqrt(np.outer(diag, diag))
    parent = {i: i for i in range(len(ids))}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if Kn[i, j] >= thresh:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups = {}
    for i, sid in enumerate(ids):
        groups.setdefault(find(i), []).append(sid)
    return list(groups.values())

rel_groups_96 = build_relative_groups(K_snp_96, thresh=0.55)
multi_groups = [g for g in rel_groups_96 if len(g) > 1]
print(f"Close-relative groups (K_norm >= 0.55) kept together in CV folds: {len(multi_groups)} groups -> {multi_groups}", flush=True)

# K=4 Genetic Clusters on Panel (N=90) via Ward clustering on SNP genetic distance
K_p90 = K_snp_96.loc[panel_90, panel_90].values
d_p90 = np.diag(K_p90)
corr_p90 = np.clip(K_p90 / np.sqrt(np.outer(d_p90, d_p90)), -1.0, 1.0)
dist_p90 = np.sqrt(np.maximum(0.0, 1.0 - corr_p90))
np.fill_diagonal(dist_p90, 0.0)
Z_link = linkage(squareform(dist_p90), method="ward")
cl_labels = fcluster(Z_link, t=4, criterion="maxclust")
cluster_df = pd.DataFrame({"GenoKey": panel_90, "Cluster_K4": cl_labels})
cluster_df.to_csv(os.path.join(OUT_DIR, "P5_00_Panel90_Genetic_Clusters_K4.csv"), index=False)
print("Panel90 K=4 cluster sizes:", cluster_df["Cluster_K4"].value_counts().sort_index().to_dict(), flush=True)

# ---------------------------------------------------------
# 2. Temporal BLUEs for CV0 / CV00 (Train: 2022-2023, Test: 2024)
# ---------------------------------------------------------
raw = pd.read_csv("data/processed/phenotype/pheno_clean_v1.0.csv")
raw = raw[raw["GenoKey"].astype(str).isin(set(panel_90))].copy()
raw["Year_CE"] = raw["Year"].map(YEAR_MAP)
raw = raw[raw["Year_CE"].isin([2022, 2023, 2024]) & raw["DAF"].isin([150, 180])].copy()

def compute_period_blues(df_period, traits):
    # Stage- and Year-adjusted genotype BLUEs via OLS
    out = {}
    for tr in traits:
        sub = df_period[["GenoKey", "Year_CE", "DAF", tr]].dropna().copy()
        genos = sorted(sub["GenoKey"].unique())
        X_g = pd.get_dummies(sub["GenoKey"], dtype=float)[genos].values
        covs = []
        if sub["DAF"].nunique() > 1:
            covs.append(np.where(sub["DAF"] == 180, 0.5, -0.5)[:, None])
        if sub["Year_CE"].nunique() > 1:
            yrs = sorted(sub["Year_CE"].unique())
            covs.append(np.where(sub["Year_CE"] == yrs[0], 0.5, -0.5)[:, None])
        X = np.hstack([X_g] + covs) if covs else X_g
        b, *_ = np.linalg.lstsq(X, sub[tr].values.astype(float), rcond=None)
        out[tr] = pd.Series(b[:len(genos)], index=genos)
    return pd.DataFrame(out)

blue_22_23 = compute_period_blues(raw[raw["Year_CE"].isin([2022, 2023])], CORE_8)
blue_2024  = compute_period_blues(raw[raw["Year_CE"] == 2024], CORE_8)
common_cv0 = sorted(list(set(blue_22_23.index).intersection(set(blue_2024.index))))
print(f"Temporal split (Panel): Train 2022-2023={len(blue_22_23)} | Test 2024={len(blue_2024)} | Matched for CV0/CV00={len(common_cv0)}", flush=True)

# ---------------------------------------------------------
# 3. Fast Eigendecomposition REML GBLUP & Paired Bootstrap TOST (±0.05)
# ---------------------------------------------------------
def fit_gblup_predict(K_tr, y_tr, K_te_tr):
    n = len(y_tr)
    ew, U = np.linalg.eigh(K_tr)
    ew = np.maximum(ew, 0.0)
    ones = np.ones(n)
    Ut1 = U.T @ ones
    Uty = U.T @ y_tr

    def neg_reml(log_d):
        d = np.exp(log_d)
        w = 1.0 / (ew + d)
        xtwx = float(np.sum(w * Ut1 * Ut1))
        mu = float(np.sum(w * Ut1 * Uty)) / xtwx
        r = Uty - mu * Ut1
        rss = float(np.sum(w * r * r))
        if rss <= 0:
            return 1e12
        return 0.5 * (float(np.sum(np.log(ew + d))) + np.log(xtwx) + (n - 1) * np.log(rss))

    res = minimize_scalar(neg_reml, bounds=(-8, 8), method="bounded")
    d = float(np.exp(res.x))
    w = 1.0 / (ew + d)
    mu = float(np.sum(w * Ut1 * Uty)) / float(np.sum(w * Ut1 * Ut1))
    alpha = U @ (w * (Uty - mu * Ut1))
    return mu + K_te_tr @ alpha

def make_grouped_folds(sample_list, rel_groups, n_folds=5, rng=None):
    # Filter rel_groups to sample_list
    s_set = set(sample_list)
    units = [[s for s in g if s in s_set] for g in rel_groups]
    units = [u for u in units if len(u) > 0]
    rng.shuffle(units)
    folds = [[] for _ in range(n_folds)]
    for u in units:
        # Place unit in currently smallest fold
        idx_min = int(np.argmin([len(f) for f in folds]))
        folds[idx_min].extend(u)
    return folds

def paired_bootstrap_tost(y_true, pred_str, pred_snp, n_boot=2000, margin=0.05, seed=123):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    r_str = float(np.corrcoef(y_true, pred_str)[0, 1])
    r_snp = float(np.corrcoef(y_true, pred_snp)[0, 1])
    dr_obs = r_str - r_snp
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if np.std(yt) < 1e-8:
            diffs[b] = np.nan
            continue
        ps, pn = pred_str[idx], pred_snp[idx]
        rs = np.corrcoef(yt, ps)[0, 1] if np.std(ps) > 1e-8 else 0.0
        rn = np.corrcoef(yt, pn)[0, 1] if np.std(pn) > 1e-8 else 0.0
        diffs[b] = rs - rn
    diffs = diffs[~np.isnan(diffs)]
    ci95_lo, ci95_hi = np.percentile(diffs, [2.5, 97.5])
    ci90_lo, ci90_hi = np.percentile(diffs, [5.0, 95.0])
    equiv_95 = (ci95_lo >= -margin) and (ci95_hi <= margin)
    equiv_90 = (ci90_lo >= -margin) and (ci90_hi <= margin)
    sig_diff = (ci95_lo > 0.0) or (ci95_hi < 0.0)
    if equiv_95:
        verdict = "Equivalent_CI95"
    elif equiv_90:
        verdict = "Equivalent_TOST90"
    elif sig_diff:
        verdict = "STR_Better" if dr_obs > 0 else "SNP_Better"
    else:
        verdict = "Inconclusive_NoDiff"
    return r_str, r_snp, dr_obs, ci95_lo, ci95_hi, ci90_lo, ci90_hi, verdict

# ---------------------------------------------------------
# 4. Run CV1 (24 traits, 20 repeats x 5-fold grouped)
# ---------------------------------------------------------
print("\n=== [1] Running CV1 (N<=96, 24 Traits, 20 Repeats x 5-Fold Grouped CV) ===", flush=True)
N_REPS = 20
cv1_rows = []
for tr in TRAITS_24:
    ys = ph96[tr].dropna()
    s_ids = ys.index.astype(str).tolist()
    y_vec = ys.values.astype(float)
    n_obs = len(s_ids)

    Ksnp = K_snp_96.loc[s_ids, s_ids].values
    Kstr = K_str_96.loc[s_ids, s_ids].values
    Knh  = K_str_nh_96.loc[s_ids, s_ids].values
    id_to_i = {s: i for i, s in enumerate(s_ids)}

    oof_snp_all = np.zeros((N_REPS, n_obs))
    oof_str_all = np.zeros((N_REPS, n_obs))
    oof_nh_all  = np.zeros((N_REPS, n_obs))
    r_snp_reps, r_str_reps, r_nh_reps = [], [], []

    rng = np.random.default_rng(100 + TRAITS_24.index(tr))
    for rep in range(N_REPS):
        folds = make_grouped_folds(s_ids, rel_groups_96, n_folds=5, rng=rng)
        for f_ids in folds:
            te_idx = np.array([id_to_i[s] for s in f_ids], dtype=int)
            tr_mask = np.ones(n_obs, dtype=bool)
            tr_mask[te_idx] = False
            tr_idx = np.where(tr_mask)[0]
            oof_snp_all[rep, te_idx] = fit_gblup_predict(Ksnp[np.ix_(tr_idx, tr_idx)], y_vec[tr_idx], Ksnp[np.ix_(te_idx, tr_idx)])
            oof_str_all[rep, te_idx] = fit_gblup_predict(Kstr[np.ix_(tr_idx, tr_idx)], y_vec[tr_idx], Kstr[np.ix_(te_idx, tr_idx)])
            oof_nh_all[rep, te_idx]  = fit_gblup_predict(Knh[np.ix_(tr_idx, tr_idx)],  y_vec[tr_idx], Knh[np.ix_(te_idx, tr_idx)])
        r_snp_reps.append(np.corrcoef(y_vec, oof_snp_all[rep])[0, 1])
        r_str_reps.append(np.corrcoef(y_vec, oof_str_all[rep])[0, 1])
        r_nh_reps.append(np.corrcoef(y_vec, oof_nh_all[rep])[0, 1])

    # Average out-of-fold prediction per genotype across 20 repeats for paired bootstrap TOST
    pred_snp_mean = np.mean(oof_snp_all, axis=0)
    pred_str_mean = np.mean(oof_str_all, axis=0)
    r_s, r_n, dr, c95l, c95h, c90l, c90h, verd = paired_bootstrap_tost(y_vec, pred_str_mean, pred_snp_mean)

    cv1_rows.append({
        "Scenario": "CV1", "Trait": tr, "N": n_obs,
        "r_SNP_MeanRep": round(float(np.mean(r_snp_reps)), 4),
        "r_STR_MeanRep": round(float(np.mean(r_str_reps)), 4),
        "r_STR_NonHomo_MeanRep": round(float(np.mean(r_nh_reps)), 4),
        "r_SNP_PooledOOF": round(r_n, 4), "r_STR_PooledOOF": round(r_s, 4),
        "Delta_r_STR_minus_SNP": round(dr, 4),
        "CI95_Lo": round(c95l, 4), "CI95_Hi": round(c95h, 4),
        "CI90_Lo": round(c90l, 4), "CI90_Hi": round(c90h, 4),
        "TOST_Verdict": verd
    })

cv1_df = pd.DataFrame(cv1_rows)
cv1_df.to_csv(os.path.join(OUT_DIR, "P5_01_CV1_24traits_TOST.csv"), index=False)
print(cv1_df[["Trait", "N", "r_SNP_MeanRep", "r_STR_MeanRep", "r_STR_NonHomo_MeanRep", "Delta_r_STR_minus_SNP", "CI95_Lo", "CI95_Hi", "TOST_Verdict"]].to_string(index=False), flush=True)

# ---------------------------------------------------------
# 5. Run CV0, CV00 & Leave-One-Cluster-Out (Core 8 Traits, Panel)
# ---------------------------------------------------------
print("\n=== [2] Running CV0, CV00 & Leave-One-Cluster-Out (Core 8 Traits, Panel) ===", flush=True)
scen_rows = []
cl_map = dict(zip(cluster_df["GenoKey"], cluster_df["Cluster_K4"]))

for tr in CORE_8:
    # --- CV0: Train all common_cv0 on 2022-2023 -> Predict 2024 ---
    s_cv0 = [s for s in common_cv0 if pd.notna(blue_22_23.loc[s, tr]) and pd.notna(blue_2024.loc[s, tr])]
    y_tr_all = blue_22_23.loc[s_cv0, tr].values.astype(float)
    y_te_all = blue_2024.loc[s_cv0, tr].values.astype(float)
    Ksnp_0 = K_snp_96.loc[s_cv0, s_cv0].values
    Kstr_0 = K_str_96.loc[s_cv0, s_cv0].values
    pred_snp_0 = fit_gblup_predict(Ksnp_0, y_tr_all, Ksnp_0)
    pred_str_0 = fit_gblup_predict(Kstr_0, y_tr_all, Kstr_0)
    r_s, r_n, dr, c95l, c95h, c90l, c90h, verd = paired_bootstrap_tost(y_te_all, pred_str_0, pred_snp_0)
    scen_rows.append({
        "Scenario": "CV0_2223to24", "Trait": tr, "N": len(s_cv0),
        "r_SNP": round(r_n, 4), "r_STR": round(r_s, 4), "Delta_r": round(dr, 4),
        "CI95_Lo": round(c95l, 4), "CI95_Hi": round(c95h, 4), "TOST_Verdict": verd
    })

    # --- CV00: 80% genotypes 2022-2023 -> 20% new genotypes 2024 (20 reps x 5-fold grouped) ---
    n0 = len(s_cv0)
    id_i0 = {s: i for i, s in enumerate(s_cv0)}
    oof_snp_00 = np.zeros((N_REPS, n0))
    oof_str_00 = np.zeros((N_REPS, n0))
    rng = np.random.default_rng(500 + CORE_8.index(tr))
    for rep in range(N_REPS):
        folds = make_grouped_folds(s_cv0, rel_groups_96, n_folds=5, rng=rng)
        for f_ids in folds:
            te_idx = np.array([id_i0[s] for s in f_ids], dtype=int)
            tr_mask = np.ones(n0, dtype=bool); tr_mask[te_idx] = False
            tr_idx = np.where(tr_mask)[0]
            oof_snp_00[rep, te_idx] = fit_gblup_predict(Ksnp_0[np.ix_(tr_idx, tr_idx)], y_tr_all[tr_idx], Ksnp_0[np.ix_(te_idx, tr_idx)])
            oof_str_00[rep, te_idx] = fit_gblup_predict(Kstr_0[np.ix_(tr_idx, tr_idx)], y_tr_all[tr_idx], Kstr_0[np.ix_(te_idx, tr_idx)])
    r_s, r_n, dr, c95l, c95h, c90l, c90h, verd = paired_bootstrap_tost(y_te_all, np.mean(oof_str_00, axis=0), np.mean(oof_snp_00, axis=0))
    scen_rows.append({
        "Scenario": "CV00_NewGeno24", "Trait": tr, "N": n0,
        "r_SNP": round(r_n, 4), "r_STR": round(r_s, 4), "Delta_r": round(dr, 4),
        "CI95_Lo": round(c95l, 4), "CI95_Hi": round(c95h, 4), "TOST_Verdict": verd
    })

    # --- Leave-One-Cluster-Out (K=4, Panel N=90) ---
    ys_p = ph96.loc[panel_90, tr].dropna()
    s_loco = ys_p.index.astype(str).tolist()
    y_loco = ys_p.values.astype(float)
    Ksnp_l = K_snp_96.loc[s_loco, s_loco].values
    Kstr_l = K_str_96.loc[s_loco, s_loco].values
    cls = np.array([cl_map[s] for s in s_loco])
    pred_snp_l = np.zeros(len(s_loco))
    pred_str_l = np.zeros(len(s_loco))
    for k_cl in [1, 2, 3, 4]:
        te_idx = np.where(cls == k_cl)[0]
        tr_idx = np.where(cls != k_cl)[0]
        pred_snp_l[te_idx] = fit_gblup_predict(Ksnp_l[np.ix_(tr_idx, tr_idx)], y_loco[tr_idx], Ksnp_l[np.ix_(te_idx, tr_idx)])
        pred_str_l[te_idx] = fit_gblup_predict(Kstr_l[np.ix_(tr_idx, tr_idx)], y_loco[tr_idx], Kstr_l[np.ix_(te_idx, tr_idx)])
    r_s, r_n, dr, c95l, c95h, c90l, c90h, verd = paired_bootstrap_tost(y_loco, pred_str_l, pred_snp_l)
    scen_rows.append({
        "Scenario": "LeaveOneClusterOut", "Trait": tr, "N": len(s_loco),
        "r_SNP": round(r_n, 4), "r_STR": round(r_s, 4), "Delta_r": round(dr, 4),
        "CI95_Lo": round(c95l, 4), "CI95_Hi": round(c95h, 4), "TOST_Verdict": verd
    })

scen_df = pd.DataFrame(scen_rows)
scen_df.to_csv(os.path.join(OUT_DIR, "P5_02_CV0_CV00_LOCOCluster_TOST.csv"), index=False)
print(scen_df.to_string(index=False), flush=True)

# ---------------------------------------------------------
# 6. Small-Panel Accuracy Curve (100, 500, 1000, 5000, All) — Strictly Inside Each Fold!
# ---------------------------------------------------------
print("\n=== [3] Running Small-Panel Accuracy Curve (Core 8 Traits, 10 Reps x 5-Fold Grouped CV) ===", flush=True)
PANEL_SIZES = [100, 500, 1000, 5000]
N_REPS_CURVE = 10

# Pre-standardize STR and Pruned SNP matrices across 96 samples for fast inner-fold ranking & kernel build
def fast_corr_abs(G_sub, y_tr):
    # G_sub: (M, n_tr), y_tr: (n_tr,)
    yc = y_tr - np.mean(y_tr)
    G_c = G_sub - np.mean(G_sub, axis=1, keepdims=True)
    num = np.abs(G_c @ yc)
    den = np.sqrt(np.sum(G_c * G_c, axis=1)) * np.linalg.norm(yc)
    return np.where(den > 1e-8, num / np.where(den > 1e-8, den, 1.0), 0.0)

curve_rows = []
for tr in CORE_8:
    ys = ph96[tr].dropna()
    s_ids = ys.index.astype(str).tolist()
    y_vec = ys.values.astype(float)
    n_obs = len(s_ids)
    s_idx = np.array([samples_96.index(s) for s in s_ids], dtype=int)
    id_to_i = {s: i for i, s in enumerate(s_ids)}

    G_str_t = G_str_imp[:, s_idx]       # (145836, n_obs)
    G_snp_t = G_snp_pruned[:, s_idx]    # (639796, n_obs)
    M_str, M_snp = G_str_t.shape[0], G_snp_t.shape[0]

    # Store OOF predictions per (panel_type, size, rep)
    types = ["Top_STR", "Top_SNP", "Random_STR", "Random_SNP"]
    oof_store = {(tp, sz): np.zeros((N_REPS_CURVE, n_obs)) for tp in types for sz in PANEL_SIZES}

    rng = np.random.default_rng(900 + CORE_8.index(tr))
    for rep in range(N_REPS_CURVE):
        folds = make_grouped_folds(s_ids, rel_groups_96, n_folds=5, rng=rng)
        for f_ids in folds:
            te_idx = np.array([id_to_i[s] for s in f_ids], dtype=int)
            tr_mask = np.ones(n_obs, dtype=bool); tr_mask[te_idx] = False
            tr_idx = np.where(tr_mask)[0]
            y_tr = y_vec[tr_idx]

            # Rank STRs and SNPs strictly inside training fold
            r_str = fast_corr_abs(G_str_t[:, tr_idx], y_tr)
            r_snp = fast_corr_abs(G_snp_t[:, tr_idx], y_tr)
            top_str_5k = np.argpartition(r_str, -5000)[-5000:]
            top_str_5k = top_str_5k[np.argsort(r_str[top_str_5k])[::-1]]
            top_snp_5k = np.argpartition(r_snp, -5000)[-5000:]
            top_snp_5k = top_snp_5k[np.argsort(r_snp[top_snp_5k])[::-1]]

            rand_str_5k = rng.choice(M_str, size=5000, replace=False)
            rand_snp_5k = rng.choice(M_snp, size=5000, replace=False)

            for sz in PANEL_SIZES:
                for tp, idx_sel, G_src in [
                    ("Top_STR",    top_str_5k[:sz],  G_str_t),
                    ("Top_SNP",    top_snp_5k[:sz],  G_snp_t),
                    ("Random_STR", rand_str_5k[:sz], G_str_t),
                    ("Random_SNP", rand_snp_5k[:sz], G_snp_t),
                ]:
                    K_sub = make_kernel_from_matrix(G_src[idx_sel])
                    oof_store[(tp, sz)][rep, te_idx] = fit_gblup_predict(
                        K_sub[np.ix_(tr_idx, tr_idx)], y_tr, K_sub[np.ix_(te_idx, tr_idx)]
                    )

    for tp in types:
        for sz in PANEL_SIZES:
            rep_rs = [np.corrcoef(y_vec, oof_store[(tp, sz)][r])[0, 1] for r in range(N_REPS_CURVE)]
            curve_rows.append({
                "Trait": tr, "Panel_Type": tp, "Panel_Size": sz,
                "Mean_r": round(float(np.mean(rep_rs)), 4),
                "SD_r": round(float(np.std(rep_rs, ddof=1)), 4)
            })
    # Append full-genome baselines from CV1
    r_full_str = float(cv1_df.loc[cv1_df["Trait"] == tr, "r_STR_MeanRep"].values[0])
    r_full_snp = float(cv1_df.loc[cv1_df["Trait"] == tr, "r_SNP_MeanRep"].values[0])
    curve_rows.append({"Trait": tr, "Panel_Type": "All_STR", "Panel_Size": M_str, "Mean_r": r_full_str, "SD_r": np.nan})
    curve_rows.append({"Trait": tr, "Panel_Type": "All_SNP_Pruned", "Panel_Size": M_snp, "Mean_r": r_full_snp, "SD_r": np.nan})
    print(f"  Completed small-panel curve for {tr}", flush=True)

curve_df = pd.DataFrame(curve_rows)
curve_df.to_csv(os.path.join(OUT_DIR, "P5_03_SmallPanel_Accuracy_Curve.csv"), index=False)

print("\n=== Mean Accuracy Across Core 8 Traits by Panel Type & Size ===")
piv = curve_df.groupby(["Panel_Type", "Panel_Size"])["Mean_r"].mean().unstack()
print(piv.round(4).to_string(), flush=True)
print("\n=== Phase 5 COMPLETE ===", flush=True)
