#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
from scipy.stats import chi2, ncx2
from scipy.linalg import cho_solve
from scipy.optimize import minimize, brentq

OUT_DIR = "results/01_phase1_pheno_meff_power"
os.makedirs(OUT_DIR, exist_ok=True)

ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv")
ph_raw = pd.read_csv("data/processed/phenotype/pheno_clean_v1.0.csv")
str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)

CORE_8 = ["C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "SFA", "MUFA", "lnOL"]
TRAITS_24 = []
for t in CORE_8:
    TRAITS_24.extend([t, f"{t}_DAF150", f"{t}_DAF180"])

# ---------------------------------------------------------
# 1. Meff Calculation (Nyholt 2004 & Li-Ji 2005)
# ---------------------------------------------------------
print("=== [1] Effective Number of Traits (Meff) across 24 Traits ===")
def calc_meff(df_traits):
    corr = df_traits.corr().values
    eigs = np.linalg.eigvalsh(corr)
    eigs = np.maximum(eigs, 0.0)
    M = len(eigs)
    # Nyholt (2004)
    var_eig = np.var(eigs, ddof=1)
    meff_nyholt = 1.0 + (M - 1.0) * (1.0 - var_eig / M)
    # Li & Ji (2005)
    meff_liji = np.sum((eigs >= 1.0).astype(float) + (eigs - np.floor(eigs)))
    return M, meff_nyholt, meff_liji, np.sort(eigs)[::-1]

for label, cols in [("All 24 Traits (8 x Overall/150/180)", TRAITS_24), ("Core 8 Overall Traits", CORE_8)]:
    M, nyh, liji, eigs = calc_meff(ph96[cols])
    print(f"  {label}: M={M} | Meff (Li-Ji)={liji:.2f} | Meff (Nyholt)={nyh:.2f}")
    if M == 24:
        meff_24_liji = liji
        meff_24_nyholt = nyh
        pd.DataFrame({"Rank": np.arange(1, M+1), "Eigenvalue": np.round(eigs, 4)}).to_csv(
            os.path.join(OUT_DIR, "P1_01_trait24_eigenvalues.csv"), index=False
        )

ph96[TRAITS_24].corr().round(4).to_csv(os.path.join(OUT_DIR, "P1_02_trait24_correlation_matrix.csv"))

# ---------------------------------------------------------
# 2. Exact REML Heritability of Delta(180 - 150)
# ---------------------------------------------------------
print("\n=== [2] Broad-Sense Heritability (H2) of Delta(180 - 150) in Panel (N<=90) ===")
panel_ids = set(ph96.loc[ph96["Group"] == "Panel", "GenoKey"].astype(str))
raw_p = ph_raw[ph_raw["GenoKey"].astype(str).isin(panel_ids)].copy()

# Inspect DAF values
print("  Unique DAF values in pheno_clean_v1.0:", sorted(raw_p["DAF"].dropna().unique().tolist()))
d150 = raw_p[raw_p["DAF"] == 150].set_index(["GenoKey", "TreeKey", "Year"])
d180 = raw_p[raw_p["DAF"] == 180].set_index(["GenoKey", "TreeKey", "Year"])
common_idx = d150.index.intersection(d180.index)
print(f"  Matched paired (TreeKey, Year) observations with both 150 & 180 DAF: {len(common_idx)} across {common_idx.get_level_values(0).nunique()} genotypes")

def fit_reml_h2(df_sub, trait_col):
    sub = df_sub[["GenoKey", "TreeKey", "Year", trait_col]].dropna().copy()
    y = sub[trait_col].values.astype(float)
    n = len(y)
    # Fixed effect: Year
    X = pd.get_dummies(sub["Year"].astype(str), drop_first=False, dtype=float).values
    # Random incidence matrices: G, GxY, Tree
    Z_g = pd.get_dummies(sub["GenoKey"].astype(str), dtype=float).values
    Z_gy = pd.get_dummies(sub["GenoKey"].astype(str) + "_" + sub["Year"].astype(str), dtype=float).values
    Z_t = pd.get_dummies(sub["TreeKey"].astype(str), dtype=float).values

    K_g = Z_g @ Z_g.T
    K_gy = Z_gy @ Z_gy.T
    K_t = Z_t @ Z_t.T
    I_n = np.eye(n)

    def neg_reml(log_vars):
        s_g, s_gy, s_t, s_e = np.exp(log_vars)
        V = s_g * K_g + s_gy * K_gy + s_t * K_t + s_e * I_n
        try:
            L = np.linalg.cholesky(V)
        except np.linalg.LinAlgError:
            return 1e12
        logdet_V = 2.0 * np.sum(np.log(np.diag(L)))
        ViX = cho_solve((L, True), X)
        Viy = cho_solve((L, True), y)
        XtViX = X.T @ ViX
        try:
            Lx = np.linalg.cholesky(XtViX)
        except np.linalg.LinAlgError:
            return 1e12
        logdet_XtViX = 2.0 * np.sum(np.log(np.diag(Lx)))
        beta = cho_solve((Lx, True), X.T @ Viy)
        r = y - X @ beta
        Vir = cho_solve((L, True), r)
        return 0.5 * (logdet_V + logdet_XtViX + float(r @ Vir))

    vy = np.var(y)
    init = np.log(np.maximum([0.2*vy, 0.1*vy, 0.1*vy, 0.6*vy], 1e-6))
    bounds = [(-15, 10)] * 4
    res = minimize(neg_reml, init, method="L-BFGS-B", bounds=bounds)
    s_g, s_gy, s_t, s_e = np.exp(res.x)
    s_tot = s_g + s_gy + s_t + s_e

    # Harmonic means per genotype for Holland H2
    g_grp = sub.groupby("GenoKey")
    n_y = len(g_grp) / np.sum(1.0 / g_grp["Year"].nunique())
    n_t = len(g_grp) / np.sum(1.0 / g_grp["TreeKey"].nunique())
    n_o = len(g_grp) / np.sum(1.0 / g_grp.size())
    h2_mean = s_g / (s_g + s_gy / n_y + s_t / n_t + s_e / n_o) if s_g > 0 else 0.0
    return {
        "Trait": trait_col, "N_Paired_Obs": n, "N_Genotypes": sub["GenoKey"].nunique(),
        "Mean_Delta": round(float(np.mean(y)), 3), "SD_Delta": round(float(np.std(y, ddof=1)), 3),
        "VarG_Pct": round(s_g / s_tot * 100, 1), "VarGY_Pct": round(s_gy / s_tot * 100, 1),
        "VarTree_Pct": round(s_t / s_tot * 100, 1), "VarE_Pct": round(s_e / s_tot * 100, 1),
        "H2_mean": round(float(h2_mean), 3),
        "Pass_GWAS_Gate_H2ge030": h2_mean >= 0.30
    }

delta_df = (d180.loc[common_idx, CORE_8] - d150.loc[common_idx, CORE_8]).reset_index()
delta_rows = [fit_reml_h2(delta_df, t) for t in CORE_8]
delta_res = pd.DataFrame(delta_rows)
delta_res.to_csv(os.path.join(OUT_DIR, "P1_03_delta_180_minus_150_heritability.csv"), index=False)
print(delta_res.to_string(index=False))

# Save genotype-mean Delta table for potential GWAS if any trait passes H2>=0.30
delta_geno = delta_df.groupby("GenoKey")[CORE_8].mean().reset_index()
delta_geno.to_csv(os.path.join(OUT_DIR, "P1_03b_delta_genotype_means.csv"), index=False)

# ---------------------------------------------------------
# 3. Statistical Power Analysis (Minimum R2 for 80% Power)
# ---------------------------------------------------------
print("\n=== [3] Statistical Power Analysis (Minimum Detectable PVE / R2 at 80% Power) ===")
m_str_all = len(str_info)
m_str_nonhomo = int((str_info["PERIOD"] > 1).sum())
m_snp = 12677998

def min_r2_for_power(N, alpha, target_power=0.80):
    crit = chi2.isf(alpha, df=1)
    def f(r2):
        ncp = N * r2 / (1.0 - r2)
        return (1.0 - ncx2.cdf(crit, df=1, nc=ncp)) - target_power
    return brentq(f, 1e-6, 0.99)

power_rows = []
for N in [96, 90]:
    scenarios = [
        ("STR study-wide (m=145,836, Meff Li-Ji)", 0.05 / (m_str_all * meff_24_liji)),
        ("STR single-trait Bonf (m=145,836)",      0.05 / m_str_all),
        ("STR non-homopolymer Bonf (m=41,504)",    0.05 / m_str_nonhomo),
        ("STR exploratory (P=1e-5)",               1e-5),
        ("SNP study-wide (m=12.68M, Meff Li-Ji)",  0.05 / (m_snp * meff_24_liji)),
        ("SNP single-trait Bonf (m=12.68M)",       0.05 / m_snp),
    ]
    for name, alpha in scenarios:
        r2_80 = min_r2_for_power(N, alpha, 0.80)
        r2_50 = min_r2_for_power(N, alpha, 0.50)
        power_rows.append({
            "N": N, "Threshold_Scenario": name, "Alpha": f"{alpha:.2e}",
            "Min_R2_80pct_Power": round(r2_80 * 100, 1),
            "Min_R2_50pct_Power": round(r2_50 * 100, 1)
        })

pow_df = pd.DataFrame(power_rows)
pow_df.to_csv(os.path.join(OUT_DIR, "P1_04_power_analysis_N96_N90.csv"), index=False)
print(pow_df.to_string(index=False))

# ---------------------------------------------------------
# 4. Pre-GWAS STR QC Summary (Homopolymer vs Non-Homopolymer)
# ---------------------------------------------------------
print("\n=== [4] Pre-GWAS STR QC Filter Summary ===")
print(f"Total STR loci in matrix: {len(str_info):,}")
print(f"  Homopolymers (PERIOD==1): {(str_info['PERIOD']==1).sum():,} ({(str_info['PERIOD']==1).mean()*100:.2f}%)")
print(f"  Non-homopolymers (PERIOD 2-6): {(str_info['PERIOD']>1).sum():,} ({(str_info['PERIOD']>1).mean()*100:.2f}%)")
for vcut in [0.0, 0.05, 0.10]:
    sub = str_info[str_info["PopVar_RepLen"] >= vcut]
    nh = (sub["PERIOD"] > 1).sum()
    print(f"  Var >= {vcut:.2f}: total={len(sub):,} | non-homopolymer={nh:,}")
