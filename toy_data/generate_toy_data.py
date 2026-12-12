#!/usr/bin/env python3
"""Generate a synthetic olive-like dataset (N=60) demonstrating all 3 audit outcomes & realistic GP."""
import os
import numpy as np
import pandas as pd

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(2026)

N = 60
samples = [f"OLV_{i:02d}" for i in range(1, N + 1)]
n_snps, n_strs = 600, 180

# Shared latent structure + kinship so K_SNP and K_STR correlate strongly (~0.85+)
u1 = rng.normal(0, 1, N)
u2 = rng.normal(0, 1, N)

snp_chrom = ["1"] * 300 + ["2"] * 250 + ["SCAF_UNPLACED"] * 50
snp_pos   = list(range(1000, 301000, 1000)) + list(range(1000, 251000, 1000)) + list(range(1000, 51000, 1000))
snp_ids   = [f"{c}:{p}" for c, p in zip(snp_chrom, snp_pos)]

p_snp = np.clip(0.35 + 0.16 * np.outer(rng.normal(0, 1, n_snps), u1) + 0.12 * np.outer(rng.normal(0, 1, n_snps), u2), 0.08, 0.92)
G_snp = rng.binomial(2, p_snp).astype(float)

str_chrom = ["1"] * 80 + ["2"] * 80 + ["SCAF_UNPLACED"] * 20
str_pos   = list(range(2000, 162000, 2000)) + list(range(2000, 162000, 2000)) + list(range(2000, 42000, 2000))
str_per   = rng.choice([1, 2, 3, 4], size=n_strs, p=[0.65, 0.20, 0.10, 0.05])
str_ids   = [f"{c}:{p}" for c, p in zip(str_chrom, str_pos)]

p_str = np.clip(0.35 + 0.16 * np.outer(rng.normal(0, 1, n_strs), u1) + 0.12 * np.outer(rng.normal(0, 1, n_strs), u2), 0.08, 0.92)
G_str = rng.binomial(2, p_str).astype(float)
DP_str = rng.integers(6, 16, size=(n_strs, N)).astype(float)

# Plant 3 clear audit test cases:
# (1) Index 10 (Chr1): TRUE depth-robust STR
g_true = rng.binomial(2, 0.35, N).astype(float)
G_str[10] = g_true
DP_str[10] = rng.integers(10, 18, size=N)

# (2) Index 90 (Chr2): DEPTH ARTIFACT (carriers have DP 5..7, so signal disappears at DP>=8)
g_art = np.zeros(N); g_art[:16] = 1.0
G_str[90] = g_art
DP_str[90] = np.where(g_art > 0, rng.integers(5, 8, size=N), rng.integers(10, 16, size=N))

# (3) Index 165 (SCAF_UNPLACED): TRANS-TAGGED SCAFFOLD (mirrors Chr1 SNP 50)
G_str[165] = G_snp[50].copy()
DP_str[165] = rng.integers(10, 18, size=N)

# Strong shared polygenic background + 3 planted major signals
poly = 1.6 * u1 - 1.1 * u2 + 0.4 * (G_snp[:100].T @ rng.normal(0, 0.08, 100))
poly = (poly - poly.mean()) / poly.std()

y1 = 2.0 * poly + 2.4 * g_true + 3.2 * g_art + rng.normal(0, 0.45, N)
y2 = 2.0 * poly + 2.6 * G_snp[50] + rng.normal(0, 0.45, N)
y3 = -1.9 * poly + 2.2 * g_true + rng.normal(0, 0.45, N)
y4 = 2.2 * poly + rng.normal(0, 0.55, N)

pd.DataFrame(G_str, index=str_ids, columns=samples).to_csv(os.path.join(OUT, "toy_str_geno.csv"))
pd.DataFrame(DP_str, index=str_ids, columns=samples).to_csv(os.path.join(OUT, "toy_str_dp.csv"))
pd.DataFrame({"LocusID": str_ids, "CHROM": str_chrom, "POS": str_pos, "PERIOD": str_per}).to_csv(os.path.join(OUT, "toy_str_info.csv"), index=False)
pd.DataFrame(G_snp, index=snp_ids, columns=samples).to_csv(os.path.join(OUT, "toy_snp_geno.csv"))
pd.DataFrame({"SNP_ID": snp_ids, "CHROM": snp_chrom, "POS": snp_pos}).to_csv(os.path.join(OUT, "toy_snp_info.csv"), index=False)
pd.DataFrame({"C16_0": y1, "C18_1": y2, "C18_2": y3, "SFA": y4}, index=samples).to_csv(os.path.join(OUT, "toy_pheno.csv"))
print(f"Generated synthetic toy dataset in {OUT}/ (N={N}, {n_strs} STRs, {n_snps} SNPs, 4 traits).")
