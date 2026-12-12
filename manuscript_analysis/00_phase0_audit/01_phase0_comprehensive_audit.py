#!/usr/bin/env python3
import os
import glob
import re
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

OUT_DIR = "results/00_phase0_audit"
os.makedirs(OUT_DIR, exist_ok=True)

print("==========================================================")
print("PHASE 0 AUDIT: GWAS/FDR, STR QC, CLONES & METADATA CHECK")
print("==========================================================\n")

# ---------------------------------------------------------
# 1. INVENTORY OF SCRIPTS & GWAS FILES
# ---------------------------------------------------------
print("--- [1] Scripts & GWAS Result Files ---")
for p in ["scripts/*", "scripts/*/*", "results/03_gwas_snp_str/*", "data/processed/*/*"]:
    matches = sorted(glob.glob(p))
    if matches:
        print(f"Pattern {p} ({len(matches)} items):")
        for m in matches[:25]:
            print(f"  {m}")

print("\n--- [1b] Grep for FDR / BH / PCs / Kinship in GWAS scripts ---")
gwas_scripts = sorted(glob.glob("scripts/03*/*")) + sorted(glob.glob("scripts/*gwas*"))
for gs in gwas_scripts:
    if os.path.isfile(gs):
        print(f"\nFile: {gs}")
        with open(gs, "r", errors="ignore") as f:
            for idx, line in enumerate(f, 1):
                if re.search(r"fdr|multipletests|bh|qval|bonf|pc|kinship|emmax|gemma|maf|missing|call", line, re.I):
                    print(f"  L{idx:03d}: {line.rstrip()[:140]}")

# ---------------------------------------------------------
# 2. MATHEMATICAL FDR AUDIT
# ---------------------------------------------------------
print("\n--- [2] Mathematical Audit of Stored FDR (184 STR hits) ---")
t07_path = "results/06_functional_annotation/T07_annotated_significant_STR_loci_184.csv"
if os.path.exists(t07_path):
    t07 = pd.read_csv(t07_path)
    print("Columns in T07:", t07.columns.tolist())
    pcol = next((c for c in t07.columns if c.upper() in ("P", "PVAL", "P_VALUE")), None)
    fcol = next((c for c in t07.columns if "FDR" in c.upper() or "QVAL" in c.upper()), None)
    if pcol and fcol:
        summary_rows = []
        m_total = 145836
        for tr, grp in t07.groupby("Trait"):
            g = grp.sort_values(pcol).reset_index(drop=True)
            k = len(g)
            max_p = g[pcol].max()
            max_stored_fdr = g[fcol].max()
            min_p = g[pcol].min()
            # Expected BH FDR at rank k if m = 145,836 (per-trait): P_(k) * m / k
            expected_bh_per_trait = max_p * m_total / k
            # Implied m_effective from stored FDR at rank k: stored_fdr * k / max_p
            implied_m = (max_stored_fdr * k / max_p) if max_p > 0 else np.nan
            summary_rows.append({
                "Trait": tr, "N_Hits": k, "Min_P": min_p, "Max_P": max_p,
                "Max_Stored_FDR": max_stored_fdr,
                "Expected_BH_m145836": expected_bh_per_trait,
                "Implied_m_at_RankK": round(implied_m, 1) if pd.notna(implied_m) else np.nan
            })
        fdr_audit = pd.DataFrame(summary_rows).sort_values("N_Hits", ascending=False)
        fdr_audit.to_csv(os.path.join(OUT_DIR, "P0_01_fdr_audit_per_trait.csv"), index=False)
        print(fdr_audit.to_string(index=False))

        # Check pooled BH hypothesis (24 traits * 145,836 = 3,500,064)
        g_all = t07.sort_values(pcol).reset_index(drop=True)
        n_all = len(g_all)
        max_p_all = g_all[pcol].max()
        print(f"\nGlobal max P among 184 hits: {max_p_all:.3e} | Stored FDR there: {g_all[fcol].iloc[-1]:.4f}")
        print(f"If pooled BH across 24*145836={24*m_total:,} tests, FDR at rank {n_all} would be: {max_p_all * (24*m_total) / n_all:.4f}")
        print(f"If per-trait BH with m=145,836, how many of the 184 hits actually pass FDR<0.05?")
        real_pass = 0
        for tr, grp in t07.groupby("Trait"):
            pvals = np.sort(grp[pcol].values)
            ranks = np.arange(1, len(pvals) + 1)
            bh = np.minimum.accumulate((pvals * m_total / ranks)[::-1])[::-1]
            real_pass += int(np.sum(bh < 0.05))
        print(f"  -> Exact per-trait BH (m=145,836) hits passing FDR<0.05: {real_pass} / {len(t07)}")

# Check full STR GWAS files if present
str_gwas_files = sorted(glob.glob("results/03_gwas_snp_str/*STR*")) + sorted(glob.glob("results/03_gwas_snp_str/*str*"))
if str_gwas_files:
    print(f"\nFound {len(str_gwas_files)} STR GWAS files in results/03_gwas_snp_str/ (showing first 10):")
    for f in str_gwas_files[:10]:
        print(f"  {os.path.basename(f)} ({os.path.getsize(f)/1e6:.2f} MB)")

# ---------------------------------------------------------
# 3. STR MATRIX QC & CHROMOSOME VS SCAFFOLD SHARE
# ---------------------------------------------------------
print("\n--- [3] STR Matrix QC & Chromosome vs. Scaffold Breakdown ---")
str_mat_path = "data/processed/str/str_gwas_matrix_96xL.csv.gz"
if os.path.exists(str_mat_path):
    str_df = pd.read_csv(str_mat_path, index_col=0)
    print(f"STR matrix shape: {str_df.shape} (loci x samples)")
    loci = str_df.index.astype(str)
    chroms = loci.str.split(":").str[0]
    is_chr = chroms.isin([str(i) for i in range(1, 24)] + [f"Chr{i}" for i in range(1, 24)] + [f"chr{i}" for i in range(1, 24)])
    n_chr = int(is_chr.sum())
    n_scaf = int((~is_chr).sum())
    print(f"  On Chromosomes 1-23 : {n_chr:,} ({n_chr/len(loci)*100:.2f}%)")
    print(f"  On Unplaced Scaffolds: {n_scaf:,} ({n_scaf/len(loci)*100:.2f}%)")

    vals = str_df.apply(pd.to_numeric, errors="coerce").values
    call_rate = np.mean(~np.isnan(vals), axis=1)
    var_dosage = np.nanvar(vals, axis=1)
    n_unique = np.array([len(np.unique(row[~np.isnan(row)])) for row in vals])

    print(f"  Call rate: min={call_rate.min():.4f}, median={np.median(call_rate):.4f}, <0.80: {(call_rate<0.80).sum():,}, <0.90: {(call_rate<0.90).sum():,}")
    print(f"  Dosage variance: min={var_dosage.min():.6f}, median={np.median(var_dosage):.4f}, <0.05: {(var_dosage<0.05).sum():,}, <0.10: {(var_dosage<0.10).sum():,}")
    print(f"  Distinct dosage values: min={n_unique.min()}, median={np.median(n_unique):.1f}, ==2: {(n_unique==2).sum():,}, >=3: {(n_unique>=3).sum():,}")

    # Per-sample missingness in STR matrix
    samp_miss = np.mean(np.isnan(vals), axis=0)
    samp_df = pd.DataFrame({"Sample": str_df.columns, "STR_Missing_Rate": np.round(samp_miss, 4)}).sort_values("STR_Missing_Rate", ascending=False)
    samp_df.to_csv(os.path.join(OUT_DIR, "P0_02_sample_str_missingness.csv"), index=False)
    print("\n  Top 12 samples with highest STR missingness:")
    print(samp_df.head(12).to_string(index=False))

# ---------------------------------------------------------
# 4. CLONES & SYNONYMS DETECTION (K_SNP & K_STR)
# ---------------------------------------------------------
print("\n--- [4] Clones / Synonyms Detection (Kinship Matrix) ---")
k_snp_path = "results/02_pop_structure/K_SNP_96x96.csv"
if os.path.exists(k_snp_path):
    K = pd.read_csv(k_snp_path, index_col=0)
    mat = K.values.astype(float)
    diag = np.diag(mat)
    # Normalized correlation-like kinship: K_ij / sqrt(K_ii * K_jj)
    denom = np.sqrt(np.outer(diag, diag))
    K_norm = np.where(denom > 0, mat / denom, np.nan)
    ids = K.index.astype(str).tolist()
    pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if mat[i, j] > 0.50 or K_norm[i, j] > 0.70:
                pairs.append({
                    "Sample1": ids[i], "Sample2": ids[j],
                    "K_SNP_raw": round(mat[i, j], 4),
                    "K_SNP_norm": round(K_norm[i, j], 4),
                    "Diag1": round(diag[i], 4), "Diag2": round(diag[j], 4)
                })
    pairs_df = pd.DataFrame(pairs).sort_values("K_SNP_norm", ascending=False) if pairs else pd.DataFrame()
    print(f"Found {len(pairs_df)} pairs with K_SNP_raw > 0.50 or K_SNP_norm > 0.70:")
    if len(pairs_df) > 0:
        pairs_df.to_csv(os.path.join(OUT_DIR, "P0_03_high_kinship_clone_pairs.csv"), index=False)
        print(pairs_df.head(30).to_string(index=False))

# ---------------------------------------------------------
# 5. SAMPLE LIST (96 GENOTYPES) & PLATFORM CHECK
# ---------------------------------------------------------
print("\n--- [5] Sample IDs (96 Genotypes) & Reference Cultivars ---")
pheno_path = "data/processed/phenotype/genotype_values_matched.csv"
if os.path.exists(pheno_path):
    ph = pd.read_csv(pheno_path)
    print(f"Phenotype table shape: {ph.shape}")
    print("Columns:", ph.columns.tolist())
    id_cols = [c for c in ph.columns if any(k in c.lower() for k in ("geno", "sample", "id", "name", "cultivar", "platform", "depth"))]
    print("ID/Metadata columns:", id_cols)
    if id_cols:
        print("\nAll 96 Sample IDs (first 2 ID cols):")
        print(ph[id_cols[:2]].to_string(index=False))

print("\nAudit complete. Tables saved in results/00_phase0_audit/")
