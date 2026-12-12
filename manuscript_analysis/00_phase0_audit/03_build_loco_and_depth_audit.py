#!/usr/bin/env python3
import os
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

OUT_DIR = "results/00_phase0_audit"
PLINK = "/cfs/earth/scratch/xpkk/tools/plink/plink"
VCF_96 = "data/processed/snp/olive_96_imputed_maf05.vcf.gz"

ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv")
samples_96 = ph96["GenoKey"].astype(str).tolist()
samples_90 = ph96.loc[ph96["Group"] == "Panel", "GenoKey"].astype(str).tolist()

# 1. Load already-extracted empirical depth table
depth_df = pd.read_csv(os.path.join(OUT_DIR, "P0_04_sample_depth_and_platform.csv"))
print(f"=== [1] Loaded empirical depth for {len(depth_df)} samples (non-null: {depth_df['Mean_STR_DP'].notna().sum()}) ===", flush=True)

# 2. Extract Chromosomes 1-23 directly with PLINK & LD-Prune
print("\n=== [2] Extracting 23-Chromosome SNPs directly via PLINK & LD-Pruning ===", flush=True)
bfile_all = os.path.join(OUT_DIR, "snp_96_chr1_23")
subprocess.run([
    PLINK, "--vcf", VCF_96, "--chr", "1-23", "--double-id",
    "--allow-extra-chr", "--chr-set", "23", "--make-bed", "--out", bfile_all
], check=True, stdout=subprocess.DEVNULL)

prune_pref = os.path.join(OUT_DIR, "snp_96_chr1_23_prune")
subprocess.run([
    PLINK, "--bfile", bfile_all, "--allow-extra-chr", "--chr-set", "23",
    "--indep-pairwise", "50", "10", "0.2", "--out", prune_pref
], check=True, stdout=subprocess.DEVNULL)

bfile_pruned = os.path.join(OUT_DIR, "snp_96_chr1_23_pruned")
subprocess.run([
    PLINK, "--bfile", bfile_all, "--allow-extra-chr", "--chr-set", "23",
    "--extract", prune_pref + ".prune.in", "--make-bed", "--out", bfile_pruned
], check=True, stdout=subprocess.DEVNULL)

n_total_chr_snps = sum(1 for _ in open(bfile_all + ".bim"))
n_pruned_chr_snps = sum(1 for _ in open(bfile_pruned + ".bim"))
print(f"23-chromosome SNPs: total={n_total_chr_snps:,} | LD-pruned (50,10,0.2)={n_pruned_chr_snps:,}", flush=True)

# 3. Build PCA (10 PCs), K_23chr & 23 LOCO Kinship Matrices
def build_cohort_pca_and_loco(cohort_name, keep_samples, out_subdir):
    os.makedirs(out_subdir, exist_ok=True)
    print(f"\n=== [3] Building 23-Chr PCA & 23 LOCO Kinship Matrices for {cohort_name} (N={len(keep_samples)}) ===", flush=True)
    keep_file = os.path.join(out_subdir, "keep_samples.txt")
    with open(keep_file, "w") as fh:
        for s in keep_samples:
            fh.write(f"{s}\t{s}\n")

    pca_pref = os.path.join(out_subdir, f"pca_23chr_{cohort_name}")
    subprocess.run([
        PLINK, "--bfile", bfile_pruned, "--allow-extra-chr", "--chr-set", "23",
        "--keep", keep_file, "--pca", "10", "--out", pca_pref
    ], check=True, stdout=subprocess.DEVNULL)

    rel_pref = os.path.join(out_subdir, "K_23chr_full")
    subprocess.run([
        PLINK, "--bfile", bfile_pruned, "--allow-extra-chr", "--chr-set", "23",
        "--keep", keep_file, "--make-rel", "square", "--out", rel_pref
    ], check=True, stdout=subprocess.DEVNULL)

    rel_ids = [line.strip().split()[1] for line in open(rel_pref + ".rel.id")]
    K_full = pd.DataFrame(np.loadtxt(rel_pref + ".rel"), index=rel_ids, columns=rel_ids).loc[keep_samples, keep_samples]
    K_full.to_csv(os.path.join(out_subdir, "K_23chr_full.csv"))

    all_eigs = np.linalg.eigvalsh(K_full.values)[::-1]
    all_eigs_pos = np.maximum(all_eigs, 0.0)
    var_pct = all_eigs_pos[:10] / np.sum(all_eigs_pos) * 100.0
    scree_df = pd.DataFrame({
        "PC": [f"PC{i}" for i in range(1, 11)],
        "Eigenvalue": np.round(all_eigs_pos[:10], 4),
        "Var_Pct": np.round(var_pct, 2)
    })
    scree_df.to_csv(os.path.join(out_subdir, "PCA_scree_23chr.csv"), index=False)
    print(f"Top 5 PCs (% variance, {cohort_name}):", ", ".join([f"PC{i}={var_pct[i-1]:.2f}%" for i in range(1, 6)]))

    evec = pd.read_csv(pca_pref + ".eigenvec", sep=r"\s+", header=None)
    evec.columns = ["FID", "IID"] + [f"PC{i}" for i in range(1, 11)]
    evec = evec.set_index("IID").loc[keep_samples].reset_index()
    evec.to_csv(os.path.join(out_subdir, "PCs_23chr.csv"), index=False)

    m_dp = evec.merge(depth_df[["GenoKey", "Mean_STR_DP", "Platform"]], left_on="IID", right_on="GenoKey")
    print(f"Correlation of Mean_STR_DP with PC1-PC5 ({cohort_name}):")
    corr_rows = []
    for i in range(1, 6):
        r_p, p_p = pearsonr(m_dp["Mean_STR_DP"], m_dp[f"PC{i}"])
        r_s, p_s = spearmanr(m_dp["Mean_STR_DP"], m_dp[f"PC{i}"])
        corr_rows.append({"Cohort": cohort_name, "PC": f"PC{i}", "Pearson_r": round(r_p, 4), "Pearson_P": p_p, "Spearman_rho": round(r_s, 4), "Spearman_P": p_s})
        print(f"  PC{i}: Pearson r={r_p:+.3f} (P={p_p:.3g}), Spearman rho={r_s:+.3f} (P={p_s:.3g})")
    pd.DataFrame(corr_rows).to_csv(os.path.join(out_subdir, "depth_vs_PC_correlations.csv"), index=False)

    for ch in range(1, 24):
        loco_pref = os.path.join(out_subdir, f"tmp_loco_chr{ch}")
        subprocess.run([
            PLINK, "--bfile", bfile_pruned, "--allow-extra-chr", "--chr-set", "23",
            "--keep", keep_file, "--not-chr", str(ch), "--make-rel", "square", "--out", loco_pref
        ], check=True, stdout=subprocess.DEVNULL)
        ids_c = [line.strip().split()[1] for line in open(loco_pref + ".rel.id")]
        Kc = pd.DataFrame(np.loadtxt(loco_pref + ".rel"), index=ids_c, columns=ids_c).loc[keep_samples, keep_samples]
        Kc.to_csv(os.path.join(out_subdir, f"K_LOCO_chr{ch}.csv"))
        for ext in (".rel", ".rel.id", ".log", ".nosex"):
            fp = loco_pref + ext
            if os.path.exists(fp):
                os.remove(fp)
    print(f"Saved K_23chr_full.csv + 23 K_LOCO_chr*.csv in {out_subdir}", flush=True)

build_cohort_pca_and_loco("N96", samples_96, os.path.join(OUT_DIR, "loco_96"))
build_cohort_pca_and_loco("Panel90", samples_90, os.path.join(OUT_DIR, "loco_90"))

for f in (prune_pref + ".prune.out", prune_pref + ".prune.in"):
    if os.path.exists(f):
        os.remove(f)

print("\n=== Phase 0 Step 3 COMPLETE ===", flush=True)
