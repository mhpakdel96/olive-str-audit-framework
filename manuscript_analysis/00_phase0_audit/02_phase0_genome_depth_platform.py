#!/usr/bin/env python3
import os
import gzip
import shutil
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, fisher_exact

OUT_DIR = "results/00_phase0_audit"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Genome length: Chromosomes 1-23 vs Unplaced Scaffolds
print("=== [1] Reference Genome Length Breakdown (Farga OE9 .fai) ===")
fai = pd.read_csv("data/raw/reference/Farga_OE9_genome.fasta.fai", sep="\t", header=None,
                  names=["Name", "Length", "Offset", "LineBases", "LineWidth"])
chr_names = set([str(i) for i in range(1, 24)] + [f"Chr{i}" for i in range(1, 24)] + [f"chr{i}" for i in range(1, 24)])
fai["Is_Chr"] = fai["Name"].astype(str).isin(chr_names)
tot_bp = fai["Length"].sum()
chr_bp = fai.loc[fai["Is_Chr"], "Length"].sum()
scaf_bp = fai.loc[~fai["Is_Chr"], "Length"].sum()
print(f"Total contigs: {len(fai):,} | Total length: {tot_bp/1e6:.2f} Mb")
print(f"  Chromosomes 1-23 ({fai['Is_Chr'].sum()}): {chr_bp/1e6:.2f} Mb ({chr_bp/tot_bp*100:.2f}%)")
print(f"  Unplaced Scaffolds ({(~fai['Is_Chr']).sum():,}): {scaf_bp/1e6:.2f} Mb ({scaf_bp/tot_bp*100:.2f}%)")
print("  Example chromosome names:", fai.loc[fai["Is_Chr"], "Name"].head(5).tolist())

# 2. Inspect config/str_vcf_copy_log.tsv and one STR VCF header
print("\n=== [2] Check str_vcf_copy_log.tsv & ConSTRain VCF FORMAT tags ===")
if os.path.exists("config/str_vcf_copy_log.tsv"):
    log_df = pd.read_csv("config/str_vcf_copy_log.tsv", sep="\t")
    print("Copy log columns:", log_df.columns.tolist())
    print(log_df[log_df.iloc[:, 0].astype(str).isin(["CI4", "CT1", "EU33", "EU66", "G2A", "G3A", "IC1"])].head(10).to_string(index=False))

sample_vcf = "data/raw/str_vcf/IC1.vcf.gz"
with gzip.open(sample_vcf, "rt") as fh:
    for line in fh:
        if line.startswith("##FORMAT"):
            print(" ", line.strip())
        elif not line.startswith("#"):
            print("  First record FORMAT & SAMPLE:", line.strip().split("\t")[8:10])
            break

# 3. Extract per-sample empirical depth (DP) from all 96 STR VCFs (first 20,000 PASS records for speed)
print("\n=== [3] Extracting Per-Sample Empirical Depth from 96 ConSTRain VCFs ===")
ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv")
depth_rows = []
for _, r in ph96.iterrows():
    sid = str(r["GenoKey"])
    vpath = f"data/raw/str_vcf/{sid}.vcf.gz"
    dps = []
    if os.path.exists(vpath):
        with gzip.open(vpath, "rt") as fh:
            dp_idx = None
            for line in fh:
                if line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if parts[6] != "PASS":
                    continue
                if dp_idx is None:
                    fmt = parts[8].split(":")
                    dp_idx = fmt.index("DP") if "DP" in fmt else -1
                if dp_idx == -1:
                    break
                sfields = parts[9].split(":")
                if dp_idx < len(sfields) and sfields[dp_idx] not in (".", ""):
                    try:
                        dps.append(float(sfields[dp_idx]))
                    except ValueError:
                        pass
                if len(dps) >= 20000:
                    break
    # Platform heuristic: EU* are public Illumina; IC*, CI4, G2A, G3A are Iranian BGISEQ; CT1 to be confirmed
    plat = "Illumina_Public" if sid.startswith("EU") else ("Reference_Other" if sid == "CT1" else "BGISEQ_Iran")
    depth_rows.append({
        "GenoKey": sid, "Genotype": r["Genotype"], "Group": r["Group"],
        "Platform_Inferred": plat,
        "Mean_STR_DP": round(float(np.mean(dps)), 2) if dps else np.nan,
        "Median_STR_DP": round(float(np.median(dps)), 2) if dps else np.nan,
        "N_Loci_Sampled": len(dps)
    })

depth_df = pd.DataFrame(depth_rows)
depth_df.to_csv(os.path.join(OUT_DIR, "P0_04_sample_depth_and_platform.csv"), index=False)
print("Depth summary by Group:")
print(depth_df.groupby("Group")[["Mean_STR_DP", "Median_STR_DP"]].agg(["count", "mean", "min", "max"]).to_string())
print("\nReference samples depth details:")
print(depth_df[depth_df["Group"] == "Reference"].to_string(index=False))

# 4. Flag STR loci with platform/group bias (Panel N=90 vs Reference N=6)
print("\n=== [4] Flagging Group/Platform-Biased STR Loci (Panel N=90 vs Reference N=6) ===")
str_mat = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0)
panel_ids = ph96.loc[ph96["Group"] == "Panel", "GenoKey"].astype(str).tolist()
ref_ids = ph96.loc[ph96["Group"] == "Reference", "GenoKey"].astype(str).tolist()

P_vals = str_mat[panel_ids].apply(pd.to_numeric, errors="coerce").values
R_vals = str_mat[ref_ids].apply(pd.to_numeric, errors="coerce").values

miss_P = np.mean(np.isnan(P_vals), axis=1)
miss_R = np.mean(np.isnan(R_vals), axis=1)
miss_diff = np.abs(miss_P - miss_R)

mean_P = np.nanmean(P_vals, axis=1)
mean_R = np.nanmean(R_vals, axis=1)
std_all = np.nanstd(np.hstack([P_vals, R_vals]), axis=1)
z_shift = np.where(std_all > 0, np.abs(mean_P - mean_R) / std_all, 0.0)

flag_df = pd.DataFrame({
    "LocusID": str_mat.index,
    "Miss_Panel90": np.round(miss_P, 4),
    "Miss_Ref6": np.round(miss_R, 4),
    "Abs_Miss_Diff": np.round(miss_diff, 4),
    "Mean_Panel90": np.round(mean_P, 4),
    "Mean_Ref6": np.round(mean_R, 4),
    "Std_Shift_Z": np.round(z_shift, 3),
    "Flag_MissDiff_gt25pct": miss_diff > 0.25,
    "Flag_Shift_gt2SD": z_shift > 2.0
})
flag_df.to_csv(os.path.join(OUT_DIR, "P0_05_platform_group_biased_STR_flags.csv.gz"), index=False)
print(f"Loci with |Miss_Panel90 - Miss_Ref6| > 0.25: {flag_df['Flag_MissDiff_gt25pct'].sum():,} ({flag_df['Flag_MissDiff_gt25pct'].mean()*100:.2f}%)")
print(f"Loci with |Mean_Panel90 - Mean_Ref6| > 2 SD: {flag_df['Flag_Shift_gt2SD'].sum():,} ({flag_df['Flag_Shift_gt2SD'].mean()*100:.2f}%)")

# 5. Check CLI tools availability for LOCO kinship build
print("\n=== [5] CLI Tools Check ===")
for tool in ["plink", "plink2", "bcftools", "gemma", "Rscript"]:
    print(f"  {tool}: {shutil.which(tool)}")
