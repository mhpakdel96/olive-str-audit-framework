# Olive STR-GWAS Auditing and Genomic Prediction Benchmarking Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/Zenodo-DOI_Pending-lightgrey.svg)](#citation)

Reproducible auditing workflow, synthetic toy dataset, and manuscript figure/table generation scripts accompanying our *GigaScience* study on short-read short tandem repeats (STRs) versus SNPs for olive (*Olea europaea* L.) fatty acid composition.

## Overview of the Uniform Auditing Funnel
Short-read STR-GWAS in fragmented plant genomes is vulnerable to sequencing-depth artifacts and unplaced-scaffold trans-tagging. This framework applies five uniform, reproducible gates to every discovery locus:
1. **Per-call Depth QC (DP >= 5 primary):** Masks individual calls below depth threshold, requires missingness <= 20% and >= 5 minor-allele carriers; locus-mean imputation is used for GRM construction.
2. **Multi-Trait LOCO-GLS & Effective Tests (M_eff):** Exact leave-one-chromosome-out mixed-model GWAS across correlated traits with Li-Ji (M_eff) and strict Nyholt FDR control.
3. **Genome-Wide Cis/Trans SNP Tagging Audit:** Computes maximum r^2 against all SNPs on the same contig and on all other contigs; loci with max r^2_other >= 0.50 are flagged as trans-tagged (rendering in-window SuSiE PIPs invalid).
4. **Multi-Depth Sensitivity Audit (DP >= 8, DP >= 10):** Verifies persistence (>= 5 carriers and P < 1e-4) at stricter per-call depth cutoffs.
5. **Genomic Prediction Equivalence Benchmark:** Evaluates GBLUP CV1 accuracy with paired bootstrap 95% confidence intervals against a TOST equivalence margin of +/-0.05.

## Quickstart (< 5 seconds on Toy Data)

    conda env create -f environment.yml
    conda activate olive-str-audit
    bash tests/run_smoke_test.sh

The smoke test plants three known scenarios into a synthetic dataset (N=60, 180 STRs, 600 SNPs, 4 traits):
* `1:22000` — true depth-robust STR (`Survives_All_Audit_Rules`)
* `2:22000` — low-depth artifact (`Excluded_DepthSensitive_DP8`)
* `SCAF_UNPLACED:12000` — unplaced scaffold trans-tagged by Chr1 (`Excluded_TransTagged_InvalidPIP`)

## Repository Structure
* `workflow/str_gwas_audit_framework.py` — Standalone CLI auditing & GP benchmarking pipeline.
* `toy_data/` — Synthetic dataset generator and pre-generated toy CSVs.
* `tests/run_smoke_test.sh` — End-to-end verification script.
* `scripts_manuscript/` — Publication figure (Fig 1–6, Fig S1–S5) and table (Table 1–3, Additional Files S1–S7) generation scripts.
* `environment.yml` — Reproducible Conda environment specification.

## Citation
Please see `CITATION.cff`. A permanent Zenodo archive DOI will be minted upon GitHub release prior to publication.
