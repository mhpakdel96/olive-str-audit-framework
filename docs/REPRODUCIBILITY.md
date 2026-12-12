# Reproducibility & Data Availability Guide

This repository supports **two complementary reproducibility tracks** aligned with *GigaScience* and FAIR software standards.

---

## Track A: End-to-End Verification of the Auditing Framework (< 5 seconds)

No external raw data are required. The synthetic dataset in `toy_data/` (`N = 60`, 180 STRs, 600 SNPs, 4 correlated traits) plants three ground-truth auditing scenarios:
- `1:22000` — true depth-robust STR (`Survives_All_Audit_Rules`)
- `2:22000` — low-depth calling artifact (`Excluded_DepthSensitive_DP8`)
- `SCAF_UNPLACED:12000` — unplaced scaffold trans-tagged by Chr1 (`Excluded_TransTagged_InvalidPIP`)

```bash
conda env create -f environment.yml
conda activate olive-str-audit
bash tests/run_smoke_test.sh
```

Expected outputs in `toy_output/`:
- `01_depth_qc_attrition.tsv` — Marker attrition across per-call DP thresholds (`1, 3, 5, 8, 10`)
- `02_uniform_gwas_audit.tsv` — Full locus-level auditing table with trans-tagging and multi-depth verdicts
- `03_genomic_prediction_cv1.tsv` — 5-fold GBLUP benchmark with paired bootstrap 95% CIs (`TOST +/-0.05`)

---

## Track B: Reproducing the Full *Olea europaea* Manuscript (Phases 0-7)

Because raw whole-genome sequencing BAMs and genome-wide VCFs (~GB scale) exceed GitHub file-size limits, large input matrices are archived separately (GigaDB / Zenodo data deposit; accession to be linked upon acceptance).

### Expected Project Layout for Full Reproduction
Place the downloaded processed matrices under `data/processed/` before running the phase scripts in `manuscript_analysis/`:

```text
data/processed/
├── phenotype/
│   └── genotype_values_matched.csv        # 96 accessions x 24 fatty acid traits
├── str/
│   ├── str_gwas_matrix_96xL.csv.gz        # HipSTR dosage matrix (145,836 x 96)
│   └── str_gwas_loci_info.csv             # STR coordinates & motif periods
└── snp/
    └── olive_96_imputed_maf05.vcf.gz      # Genome-wide SNP panel (OE9 assembly)
```

### Execution Order
1. **Phase 0 (`00_phase0_audit/`):** Sample QC, sequencing depth profiling, and LOCO kinship (`K_SNP`) construction.
2. **Phases 1-4 (`01_*` to `04_*`):** Genome-wide STR-GWAS, fine-mapping (`SuSiE`), and multi-year (2022-2024) REML stability.
3. **Phase 5 (`05_phase5_gp/`):** Genomic prediction benchmarks (`CV1`, `CV00`, `CV0`, `LOCO-Cluster`, small-panel curves).
4. **Phase 6 & Revisions (`06_*`):** Per-call `DP >= 5/8/10` uniform audit, 73-gene fruit lipid pathway scan (STR vs. SNP), bidirectional trans-SNP conditional tests, and `CACTIH010007315.1` <-> Chr19 linkage verification.
5. **Phase 7 (`07_phase7_figures/`):** Generates all 6 main figures (`Fig 1-6`), 5 supplementary figures (`Fig S1-S5`), 3 main tables (`Table 1-3`), and Additional Files (`S1-S7`).

See [`SCRIPT_MANIFEST.md`](SCRIPT_MANIFEST.md) for the complete script inventory.
