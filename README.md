<div align="center">

# Olive STR-GWAS Auditing & Genomic Prediction Benchmarking Framework

**A reproducible five-stage auditing funnel for short-read short tandem repeat (STR) GWAS and genomic prediction in fragmented plant genomes**

[![Audit Framework CI](https://github.com/mhpakdel96/olive-str-audit-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/mhpakdel96/olive-str-audit-framework/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](environment.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-DOI_Pending-blue.svg)](#citation)

</div>

---

## Overview

Short-read STR genotyping in heterozygous, scaffold-rich plant assemblies such as olive (*Olea europaea* L., `OE9`) suffers from two major sources of false positives: **low per-call sequencing depth artifacts** and **trans-contig SNP tagging** (including unplaced scaffolds physically linked to chromosomal QTLs), which invalidate standard in-window statistical fine-mapping (`SuSiE`).

This repository provides:
1. **A standalone, reusable CLI framework** (`workflow/str_gwas_audit_framework.py`) that applies a uniform five-stage auditing funnel and genomic prediction equivalence benchmark (`TOST +/-0.05`) to any STR + SNP dataset.
2. **The complete analytical codebase** (`manuscript_analysis/`) and figure/table generation pipelines (`scripts_manuscript/`) for our *GigaScience* study evaluating 77,883 depth-filtered STRs against 639,796 LD-pruned SNPs across 24 olive oil fatty acid traits (`N = 96`, 3 harvest years).

<p align="center">
  <img src="docs/assets/fig2_audit_funnel.png" alt="Systematic STR-GWAS Auditing Funnel and Uniform Audit Matrix" width="92%">
  <br>
  <em><b>Figure 2 (Overview):</b> Systematic genome-wide STR-GWAS auditing funnel (Primary DP &ge; 5 vs. Unfiltered DP &ge; 1 sensitivity) and uniform locus-level audit matrix across all 9 primary discovery loci.</em>
</p>

---

## The Five-Stage Uniform Auditing Funnel

| Stage | Gate / Criterion | Purpose | Key Outcome in *Olea europaea* (`N = 96`) |
| :---: | :--- | :--- | :--- |
| **1** | **Per-Call Depth QC** (`DP >= 5`, miss <= 20%, carriers >= 5) | Eliminates low-depth stutter/dropout calls before association testing | `139,556 -> 77,883` testable STRs (`55.8%`); `K_SNP` vs `K_STR_DP5` *r* = 0.9722 |
| **2** | **Multi-Trait LOCO-GLS** (Li-Ji *M*_eff = 6.06; Nyholt 15.09) | Exact mixed-model scan across correlated traits with population structure control | `9` unique discovery loci at Li-Ji FDR (`0` survive strict Nyholt + all rules) |
| **3** | **Genome-Wide Cis/Trans Tagging** (max *r*<sup>2</sup>_other < 0.50) | Flags distant/unplaced-scaffold SNP proxies that invalidate in-window `SuSiE PIP` | `5/9` excluded as trans-tagged; proved `CACTIH010007315.1` links to Chr19 `16-18 Mb` (*KAS*) |
| **4** | **Multi-Depth & Multi-Year Audit** (`DP >= 8/10`, *C* >= 5, *P* < 10<sup>-4</sup>) | Verifies robustness to stricter depth cutoffs and 3-year REML consistency (2022-2024) | `3` loci survive `DP >= 8` (`2` also survive `DP >= 10`); all `3` consistent across 3 years |
| **5** | **Genomic Prediction Benchmark** (`GBLUP`, `TOST +/-0.05`) | Tests whether STRs match or exceed dense SNPs in `CV1`, `CV00`, `CV0`, and `LOCO-Cluster` | **24/24** traits statistically equivalent in `CV1` (`N <= 96` & `Panel90`) and **8/8** in `CV00` using **8.21x fewer** markers |

> **Targeted Lipid Pathway Summary (73 Pre-Specified Fruit-Expressed Genes, +/-50 kb):** The matched SNP scan (`85,518` SNPs) identified **11** lipid genes at Li-Ji FDR (including *ENR*, *KAS*, and two *FAD2* paralogs), whereas the STR panel (`567` `DP >= 5` STRs) identified **3** candidate association regions (*KAS*, *ACCase*, *DGAT1*), demonstrating complementary rather than superior locus discovery.

---

## Quickstart (< 5 Seconds on Toy Data)

```bash
# 1. Clone repository and create environment
git clone [https://github.com/mhpakdel96/olive-str-audit-framework.git](https://github.com/mhpakdel96/olive-str-audit-framework.git)
cd olive-str-audit-framework
conda env create -f environment.yml
conda activate olive-str-audit

# 2. Run end-to-end verification on synthetic data (3 planted audit scenarios)
bash tests/run_smoke_test.sh
```

### Running the CLI Framework on Your Own Dataset

```bash
python workflow/str_gwas_audit_framework.py \
  --str-geno path/to/str_dosage.csv \
  --str-dp   path/to/str_percall_dp.csv \
  --str-info path/to/str_metadata.csv \
  --snp-geno path/to/snp_dosage.csv \
  --snp-info path/to/snp_metadata.csv \
  --pheno    path/to/phenotypes.csv \
  --out-dir  results/audit_run \
  --min-dp 5 --max-miss 0.20 --min-carriers 5 --trans-r2 0.50 --gp-repeats 20
```

---

## Repository Structure

```text
olive-str-audit-framework/
├── .github/workflows/ci.yml               # Automated CI running smoke test on every push
├── workflow/
│   └── str_gwas_audit_framework.py        # Standalone 5-stage CLI auditing & GP pipeline
├── toy_data/
│   ├── generate_toy_data.py               # Synthetic data generator (3 planted audit cases)
│   └── toy_*.csv                          # Pre-generated toy matrices (N = 60)
├── tests/
│   └── run_smoke_test.sh                  # End-to-end smoke test script
├── manuscript_analysis/                   # Full Phase 0-7 olive study analysis scripts
├── scripts_manuscript/                    # Publication figure (Fig 1-6, S1-S5) & table scripts
├── docs/
│   ├── REPRODUCIBILITY.md                 # Track A (CLI) & Track B (Full manuscript) guide
│   ├── SCRIPT_MANIFEST.md                 # Complete inventory of Phase 0-7 scripts
│   └── assets/fig2_audit_funnel.png       # Visual overview figure
├── environment.yml                        # Reproducible Conda environment
├── CITATION.cff                           # Machine-readable citation metadata
└── LICENSE                                # MIT License
```

---

## Reproducibility & Data Availability

- **Framework Verification (Track A):** Fully self-contained and continuously verified via GitHub Actions CI.
- **Full Manuscript Reproduction (Track B):** Complete phase-by-phase scripts are provided in [`manuscript_analysis/`](manuscript_analysis/) and indexed in [`docs/SCRIPT_MANIFEST.md`](docs/SCRIPT_MANIFEST.md). Detailed data placement and execution instructions are documented in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## Citation

If you use this auditing framework or any part of the analysis pipeline, please cite the repository (`CITATION.cff`) and the accompanying *GigaScience* manuscript (DOI to be added upon Zenodo release and journal publication).

## License

This project is released under the [MIT License](LICENSE).
