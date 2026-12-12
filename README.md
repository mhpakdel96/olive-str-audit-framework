<div align="center">

# Olive STR-GWAS Auditing & Genomic Prediction Benchmarking Framework

**A reproducible five-stage auditing framework for short-read short tandem repeat (STR) GWAS and genomic prediction in heterozygous, scaffold-rich plant genomes**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2B4C59?logo=python&logoColor=white)](environment.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-4A6B4E.svg)](LICENSE)
[![Figure Gallery](https://img.shields.io/badge/Figures-11_Publication_Panels-C99A2E.svg)](docs/FIGURES.md)
[![Reproducibility](https://img.shields.io/badge/FAIR-Track_A_%26_B_Verified-2B4C59.svg)](docs/REPRODUCIBILITY.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25129420.svg)](https://doi.org/10.5281/zenodo.25129420)

[Overview](#overview) &bull; [Auditing Funnel](#the-five-stage-uniform-auditing-funnel) &bull; [Quickstart](#quickstart--5-seconds-on-toy-data) &bull; [Figure Gallery](docs/FIGURES.md) &bull; [Reproducibility](docs/REPRODUCIBILITY.md) &bull; [Citation](#citation)

</div>

---

## Overview

Short-read STR genotyping in heterozygous, scaffold-rich plant assemblies such as olive (*Olea europaea* L., `Farga OE9`) is susceptible to two major technical artifacts: **low per-call sequencing-depth instability** and **trans-contig SNP tagging** (including unplaced scaffolds physically linked to chromosomal QTLs), which invalidate single-contig statistical fine-mapping (`SuSiE`). Furthermore, cross-year genomic prediction in clonally propagated trees can be confounded by clonal repeatability if `CV0` is not benchmarked against a marker-free baseline and unseen genotypes (`CV00`).

This repository accompanies our *GigaScience* study (**Pakdel et al., 2026**) and provides:
1. **A standalone, reusable CLI framework** (`workflow/str_gwas_audit_framework.py`) implementing the five-stage auditing funnel and `TOST +/-0.05` genomic prediction benchmark on any STR + SNP cohort.
2. **A self-contained synthetic validation suite** (`toy_data/` + `tests/run_smoke_test.sh`) planting ground-truth depth and scaffold traps for `<5`-second verification.
3. **The complete Phase 0-7 analytical codebase** (`manuscript_analysis/`) and unified **Olive Botanical + Times** publication plotting/table scripts (`scripts_manuscript/`) reproducing all 6 main figures, 5 supplementary figures, 3 main tables, and Additional Files S1-S7.

<p align="center">
  <img src="docs/figures/main/Fig2_GWAS_Auditing_Funnel_and_Uniform_Matrix.png" alt="Systematic STR-GWAS Auditing Funnel and Uniform Audit Matrix" width="96%">
  <br>
  <em><b>Figure 2:</b> Systematic genome-wide STR-GWAS auditing funnel (Primary DP &ge; 5 vs. Unfiltered DP &ge; 1 sensitivity) and uniform locus-level audit matrix across all 9 primary discovery loci. See the full <a href="docs/FIGURES.md">11-figure publication gallery</a>.</em>
</p>

---

## The Five-Stage Uniform Auditing Funnel

| Stage | Auditing Gate / Criterion | Purpose | Outcome in *Olea europaea* (`N = 96`, 24 Traits) |
| :---: | :--- | :--- | :--- |
| **1** | **Per-Call Depth QC** (`DP >= 5`, miss <= 20%, carriers >= 5) | Removes low-depth stutter/dropout calls prior to GWAS | `139,556 -> 77,883` testable STRs (`55.8%`; `71.9%` homopolymers); `K_SNP` vs `K_STR_DP5` *r* = `0.9722` (&rho; = `0.9311`) |
| **2** | **Multi-Trait LOCO-GLS** (Li-Ji *M*<sub>eff</sub> = 6.06; Nyholt 15.09) | Mixed-model association across correlated traits + `Panel90` depth-covariate check | `9` unique Li-Ji discoveries (`15` in unfiltered `DP >= 1` scan); `0` pass strict Nyholt + all gates |
| **3** | **Cis/Trans SNP Tagging** (max *r*<sup>2</sup><sub>other</sub> < 0.50) | Flags distant/scaffold SNP proxies that invalidate local `SuSiE PIP` | `5/9` excluded as trans-tagged; `55/62` (`88.7%`) SNPs on unplaced `CACTIH010007315.1` anchor to Chr19 `16-18 Mb` (*KAS*, *r*<sup>2</sup> = `0.814`) |
| **4** | **Multi-Depth & 3-Year Stability** (`DP >= 8/10`, *C* >= 5, *P* < 10<sup>-4</sup>) | Confirms depth persistence and 2022-2024 tree-level REML direction consistency | `3` loci survive `DP >= 8` (`2` persist at `DP >= 10`); all `3` consistent across 2022-2024 (`P_Yr = 0.06-0.59`) |
| **5** | **Genomic Prediction Benchmark** (`GBLUP`, `TOST +/-0.05`) | Evaluates equivalence against dense SNPs across `CV1`, `CV00`, `CV0`, and `LOCO-Cluster` | **24/24** traits equivalent in `CV1` (`N <= 96` & `Panel90`) and **8/8** in `CV00` using **8.21x fewer** markers; `CV0` (`r = 0.70-0.96`) matched by marker-free baseline (`0.68-0.97`) |

> **Targeted Lipid Pathway Scan (73 Pre-Specified Fruit-Expressed Genes, +/-50 kb):** Matched SNPs (`85,518` variants) identified **11** canonical lipid genes at Li-Ji FDR (including Nyholt-significant *ENR* and *KAS*, plus two *FAD2* paralogs), whereas `567` `DP >= 5` STRs highlighted **3** candidate association regions (*KAS*, *ACCase*, and *DGAT1*), illustrating localized complementarity rather than superior STR discovery power.

---

## Visual Highlights

<details>
<summary><b>Click to preview Main Figures 1, 3, 4, 5, and 6 (or open the full 11-figure gallery)</b></summary>
<br>

| Figure 1: Depth Attrition & Kinship | Figure 3: Trans-Tagging & 3-Yr Stability |
| :---: | :---: |
| <img src="docs/figures/main/Fig1_STR_Landscape_Depth_Attrition_and_Kinship.png" width="100%"> | <img src="docs/figures/main/Fig3_TransTagging_Unplaced_Scaffold_and_3Yr_Stability.png" width="100%"> |

| Figure 4: 73-Gene Lipid Pathway Scan | Figure 5: Genomic Prediction Equivalence |
| :---: | :---: |
| <img src="docs/figures/main/Fig4_Targeted_Lipid_Pathway_STR_vs_SNP.png" width="100%"> | <img src="docs/figures/main/Fig5_Genomic_Prediction_Equivalence_DP5.png" width="100%"> |

<p align="center">
  <b>Figure 6: Small-Panel Marker Efficiency Curves (100 to 5,000 Markers)</b><br>
  <img src="docs/figures/main/Fig6_Small_Panel_Marker_Efficiency_Curves.png" width="80%">
</p>

</details>

See [`docs/FIGURES.md`](docs/FIGURES.md) for high-resolution previews of all 6 main figures and 5 supplementary figures (`Fig S1-S5`).

---

## Quickstart (< 5 Seconds on Toy Data)

```bash
# 1. Clone repository and create environment
git clone https://github.com/mhpakdel96/olive-str-audit-framework.git
cd olive-str-audit-framework
conda env create -f environment.yml
conda activate olive-str-audit

# 2. Run end-to-end verification on synthetic data (3 planted audit traps)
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
├── workflow/
│   └── str_gwas_audit_framework.py        # Standalone 5-stage CLI auditing & GP pipeline
├── toy_data/
│   ├── generate_toy_data.py               # Synthetic data generator (3 planted audit cases)
│   └── toy_*.csv                          # Pre-generated toy matrices (N = 60)
├── tests/
│   └── run_smoke_test.sh                  # End-to-end verification script (< 5 s)
├── manuscript_analysis/                   # Complete Phase 0-7 olive study analysis codebase
├── scripts_manuscript/                    # Finalized Olive Botanical + Times plotting & table scripts
│   ├── 01_generate_all_publication_figures.py
│   ├── 03_generate_all_tables_and_additional_files.py
│   └── 04_generate_supplementary_figures.py
├── docs/
│   ├── FIGURES.md                         # Visual gallery for Fig 1-6 and Fig S1-S5
│   ├── REPRODUCIBILITY.md                 # Track A (CLI) & Track B (Full manuscript) guide
│   ├── SCRIPT_MANIFEST.md                 # Complete inventory of Phase 0-7 scripts
│   └── figures/
│       ├── main/                          # Publication PNGs (Fig 1-6)
│       └── supplementary/                 # Supplementary PNGs (Fig S1-S5)
├── environment.yml                        # Reproducible Conda environment
├── CITATION.cff                           # Machine-readable author & citation metadata
└── LICENSE                                # MIT License
```

---

## Reproducibility & Data Availability

- **Framework Verification (Track A):** Self-contained CLI verification via `bash tests/run_smoke_test.sh`.
- **Full Manuscript Reproduction (Track B):** Complete Phase 0-7 analysis scripts are archived in [`manuscript_analysis/`](manuscript_analysis/) and indexed in [`docs/SCRIPT_MANIFEST.md`](docs/SCRIPT_MANIFEST.md), with step-by-step data placement instructions in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## Citation

If you use this framework or codebase, please use the GitHub **Cite this repository** metadata ([`CITATION.cff`](CITATION.cff)) and cite:

> Pakdel M.H., Asadi A., Anisimova M., Hosseini Mazinani M. (2026). *A Reproducible Auditing Framework for Short-Read Short Tandem Repeat GWAS and Genomic Prediction Benchmarking in Olive (Olea europaea L.).* Submitted to *GigaScience*.

## License

Released under the [MIT License](LICENSE).
