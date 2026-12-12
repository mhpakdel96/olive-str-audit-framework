# Publication Figure Gallery (Main & Supplementary)

All 11 publication figures are rendered in unified **Times serif (`Nimbus Roman` + `STIX`)** typography using the **Olive Botanical** colorblind-safe palette (`scripts_manuscript/01_generate_all_publication_figures.py` and `04_generate_supplementary_figures.py`).

---

## Main Figures (Figures 1-6)

### Figure 1: STR Motif Landscape, Per-Call Depth Attrition, and Kinship Concordance
<p align="center">
  <img src="figures/main/Fig1_STR_Landscape_Depth_Attrition_and_Kinship.png" alt="Figure 1" width="96%">
</p>
<em>Repeat-unit period distribution (raw 145.8k vs. primary DP &ge; 5 77.9k), progressive depth QC attrition (DP &ge; 1 to 10), and pairwise kinship concordance between 639,796 LD-pruned SNPs and 77,883 DP &ge; 5 STRs (Pearson r = 0.9722, Spearman &rho; = 0.9311).</em>

---

### Figure 2: Genome-Wide STR-GWAS Auditing Funnel and Uniform Audit Matrix
<p align="center">
  <img src="figures/main/Fig2_GWAS_Auditing_Funnel_and_Uniform_Matrix.png" alt="Figure 2" width="96%">
</p>
<em>Uniform seven-step attrition comparing primary DP &ge; 5 (9 &rarr; 3 &rarr; 2 &rarr; 0) versus unfiltered DP &ge; 1 (15 &rarr; 1 &rarr; 1 &rarr; 0), alongside locus-level audit verdicts across all 9 primary genome-wide discovery loci.</em>

---

### Figure 3: Cis/Trans SNP Tagging Audit, Unplaced Scaffold Linkage, and Three-Year Stability
<p align="center">
  <img src="figures/main/Fig3_TransTagging_Unplaced_Scaffold_and_3Yr_Stability.png" alt="Figure 3" width="96%">
</p>
<em>Genome-wide same-contig versus other-contig max r<sup>2</sup> audit, physical linkage of unplaced scaffold CACTIH010007315.1 to Chr19 16-18 Mb (55/62 SNPs; anchor r<sup>2</sup> = 0.814), and 2022-2024 REML effect consistency for the 3 surviving genome-wide loci.</em>

---

### Figure 4: Targeted 73-Gene Fruit Lipid Pathway Scan (STR vs. SNP)
<p align="center">
  <img src="figures/main/Fig4_Targeted_Lipid_Pathway_STR_vs_SNP.png" alt="Figure 4" width="96%">
</p>
<em>Matched targeted SNP (11 Li-Ji genes, including Nyholt-significant ENR and KAS) versus DP &ge; 5 STR (3 candidate regions: KAS, ACCase, DGAT1) comparison, bidirectional conditional audit against distant trans-SNPs, and 3-year consistency.</em>

---

### Figure 5: Genomic Prediction Equivalence (DP &ge; 5) and CV0 Repeatability Baseline
<p align="center">
  <img src="figures/main/Fig5_Genomic_Prediction_Equivalence_DP5.png" alt="Figure 5" width="96%">
</p>
<em>TOST (&plusmn;0.05) equivalence across 24/24 traits in CV1 (N &le; 96 and Panel90) and 8/8 traits in CV00 using 8.21&times; fewer STR markers, heterogeneous LOCO-Cluster outcomes, and marker-free clonal repeatability baseline in CV0.</em>

---

### Figure 6: Small-Panel Genomic Prediction Efficiency Curves (100 to 5,000 Markers)
<p align="center">
  <img src="figures/main/Fig6_Small_Panel_Marker_Efficiency_Curves.png" alt="Figure 6" width="94%">
</p>
<em>Mean prediction accuracy (r &plusmn; SE across 8 core traits) and paired bootstrap 95% CIs for Top-GWAS and Random STR versus SNP panels across 100 to 5,000 markers.</em>

---

## Supplementary Figures (Figures S1-S5)

| Figure | Description | Preview |
| :---: | :--- | :---: |
| **Fig S1** | Population structure (`K = 4` + 6 reference cultivars) and per-sample mean STR read depth | [View PNG](figures/supplementary/FigS1_Population_Structure_and_STR_Depth.png) |
| **Fig S2** | 24-trait phenotypic correlation matrix and eigenvalue scree plot (`M_eff` Li-Ji / Nyholt) | [View PNG](figures/supplementary/FigS2_24Trait_Correlation_and_Meff_Scree.png) |
| **Fig S3** | Per-call depth attenuation trajectories (`DP >= 5 -> 8 -> 10`) for genome-wide & lipid hits | [View PNG](figures/supplementary/FigS3_Depth_Sensitivity_Trajectories.png) |
| **Fig S4** | Six-tissue Farga OE9 expression atlas and cultivar (`Mari` vs. `Shengeh`) fruit TPM | [View PNG](figures/supplementary/FigS4_Candidate_Gene_Expression_Atlas.png) |
| **Fig S5** | Absolute GBLUP prediction accuracy (`r`) across all 24 traits (`CV1`, `CV00`, `LOCO-Cluster`) | [View PNG](figures/supplementary/FigS5_Absolute_Genomic_Prediction_Accuracy_24Traits.png) |
