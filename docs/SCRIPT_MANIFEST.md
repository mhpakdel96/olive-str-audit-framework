# Manuscript Analysis Script Manifest (Phases 0-7)

Complete inventory of analysis, auditing, and visualization scripts used to generate all results, figures, and tables in the accompanying *Olea europaea* STR-GWAS manuscript.

| Phase / Directory | Script | Type |
|---|---|---|
| `00_phase0_audit` | `00_phase0_audit/01_phase0_comprehensive_audit.py` | `py` |
| `00_phase0_audit` | `00_phase0_audit/02_phase0_genome_depth_platform.py` | `py` |
| `00_phase0_audit` | `00_phase0_audit/03_build_loco_and_depth_audit.py` | `py` |
| `01_phase1_pheno_meff_power` | `01_phase1_pheno_meff_power/01_phase1_meff_power_delta.py` | `py` |
| `02_phase2_gwas` | `02_phase2_gwas/01_str_loco_gwas_and_phase0_gate.py` | `py` |
| `02_phase2_gwas` | `02_phase2_gwas/02_snp_loco_gwas_and_fair_comparison.py` | `py` |
| `03_phase3_stability` | `03_phase3_stability/01_tree_level_stability_reml.py` | `py` |
| `04_phase4_independence` | `04_phase4_independence/01_phase4_susie_and_untagged_reml.py` | `py` |
| `05_phase5_gp` | `05_phase5_gp/01_phase5_genomic_prediction.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/01_phase6_candidates_perm_and_marishengeh.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/02_extract_tier1_gene_annotations.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/03_fetch_ensembl_annotations.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/04_peer_review_revisions.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/05a_chr5_biomart_annot.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/05b_complete_chr5_lnol_and_fair3level.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/05c_fix_fair3level_exact_gls.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/06_final_audit_dp10_and_reconcile.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/07_genomewide_dp_qc_and_audit.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/08_susie_new_dp5_loci.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/09_dp5_new_loci_biomart_annot.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/10_targeted_lipid_pathway_str_gwas.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/11_audit_targeted_lipid_hits.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/12_targeted_snp_p3_and_gp_dp5.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/13_trans_snp_pvals_11genes_and_cv1_24traits.py` | `py` |
| `06_phase6_functional` | `06_phase6_functional/14_check_scaf7315_chr19_ld.py` | `py` |
| `07_phase7_figures` | `07_phase7_figures/01_generate_all_publication_figures.py` | `py` |
| `07_phase7_figures` | `07_phase7_figures/02_fix_fig6_small_panel.py` | `py` |
| `07_phase7_figures` | `07_phase7_figures/03_generate_all_tables_and_additional_files.py` | `py` |
| `07_phase7_figures` | `07_phase7_figures/04_generate_supplementary_figures.py` | `py` |
| `utils` | `utils/common.R` | `R` |
| `utils` | `utils/theme_olive.R` | `R` |
