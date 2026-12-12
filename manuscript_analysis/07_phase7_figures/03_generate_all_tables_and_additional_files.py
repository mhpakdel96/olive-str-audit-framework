#!/usr/bin/env python3
"""
Phase 7 — Main Manuscript Tables (Table 1-3) & Additional Files (S1-S7) for GigaScience
Generates formatted Excel workbooks (.xlsx), TSVs, and Markdown tables directly from locked outputs.
"""
import os
import numpy as np
import pandas as pd

REV_DIR = "results/06b_revisions"
GP_DIR  = "results/05_phase5_gp"
OUT_DIR = "results/07_phase7_tables"
TSV_DIR = os.path.join(OUT_DIR, "additional_files_tsv")
os.makedirs(TSV_DIR, exist_ok=True)

def fmt_p(val):
    if pd.isna(val):
        return "NA"
    v = float(val)
    return f"{v:.2e}" if v < 0.001 else f"{v:.4f}"

def write_excel(path, sheet_dict):
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment
    except ImportError:
        print(f"  [WARN] openpyxl not installed; skipping Excel export for {path} (TSVs saved).")
        return
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sname, df in sheet_dict.items():
            safe_name = sname[:31]
            df.to_excel(writer, sheet_name=safe_name, index=False)
            ws = writer.sheets[safe_name]
            hdr_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
            hdr_font = Font(bold=True, color="FFFFFF", size=10)
            for cell in ws[1]:
                cell.fill = hdr_fill
                cell.font = hdr_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for col in ws.columns:
                max_len = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 48)
            ws.freeze_panes = "A2"
    print(f"  [SAVED EXCEL] {path} ({len(sheet_dict)} sheets)", flush=True)

def save_md_table(df, path, title, footnote):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"## {title}\n\n")
        cols = [str(c) for c in df.columns]
        fh.write("| " + " | ".join(cols) + " |\n")
        fh.write("| " + " | ".join(["---"] * len(cols)) + " |\n")
        for _, row in df.iterrows():
            vals = [str(v).replace("|", "\\|").replace("\n", " ") for v in row.values]
            fh.write("| " + " | ".join(vals) + " |\n")
        fh.write(f"\n\n*Notes:* {footnote}\n")

# ==================================================================
# TABLE 1: Uniform Audit of All 9 Primary (DP>=5) Genome-Wide Discovery Loci
# ==================================================================
print("=== [1] Building Table 1 (Genome-Wide DP>=5 Uniform Audit) ===", flush=True)
u5 = pd.read_csv(os.path.join(REV_DIR, "R9_03_Uniform_Audit_DP5_Hits.csv"))
s_new = pd.read_csv(os.path.join(REV_DIR, "R9_06_SuSiE_New_DP5_Loci.csv")).set_index(["Trait", "LocusID"])
for idx, r in u5.iterrows():
    key = (r["Trait"], r["LocusID"])
    if pd.isna(r["Unif_LeadSTR_PIP"]) and key in s_new.index:
        u5.loc[idx, "Unif_LeadSTR_PIP"] = float(s_new.loc[key, "Unif_LeadSTR_PIP"])

p3_gw = pd.read_csv(os.path.join(REV_DIR, "R11_03_Phase3_Stability_3_GW_DP5_Loci.csv")).set_index("LocusID")

# Collapse to 9 unique loci (lead trait per locus) + count traits passing Li-Ji
n_tr_map = u5.groupby("LocusID")["Trait"].nunique().to_dict()
u9 = u5.sort_values("P_96").groupby("LocusID", as_index=False).first()

def t1_rank(r):
    pass8 = (r["Max_R2_OtherContig_GW"] < 0.50) and (pd.notna(r["Unif_LeadSTR_PIP"]) and r["Unif_LeadSTR_PIP"] >= 0.90) and (r["Status_DP8"] == "Depth_Robust_P<1e-4")
    pass10 = pass8 and (r["Status_DP10"] == "Depth_Robust_P<1e-4")
    return (0 if pass10 else (1 if pass8 else (2 if r["Max_R2_OtherContig_GW"] < 0.50 else 3)), r["P_96"])

u9["_rk"] = [t1_rank(r) for _, r in u9.iterrows()]
u9 = u9.sort_values("_rk").reset_index(drop=True)

gene_annot_map = {
    "CACTIH010007321.1:21599": "Near LOX (oxidative/aroma; not de novo FA)",
    "5:5911015":               "OE9A042181 intron (Ca/H exchanger, 0 TPM fruit); Dicer 39 kb",
    "3:31314311":              "OE9A024060 intron (F-box, 20 TPM); DnaJ 8.5 kb; MADS 29 kb",
    "7:2641067":               "OE9A095903 CDS (COV1-like Golgi, 7.3 TPM)",
    "CACTIH010007315.1:485649":"Unplaced Chr19 (16-18 Mb, KAS region; r2=0.814 anchor)",
}

t1_rows = []
for _, r in u9.iterrows():
    lid = r["LocusID"]
    trans = r["Max_R2_OtherContig_GW"] >= 0.50
    pip_str = "Invalid (Trans-tag)" if trans else (f"{r['Unif_LeadSTR_PIP']:.3f}" if pd.notna(r["Unif_LeadSTR_PIP"]) else "NA")
    # Uniform Audit Verdict
    if trans:
        verdict = "Excluded: Trans-tagged (r²≥0.50)"
    elif pd.isna(r["Unif_LeadSTR_PIP"]) or r["Unif_LeadSTR_PIP"] < 0.90:
        verdict = "Excluded: PIP<0.90 & DP≥8 C<5"
    elif r["Status_DP8"] == "Depth_Robust_P<1e-4" and r["Status_DP10"] == "Depth_Robust_P<1e-4":
        verdict = "Survives All Rules (incl. DP≥10)"
    elif r["Status_DP8"] == "Depth_Robust_P<1e-4":
        verdict = "Survives DP≥8 (DP≥10 sensitive)"
    else:
        verdict = f"Excluded: {r['Status_DP8']}"

    if lid in p3_gw.index:
        p3r = p3_gw.loc[lid]
        stab_str = f"3-yr consistent (β={p3r['BETA_Main']:+.2f}, P_Main={fmt_p(p3r['P_Main'])}, P_Yr={p3r['P_STRxYear']:.2f})"
    else:
        stab_str = "—"

    t1_rows.append({
        "LocusID": lid,
        "Period_bp": int(r["PERIOD"]),
        "Lead_Trait": r["Trait"],
        "N_Traits_LiJi": int(n_tr_map[lid]),
        "Carriers_DP5": int(r["Carriers_96"]),
        "P_DP5": fmt_p(r["P_96"]),
        "Pass_Nyholt": "Yes" if bool(r["Pass_Nyholt"]) else "No",
        "P_Panel90": fmt_p(r["P_P90"]),
        "Max_r2_Same": round(float(r["Max_R2_SameContig"]), 3),
        "Max_r2_Other": round(float(r["Max_R2_OtherContig_GW"]), 3),
        "SuSiE_Unif_PIP": pip_str,
        "DP8_Audit": f"C={int(r['C_DP8'])}, P={fmt_p(r['P_DP8'])}",
        "DP10_Audit": f"C={int(r['C_DP10'])}, P={fmt_p(r['P_DP10'])}",
        "3Yr_Stability_REML": stab_str,
        "Uniform_Audit_Status": verdict,
        "Genomic_Context": gene_annot_map.get(lid, "Trans-tagged locus"),
    })

table1 = pd.DataFrame(t1_rows)
table1.to_csv(os.path.join(OUT_DIR, "Table1_GW_DP5_Uniform_Audit.tsv"), sep="\t", index=False)
save_md_table(
    table1, os.path.join(OUT_DIR, "Table1_GW_DP5_Uniform_Audit.md"),
    "Table 1. Uniform Audit of All Nine Primary (DP ≥ 5; 77,883 STRs) Genome-Wide Discovery Loci",
    "Primary QC requires per-call DP ≥ 5, missingness ≤ 20%, and ≥ 5 minor-allele carriers. "
    "Trans-tagging rule: loci with genome-wide Max r² ≥ 0.50 against SNPs on any other contig are flagged as trans-tagged and their in-window SuSiE PIP is marked invalid. "
    "Depth robustness requires ≥ 5 carriers and P < 1×10⁻⁴ at DP ≥ 8 and DP ≥ 10. Zero loci pass strict Nyholt FDR (M_eff = 15.09) plus all audit rules."
)

# ==================================================================
# TABLE 2: Targeted Hypothesis-Driven Lipid Pathway Scan (73 Fruit Genes, ±50 kb)
# ==================================================================
print("=== [2] Building Table 2 (Targeted Lipid Pathway: STR vs SNP) ===", flush=True)
t_hits = pd.read_csv(os.path.join(REV_DIR, "R10_03_Targeted_Hits_FDR05_DP5.csv"))
t_aud  = pd.read_csv(os.path.join(REV_DIR, "R10_04_Targeted_Lipid_Hits_Uniform_Audit.csv")).set_index("GeneID")
t_p3   = pd.read_csv(os.path.join(REV_DIR, "R10_05_Targeted_Lipid_Hits_3Yr_Stability.csv")).set_index("GeneID")
t_tr   = pd.read_csv(os.path.join(REV_DIR, "R12_01_TransTag_SNP_Pvals_and_Conditional.csv")).set_index("GeneID")
t_snp3 = pd.read_csv(os.path.join(REV_DIR, "R11_02_Targeted_SNP_Best_in_KAS_ACCase_DGAT1.csv"))
snp11  = pd.read_csv(os.path.join(REV_DIR, "R12_02_Targeted_SNP_11Genes_Annotated.csv"))

t2_specs = [
    ("OE9A120045", "KAS (Beta-ketoacyl synthase)", "19:16089527",              "C16_0_DAF180", 28534, 310.69, "Fruit",
     "Shared SNP–STR candidate region; local SNP stronger (19:16089969, P=1.82e-08; C16:0_180 P=2.45e-07); STR absorbed by local SNPs (PIP=0.003). Distant tag 7315.1:455436 reflects unplaced Chr19 local linkage."),
    ("OE9A046773", "ACCase (Plastid BCCP)",        "CACTIH010007609.1:155431", "C16_1_DAF150", 17388, 100.19, "Fruit",
     "STR discovery advantage over local SNPs (SNP FDR=0.21) and survives conditioning on distant SNP (P=2.1e-04; SNP|STR P=0.40); robust at DP≥8 (P=3.9e-07) but sensitive at DP≥10 (C=13, P=5.1e-03); causality unproven due to potential untyped variants."),
    ("OE9A119597", "DGAT1 (MBOAT / Kennedy)",      "21:12157293",              "C18_2_DAF150", 46603,   9.75, "Root",
     "Weakest candidate: 46.6 kb (>2× LD half-decay), root-predominant expression (9.8 TPM fruit), trans-tagged (r²=0.773), and underpowered at DP≥10 (C=3)."),
]

t2_rows = []
for gid, ename, lid, tr, dist_bp, ftpm, top_t, interp in t2_specs:
    hrow = t_hits[(t_hits["LocusID"] == lid) & (t_hits["Trait"] == tr)].iloc[0]
    arow = t_aud.loc[gid]
    prow = t_p3.loc[gid]
    crow = t_tr.loc[gid]
    s_same = t_snp3[(t_snp3["GeneID"] == gid) & (t_snp3["Trait"] == tr)].iloc[0]
    t2_rows.append({
        "Candidate_Region_Gene": f"{ename} ({gid})",
        "Lead_STR_DP5": f"{lid} (P={int(hrow['PERIOD'])})",
        "Lead_Trait": tr,
        "Dist_to_Gene_bp": dist_bp,
        "Fruit_TPM_TopTissue": f"{ftpm:.1f} ({top_t})",
        "STR_DP5_P_FDR": f"P={fmt_p(hrow['P_96'])}, FDR={hrow['FDR_Targeted']:.4f} (C={int(hrow['Carriers_96'])})",
        "STR_DP8_DP10_Audit": f"DP≥8: C={int(hrow['C_DP8'])}, P={fmt_p(hrow['P_DP8'])} | DP≥10: C={int(hrow['C_DP10'])}, P={fmt_p(hrow['P_DP10'])}",
        "Local_Targeted_SNP_SameTrait": f"P={fmt_p(s_same['P_SNP'])}, FDR={s_same['FDR_Targeted_SNP']:.3f} ({s_same['Best_SNP']})",
        "Max_r2_Same_Other": f"{arow['Max_R2_SameContig']:.3f} / {arow['Max_R2_OtherContig_GW']:.3f} ({arow['Best_SNP_Other']})",
        "Distant_SNP_P_and_Bidirectional": f"SNP P={fmt_p(crow['P_Best_SNP_Other'])} | STR|SNP={fmt_p(crow['P_STR_cond_OtherSNP'])} | SNP|STR={fmt_p(crow['P_OtherSNP_cond_STR'])}",
        "3Yr_Consistency_2022_2024": f"Same dir. (β={prow['BETA_Main']:+.2f}, P_Main={fmt_p(prow['P_Main'])}, P_Yr={prow['P_STRxYear']:.2f})",
        "Balanced_Interpretation": interp,
    })

table2 = pd.DataFrame(t2_rows)
table2.to_csv(os.path.join(OUT_DIR, "Table2_Targeted_Lipid_Pathway_STR_vs_SNP.tsv"), sep="\t", index=False)
save_md_table(
    table2, os.path.join(OUT_DIR, "Table2_Targeted_Lipid_Pathway_STR_vs_SNP.md"),
    "Table 2. Targeted Hypothesis-Driven Lipid Pathway Scan (73 Pre-Specified Fruit-Expressed Genes, ±50 kb): STR (567 DP ≥ 5 STRs) vs. SNP (85,518 SNPs)",
    "All three STR loci are designated candidate association regions consistent across three years (2022–2024), not confirmed causal QTLs. "
    "Conversely, the matched targeted SNP scan identified 11 unique genes at Li–Ji FDR (including Nyholt-significant ENR [OE9A114340, lnOL P=3.10×10⁻⁹] and KAS [OE9A120045, C18:1_180 P=1.82×10⁻⁸], plus two FAD2 paralogs, ACCA, Oleosin, FabH, and DGAT1/MBOAT), 10 of which were missed by the STR panel."
)

# ==================================================================
# TABLE 3: Genomic Prediction Benchmark (Primary DP>=5 77,883 STRs vs 639,796 SNPs)
# ==================================================================
print("=== [3] Building Table 3 (Genomic Prediction Benchmark DP>=5) ===", flush=True)
cv1_all = pd.read_csv(os.path.join(REV_DIR, "R12_03_CV1_24traits_DP5_N96_and_Panel90.csv"))
gp_dp5  = pd.read_csv(os.path.join(REV_DIR, "R11_04_Genomic_Prediction_DP5_77883STRs.csv"))
cv0b    = pd.read_csv(os.path.join(REV_DIR, "R9_05_CV0_MarkerFree_Baseline_Comparison.csv"))

def summarize_gp(df, scen_name, cohort_desc, note):
    vc = df["Verdict"].value_counts().to_dict()
    vc_str = "; ".join(f"{k}: {v}/{len(df)}" for k, v in vc.items())
    return {
        "Scenario": scen_name,
        "Cohort_and_Traits": cohort_desc,
        "Mean_r_SNP_639k": round(float(df["r_SNP"].mean()), 4),
        "Mean_r_STR_DP5_78k": round(float(df["r_STR_DP5"].mean()), 4),
        "Mean_Delta_r_STR_minus_SNP": round(float(df["Delta_r"].mean()), 4),
        "Range_Delta_r": f"{df['Delta_r'].min():+.4f} to {df['Delta_r'].max():+.4f}",
        "Equivalence_TOST_pm005_Verdict": vc_str,
        "Interpretation": note,
    }

cv1_96 = cv1_all[cv1_all["Cohort"] == "N96_Primary"]
cv1_90 = cv1_all[cv1_all["Cohort"] == "Panel90_Sensitivity"]
cv00   = gp_dp5[gp_dp5["Scenario"] == "CV00_NewGeno24"]
loco   = gp_dp5[gp_dp5["Scenario"] == "LeaveOneClusterOut"]

t3_rows = [
    summarize_gp(cv1_96, "CV1 (Primary, 5-fold × 20)", "N ≤ 96; all 24 traits",
                 "Complete statistical equivalence (24/24 traits within ±0.05) using 8.21× fewer STR markers (K_SNP vs K_STR_DP5 r = 0.9722)."),
    summarize_gp(cv1_90, "CV1 (Sensitivity, 5-fold × 20)", "Panel90 (N ≤ 90); all 24 traits",
                 "Complete statistical equivalence (24/24 traits) after excluding 6 reference cultivars."),
    summarize_gp(cv00, "CV00 (New Genotypes in 2024)", "Panel90 (N = 87); 8 core traits",
                 "Complete statistical equivalence (8/8 traits) predicting held-out genotypes across harvest years."),
    summarize_gp(loco, "Leave-One-Cluster-Out (K = 4)", "Panel90 (N = 90); 8 core traits",
                 "Suggestive, heterogeneous pattern (unadjusted): STR higher in 4 traits (+0.056 to +0.080), SNP higher in C18:0 (−0.107), inconclusive in 3."),
    {
        "Scenario": "CV0 (2022–23 → 2024, Same Geno)",
        "Cohort_and_Traits": "Panel90 (N = 87); 8 core traits",
        "Mean_r_SNP_639k": round(float(cv0b["r_SNP"].mean()), 4),
        "Mean_r_STR_DP5_78k": round(float(cv0b["r_STR"].mean()), 4),
        "Mean_Delta_r_STR_minus_SNP": round(float((cv0b["r_STR"] - cv0b["r_SNP"]).mean()), 4),
        "Range_Delta_r": f"{(cv0b['r_STR'] - cv0b['r_SNP']).min():+.4f} to {(cv0b['r_STR'] - cv0b['r_SNP']).max():+.4f}",
        "Equivalence_TOST_pm005_Verdict": f"Marker-free baseline mean r = {cv0b['r_Baseline_2223Mean_or_KeqI'].mean():.4f}",
        "Interpretation": "High CV0 accuracy (0.76–0.96) is driven almost entirely by clonal repeatability; marker-free 2022–23 mean matches both SNP and STR GBLUP.",
    }
]

table3 = pd.DataFrame(t3_rows)
table3.to_csv(os.path.join(OUT_DIR, "Table3_Genomic_Prediction_Benchmark_DP5.tsv"), sep="\t", index=False)
save_md_table(
    table3, os.path.join(OUT_DIR, "Table3_Genomic_Prediction_Benchmark_DP5.md"),
    "Table 3. Genomic Prediction Benchmark: Primary DP ≥ 5 STR Panel (77,883 STRs) vs. LD-Pruned SNP Panel (639,796 SNPs; 8.21× Fewer STR Markers)",
    "Missing STR genotypes after per-call DP ≥ 5 masking were imputed by locus mean prior to standardization and GRM construction. "
    "CV00, CV0, and Leave-One-Cluster-Out were evaluated on Panel90 because the 6 external reference cultivars lack 3-year tree-level harvest records."
)

write_excel(os.path.join(OUT_DIR, "Main_Tables_1_to_3.xlsx"), {
    "Table1_GW_Audit": table1,
    "Table2_Targeted_Lipid": table2,
    "Table3_Genomic_Prediction": table3,
})

# ==================================================================
# ADDITIONAL FILES (S1 to S7) — Excel Workbook + Individual TSVs
# ==================================================================
print("\n=== [4] Building Additional Files (S1–S7) ===", flush=True)

# S1: Depth QC Attrition + Full DP>=5 Audit (all trait-locus pairs)
s1_attrition = pd.DataFrame([
    {"PerCall_DP_Threshold": "DP>=1 (Unfiltered Sens.)", "Testable_STRs": 139556, "NonHomopolymer_STRs": 38045, "Retained_Pct": 100.0, "GW_LiJi_Loci": 15, "Panel90_Robust": 15, "No_TransTag": 7, "Valid_PIP_ge090": 4, "DP8_Robust": 1, "DP10_Robust": 1, "Nyholt_AllRules": 0},
    {"PerCall_DP_Threshold": "DP>=3",                    "Testable_STRs": 112487, "NonHomopolymer_STRs": 31044, "Retained_Pct": 80.6,  "GW_LiJi_Loci": np.nan, "Panel90_Robust": np.nan, "No_TransTag": np.nan, "Valid_PIP_ge090": np.nan, "DP8_Robust": np.nan, "DP10_Robust": np.nan, "Nyholt_AllRules": np.nan},
    {"PerCall_DP_Threshold": "DP>=5 (Primary QC)",       "Testable_STRs": 77883,  "NonHomopolymer_STRs": 21901, "Retained_Pct": 55.8,  "GW_LiJi_Loci": 9,  "Panel90_Robust": 9,  "No_TransTag": 4, "Valid_PIP_ge090": 3, "DP8_Robust": 3, "DP10_Robust": 2, "Nyholt_AllRules": 0},
    {"PerCall_DP_Threshold": "DP>=8 (Strict Depth)",     "Testable_STRs": 24689,  "NonHomopolymer_STRs": 7729,  "Retained_Pct": 17.7,  "GW_LiJi_Loci": np.nan, "Panel90_Robust": np.nan, "No_TransTag": np.nan, "Valid_PIP_ge090": np.nan, "DP8_Robust": np.nan, "DP10_Robust": np.nan, "Nyholt_AllRules": np.nan},
    {"PerCall_DP_Threshold": "DP>=10",                   "Testable_STRs": 8042,   "NonHomopolymer_STRs": 2843,  "Retained_Pct": 5.8,   "GW_LiJi_Loci": np.nan, "Panel90_Robust": np.nan, "No_TransTag": np.nan, "Valid_PIP_ge090": np.nan, "DP8_Robust": np.nan, "DP10_Robust": np.nan, "Nyholt_AllRules": np.nan},
])

# S2: BioMart + Exonic TPM for 3 new chromosomal DP>=5 loci (15 genes within ±50 kb)
s2_biomart = pd.read_csv(os.path.join(REV_DIR, "R9_07_DP5_NewLoci_Window50kb_BioMart_TPM.csv"))

# S3: Combined 3-Year Stability REML (3 GW DP>=5 loci + 3 Targeted Lipid regions)
p3_gw_df  = pd.read_csv(os.path.join(REV_DIR, "R11_03_Phase3_Stability_3_GW_DP5_Loci.csv"))
p3_gw_df.insert(0, "Scan_Type", "GenomeWide_DP5_Surviving")
p3_lip_df = pd.read_csv(os.path.join(REV_DIR, "R10_05_Targeted_Lipid_Hits_3Yr_Stability.csv"))
p3_lip_df.insert(0, "Scan_Type", "Targeted_Lipid_Pathway")
s3_stab = pd.concat([p3_gw_df, p3_lip_df], ignore_index=True)

# S4: Pre-Specified 73 Fruit-Expressed Canonical Lipid Biosynthesis Genes
s4_panel73 = pd.read_csv(os.path.join(REV_DIR, "R10_01b_Prespecified_Fruit_Lipid_GenePanel.csv"))

# S5: Targeted Pathway Results (All 22 DP>=5 STR FDR<0.05 hits + 11 SNP Li-Ji genes + Trans-SNP Bidirectional)
s5_str_targ = t_hits.copy()
s5_snp_11   = snp11.copy()
s5_bidir    = pd.read_csv(os.path.join(REV_DIR, "R12_01_TransTag_SNP_Pvals_and_Conditional.csv"))

# S6: Full Genomic Prediction Results (24-trait CV1 N<=96 & Panel90 + CV00 + LOCO + CV0 Baseline)
s6_cv1_24 = cv1_all.copy()
s6_gp_8   = gp_dp5.copy()
s6_cv0_b  = cv0b.copy()

# S7: Small-Panel Efficiency Curve (100 to 5,000 markers + paired bootstrap 95% CI)
p53 = pd.read_csv(os.path.join(GP_DIR, "P5_03_SmallPanel_Accuracy_Curve.csv"))
p53_sub = p53[p53["Panel_Size"] <= 5000].copy()
piv = p53_sub.pivot_table(index=["Trait", "Panel_Size"], columns="Panel_Type", values="Mean_r").reset_index()
rng = np.random.default_rng(42)
sp_ci_rows = []
for mode, sc, nc in [("Top_GWAS", "Top_STR", "Top_SNP"), ("Random", "Random_STR", "Random_SNP")]:
    for sz in sorted(p53_sub["Panel_Size"].unique()):
        sub = piv[piv["Panel_Size"] == sz].dropna(subset=[sc, nc])
        d = (sub[sc] - sub[nc]).values
        boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
        sp_ci_rows.append({
            "Selection_Mode": mode, "Panel_Size": int(sz), "N_Traits": len(d),
            "Mean_r_STR": round(float(sub[sc].mean()), 4),
            "Mean_r_SNP": round(float(sub[nc].mean()), 4),
            "Mean_Delta_r": round(float(d.mean()), 4),
            "CI95_Lo": round(float(np.percentile(boots, 2.5)), 4),
            "CI95_Hi": round(float(np.percentile(boots, 97.5)), 4),
            "Note": "Suggestive (unadjusted)" if (mode == "Random" and sz in (500, 1000)) else "Equivalent / No clear diff"
        })
s7_small = pd.DataFrame(sp_ci_rows)

readme_df = pd.DataFrame([
    {"Sheet": "S1a_Depth_Attrition",      "Description": "Genome-wide per-call depth QC attrition (DP>=1, 3, 5, 8, 10) and uniform auditing funnel counts."},
    {"Sheet": "S1b_GW_DP5_AllHits",       "Description": "All trait-locus associations passing Li-Ji FDR in primary genome-wide DP>=5 STR-GWAS with uniform audit metrics."},
    {"Sheet": "S2_NewLoci_BioMart_TPM",   "Description": "BioMart InterPro/GO and 6-tissue + Mari/Shengeh Exonic TPM annotations for all 15 genes within ±50 kb of 3 new DP>=5 loci."},
    {"Sheet": "S3_3Yr_Stability_REML",    "Description": "Three-year (2022–2024) tree-level stability REML for 3 surviving GW DP>=5 loci and 3 targeted lipid pathway regions."},
    {"Sheet": "S4_73_Lipid_GenePanel",    "Description": "Pre-specified blind panel of 73 fruit-expressed (Exonic TPM >= 5) canonical fatty-acid and TAG biosynthesis genes."},
    {"Sheet": "S5a_Targeted_STR_Hits",    "Description": "All 22 targeted lipid pathway STR associations (FDR < 0.05, DP>=5, 567 STRs) with Panel90, DP>=8 and DP>=10 audits."},
    {"Sheet": "S5b_Targeted_SNP_11Genes", "Description": "All 11 unique lipid pathway genes passing Li-Ji FDR in the matched targeted SNP scan (85,518 SNPs; including ENR, KAS, FAD2)."},
    {"Sheet": "S5c_TransSNP_Bidirect",    "Description": "Bidirectional conditional test of targeted STR loci against their strongest distant trans-tagging SNPs."},
    {"Sheet": "S6a_CV1_24Traits_DP5",     "Description": "Full 24-trait CV1 (5-fold x 20) genomic prediction equivalence (Primary N<=96 & Sensitivity Panel90; 77,883 DP>=5 STRs)."},
    {"Sheet": "S6b_CV00_LOCO_DP5",        "Description": "CV00 (new genotypes in 2024) and Leave-One-Cluster-Out (K=4, suggestive) benchmarks on Panel90 (77,883 DP>=5 STRs)."},
    {"Sheet": "S6c_CV0_MarkerFreeBase",   "Description": "CV0 (2022–23 -> 2024) comparison against marker-free clonal repeatability baseline (2022–23 mean / K=I)."},
    {"Sheet": "S7_SmallPanel_Curves_CI",  "Description": "Small-panel marker efficiency (100 to 5,000 markers) for Top-GWAS and Random STR vs SNP panels with 95% paired bootstrap CIs."},
])

add_sheets = {
    "README": readme_df,
    "S1a_Depth_Attrition": s1_attrition,
    "S1b_GW_DP5_AllHits": u5,
    "S2_NewLoci_BioMart_TPM": s2_biomart,
    "S3_3Yr_Stability_REML": s3_stab,
    "S4_73_Lipid_GenePanel": s4_panel73,
    "S5a_Targeted_STR_Hits": s5_str_targ,
    "S5b_Targeted_SNP_11Genes": s5_snp_11,
    "S5c_TransSNP_Bidirect": s5_bidir,
    "S6a_CV1_24Traits_DP5": s6_cv1_24,
    "S6b_CV00_LOCO_DP5": s6_gp_8,
    "S6c_CV0_MarkerFreeBase": s6_cv0_b,
    "S7_SmallPanel_Curves_CI": s7_small,
}

# Save individual TSVs + unified Excel workbook
for sname, df in add_sheets.items():
    df.to_csv(os.path.join(TSV_DIR, f"Additional_{sname}.tsv"), sep="\t", index=False)

write_excel(os.path.join(OUT_DIR, "GigaScience_Additional_Files_S1_to_S7.xlsx"), add_sheets)
print(f"\n=== ALL MAIN TABLES (1–3) & ADDITIONAL FILES (S1–S7) GENERATED IN {OUT_DIR}/ ===", flush=True)
