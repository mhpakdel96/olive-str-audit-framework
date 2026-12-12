#!/usr/bin/env python3
import os
import gzip
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

OUT_DIR = "results/06_phase6_functional"
os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(42)

# ---------------------------------------------------------
# 1. Parse Farga OE9 GFF3 Genes & Effective Gene Lengths
# ---------------------------------------------------------
print("=== [1] Parsing Farga OE9 Gene Annotation (GFF3) ===", flush=True)
gff_path = "data/raw/reference/Farga_OE9_annotation.sorted.gff.gz"
genes = []
with gzip.open(gff_path, "rt") as fh:
    for line in fh:
        if line.startswith("#") or not line.strip():
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 9 or parts[2] != "gene":
            continue
        ch, start, end, strand, attr = parts[0], int(parts[3]), int(parts[4]), parts[6], parts[8]
        kv = {}
        for item in attr.split(";"):
            if "=" in item:
                k, v = item.split("=", 1)
                kv[k] = v
        gid = kv.get("ID", kv.get("Name", "")).replace("gene:", "")
        desc = kv.get("description", kv.get("Note", kv.get("product", "")))
        name = kv.get("Name", gid)
        genes.append((ch, start, end, end - start + 1, strand, gid, name, desc))

genes_df = pd.DataFrame(genes, columns=["CHROM", "Start", "End", "Length_bp", "Strand", "GeneID", "GeneName", "Description"])
genes_df["CHROM"] = genes_df["CHROM"].astype(str)
print(f"Loaded {len(genes_df):,} genes across {genes_df['CHROM'].nunique():,} contigs.", flush=True)

genes_by_ch = {}
for ch, grp in genes_df.groupby("CHROM"):
    g = grp.sort_values("Start").reset_index(drop=True)
    genes_by_ch[ch] = (g["Start"].values, g["End"].values, g["GeneID"].values)

# ---------------------------------------------------------
# 2. Read 'All' Sheet from Count_All_Tissue.ods & Compute TPM
# ---------------------------------------------------------
print("\n=== [2] Loading Sheet 'All' from Count_All_Tissue.ods & Computing TPM ===", flush=True)
ods_path = "data/raw/Count_All_Tissue.ods"
ns = {
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
}
with zipfile.ZipFile(ods_path, "r") as z:
    root = ET.fromstring(z.read("content.xml"))

all_sheet = None
for sh in root.findall(".//table:table", ns):
    if sh.attrib.get(f"{{{ns['table']}}}name", "") == "All":
        all_sheet = sh
        break
assert all_sheet is not None, "Sheet 'All' not found in Count_All_Tissue.ods"

rows = []
for row in all_sheet.findall("table:table-row", ns):
    vals = []
    for cell in row.findall("table:table-cell", ns):
        rep_c = int(cell.attrib.get(f"{{{ns['table']}}}number-columns-repeated", "1"))
        ps = ["".join(p.itertext()) for p in cell.findall("text:p", ns)]
        val = " ".join(ps).strip() if ps else ""
        if rep_c > 20 and val == "":
            break
        vals.extend([val] * rep_c)
    if len(vals) >= 7 and vals[0] != "":
        rows.append(vals[:7])

expr_df = pd.DataFrame(rows[1:], columns=rows[0])
tissues_ordered = ["Fruit", "Flower", "Leaf", "Stem", "Meristem", "Root"]
expr_df["Gene_ID"] = expr_df["Gene_ID"].astype(str).str.strip()
for t in tissues_ordered:
    expr_df[t] = pd.to_numeric(expr_df[t], errors="coerce").fillna(0.0)

# Merge gene length & compute TPM per tissue: RPK = count / (Length_kb); TPM = RPK / sum(RPK) * 1e6
len_map = dict(zip(genes_df["GeneID"], genes_df["Length_bp"]))
expr_df["Length_kb"] = expr_df["Gene_ID"].map(len_map).fillna(1000.0) / 1000.0
tpm_df = pd.DataFrame({"Gene_ID": expr_df["Gene_ID"]})
for t in tissues_ordered:
    rpk = expr_df[t].values / expr_df["Length_kb"].values
    tpm_df[t] = rpk / np.sum(rpk) * 1e6

tpm_df.to_csv(os.path.join(OUT_DIR, "P6_00_Farga_OE9_6Tissue_TPM.csv.gz"), index=False, compression="gzip")
fruit_tpm_map = dict(zip(tpm_df["Gene_ID"], tpm_df["Fruit"]))
fruit_cnt_map = dict(zip(expr_df["Gene_ID"], expr_df["Fruit"]))

matched_n = sum(1 for g in genes_df["GeneID"] if g in fruit_tpm_map)
print(f"GFF3 genes matched in 6-tissue atlas: {matched_n:,} / {len(genes_df):,} ({matched_n/len(genes_df)*100:.1f}%)")
print(f"Genome-wide Fruit TPM: median={tpm_df['Fruit'].median():.2f}, mean={tpm_df['Fruit'].mean():.2f}, % expressed (TPM>=1)={(tpm_df['Fruit']>=1).mean()*100:.1f}%", flush=True)

# ---------------------------------------------------------
# 3. Map All 145,836 STRs to Nearest Gene & ±50kb Window
# ---------------------------------------------------------
print("\n=== [3] Mapping All 145,836 STRs to Nearest Gene & ±50kb Window ===", flush=True)
str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_info["CHROM"] = str_info["CHROM"].astype(str)
str_info["POS"] = str_info["POS"].astype(int)

nearest_dist = np.full(len(str_info), 1_000_000, dtype=np.int64)
nearest_gid = [""] * len(str_info)
win50_genes = [None] * len(str_info)

for ch, grp in str_info.groupby("CHROM"):
    if ch not in genes_by_ch:
        continue
    starts, ends, gids = genes_by_ch[ch]
    idxs = grp.index.values
    poss = grp["POS"].values
    ins = np.searchsorted(starts, poss)
    for k, (row_i, p) in enumerate(zip(idxs, poss)):
        lo_n = max(0, ins[k] - 15)
        hi_n = min(len(starts), ins[k] + 5)
        d_arr = np.where((p >= starts[lo_n:hi_n]) & (p <= ends[lo_n:hi_n]), 0,
                         np.minimum(np.abs(p - starts[lo_n:hi_n]), np.abs(p - ends[lo_n:hi_n])))
        best_j = int(np.argmin(d_arr))
        nearest_dist[row_i] = int(d_arr[best_j])
        nearest_gid[row_i] = gids[lo_n + best_j]

        lo_w = np.searchsorted(starts, p - 150000, side="left")
        hi_w = np.searchsorted(starts, p + 50000, side="right")
        ov = (starts[lo_w:hi_w] <= p + 50000) & (ends[lo_w:hi_w] >= p - 50000)
        win50_genes[row_i] = gids[lo_w:hi_w][ov].tolist() if np.any(ov) else []

str_info["Nearest_GeneID"] = nearest_gid
str_info["Dist_to_Gene_bp"] = nearest_dist
str_info["Motif_Class"] = np.where(str_info["PERIOD"] == 1, "Homo", "NonHomo")
str_info["Dist_Bin"] = pd.cut(
    str_info["Dist_to_Gene_bp"],
    bins=[-1, 0, 5000, 20000, 50000, 10_000_000],
    labels=["Genic", "0-5kb", "5-20kb", "20-50kb", ">50kb"]
).astype(str)
str_info["Match_Stratum"] = str_info["Motif_Class"] + "_" + str_info["Dist_Bin"]
str_idx_lookup = pd.Series(str_info.index.values, index=str_info["LocusID"]).to_dict()

# ---------------------------------------------------------
# 4. Candidate Genes for Strict Tier-1 Loci + Mari vs Shengeh Concordance
# ---------------------------------------------------------
print("\n=== [4] Strict Tier-1 Candidate Genes & Mari (CI4) vs Shengeh (G2A) Allele Direction ===", flush=True)
gate = pd.read_csv("results/02_phase2_gwas/P2_05_Phase0_Gate_Strict_STR_Table.csv")
tier1 = gate[gate["Strict_Tier1_Meff_Both"]].sort_values("P").reset_index(drop=True)
fm = pd.read_csv("results/04_phase4_independence/P4_01_Joint_FineMapping_SuSiE_and_Stepwise.csv")
stab = pd.read_csv("results/03_phase3_stability/P3_01_TreeLevel_STR_Year_Stage_Stability.csv")

tier1 = tier1.merge(
    fm[["Trait", "LocusID", "Unif_LeadSTR_PIP", "Unif_CS_Has_STR", "Bal_LeadSTR_PIP", "P_Cond_Stepwise"]],
    on=["Trait", "LocusID"], how="left"
)
tier1["Core_Trait"] = tier1["Trait"].str.replace(r"_DAF(150|180)$", "", regex=True)
tier1 = tier1.merge(
    stab[["Core_Trait", "LocusID", "N_NonMajor_Carriers", "Stability_Class", "Same_Dir_3Yr"]],
    on=["Core_Trait", "LocusID"], how="left"
)

str_mat = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0)
ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
gene_desc_map = dict(zip(genes_df["GeneID"], genes_df["Description"]))
tpm_lookup = tpm_df.set_index("Gene_ID")[tissues_ordered]

cand_rows = []
for _, r in tier1.iterrows():
    loc = r["LocusID"]
    tr = r["Trait"]
    s_i = str_idx_lookup[loc]
    ng = str_info.loc[s_i, "Nearest_GeneID"]
    nd = int(str_info.loc[s_i, "Dist_to_Gene_bp"])
    wgenes = win50_genes[s_i] or []
    w_tpms = [fruit_tpm_map[g] for g in wgenes if g in fruit_tpm_map]
    # Top fruit-expressed gene in ±50kb window
    top_wg = max(wgenes, key=lambda g: fruit_tpm_map.get(g, -1.0)) if wgenes else ""

    # Tissue specificity (Fruit rank among 6 tissues) for nearest gene
    if ng in tpm_lookup.index:
        row_t = tpm_lookup.loc[ng]
        top_tissue = str(row_t.idxmax())
        ng_tpm = float(row_t["Fruit"])
    else:
        top_tissue, ng_tpm = "", np.nan

    # Mari (CI4) vs Shengeh (G2A)
    d_mari = pd.to_numeric(str_mat.loc[loc, "CI4"], errors="coerce")
    d_shen = pd.to_numeric(str_mat.loc[loc, "G2A"], errors="coerce")
    y_mari = ph96.loc["CI4", tr] if tr in ph96.columns else np.nan
    y_shen = ph96.loc["G2A", tr] if tr in ph96.columns else np.nan
    if pd.notna(d_mari) and pd.notna(d_shen) and abs(d_mari - d_shen) > 1e-6 and pd.notna(y_mari) and pd.notna(y_shen):
        concordant = bool(np.sign((d_mari - d_shen) * r["BETA"]) == np.sign(y_mari - y_shen))
    else:
        concordant = np.nan

    cand_rows.append({
        "Trait": tr, "LocusID": loc, "PERIOD": int(r["PERIOD"]),
        "N_Carriers": int(r["N_NonMajor_Carriers"]) if pd.notna(r["N_NonMajor_Carriers"]) else np.nan,
        "Stability": r["Stability_Class"], "SuSiE_Unif_PIP": r["Unif_LeadSTR_PIP"],
        "BETA": round(r["BETA"], 4), "P": r["P"],
        "Nearest_GeneID": ng, "Dist_bp": nd,
        "Nearest_Fruit_TPM": round(ng_tpm, 2) if pd.notna(ng_tpm) else np.nan,
        "Nearest_TopTissue": top_tissue,
        "N_Genes_50kb": len(wgenes),
        "TopFruitGene_50kb": top_wg,
        "Max_Fruit_TPM_50kb": round(max(w_tpms), 2) if w_tpms else np.nan,
        "Mari_STR": d_mari, "Shengeh_STR": d_shen, "Mari_Shengeh_Concordant": concordant,
        "Nearest_Gene_Desc": str(gene_desc_map.get(ng, ""))[:75]
    })

cand_df = pd.DataFrame(cand_rows)
cand_df.to_csv(os.path.join(OUT_DIR, "P6_01_Strict_Tier1_Candidates_and_MariShengeh.csv"), index=False)
cols_show = ["Trait", "LocusID", "PERIOD", "N_Carriers", "SuSiE_Unif_PIP", "Nearest_GeneID", "Dist_bp", "Nearest_Fruit_TPM", "Nearest_TopTissue", "Mari_STR", "Shengeh_STR", "Mari_Shengeh_Concordant"]
print(cand_df[cols_show].to_string(index=False), flush=True)

# ---------------------------------------------------------
# 5. Stratified Permutation Test (1,000 Permutations) on Fruit TPM & Raw Count
# ---------------------------------------------------------
print("\n=== [5] Stratified Permutation Test (1,000x, Matched by Motif Class & Gene Distance) ===", flush=True)
stratum_pools = {st: grp.index.values for st, grp in str_info.groupby("Match_Stratum")}

def run_perm_test(label, loci_list, n_perm=1000, seed=2026):
    idx_list = [str_idx_lookup[l] for l in loci_list]
    def get_stats(indices):
        gset = set()
        for i in indices:
            if win50_genes[i]:
                gset.update(win50_genes[i])
        tpms = [fruit_tpm_map[g] for g in gset if g in fruit_tpm_map]
        cnts = [fruit_cnt_map[g] for g in gset if g in fruit_cnt_map]
        if not tpms:
            return np.nan, np.nan, 0
        return float(np.median(tpms)), float(np.median(cnts)), len(tpms)

    obs_tpm, obs_cnt, obs_ng = get_stats(idx_list)
    strata_cnt = str_info.loc[idx_list, "Match_Stratum"].value_counts().to_dict()
    rng = np.random.default_rng(seed)
    p_tpms = np.empty(n_perm)
    p_cnts = np.empty(n_perm)
    for b in range(n_perm):
        drawn = []
        for st, cnt in strata_cnt.items():
            drawn.extend(rng.choice(stratum_pools[st], size=cnt, replace=False).tolist())
        p_tpms[b], p_cnts[b], _ = get_stats(drawn)
    emp_p_tpm = (1 + int(np.sum(p_tpms >= obs_tpm))) / (n_perm + 1)
    emp_p_cnt = (1 + int(np.sum(p_cnts >= obs_cnt))) / (n_perm + 1)
    print(f"  [{label}] Loci={len(loci_list)}, ±50kb Genes={obs_ng}")
    print(f"    Fruit TPM   : Obs Median={obs_tpm:.2f} | Null Median={np.nanmedian(p_tpms):.2f} (IQR {np.nanpercentile(p_tpms,25):.2f}-{np.nanpercentile(p_tpms,75):.2f}) | Emp P={emp_p_tpm:.4f}")
    print(f"    Fruit Count : Obs Median={obs_cnt:.2f} | Null Median={np.nanmedian(p_cnts):.2f} | Emp P={emp_p_cnt:.4f}")
    return {
        "Set": label, "N_Loci": len(loci_list), "N_Genes_50kb": obs_ng,
        "Obs_Median_TPM": round(obs_tpm, 3), "Null_Median_TPM": round(float(np.nanmedian(p_tpms)), 3),
        "Emp_P_TPM": round(emp_p_tpm, 4),
        "Obs_Median_Count": round(obs_cnt, 3), "Null_Median_Count": round(float(np.nanmedian(p_cnts)), 3),
        "Emp_P_Count": round(emp_p_cnt, 4)
    }

perm_rows = [
    run_perm_test("Strict_Tier1_All17", tier1["LocusID"].unique().tolist(), 1000, 2026),
    run_perm_test("Strict_Tier1_CommonCarriers_ge5", tier1.loc[tier1["N_NonMajor_Carriers"] >= 5, "LocusID"].unique().tolist(), 1000, 2027),
    run_perm_test("SuSiE_Resolved_PIPge90", tier1.loc[tier1["Unif_LeadSTR_PIP"] >= 0.90, "LocusID"].unique().tolist(), 1000, 2028),
]
pd.DataFrame(perm_rows).to_csv(os.path.join(OUT_DIR, "P6_02_Fruit_Expression_Permutation_Test.csv"), index=False)
print("\n=== Phase 6 Step 1 COMPLETE ===", flush=True)
