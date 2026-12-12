#!/usr/bin/env python3
import os
import re
import gzip
import glob
from urllib.parse import unquote
import numpy as np
import pandas as pd

OUT_DIR = "results/06_phase6_functional"
GFF_PATH = "data/raw/reference/Farga_OE9_annotation.sorted.gff.gz"

# Check if any extra annotation files exist in data/raw/reference/
print("=== [0] Checking data/raw/reference/ for supplementary annotation files ===")
for f in sorted(glob.glob("data/raw/reference/*")):
    print(" ", os.path.basename(f))

# Load Tier-1 candidates & 6-tissue TPM
cand_df = pd.read_csv(os.path.join(OUT_DIR, "P6_01_Strict_Tier1_Candidates_and_MariShengeh.csv"))
tpm_df = pd.read_csv(os.path.join(OUT_DIR, "P6_00_Farga_OE9_6Tissue_TPM.csv.gz")).set_index("Gene_ID")
tissues = ["Fruit", "Flower", "Leaf", "Stem", "Meristem", "Root"]

# Get unique 17 Tier-1 loci with coordinates
str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_info["CHROM"] = str_info["CHROM"].astype(str)
str_info["POS"] = str_info["POS"].astype(int)

tier1_loci = (
    cand_df.groupby("LocusID", as_index=False)
    .agg(
        Traits=("Trait", lambda x: ",".join(sorted(set(x)))),
        PERIOD=("PERIOD", "first"),
        N_Carriers=("N_Carriers", "first"),
        Stability=("Stability", "first"),
        SuSiE_Unif_PIP=("SuSiE_Unif_PIP", "max"),
        Min_P=("P", "min"),
        BETA_Lead=("BETA", "first"),
    )
    .merge(str_info[["LocusID", "CHROM", "POS", "RU"]], on="LocusID", how="left")
    .sort_values("Min_P")
    .reset_index(drop=True)
)
target_chroms = set(tier1_loci["CHROM"].astype(str))

# ---------------------------------------------------------
# 1. Full GFF3 Parse on Target Contigs (gene + mRNA + exon/CDS/UTR)
# ---------------------------------------------------------
print(f"\n=== [1] Parsing GFF3 features on {len(target_chroms)} Tier-1 contigs ===", flush=True)
genes = {}        # gid -> dict
mrna_to_gene = {} # mrna_id -> gid
sub_feats = {}    # gid -> list of (ftype, start, end)
sample_attrs = {} # inspect attribute keys per feature type

def parse_attr(attr_str):
    d = {}
    for item in attr_str.split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            d[k.strip()] = unquote(v.strip())
    return d

with gzip.open(GFF_PATH, "rt") as fh:
    for line in fh:
        if line.startswith("#") or not line.strip():
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 9:
            continue
        ch = parts[0]
        if ch not in target_chroms:
            continue
        ftype, start, end, strand, attr_str = parts[2], int(parts[3]), int(parts[4]), parts[6], parts[8]
        kv = parse_attr(attr_str)
        if ftype not in sample_attrs:
            sample_attrs[ftype] = list(kv.keys())

        if ftype == "gene":
            gid = kv.get("ID", kv.get("Name", "")).replace("gene:", "")
            genes[gid] = {
                "GeneID": gid, "CHROM": ch, "Start": start, "End": end, "Strand": strand,
                "Name": kv.get("Name", ""),
                "Description": kv.get("description", kv.get("Note", kv.get("product", ""))),
                "Dbxref": set(kv.get("Dbxref", "").split(",")) if kv.get("Dbxref") else set(),
                "GO": set(kv.get("Ontology_term", "").split(",")) if kv.get("Ontology_term") else set(),
                "Extra": []
            }
            sub_feats[gid] = []
        elif ftype in ("mRNA", "transcript"):
            mid = kv.get("ID", "").replace("transcript:", "").replace("mRNA:", "")
            parent = kv.get("Parent", "").replace("gene:", "").split(",")[0]
            if parent in genes:
                mrna_to_gene[mid] = parent
                mrna_to_gene[kv.get("ID", "")] = parent
                for key in ("description", "product", "Note", "function"):
                    if key in kv and kv[key] and kv[key] not in genes[parent]["Description"]:
                        genes[parent]["Extra"].append(f"{key}={kv[key]}")
                if kv.get("Dbxref"):
                    genes[parent]["Dbxref"].update(kv["Dbxref"].split(","))
                if kv.get("Ontology_term"):
                    genes[parent]["GO"].update(kv["Ontology_term"].split(","))
        elif ftype in ("exon", "CDS", "five_prime_UTR", "three_prime_UTR"):
            p_raw = kv.get("Parent", "").split(",")[0]
            gid = mrna_to_gene.get(p_raw, mrna_to_gene.get(p_raw.replace("transcript:", "").replace("mRNA:", ""), p_raw.replace("gene:", "")))
            if gid in sub_feats:
                sub_feats[gid].append((ftype, start, end))
                for key in ("product", "Note", "description"):
                    if key in kv and kv[key] and kv[key] not in genes[gid]["Description"]:
                        genes[gid]["Extra"].append(f"{key}={kv[key]}")
                if kv.get("Dbxref"):
                    genes[gid]["Dbxref"].update(kv["Dbxref"].split(","))
                if kv.get("Ontology_term"):
                    genes[gid]["GO"].update(kv["Ontology_term"].split(","))

print("GFF3 attribute keys observed per feature type:", sample_attrs)

# Build clean gene table on target contigs
g_rows = []
for gid, info in genes.items():
    desc = info["Description"]
    if info["Extra"]:
        uniq_ex = list(dict.fromkeys(info["Extra"]))
        desc = (desc + " | " if desc else "") + " ; ".join(uniq_ex[:3])
    dbx = ",".join(sorted(x for x in info["Dbxref"] if x))
    gos = ",".join(sorted(x for x in info["GO"] if x))
    g_rows.append({
        "GeneID": gid, "CHROM": info["CHROM"], "Start": info["Start"], "End": info["End"],
        "Strand": info["Strand"], "GeneName": info["Name"],
        "Full_Annotation": desc if desc else "No GFF3 description",
        "Dbxref": dbx, "GO_Terms": gos
    })
g_df = pd.DataFrame(g_rows)

# ---------------------------------------------------------
# 2. Lipid / Fatty Acid / Oil-Regulator Keyword Screen
# ---------------------------------------------------------
LIPID_PATTERNS = {
    "FattyAcid_Desaturase_Elongase": r"\b(desaturase|FAD[0-9]?|SAD|FAB2|KCS|KAS|ketoacyl|enoyl|acyl-ACP|thioesterase|FAT[AB]|elongase|LACS|acyl-CoA|acetyl-CoA|malonyl|ACC|biotin carboxylase|oleoyl|linoleoyl|palmitoyl|stearoyl)\b",
    "TAG_Glycerolipid_Lipase": r"\b(DGAT|PDAT|GPAT|LPAT|LPAAT|PAP|phosphatidate|diacylglycerol|triacylglycerol|oleosin|caleosin|steroleosin|lipid droplet|lipase|GDSL|phospholipase|PLD|PLA|PLC|MGDG|DGDG|sulfolipid|wax|cutin|suberin|lipid transfer|LTP|ABC transporter|ABCG|ABCA|peroxisom|beta-oxidation|ACX|MFP|KAT)\b",
    "Oil_Ripening_TF_Hormone": r"\b(WRINKLED|WRI1|LEC[12]|FUS3|ABI3|MYB|bHLH|AP2|ERF|NAC|WRKY|bZIP|MADS|ethylene|jasmon|abscisic|auxin|ripening)\b",
}

def screen_lipid(text):
    hits = []
    for cat, pat in LIPID_PATTERNS.items():
        if re.search(pat, str(text), re.I):
            hits.append(cat)
    return ";".join(hits) if hits else ""

def get_str_genomic_context(pos, gene_row):
    s, e, strand, gid = gene_row["Start"], gene_row["End"], gene_row["Strand"], gene_row["GeneID"]
    if s <= pos <= e:
        feats = sub_feats.get(gid, [])
        hit_types = {ft for ft, fs, fe in feats if fs <= pos <= fe}
        if "CDS" in hit_types:
            return "CDS_Exon"
        if "five_prime_UTR" in hit_types:
            return "5UTR"
        if "three_prime_UTR" in hit_types:
            return "3UTR"
        if "exon" in hit_types:
            return "Exon_NonCoding"
        return "Intron"
    # Outside gene body
    if strand == "+":
        dist_tss = s - pos  # positive if upstream
        if 0 < dist_tss <= 2000:
            return f"Promoter_Up_{dist_tss}bp"
        return f"Upstream_{dist_tss}bp" if dist_tss > 0 else f"Downstream_{pos - e}bp"
    else:
        dist_tss = pos - e  # positive if upstream on - strand
        if 0 < dist_tss <= 2000:
            return f"Promoter_Up_{dist_tss}bp"
        return f"Upstream_{dist_tss}bp" if dist_tss > 0 else f"Downstream_{s - pos}bp"

# ---------------------------------------------------------
# 3. Map ±50 kb Window Genes & Nearest Gene for All 17 Unique Tier-1 Loci
# ---------------------------------------------------------
nearest_rows = []
win50_rows = []

for _, loc in tier1_loci.iterrows():
    ch, pos, lid = str(loc["CHROM"]), int(loc["POS"]), loc["LocusID"]
    sub_g = g_df[g_df["CHROM"] == ch].copy()
    if len(sub_g) == 0:
        continue
    sub_g["Dist_bp"] = np.where(
        (pos >= sub_g["Start"]) & (pos <= sub_g["End"]), 0,
        np.minimum(np.abs(pos - sub_g["Start"]), np.abs(pos - sub_g["End"]))
    )
    sub_g = sub_g.sort_values("Dist_bp")

    # Nearest gene
    ng = sub_g.iloc[0]
    ctx = get_str_genomic_context(pos, ng)
    ng_tpm = tpm_df.loc[ng["GeneID"]] if ng["GeneID"] in tpm_df.index else None
    fruit_tpm = float(ng_tpm["Fruit"]) if ng_tpm is not None else np.nan
    top_tiss = str(ng_tpm[tissues].idxmax()) if ng_tpm is not None else ""
    lip_cat = screen_lipid(ng["Full_Annotation"] + " " + ng["GeneName"])

    nearest_rows.append({
        "LocusID": lid, "Traits": loc["Traits"], "RU": loc["RU"], "PERIOD": int(loc["PERIOD"]),
        "N_Carriers": int(loc["N_Carriers"]), "SuSiE_PIP": round(float(loc["SuSiE_Unif_PIP"]), 4),
        "Stability": loc["Stability"], "STR_Context": ctx,
        "Nearest_GeneID": ng["GeneID"], "Dist_bp": int(ng["Dist_bp"]),
        "Fruit_TPM": round(fruit_tpm, 2), "Top_Tissue": top_tiss,
        "Lipid_Pathway_Hit": lip_cat,
        "Full_Annotation": ng["Full_Annotation"], "GO_Terms": ng["GO_Terms"]
    })

    # All genes within ±50 kb
    w_g = sub_g[sub_g["Dist_bp"] <= 50000]
    for _, gr in w_g.iterrows():
        gid = gr["GeneID"]
        gt = tpm_df.loc[gid] if gid in tpm_df.index else None
        ftpm = float(gt["Fruit"]) if gt is not None else np.nan
        ttiss = str(gt[tissues].idxmax()) if gt is not None else ""
        # Fruit specificity ratio = Fruit / (mean of other 5 tissues + 0.1)
        if gt is not None:
            others_m = float(gt[["Flower", "Leaf", "Stem", "Meristem", "Root"]].mean())
            fruit_fc = round(ftpm / (others_m + 0.1), 2)
        else:
            fruit_fc = np.nan
        lcat = screen_lipid(gr["Full_Annotation"] + " " + gr["GeneName"])
        win50_rows.append({
            "LocusID": lid, "Traits": loc["Traits"], "SuSiE_PIP": round(float(loc["SuSiE_Unif_PIP"]), 4),
            "GeneID": gid, "Is_Nearest": gid == ng["GeneID"],
            "Dist_bp": int(gr["Dist_bp"]), "STR_Context": get_str_genomic_context(pos, gr) if gid == ng["GeneID"] else "",
            "Fruit_TPM": round(ftpm, 2), "Fruit_vs_Other_Ratio": fruit_fc, "Top_Tissue": ttiss,
            "Lipid_Pathway_Hit": lcat,
            "Full_Annotation": gr["Full_Annotation"], "GO_Terms": gr["GO_Terms"]
        })

near_df = pd.DataFrame(nearest_rows)
win_df = pd.DataFrame(win50_rows)

near_df.to_csv(os.path.join(OUT_DIR, "P6_03_Tier1_17_Nearest_Genes_Full_Annotation.csv"), index=False)
win_df.to_csv(os.path.join(OUT_DIR, "P6_04_Tier1_78_Window50kb_Genes_Full_Annotation.csv"), index=False)

print(f"\n=== [2] 17 Nearest Genes to Strict Tier-1 STR Loci (with Genomic Context & Annotation) ===")
for _, r in near_df.iterrows():
    flag = f" ***[{r['Lipid_Pathway_Hit']}]***" if r["Lipid_Pathway_Hit"] else ""
    print(f"• {r['LocusID']} ({r['Traits']} | RU={r['RU']} P={r['PERIOD']} | PIP={r['SuSiE_PIP']:.3f} | Carriers={r['N_Carriers']})")
    print(f"    -> {r['Nearest_GeneID']} | {r['STR_Context']} | Fruit={r['Fruit_TPM']} TPM (Top={r['Top_Tissue']}){flag}")
    print(f"    -> Annot: {r['Full_Annotation'][:140]}")

print(f"\n=== [3] All ±50 kb Window Genes ({len(win_df)} rows, {win_df['GeneID'].nunique()} unique genes) Matching Lipid / Fatty-Acid / TF Keywords ===")
lip_hits = win_df[win_df["Lipid_Pathway_Hit"] != ""].sort_values(["SuSiE_PIP", "Fruit_TPM"], ascending=[False, False])
if len(lip_hits) > 0:
    for _, r in lip_hits.iterrows():
        print(f"  [{r['Lipid_Pathway_Hit']}] {r['LocusID']} ({r['Traits']}, PIP={r['SuSiE_PIP']:.3f}) -> {r['GeneID']} (dist={r['Dist_bp']}bp, Fruit={r['Fruit_TPM']} TPM, Ratio={r['Fruit_vs_Other_Ratio']}x, Top={r['Top_Tissue']})")
        print(f"     Annot: {r['Full_Annotation'][:150]}")
else:
    print("  No keyword matches found in GFF3 descriptions (check if GFF3 lacks functional descriptions).")

print("\n=== [4] Top 15 Highest Fruit-Expressed Genes in ±50 kb Windows ===")
top_fr = win_df.sort_values("Fruit_TPM", ascending=False).head(15)
for _, r in top_fr.iterrows():
    print(f"  {r['GeneID']} | Fruit={r['Fruit_TPM']:6.2f} TPM (Ratio={r['Fruit_vs_Other_Ratio']}x, Top={r['Top_Tissue']}) | {r['LocusID']} ({r['Traits']}, dist={r['Dist_bp']}bp) | {r['Full_Annotation'][:95]}")
