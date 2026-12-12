#!/usr/bin/env python3
import os, gzip, urllib.request, urllib.parse
import numpy as np
import pandas as pd

OUT_DIR = "results/06b_revisions"
GFF_PATH = "data/raw/reference/Farga_OE9_annotation.sorted.gff.gz"
TARGET_CH, TARGET_POS = "5", 16811562

# 1. Extract genes & sub-features within ±50 kb of 5:16811562
genes, mrna_to_gene, sub_feats = {}, {}, {}
with gzip.open(GFF_PATH, "rt") as fh:
    for line in fh:
        if line[0] == "#" or not line.startswith("5\t"):
            continue
        p = line.rstrip("\n").split("\t")
        ft, s, e, st = p[2], int(p[3]), int(p[4]), p[6]
        kv = dict(x.split("=", 1) for x in p[8].split(";") if "=" in x)
        if ft == "gene":
            dist = 0 if (s <= TARGET_POS <= e) else min(abs(TARGET_POS - s), abs(TARGET_POS - e))
            if dist <= 50000:
                gid = kv.get("ID", "").replace("gene:", "")
                genes[gid] = {"GeneID": gid, "Start": s, "End": e, "Strand": st, "Dist_bp": dist}
                sub_feats[gid] = []
        elif ft in ("mRNA", "transcript"):
            par = kv.get("Parent", "").replace("gene:", "").split(",")[0]
            if par in genes:
                mid = kv.get("ID", "")
                mrna_to_gene[mid] = par
                mrna_to_gene[mid.replace("transcript:", "").replace("mRNA:", "")] = par
        elif ft in ("exon", "CDS", "five_prime_UTR", "three_prime_UTR"):
            par = kv.get("Parent", "").split(",")[0]
            gid = mrna_to_gene.get(par, par.replace("gene:", ""))
            if gid in sub_feats:
                sub_feats[gid].append((ft, s, e))

def get_ctx(pos, g):
    s, e, st, gid = g["Start"], g["End"], g["Strand"], g["GeneID"]
    if s <= pos <= e:
        hts = {ft for ft, fs, fe in sub_feats[gid] if fs <= pos <= fe}
        for k in ("CDS", "five_prime_UTR", "three_prime_UTR", "exon"):
            if k in hts: return k
        return "Intron"
    d_tss = (s - pos) if st == "+" else (pos - e)
    if 0 < d_tss <= 2000: return f"Promoter_Up_{d_tss}bp"
    return f"Upstream_{d_tss}bp" if d_tss > 0 else f"Downstream_{abs(pos - (e if st == '+' else s))}bp"

g_df = pd.DataFrame(list(genes.values())).sort_values("Dist_bp").reset_index(drop=True)
g_ids = g_df["GeneID"].tolist()
print(f"Found {len(g_ids)} genes within ±50 kb of 5:16811562: {g_ids}", flush=True)

# 2. Query Ensembl Plants BioMart
xml_q = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE Query>
<Query virtualSchemaName="plants_mart" formatter="TSV" header="1" uniqueRows="1" datasetConfigVersion="0.6">
  <Dataset name="oeuropaea_eg_gene" interface="default">
    <Filter name="ensembl_gene_id" value="{','.join(g_ids)}"/>
    <Attribute name="ensembl_gene_id"/>
    <Attribute name="description"/>
    <Attribute name="interpro_short_description"/>
    <Attribute name="name_1006"/>
  </Dataset>
</Query>"""
url = "https://plants.ensembl.org/biomart/martservice?query=" + urllib.parse.quote(xml_q)
with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as resp:
    lines = [l for l in resp.read().decode("utf-8").splitlines() if l.strip()]

amap = {g: {"desc": set(), "ipr": set(), "go": set()} for g in g_ids}
for line in lines[1:]:
    parts = [x.strip() for x in line.split("\t")]
    if len(parts) >= 4 and parts[0] in amap:
        if parts[1]: amap[parts[0]]["desc"].add(parts[1])
        if parts[2]: amap[parts[0]]["ipr"].add(parts[2])
        if parts[3]: amap[parts[0]]["go"].add(parts[3])

def fmt_a(g):
    a = amap[g]
    bits = []
    if a["desc"]: bits.append("; ".join(sorted(a["desc"])))
    if a["ipr"]:  bits.append("InterPro: " + ", ".join(sorted(a["ipr"])[:4]))
    if a["go"]:   bits.append("GO: " + ", ".join(sorted(a["go"])[:3]))
    return " | ".join(bits) if bits else "Uncharacterized protein"

# 3. Attach Exonic TPM (6-tissue + Mari/Shengeh)
tpm6 = pd.read_csv(os.path.join(OUT_DIR, "R6_01_Farga_OE9_6Tissue_Exonic_TPM.csv.gz")).set_index("Gene_ID")
ms   = pd.read_csv(os.path.join(OUT_DIR, "R6_02_Mari_vs_Shengeh_Exonic_TPM.csv.gz")).set_index("Gene_ID")
tissues = ["Fruit", "Flower", "Leaf", "Stem", "Meristem", "Root"]

g_df["Context"] = [get_ctx(TARGET_POS, r) for _, r in g_df.iterrows()]
g_df["Fruit_Exonic_TPM"] = [round(float(tpm6.loc[g, "Fruit"]), 2) if g in tpm6.index else np.nan for g in g_ids]
g_df["Top_Tissue"] = [str(tpm6.loc[g, tissues].idxmax()) if g in tpm6.index else "" for g in g_ids]
g_df["Mari_TPM"] = [round(float(ms.loc[g, "Mari_TPM"]), 2) if g in ms.index else np.nan for g in g_ids]
g_df["Shengeh_TPM"] = [round(float(ms.loc[g, "Shengeh_TPM"]), 2) if g in ms.index else np.nan for g in g_ids]
g_df["log2FC_MS"] = [round(float(ms.loc[g, "log2FC_Mari_vs_Shengeh"]), 3) if g in ms.index else np.nan for g in g_ids]
g_df["Full_Annotation"] = [fmt_a(g) for g in g_ids]

g_df.to_csv(os.path.join(OUT_DIR, "R7_01_Chr5_16811562_Window50kb_BioMart_TPM.csv"), index=False)
print("\n=== 5:16811562 ±50 kb Genes (BioMart + Exonic TPM + Mari/Shengeh) ===")
for _, r in g_df.iterrows():
    print(f"• {r['GeneID']} | dist={r['Dist_bp']}bp ({r['Context']}) | Fruit={r['Fruit_Exonic_TPM']} TPM (Top={r['Top_Tissue']}) | Mari={r['Mari_TPM']}, Shengeh={r['Shengeh_TPM']} (log2FC={r['log2FC_MS']})")
    print(f"    {r['Full_Annotation'][:150]}")
