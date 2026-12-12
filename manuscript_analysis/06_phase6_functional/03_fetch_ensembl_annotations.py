#!/usr/bin/env python3
import os, re, urllib.request, urllib.parse
import pandas as pd

OUT_DIR = "results/06_phase6_functional"
near_df = pd.read_csv(os.path.join(OUT_DIR, "P6_03_Tier1_17_Nearest_Genes_Full_Annotation.csv"))
win_df  = pd.read_csv(os.path.join(OUT_DIR, "P6_04_Tier1_78_Window50kb_Genes_Full_Annotation.csv"))

gene_ids = sorted(set(near_df["Nearest_GeneID"].dropna()).union(set(win_df["GeneID"].dropna())))
print(f"Querying Ensembl Plants BioMart (oeuropaea_eg_gene) for {len(gene_ids)} genes...", flush=True)

xml_query = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE Query>
<Query virtualSchemaName="plants_mart" formatter="TSV" header="1" uniqueRows="1" datasetConfigVersion="0.6">
  <Dataset name="oeuropaea_eg_gene" interface="default">
    <Filter name="ensembl_gene_id" value="{','.join(gene_ids)}"/>
    <Attribute name="ensembl_gene_id"/>
    <Attribute name="external_gene_name"/>
    <Attribute name="description"/>
    <Attribute name="interpro_short_description"/>
    <Attribute name="name_1006"/>
  </Dataset>
</Query>"""

url = "https://plants.ensembl.org/biomart/martservice?query=" + urllib.parse.quote(xml_query)
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=60) as resp:
    text = resp.read().decode("utf-8")

lines = [l for l in text.splitlines() if l.strip()]
print(f"BioMart returned {len(lines)-1} annotation rows.")

annot_map = {g: {"name": set(), "desc": set(), "ipr": set(), "go": set()} for g in gene_ids}
for line in lines[1:]:
    parts = line.split("\t")
    if len(parts) < 5:
        continue
    gid, gname, desc, ipr, go_name = [p.strip() for p in parts[:5]]
    if gid in annot_map:
        if gname: annot_map[gid]["name"].add(gname)
        if desc:  annot_map[gid]["desc"].add(desc)
        if ipr:   annot_map[gid]["ipr"].add(ipr)
        if go_name: annot_map[gid]["go"].add(go_name)

def format_annot(gid):
    a = annot_map.get(gid)
    if not a:
        return "Uncharacterized protein"
    bits = []
    if a["desc"]: bits.append("; ".join(sorted(a["desc"])))
    if a["ipr"]:  bits.append("InterPro: " + ", ".join(sorted(a["ipr"])[:4]))
    if a["go"]:   bits.append("GO: " + ", ".join(sorted(a["go"])[:3]))
    return " | ".join(bits) if bits else "Uncharacterized protein"

LIPID_PAT = r"(desaturase|FAD|SAD|KCS|KAS|ketoacyl|enoyl|acyl|thioesterase|elongase|LACS|acetyl-CoA|malonyl|DGAT|PDAT|GPAT|LPAT|lipase|GDSL|phospholip|lipid|fatty acid|oleosin|wax|cutin|peroxisom|ABC transporter|WRINKLED|MYB|bHLH|AP2|ERF|NAC|WRKY|bZIP|MADS|ethylene|jasmon|abscisic|auxin|cytochrome P450|transferase)"

near_df["Full_Annotation"] = near_df["Nearest_GeneID"].map(format_annot)
near_df["Lipid_Pathway_Hit"] = near_df["Full_Annotation"].apply(lambda x: "YES" if re.search(LIPID_PAT, str(x), re.I) else "")
win_df["Full_Annotation"]  = win_df["GeneID"].map(format_annot)
win_df["Lipid_Pathway_Hit"] = win_df["Full_Annotation"].apply(lambda x: "YES" if re.search(LIPID_PAT, str(x), re.I) else "")

near_df.to_csv(os.path.join(OUT_DIR, "P6_03_Tier1_17_Nearest_Genes_Full_Annotation.csv"), index=False)
win_df.to_csv(os.path.join(OUT_DIR, "P6_04_Tier1_78_Window50kb_Genes_Full_Annotation.csv"), index=False)

print("\n=== 17 Nearest Genes (Ensembl Plants BioMart Annotations) ===")
for _, r in near_df.iterrows():
    tag = " ***[LIPID/TF HIT]***" if r["Lipid_Pathway_Hit"] else ""
    print(f"• {r['LocusID']} ({r['Traits']} | PIP={r['SuSiE_PIP']:.3f}) -> {r['Nearest_GeneID']} ({r['STR_Context']}, Fruit={r['Fruit_TPM']} TPM){tag}")
    print(f"    {r['Full_Annotation'][:160]}")

print("\n=== ±50 kb Window Genes Matching Lipid / Fatty-Acid / TF Keywords ===")
hits = win_df[win_df["Lipid_Pathway_Hit"] == "YES"].sort_values(["SuSiE_PIP", "Fruit_TPM"], ascending=[False, False])
print(f"Total lipid/fatty-acid/TF hits in ±50 kb windows: {len(hits)}")
for _, r in hits.iterrows():
    print(f"• {r['GeneID']} (dist={r['Dist_bp']}bp, Fruit={r['Fruit_TPM']} TPM, Ratio={r['Fruit_vs_Other_Ratio']}x) | {r['LocusID']} ({r['Traits']}, PIP={r['SuSiE_PIP']:.3f})")
    print(f"    {r['Full_Annotation'][:160]}")

print("\n=== Top 10 Fruit-Expressed ±50 kb Genes ===")
for _, r in win_df.sort_values("Fruit_TPM", ascending=False).head(10).iterrows():
    print(f"• {r['GeneID']} | Fruit={r['Fruit_TPM']:6.2f} TPM ({r['Fruit_vs_Other_Ratio']}x, Top={r['Top_Tissue']}) | {r['LocusID']}")
    print(f"    {r['Full_Annotation'][:150]}")
