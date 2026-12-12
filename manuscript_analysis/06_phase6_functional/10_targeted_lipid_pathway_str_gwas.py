#!/usr/bin/env python3
import os, gzip, re, urllib.request, urllib.parse
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import f as f_dist, chi2

OUT_DIR = "results/06b_revisions"
os.makedirs(OUT_DIR, exist_ok=True)

MEFF_LIJI = 6.06
MEFF_NYHOLT = 15.09
CORE_8 = ["C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "SFA", "MUFA", "lnOL"]
TRAITS_24 = [t for c in CORE_8 for t in (c, f"{c}_DAF150", f"{c}_DAF180")]
CHR_SET = set(str(i) for i in range(1, 24))
GFF_PATH = "data/raw/reference/Farga_OE9_annotation.sorted.gff.gz"

# ---------------------------------------------------------
# 1. Pre-specify Core Olive Oil / Fatty-Acid Biosynthesis Genes (Blind to GWAS)
# ---------------------------------------------------------
print("=== [1] Querying Ensembl Plants BioMart for Canonical FA & TAG Biosynthesis Genes ===", flush=True)
GO_IDS = [
    "GO:0006633",  # fatty acid biosynthetic process
    "GO:0006636",  # unsaturated fatty acid biosynthetic process
    "GO:0019432",  # triglyceride biosynthetic process
    "GO:0045300",  # acyl-[ACP] desaturase activity (SAD/FAB2)
    "GO:0004768",  # stearoyl-CoA 9-desaturase activity
    "GO:0004144",  # diacylglycerol O-acyltransferase activity (DGAT)
    "GO:0005811",  # lipid droplet (oleosins)
]

xml_q = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE Query>
<Query virtualSchemaName="plants_mart" formatter="TSV" header="1" uniqueRows="1" datasetConfigVersion="0.6">
  <Dataset name="oeuropaea_eg_gene" interface="default">
    <Filter name="go_parent_term" value="{','.join(GO_IDS)}"/>
    <Attribute name="ensembl_gene_id"/>
    <Attribute name="description"/>
    <Attribute name="interpro_short_description"/>
    <Attribute name="name_1006"/>
  </Dataset>
</Query>"""
url = "https://plants.ensembl.org/biomart/martservice?query=" + urllib.parse.quote(xml_q)
with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=90) as resp:
    lines = [l for l in resp.read().decode("utf-8").splitlines() if l.strip()]

raw_annot = {}
for line in lines[1:]:
    p = [x.strip() for x in line.split("\t")]
    if not p or not p[0]:
        continue
    g = p[0]
    raw_annot.setdefault(g, {"desc": set(), "ipr": set(), "go": set()})
    if len(p) > 1 and p[1]: raw_annot[g]["desc"].add(p[1])
    if len(p) > 2 and p[2]: raw_annot[g]["ipr"].add(p[2])
    if len(p) > 3 and p[3]: raw_annot[g]["go"].add(p[3])

print(f"BioMart returned {len(raw_annot):,} unique genes matching lipid biosynthesis GO terms.", flush=True)

# Strict canonical olive oil biosynthesis step classifier (excludes catabolic lipoxygenases & non-core)
PATHWAY_RULES = [
    ("1_ACCase_Plastid",    r"acetyl-coa carboxylase|biotin_carb|biotin_lipoyl|carboxyl_trans|acc_biotin|bccp"),
    ("2_FAS_Elongation",    r"ketoacyl|fabh|fabf|fabg|fabz|fabi|enoyl-acp|acyl_carrier|acp_like|malonyl|chal_sti_synt_n|beta-ketoacyl|3-oxoacyl|thioesterase|acyl-acp_thioest|fata|fatb|hotdog"),
    ("3_Desaturase_SAD_FAD",r"desaturase|fa_desaturase|acyl-acp_desat|stearoyl|fad2|fad3|fad6|fad7|fad8|delta-9|delta-12"),
    ("4_Acyl_Activation",   r"long-chain.*acyl-coa|lacs|amp-dependent synthetase|amp_bind"),
    ("5_TAG_Kennedy_PDAT",  r"diacylglycerol|dgat|pdat|lcat|gpat|lpat|lpaat|acyltransferase|plsC|mboat|pap2|lipin"),
    ("6_OilBody_Oleosin",   r"oleosin|caleosin|steroleosin|lipid_droplet"),
]
EXCLUDE_RE = re.compile(r"lipoase|lipoxygenase|peroxygenase|wax|cer1|very-long-chain|elongase|kcs|cuticle|suberin", re.I)

tpm6 = pd.read_csv(os.path.join(OUT_DIR, "R6_01_Farga_OE9_6Tissue_Exonic_TPM.csv.gz")).set_index("Gene_ID")

cand_rows = []
for g, a in sorted(raw_annot.items()):
    blob = " | ".join(sorted(a["desc"]) + sorted(a["ipr"]) + sorted(a["go"]))
    if EXCLUDE_RE.search(blob):
        continue
    matched_step = None
    for step, pat in PATHWAY_RULES:
        if re.search(pat, blob, re.I):
            matched_step = step
            break
    if not matched_step:
        continue
    ftpm = float(tpm6.loc[g, "Fruit"]) if g in tpm6.index else 0.0
    cand_rows.append({
        "GeneID": g,
        "Pathway_Step": matched_step,
        "Fruit_Exonic_TPM": round(ftpm, 2),
        "Annotation": (" ; ".join(sorted(a["desc"])) + " | IPR: " + ", ".join(sorted(a["ipr"])[:4])).strip(" |")
    })

cand_all_df = pd.DataFrame(cand_rows)
# Attach coordinates from GFF3
gene_coords = {}
target_set = set(cand_all_df["GeneID"])
with gzip.open(GFF_PATH, "rt") as fh:
    for line in fh:
        if line[0] == "#": continue
        p = line.rstrip("\n").split("\t")
        if len(p) >= 9 and p[2] == "gene":
            kv = dict(x.split("=", 1) for x in p[8].split(";") if "=" in x)
            gid = kv.get("ID", "").replace("gene:", "")
            if gid in target_set:
                gene_coords[gid] = (p[0], int(p[3]), int(p[4]))

cand_all_df["CHROM"] = [gene_coords.get(g, ("", 0, 0))[0] for g in cand_all_df["GeneID"]]
cand_all_df["Start"] = [gene_coords.get(g, ("", 0, 0))[1] for g in cand_all_df["GeneID"]]
cand_all_df["End"]   = [gene_coords.get(g, ("", 0, 0))[2] for g in cand_all_df["GeneID"]]
cand_all_df = cand_all_df[cand_all_df["CHROM"] != ""].sort_values(["Fruit_Exonic_TPM"], ascending=False).reset_index(drop=True)

# Pre-specified primary panel: fruit-expressed canonical lipid biosynthesis genes (Fruit TPM >= 5.0; cap top 60 if very large, or keep all >= 10)
cand_fruit = cand_all_df[cand_all_df["Fruit_Exonic_TPM"] >= 5.0].copy().reset_index(drop=True)
if len(cand_fruit) > 80:
    cand_fruit = cand_all_df[cand_all_df["Fruit_Exonic_TPM"] >= 10.0].copy().reset_index(drop=True)

cand_all_df.to_csv(os.path.join(OUT_DIR, "R10_01a_All_Canonical_Lipid_Genes.csv"), index=False)
cand_fruit.to_csv(os.path.join(OUT_DIR, "R10_01b_Prespecified_Fruit_Lipid_GenePanel.csv"), index=False)

print(f"Canonical FA/TAG genes found: {len(cand_all_df)} total | Pre-specified Fruit-expressed panel: {len(cand_fruit)} genes", flush=True)
print("Pathway step breakdown (Fruit-expressed panel):")
print(cand_fruit["Pathway_Step"].value_counts().sort_index().to_string(), flush=True)

# ---------------------------------------------------------
# 2. Map STRs within ±50 kb of Pre-specified Gene Panel
# ---------------------------------------------------------
print("\n=== [2] Mapping STRs within ±50 kb of Pre-specified Lipid Gene Panel ===", flush=True)
ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()
panel_90 = ph96.index[ph96["Group"] == "Panel"].astype(str).tolist()
depth_df = pd.read_csv("results/00_phase0_audit/P0_04_sample_depth_and_platform.csv").set_index("GenoKey")

str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
str_info["CHROM"] = str_info["CHROM"].astype(str)
str_info["POS"] = str_info["POS"].astype(int)
str_info["gkey"] = np.where(str_info["CHROM"].isin(CHR_SET), str_info["CHROM"], "scaf")

G_raw = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0).loc[str_info["LocusID"], samples_96].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
DP_mat = np.load(os.path.join(OUT_DIR, "R9_00_STR_DP_matrix_145836x96.npz"))["DP"]

K96 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0).loc[samples_96, samples_96]}
K90 = {"scaf": pd.read_csv("results/00_phase0_audit/loco_90/K_23chr_full.csv", index_col=0).loc[panel_90, panel_90]}
for ch in range(1, 24):
    K96[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_96/K_LOCO_chr{ch}.csv", index_col=0).loc[samples_96, samples_96]
    K90[str(ch)] = pd.read_csv(f"results/00_phase0_audit/loco_90/K_LOCO_chr{ch}.csv", index_col=0).loc[panel_90, panel_90]

ew96, ev96 = np.linalg.eigh(K96["scaf"].values)
pcs96 = pd.DataFrame(ev96[:, -3:][:, ::-1], index=samples_96, columns=["PC1", "PC2", "PC3"])
ew90, ev90 = np.linalg.eigh(K90["scaf"].values)
pcs90 = pd.DataFrame(ev90[:, -3:][:, ::-1], index=panel_90, columns=["PC1", "PC2", "PC3"])

# Map each STR to nearest pre-specified lipid gene within ±50 kb
str_to_gene = {}
for ch, grp in cand_fruit.groupby("CHROM"):
    s_idx = str_info.index[str_info["CHROM"] == str(ch)].values
    if not len(s_idx): continue
    s_pos = str_info.loc[s_idx, "POS"].values
    for _, gr in grp.iterrows():
        gs, ge, gid, step, ftpm = int(gr["Start"]), int(gr["End"]), gr["GeneID"], gr["Pathway_Step"], gr["Fruit_Exonic_TPM"]
        dist = np.where((s_pos >= gs) & (s_pos <= ge), 0, np.minimum(np.abs(s_pos - gs), np.abs(s_pos - ge)))
        hit_k = np.where(dist <= 50000)[0]
        for k in hit_k:
            ri = int(s_idx[k])
            d = int(dist[k])
            if ri not in str_to_gene or d < str_to_gene[ri][1]:
                str_to_gene[ri] = (gid, d, step, ftpm)

target_str_indices = np.array(sorted(str_to_gene.keys()), dtype=int)
print(f"Total STRs in ±50 kb of {len(cand_fruit)} pre-specified fruit lipid genes: {len(target_str_indices):,} (raw catalog)", flush=True)

# Helpers
def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float); m = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m); out[o] = np.clip(q, 0.0, 1.0); return out

def count_carriers(G_sub):
    out = np.zeros(G_sub.shape[0], dtype=int)
    for i in range(G_sub.shape[0]):
        v = np.round(G_sub[i][~np.isnan(G_sub[i])], 2)
        if len(v): _, c = np.unique(v, return_counts=True); out[i] = len(v) - int(c.max())
    return out

def get_gls_proj(y, X, K):
    n, p = len(y), X.shape[1]
    ew, U = np.linalg.eigh(K); ew = np.maximum(ew, 0.0)
    Uty, UtX = U.T @ y, U.T @ X
    def nr(ld):
        d = np.exp(ld); w = 1.0 / (ew + d)
        XtWX = UtX.T @ (w[:, None] * UtX)
        s, ldt = np.linalg.slogdet(XtWX)
        if s <= 0: return 1e12
        b = np.linalg.solve(XtWX, UtX.T @ (w * Uty))
        rss = float(np.sum(w * (Uty - UtX @ b) ** 2))
        return 0.5 * (float(np.sum(np.log(ew + d))) + ldt + (n - p) * np.log(max(rss, 1e-12)))
    d = float(np.exp(minimize_scalar(nr, bounds=(-12, 12), method="bounded").x))
    Vis = (U * (1.0 / np.sqrt(ew + d))[None, :]) @ U.T
    Q, _ = np.linalg.qr(Vis @ X)
    P_res = Vis - Q @ (Q.T @ Vis)
    y_rot = P_res @ y
    return P_res, y_rot, float(y_rot @ y_rot), n - p - 1

def exact_gls_single(gv, y, X, K):
    ok = ~np.isnan(gv) & ~np.isnan(y) & np.all(~np.isnan(X), axis=1)
    nn = int(np.sum(ok))
    if nn < 15: return np.nan, np.nan, nn, 0
    g_ok = gv[ok]
    v_rnd = np.round(g_ok, 2); _, cnts = np.unique(v_rnd, return_counts=True)
    nc = int(len(v_rnd) - cnts.max())
    if np.std(g_ok) < 1e-8 or nc < 2: return np.nan, np.nan, nn, nc
    P_res, y_rot, r0, df = get_gls_proj(y[ok], X[ok], K[np.ix_(ok, ok)])
    g_rot = P_res @ g_ok; gtg = float(g_rot @ g_rot)
    if gtg < 1e-10: return np.nan, np.nan, nn, nc
    gty = float(g_rot @ y_rot); beta = gty / gtg
    r1 = max(r0 - (gty * gty) / gtg, 1e-12)
    return beta, float(f_dist.sf(max((r0 - r1) / (r1 / df), 0.0), 1, df)), nn, nc

# ---------------------------------------------------------
# 3. Run Targeted Hypothesis-Driven LOCO-GWAS (DP>=5 Primary & DP>=1 Sensitivity)
# ---------------------------------------------------------
def run_targeted(dp_thr, tag):
    print(f"\n=== [3-{tag}] Targeted Hypothesis-Driven STR LOCO-GWAS (Per-Call DP>={dp_thr}, Miss<=20%, Carriers>=5) ===", flush=True)
    G_f = np.where(DP_mat[target_str_indices] >= dp_thr, G_raw[target_str_indices], np.nan)
    miss_ok = np.isnan(G_f).mean(axis=1) <= 0.20
    c_ok = count_carriers(G_f) >= 5
    keep_sub = np.where(miss_ok & c_ok)[0]
    kept_global_idx = target_str_indices[keep_sub]
    m_targ = len(kept_global_idx)
    n_genes_cov = len({str_to_gene[i][0] for i in kept_global_idx})
    print(f"  [{tag}] Qualified targeted STRs: m = {m_targ:,} covering {n_genes_cov} / {len(cand_fruit)} fruit lipid genes", flush=True)
    print(f"  [{tag}] Targeted Bonferroni (0.05 / m*Meff_LiJi): P < {0.05 / (m_targ * MEFF_LIJI):.2e} | Per-trait Bonferroni: P < {0.05 / m_targ:.2e}", flush=True)

    all_res = []
    for tr in TRAITS_24:
        ys = ph96[tr].dropna(); oids = ys.index.astype(str).tolist()
        oidx = np.array([samples_96.index(s) for s in oids], dtype=int)
        yv = ys.values.astype(float)
        X3 = np.column_stack([np.ones(len(oids)), pcs96.loc[oids].values])

        Gt = np.where(DP_mat[kept_global_idx][:, oidx] >= dp_thr, G_raw[kept_global_idx][:, oidx], np.nan)
        ct = count_carriers(Gt)
        mt = np.isnan(Gt).mean(axis=1)

        tr_rows = []
        for k, gi in enumerate(kept_global_idx):
            if ct[k] < 5 or mt[k] > 0.20:
                continue
            gk = str_info.loc[gi, "gkey"]
            be, pe, ne, ce = exact_gls_single(Gt[k], yv, X3, K96[gk].loc[oids, oids].values)
            if pd.isna(pe):
                continue
            gid, dist, step, ftpm = str_to_gene[gi]
            tr_rows.append({
                "Trait": tr, "LocusID": str_info.loc[gi, "LocusID"], "GlobalIdx": gi,
                "PERIOD": int(str_info.loc[gi, "PERIOD"]), "RU": str_info.loc[gi, "RU"],
                "GeneID": gid, "Pathway_Step": step, "Dist_bp": dist, "Fruit_TPM": ftpm,
                "N_96": ne, "Carriers_96": ce, "BETA_96": round(be, 4), "P_96": pe
            })
        if not tr_rows:
            continue
        tdf = pd.DataFrame(tr_rows)
        tdf["FDR_Targeted"] = bh_fdr(tdf["P_96"].values)
        tdf["Pass_FDR05"] = tdf["FDR_Targeted"] < 0.05
        tdf["Pass_LiJi"] = tdf["FDR_Targeted"] < (0.05 / MEFF_LIJI)
        tdf["Pass_Nyholt"] = tdf["FDR_Targeted"] < (0.05 / MEFF_NYHOLT)
        tdf["Pass_Bonf_SW"] = tdf["P_96"] < (0.05 / (len(tdf) * MEFF_LIJI))
        all_res.append(tdf)

    res_df = pd.concat(all_res, ignore_index=True).sort_values("P_96").reset_index(drop=True)
    # Audit any hit with FDR_Targeted < 0.05 (Panel90 + DP>=8 + DP>=10)
    hits05 = res_df[res_df["Pass_FDR05"]].copy()
    if len(hits05):
        p90_p, p90_c, p8_p, p8_c, p10_p, p10_c = [], [], [], [], [], []
        for _, r in hits05.iterrows():
            tr, gi = r["Trait"], int(r["GlobalIdx"])
            gk = str_info.loc[gi, "gkey"]
            # Panel90
            ys90 = ph96.loc[panel_90, tr].dropna(); ids90 = ys90.index.tolist()
            idx90 = np.array([samples_96.index(s) for s in ids90])
            dp90 = depth_df.loc[ids90, "Mean_STR_DP"].values
            X90 = np.column_stack([np.ones(len(ids90)), pcs90.loc[ids90].values, (dp90 - dp90.mean()) / dp90.std()])
            g90 = np.where(DP_mat[gi, idx90] >= dp_thr, G_raw[gi, idx90], np.nan)
            _, pv90, _, cv90 = exact_gls_single(g90, ys90.values.astype(float), X90, K90[gk].loc[ids90, ids90].values)
            p90_p.append(pv90); p90_c.append(cv90)
            # DP>=8 & DP>=10 in N=96
            ys = ph96[tr].dropna(); oids = ys.index.tolist(); oidx = np.array([samples_96.index(s) for s in oids])
            X3 = np.column_stack([np.ones(len(oids)), pcs96.loc[oids].values])
            _, pv8, _, cv8   = exact_gls_single(np.where(DP_mat[gi, oidx] >= 8,  G_raw[gi, oidx], np.nan), ys.values.astype(float), X3, K96[gk].loc[oids, oids].values)
            _, pv10, _, cv10 = exact_gls_single(np.where(DP_mat[gi, oidx] >= 10, G_raw[gi, oidx], np.nan), ys.values.astype(float), X3, K96[gk].loc[oids, oids].values)
            p8_p.append(pv8); p8_c.append(cv8); p10_p.append(pv10); p10_c.append(cv10)
        hits05["C_P90"] = p90_c; hits05["P_P90"] = p90_p
        hits05["C_DP8"] = p8_c;  hits05["P_DP8"] = p8_p
        hits05["C_DP10"] = p10_c; hits05["P_DP10"] = p10_p

    res_df.drop(columns=["GlobalIdx"]).to_csv(os.path.join(OUT_DIR, f"R10_02_Targeted_Lipid_STR_GWAS_{tag}.csv.gz"), index=False, compression="gzip")
    hits05.drop(columns=["GlobalIdx"], errors="ignore").to_csv(os.path.join(OUT_DIR, f"R10_03_Targeted_Hits_FDR05_{tag}.csv"), index=False)

    print(f"  [{tag}] Summary across 24 traits ({len(res_df):,} tests): Min P = {res_df['P_96'].min():.2e} | FDR<0.05 = {res_df['Pass_FDR05'].sum()} | Li-Ji = {res_df['Pass_LiJi'].sum()} | Nyholt = {res_df['Pass_Nyholt'].sum()} | Study-Wide Bonf = {res_df['Pass_Bonf_SW'].sum()}", flush=True)
    if len(hits05):
        print(f"  [{tag}] Targeted Hits (FDR_Targeted < 0.05):")
        print(hits05[["Trait", "LocusID", "PERIOD", "GeneID", "Pathway_Step", "Dist_bp", "Carriers_96", "P_96", "FDR_Targeted", "Pass_LiJi", "P_P90", "C_DP8", "P_DP8", "C_DP10", "P_DP10"]].to_string(index=False), flush=True)
    else:
        print(f"  [{tag}] Top 10 strongest targeted associations (none passed FDR < 0.05):")
        print(res_df.head(10)[["Trait", "LocusID", "PERIOD", "GeneID", "Pathway_Step", "Dist_bp", "Carriers_96", "P_96", "FDR_Targeted"]].to_string(index=False), flush=True)

run_targeted(5, "DP5")
run_targeted(1, "DP1_Sens")
print("\n=== TARGETED HYPOTHESIS-DRIVEN LIPID PATHWAY STR-GWAS COMPLETE ===", flush=True)
