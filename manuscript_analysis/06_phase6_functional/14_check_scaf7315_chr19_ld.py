#!/usr/bin/env python3
import os, gzip, subprocess
import numpy as np
import pandas as pd

VCF_SNP = "data/processed/snp/olive_96_imputed_maf05.vcf.gz"
GT_MAP = {"0|0": 0.0, "0/0": 0.0, "0|1": 1.0, "1|0": 1.0, "0/1": 1.0, "1/0": 1.0, "1|1": 2.0, "1/1": 2.0}
ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
samples_96 = ph96.index.astype(str).tolist()

with gzip.open(VCF_SNP, "rt") as fh:
    for line in fh:
        if line.startswith("#CHROM"):
            vcf_s = line.rstrip("\n").split("\t")[9:]; break
scol = [9 + vcf_s.index(s) for s in samples_96]

def read_region(chrom):
    pos_l, g_l = [], []
    if os.path.exists(VCF_SNP + ".tbi") or os.path.exists(VCF_SNP + ".csi"):
        out = subprocess.check_output(["tabix", VCF_SNP, chrom], text=True)
        for line in out.splitlines():
            p = line.split("\t")
            pos_l.append(int(p[1]))
            g_l.append([GT_MAP.get(p[i][:3], 0.0) for i in scol])
    else:
        proc = subprocess.Popen(["gzip", "-dc", VCF_SNP], stdout=subprocess.PIPE, text=True, bufsize=1024*1024)
        pref = chrom + "\t"
        for line in proc.stdout:
            if line.startswith(pref):
                p = line.rstrip("\n").split("\t")
                pos_l.append(int(p[1]))
                g_l.append([GT_MAP.get(p[i][:3], 0.0) for i in scol])
        proc.wait()
    return np.array(pos_l, dtype=int), np.asarray(g_l, dtype=np.float32)

print("Reading CACTIH010007315.1 and chr19 SNPs...", flush=True)
p_sc, G_sc = read_region("CACTIH010007315.1")
p_19, G_19 = read_region("19")

# Sample ~100 evenly spaced SNPs across CACTIH010007315.1 + exact pos 455436
step = max(1, len(p_sc) // 100)
idx_sub = np.unique(np.append(np.arange(0, len(p_sc), step), np.argmin(np.abs(p_sc - 455436))))
Gs = G_sc[idx_sub]
Gs = Gs - Gs.mean(1, keepdims=True)
Gs = Gs / np.maximum(np.linalg.norm(Gs, axis=1, keepdims=True), 1e-6)

# Normalize chr19 SNPs in chunks and record best chr19 position per scaffold SNP
best_r2 = np.zeros(len(idx_sub), dtype=np.float32)
best_pos19 = np.zeros(len(idx_sub), dtype=int)
for s in range(0, len(p_19), 20000):
    e = min(s + 20000, len(p_19))
    Gc = G_19[s:e]
    Gc = Gc - Gc.mean(1, keepdims=True)
    nrm = np.linalg.norm(Gc, axis=1, keepdims=True)
    ok = nrm[:, 0] > 1e-6
    if not np.any(ok): continue
    Gcu = Gc[ok] / nrm[ok]
    pc = p_19[s:e][ok]
    R2 = (Gcu @ Gs.T) ** 2
    jmax = np.argmax(R2, axis=0)
    rmax = R2[jmax, np.arange(len(idx_sub))]
    upd = rmax > best_r2
    best_r2[upd] = rmax[upd]
    best_pos19[upd] = pc[jmax[upd]]

df = pd.DataFrame({
    "Scaf_POS": p_sc[idx_sub],
    "Best_Chr19_POS": best_pos19,
    "Max_R2_Chr19": np.round(best_r2, 4),
    "Chr19_Mb_Bin": (best_pos19 // 1_000_000)
})
high = df[df["Max_R2_Chr19"] >= 0.50]
print(f"\nTotal sampled SNPs across CACTIH010007315.1 ({p_sc.min():,}–{p_sc.max():,} bp): {len(df)}")
print(f"SNPs with Max r2 >= 0.50 on chr19: {len(high)} / {len(df)} ({100*len(high)/len(df):.1f}%)")
if len(high):
    print("Chr19 1-Mb bin distribution of high-LD matches (r2 >= 0.50):")
    print(high["Chr19_Mb_Bin"].value_counts().head(5).to_string())
    print(f"Median Chr19 position of high-LD matches: {int(high['Best_Chr19_POS'].median()):,} bp (IQR: {int(high['Best_Chr19_POS'].quantile(0.25)):,}–{int(high['Best_Chr19_POS'].quantile(0.75)):,} bp)")
print("\nAnchor check near 455,436 bp:")
print(df[np.abs(df["Scaf_POS"] - 455436) <= 50000].head(10).to_string(index=False))
