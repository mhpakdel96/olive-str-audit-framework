#!/usr/bin/env python3
import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

OUT_DIR = "results/07_phase7_figures"
REV_DIR = "results/06b_revisions"
P53_PATH = "results/05_phase5_gp/P5_03_SmallPanel_Accuracy_Curve.csv"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.labelsize": 8.5, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
})

C_BLUE, C_SKY, C_VERM, C_ORANGE, C_GREY, C_LGREY, C_DARK = (
    "#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#666666", "#DCDCDC", "#222222"
)

# 1. Load P5_03 long-format curve
df = pd.read_csv(P53_PATH)
print("P5_03 Panel_Type values:", df["Panel_Type"].unique().tolist())
print("P5_03 Panel_Size values:", sorted(df["Panel_Size"].unique().tolist()))

# Check if a precomputed CI CSV exists in results/06b_revisions/
ci_df = None
for p in sorted(glob.glob(os.path.join(REV_DIR, "*.csv"))):
    try:
        tmp = pd.read_csv(p, nrows=3)
    except Exception:
        continue
    cols = set(tmp.columns)
    if ("Panel_Size" in cols or "Size" in cols) and any("CI" in c or "ci" in c for c in cols):
        ci_df = pd.read_csv(p)
        print(f"Found precomputed small-panel CI file: {p} | cols={list(ci_df.columns)}")
        break

# Aggregate Panel A (mean ± SE across traits per Panel_Type & Panel_Size)
agg = df.groupby(["Panel_Type", "Panel_Size"], as_index=False).agg(
    Mean_r=("Mean_r", "mean"),
    SE_r=("Mean_r", lambda x: np.std(x, ddof=1) / np.sqrt(len(x))),
    N_Traits=("Trait", "nunique"),
)
sizes = [s for s in sorted(df["Panel_Size"].unique().tolist()) if s <= 5000]
df_full = df[df["Panel_Size"] > 5000].copy()
df = df[df["Panel_Size"] <= 5000].copy()

# Compute Panel B (paired Delta_r = STR - SNP with 95% bootstrap CI across traits)
piv = df.pivot_table(index=["Trait", "Panel_Size"], columns="Panel_Type", values="Mean_r").reset_index()
rng = np.random.default_rng(42)

def compute_delta(str_col, snp_col):
    rows = []
    for sz in sizes:
        sub = piv[piv["Panel_Size"] == sz].dropna(subset=[str_col, snp_col])
        d = (sub[str_col] - sub[snp_col]).values
        n = len(d)
        boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(5000)])
        rows.append({
            "Panel_Size": sz,
            "Delta_r": float(d.mean()),
            "CI95_Lo": float(np.percentile(boots, 2.5)),
            "CI95_Hi": float(np.percentile(boots, 97.5)),
        })
    return pd.DataFrame(rows)

d_top = compute_delta("Top_STR", "Top_SNP")
d_rnd = compute_delta("Random_STR", "Random_SNP")
print("\n--- Top (STR - SNP) across traits ---")
print(d_top.to_string(index=False))
print("\n--- Random (STR - SNP) across traits ---")
print(d_rnd.to_string(index=False))

# Plot Figure 6
fig = plt.figure(figsize=(10.8, 4.0))
gs = GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.30)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])

styles = {
    "Top_STR":    (C_BLUE,   "o", "-",  "Top-GWAS STR"),
    "Top_SNP":    (C_SKY,    "s", "-",  "Top-GWAS SNP"),
    "Random_STR": (C_VERM,   "o", "--", "Random STR"),
    "Random_SNP": (C_ORANGE, "s", "--", "Random SNP"),
}
for pt, (col, mk, ls, lbl) in styles.items():
    sub = agg[agg["Panel_Type"] == pt].sort_values("Panel_Size")
    if len(sub):
        ax1.plot(sub["Panel_Size"], sub["Mean_r"], ls=ls, marker=mk, ms=4.8, color=col, lw=1.6, label=lbl)
        ax1.fill_between(sub["Panel_Size"], sub["Mean_r"] - sub["SE_r"], sub["Mean_r"] + sub["SE_r"],
                         color=col, alpha=0.10, lw=0)

ax1.set_xscale("log")
ax1.set_xticks(sizes)
ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax1.set_xlabel("Number of Markers in Panel (log scale)")
ax1.set_ylabel("Mean Prediction Accuracy (r ± SE across 8 core traits)")
ax1.set_title("Small-Panel Genomic Prediction Efficiency")
ax1.legend(frameon=False, loc="lower right", fontsize=7.2)
ax1.text(-0.14, 1.06, "A", transform=ax1.transAxes, fontsize=11.5, fontweight="bold", va="top", ha="left", color=C_DARK)

# Panel B: Delta_r with 95% CI
ax2.axhline(0, ls="--", lw=0.9, color=C_GREY)
ax2.errorbar(d_top["Panel_Size"] * 0.94, d_top["Delta_r"],
             yerr=[np.maximum(d_top["Delta_r"] - d_top["CI95_Lo"], 0),
                   np.maximum(d_top["CI95_Hi"] - d_top["Delta_r"], 0)],
             fmt="o-", ms=4.8, color=C_BLUE, capsize=3.0, lw=1.5, label="Top-GWAS (STR − SNP)")
ax2.errorbar(d_rnd["Panel_Size"] * 1.06, d_rnd["Delta_r"],
             yerr=[np.maximum(d_rnd["Delta_r"] - d_rnd["CI95_Lo"], 0),
                   np.maximum(d_rnd["CI95_Hi"] - d_rnd["Delta_r"], 0)],
             fmt="s--", ms=4.6, color=C_VERM, capsize=3.0, lw=1.5, label="Random (STR − SNP)")

ax2.set_xscale("log")
ax2.set_xticks(sizes)
ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax2.set_xlabel("Number of Markers in Panel (log scale)")
ax2.set_ylabel("Δr = r(STR) − r(SNP)   [95% Paired Bootstrap CI]")
ax2.set_title("STR vs. SNP Difference Across Panel Sizes")
ax2.legend(frameon=False, loc="upper right", fontsize=7.2)
ax2.text(0.03, 0.05, "Note: Random STR > SNP at 500 & 1,000 markers\nis suggestive (2/8 unadjusted comparisons).",
         transform=ax2.transAxes, fontsize=6.7, color=C_GREY,
         bbox=dict(boxstyle="round,pad=0.25", fc="#FAFAFA", ec=C_LGREY))
ax2.text(-0.14, 1.06, "B", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", va="top", ha="left", color=C_DARK)

pdf_p = os.path.join(OUT_DIR, "Fig6_Small_Panel_Marker_Efficiency_Curves.pdf")
png_p = os.path.join(OUT_DIR, "Fig6_Small_Panel_Marker_Efficiency_Curves.png")
fig.savefig(pdf_p, format="pdf")
fig.savefig(png_p, format="png", dpi=300)
plt.close(fig)
print(f"\n[SAVED] {pdf_p} & {png_p}")
