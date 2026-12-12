#!/usr/bin/env python3
"""
Phase 7 — Supplementary Figures (Fig S1 to Fig S5) — Olive Botanical & Times Style
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec

OUT_DIR = "results/07_phase7_figures/supplementary"
REV_DIR = "results/06b_revisions"
GP_DIR  = "results/05_phase5_gp"
os.makedirs(OUT_DIR, exist_ok=True)

avail_fonts = {f.name for f in fm.fontManager.ttflist}
SERIF_FONT = next(
    (c for c in ["Times New Roman", "Nimbus Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif"] if c in avail_fonts),
    "serif"
)
print(f"[Font] Supplementary figures using: {SERIF_FONT} (mathtext: stix)", flush=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [SERIF_FONT, "Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.labelsize": 9.6,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.10,
})

# Palette 3: Olive Botanical
C_PRIM  = "#2B4C59"
C_SAGE  = "#9FB197"
C_TERRA = "#B8523B"
C_OLIVE = "#4A6B4E"
C_GOLD  = "#C99A2E"
C_NEUT  = "#DCD9D0"
C_GREY  = "#6B706C"
C_DARK  = "#1F2421"

CMAP_OLIVE = LinearSegmentedColormap.from_list(
    "olive_botanical", ["#FAF9F5", "#C7D5C1", "#6C8E71", "#2B4C59", "#14262E"]
)
CMAP_DIV = LinearSegmentedColormap.from_list(
    "olive_div", ["#2B4C59", "#9FB197", "#FAF9F5", "#E2A696", "#B8523B"]
)

CORE_8 = ["C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "SFA", "MUFA", "lnOL"]
TRAITS_24 = [t for c in CORE_8 for t in (c, f"{c}_DAF150", f"{c}_DAF180")]

def fmt_trait(t):
    t = str(t)
    t = t.replace("C16_0", "C16:0").replace("C16_1", "C16:1")
    t = t.replace("C18_0", "C18:0").replace("C18_1", "C18:1").replace("C18_2", "C18:2")
    t = t.replace("_DAF150", " (150 DAF)").replace("_DAF180", " (180 DAF)")
    return t

def save_fig(fig, stem):
    pdf_p = os.path.join(OUT_DIR, f"{stem}.pdf")
    png_p = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(pdf_p, format="pdf")
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    print(f"  [SAVED] {pdf_p} & {png_p}", flush=True)

def panel_label(ax, letter, x=-0.16, y=1.20):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=13.5, fontweight="bold",
            va="top", ha="left", color=C_DARK)

def top_legend(ax, ncol=2, y=1.03, **kwargs):
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol,
        frameon=False, handlelength=1.5, columnspacing=1.0, handletextpad=0.45, **kwargs
    )

# FIG S1
def make_fig_s1():
    ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
    samples_96 = ph96.index.astype(str).tolist()
    K96 = pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0).loc[samples_96, samples_96].values
    cl_df = pd.read_csv(os.path.join(GP_DIR, "P5_00_Panel90_Genetic_Clusters_K4.csv")).set_index("GenoKey")
    dp_df = pd.read_csv("results/00_phase0_audit/P0_04_sample_depth_and_platform.csv").set_index("GenoKey").loc[samples_96]

    ew, ev = np.linalg.eigh(K96)
    ew = np.maximum(ew[::-1], 0.0)
    ev = ev[:, ::-1]
    var_pct = 100.0 * ew / ew.sum()
    pc1, pc2 = ev[:, 0], ev[:, 1]

    fig = plt.figure(figsize=(10.8, 4.3))
    gs = GridSpec(1, 2, width_ratios=[1.1, 1.0], wspace=0.34)

    ax1 = fig.add_subplot(gs[0])
    cl_colors = {1: C_PRIM, 2: C_TERRA, 3: C_OLIVE, 4: C_GOLD}
    for k in [1, 2, 3, 4]:
        m = np.array([s in cl_df.index and int(cl_df.loc[s, "Cluster_K4"]) == k for s in samples_96])
        ax1.scatter(pc1[m], pc2[m], s=46, color=cl_colors[k], edgecolor="white", lw=0.55,
                    alpha=0.92, label=f"Cluster {k} ($n={m.sum()}$)")
    m_ref = np.array([s not in cl_df.index for s in samples_96])
    ax1.scatter(pc1[m_ref], pc2[m_ref], s=90, color=C_DARK, marker="*", edgecolor="white", lw=0.4,
                zorder=6, label=f"Ref. cultivars ($n={m_ref.sum()}$)")
    ax1.axhline(0, ls=":", lw=0.7, color=C_NEUT)
    ax1.axvline(0, ls=":", lw=0.7, color=C_NEUT)
    ax1.set_xlabel(f"PC1 ({var_pct[0]:.1f}% variance)")
    ax1.set_ylabel(f"PC2 ({var_pct[1]:.1f}% variance)")
    top_legend(ax1, ncol=3, y=1.03, fontsize=7.6)
    panel_label(ax1, "A", x=-0.16, y=1.24)

    ax2 = fig.add_subplot(gs[1])
    dp_p90 = dp_df.loc[~m_ref, "Mean_STR_DP"].values
    dp_ref = dp_df.loc[m_ref, "Mean_STR_DP"].values
    bins = np.linspace(0, max(dp_df["Mean_STR_DP"].max() + 1, 20), 22)
    ax2.hist(dp_p90, bins=bins, color=C_SAGE,  edgecolor=C_DARK, lw=0.55, alpha=0.92,
             label=f"Panel90 (med. {np.median(dp_p90):.1f}$\\times$)")
    ax2.hist(dp_ref, bins=bins, color=C_TERRA, edgecolor=C_DARK, lw=0.55, alpha=0.92,
             label=f"Ref. (med. {np.median(dp_ref):.1f}$\\times$)")
    ax2.axvline(5.0, ls="--", lw=1.25, color=C_PRIM,  label=r"Primary ($\mathrm{DP}\geq 5$)")
    ax2.axvline(8.0, ls=":",  lw=1.35, color=C_TERRA, label=r"Strict ($\mathrm{DP}\geq 8$)")
    ax2.set_xlabel(r"Per-sample mean STR read depth ($\times$)")
    ax2.set_ylabel("Number of accessions")
    top_legend(ax2, ncol=2, y=1.03, fontsize=7.6)
    panel_label(ax2, "B", x=-0.16, y=1.24)

    save_fig(fig, "FigS1_Population_Structure_and_STR_Depth")

# FIG S2
def make_fig_s2():
    ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
    R = ph96[TRAITS_24].corr().values
    eig = np.maximum(np.linalg.eigvalsh(R)[::-1], 0.0)
    cum_var = 100.0 * np.cumsum(eig) / eig.sum()
    t_lbls = [fmt_trait(t) for t in TRAITS_24]

    fig = plt.figure(figsize=(12.2, 5.2))
    gs = GridSpec(1, 2, width_ratios=[1.35, 1.0], wspace=0.34)

    ax1 = fig.add_subplot(gs[0])
    im = ax1.imshow(R, cmap=CMAP_DIV, vmin=-1, vmax=1, aspect="equal")
    ax1.set_xticks(np.arange(24)); ax1.set_yticks(np.arange(24))
    ax1.set_xticklabels(t_lbls, rotation=90, fontsize=6.7)
    ax1.set_yticklabels(t_lbls, fontsize=6.7)
    for b in range(3, 24, 3):
        ax1.axhline(b - 0.5, color="white", lw=0.8)
        ax1.axvline(b - 0.5, color="white", lw=0.8)
    cb = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cb.set_label(r"Pearson $r$", fontsize=8.8)
    panel_label(ax1, "A", x=-0.30, y=1.06)

    ax2 = fig.add_subplot(gs[1])
    xs = np.arange(1, 25)
    b1 = ax2.bar(xs, eig, color=C_PRIM, edgecolor=C_DARK, lw=0.48, alpha=0.90)
    l1 = ax2.axhline(1.0, ls="--", lw=1.05, color=C_TERRA)
    ax2.set_xlabel("Principal component index (24 traits)")
    ax2.set_ylabel(r"Eigenvalue ($\lambda$)", color=C_PRIM)
    ax2.set_xlim(0.2, 24.8)

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    l2, = ax2b.plot(xs, cum_var, color=C_GOLD, marker="o", ms=3.6, lw=1.5)
    ax2b.set_ylabel("Cumulative variance explained (%)", color="#8C6A1A")
    ax2b.set_ylim(0, 105)

    ax2.text(
        0.44, 0.36,
        f"Nominal traits: 24\n"
        f"Li\u2013Ji $M_{{\\mathrm{{eff}}}} = 6.06$\n"
        f"Nyholt $M_{{\\mathrm{{eff}}}} = 15.09$\n"
        f"Top 6 PCs: {cum_var[5]:.1f}% var.",
        transform=ax2.transAxes, fontsize=8.1, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FAF9F6", ec=C_NEUT, lw=0.85)
    )
    ax2.legend(
        [b1, l1, l2], [r"Eigenvalue ($\lambda$)", r"$\lambda = 1$", "Cumulative variance (%)"],
        loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False, fontsize=8.0
    )
    panel_label(ax2, "B", x=-0.18, y=1.18)

    save_fig(fig, "FigS2_24Trait_Correlation_and_Meff_Scree")

# FIG S3
def make_fig_s3():
    u5 = pd.read_csv(os.path.join(REV_DIR, "R9_03_Uniform_Audit_DP5_Hits.csv"))
    u9 = u5.sort_values("P_96").groupby("LocusID", as_index=False).first().sort_values("P_96")
    t_hits = pd.read_csv(os.path.join(REV_DIR, "R10_03_Targeted_Hits_FDR05_DP5.csv"))
    t3_pairs = [
        ("C16_0_DAF180", "19:16089527",              r"$\it{KAS}$ (19:16089527)"),
        ("C16_1_DAF150", "CACTIH010007609.1:155431", r"$\it{ACCase}$ (7609.1:155431)"),
        ("C18_2_DAF150", "21:12157293",              r"$\it{DGAT1}$ (21:12157293)"),
    ]

    fig = plt.figure(figsize=(11.2, 4.6))
    gs = GridSpec(1, 2, width_ratios=[1.1, 1.0], wspace=0.32)
    x = np.array([0, 1, 2])

    ax1 = fig.add_subplot(gs[0])
    surv_cols = {"CACTIH010007321.1:21599": C_PRIM, "5:5911015": C_OLIVE, "3:31314311": C_TERRA}
    for _, r in u9.iterrows():
        lid = r["LocusID"]
        vals = [-np.log10(max(float(r[c]), 1e-12)) if pd.notna(r[c]) else np.nan for c in ("P_96", "P_DP8", "P_DP10")]
        if lid in surv_cols:
            short_id = lid.replace("CACTIH01000", "Scaf ")
            ax1.plot(x, vals, marker="o", ms=5.6, lw=1.95, color=surv_cols[lid], zorder=5,
                     label=f"{short_id} (P={int(r['PERIOD'])})")
        else:
            ax1.plot(x, vals, marker="x", ms=4.5, lw=0.9, ls="--", color=C_GREY, alpha=0.55, zorder=2)
    ax1.plot([], [], marker="x", ls="--", color=C_GREY, lw=0.9, label="6 excluded loci")
    ax1.axhline(4.0, ls=":", lw=1.15, color=C_DARK, label=r"$P = 10^{-4}$ rule")
    ax1.set_xticks(x); ax1.set_xticklabels([r"$\mathrm{DP}\geq 5$", r"$\mathrm{DP}\geq 8$", r"$\mathrm{DP}\geq 10$"])
    ax1.set_ylabel(r"$-\log_{10}(P)$")
    ax1.set_ylim(0, 9.2)
    top_legend(ax1, ncol=2, y=1.03, fontsize=7.6)
    panel_label(ax1, "A", x=-0.15, y=1.26)

    ax2 = fig.add_subplot(gs[1])
    t_cols = [C_PRIM, C_TERRA, C_GOLD]
    for (tr, lid, lbl), col in zip(t3_pairs, t_cols):
        r = t_hits[(t_hits["Trait"] == tr) & (t_hits["LocusID"] == lid)].iloc[0]
        vals = [-np.log10(max(float(r[c]), 1e-12)) for c in ("P_96", "P_DP8", "P_DP10")]
        cs = [int(r["Carriers_96"]), int(r["C_DP8"]), int(r["C_DP10"])]
        ax2.plot(x, vals, marker="o", ms=5.8, lw=1.95, color=col, label=f"{lbl} ($C={cs[0]}\\to{cs[1]}\\to{cs[2]}$)")
        for xi, yi, ci in zip(x, vals, cs):
            ax2.text(xi, yi + 0.22, f"$C={ci}$", ha="center", va="bottom", fontsize=7.6, color=col, fontweight="bold")
    ax2.axhline(4.0, ls=":", lw=1.15, color=C_DARK, label=r"$P = 10^{-4}$ rule")
    ax2.set_xticks(x); ax2.set_xticklabels([r"$\mathrm{DP}\geq 5$", r"$\mathrm{DP}\geq 8$", r"$\mathrm{DP}\geq 10$"])
    ax2.set_ylabel(r"$-\log_{10}(P)$")
    ax2.set_ylim(0, 7.6)
    top_legend(ax2, ncol=1, y=1.03, fontsize=7.6)
    panel_label(ax2, "B", x=-0.17, y=1.26)

    save_fig(fig, "FigS3_Depth_Sensitivity_Trajectories")

# FIG S4
def make_fig_s4():
    tpm6 = pd.read_csv(os.path.join(REV_DIR, "R6_01_Farga_OE9_6Tissue_Exonic_TPM.csv.gz")).set_index("Gene_ID")
    ms   = pd.read_csv(os.path.join(REV_DIR, "R6_02_Mari_vs_Shengeh_Exonic_TPM.csv.gz")).set_index("Gene_ID")
    tissues = ["Fruit", "Flower", "Leaf", "Stem", "Meristem", "Root"]

    genes = [
        ("OE9A120045", r"$\it{KAS}$ (STR+SNP)"),
        ("OE9A046773", r"$\it{ACCase}$/BCCP (STR)"),
        ("OE9A119597", r"$\it{DGAT1}$ (STR)"),
        ("OE9A114340", r"$\it{ENR}$ (SNP #1)"),
        ("OE9A089828", r"$\it{FAD2}$-a (SNP)"),
        ("OE9A048475", r"$\it{FAD2}$-b (SNP)"),
        ("OE9A096590", r"$\it{Oleosin}$ (SNP)"),
        ("OE9A042181", "Ca/H exch. (5:5911015)"),
        ("OE9A024060", "F-box (3:31314311)"),
    ]
    gids = [g[0] for g in genes if g[0] in tpm6.index]
    glbls = [g[1] for g in genes if g[0] in tpm6.index]

    raw_mat = tpm6.loc[gids, tissues].values.astype(float)
    mat = np.log2(raw_mat + 1.0)

    fig = plt.figure(figsize=(11.4, 4.7))
    gs = GridSpec(1, 2, width_ratios=[1.45, 1.0], wspace=0.36)

    ax1 = fig.add_subplot(gs[0])
    im = ax1.imshow(mat, cmap=CMAP_OLIVE, aspect="auto")
    for i in range(len(gids)):
        for j in range(len(tissues)):
            v = raw_mat[i, j]
            txt_c = "white" if mat[i, j] > 0.55 * mat.max() else C_DARK
            ax1.text(j, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center",
                     fontsize=7.6, color=txt_c)
    ax1.set_xticks(np.arange(len(tissues))); ax1.set_xticklabels(tissues, fontsize=8.5)
    ax1.set_yticks(np.arange(len(gids))); ax1.set_yticklabels(glbls, fontsize=8.2)
    cb = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03)
    cb.set_label(r"$\log_{2}(\mathrm{TPM} + 1)$", fontsize=8.8)
    panel_label(ax1, "A", x=-0.42, y=1.10)

    ax2 = fig.add_subplot(gs[1])
    y = np.arange(len(gids))[::-1]
    h = 0.36
    m_vals = [float(ms.loc[g, "Mari_TPM"]) if g in ms.index else 0.0 for g in gids]
    s_vals = [float(ms.loc[g, "Shengeh_TPM"]) if g in ms.index else 0.0 for g in gids]
    ax2.barh(y + h/2, np.log2(np.array(m_vals) + 1.0), height=h, color=C_PRIM, edgecolor=C_DARK, lw=0.48, label="Mari (high-oil)")
    ax2.barh(y - h/2, np.log2(np.array(s_vals) + 1.0), height=h, color=C_GOLD, edgecolor=C_DARK, lw=0.48, label="Shengeh")
    ax2.set_yticks(y)
    ax2.set_yticklabels([g.split(" (")[0] for g in glbls[::-1]], fontsize=8.2)
    ax2.set_xlabel(r"Fruit expression, $\log_{2}(\mathrm{TPM} + 1)$")
    top_legend(ax2, ncol=2, y=1.03)
    panel_label(ax2, "B", x=-0.26, y=1.16)

    save_fig(fig, "FigS4_Candidate_Gene_Expression_Atlas")

# FIG S5
def make_fig_s5():
    cv1 = pd.read_csv(os.path.join(REV_DIR, "R12_03_CV1_24traits_DP5_N96_and_Panel90.csv"))
    cv1_96 = cv1[cv1["Cohort"] == "N96_Primary"].reset_index(drop=True)
    gp8 = pd.read_csv(os.path.join(REV_DIR, "R11_04_Genomic_Prediction_DP5_77883STRs.csv"))
    cv00 = gp8[gp8["Scenario"] == "CV00_NewGeno24"].reset_index(drop=True)
    loco = gp8[gp8["Scenario"] == "LeaveOneClusterOut"].reset_index(drop=True)

    fig = plt.figure(figsize=(12.0, 6.0))
    gs = GridSpec(2, 2, width_ratios=[1.28, 1.0], wspace=0.36, hspace=0.62)

    ax1 = fig.add_subplot(gs[:, 0])
    y = np.arange(len(cv1_96))[::-1]
    h = 0.38
    ax1.barh(y + h/2, cv1_96["r_SNP"],     height=h, color=C_SAGE, edgecolor=C_DARK, lw=0.42, label="SNP GBLUP (639,796 SNPs)")
    ax1.barh(y - h/2, cv1_96["r_STR_DP5"], height=h, color=C_PRIM, edgecolor=C_DARK, lw=0.42, label=r"STR GBLUP (77,883 $\mathrm{DP}\geq 5$ STRs)")
    ax1.set_yticks(y); ax1.set_yticklabels([fmt_trait(t) for t in cv1_96["Trait"].values], fontsize=7.8)
    ax1.set_xlim(0, 0.85)
    ax1.set_xlabel(r"Prediction accuracy ($r$)")
    top_legend(ax1, ncol=1, y=1.015)
    panel_label(ax1, "A", x=-0.29, y=1.11)

    ax2 = fig.add_subplot(gs[0, 1])
    x8 = np.arange(len(cv00))
    w = 0.38
    ax2.bar(x8 - w/2, cv00["r_SNP"],     width=w, color=C_SAGE, edgecolor=C_DARK, lw=0.48, label="SNP (639.8k)")
    ax2.bar(x8 + w/2, cv00["r_STR_DP5"], width=w, color=C_PRIM, edgecolor=C_DARK, lw=0.48, label=r"STR ($\mathrm{DP}\geq 5$, 77.9k)")
    ax2.set_xticks(x8); ax2.set_xticklabels([fmt_trait(t) for t in cv00["Trait"].values], rotation=28, ha="right", fontsize=8.0)
    ax2.set_ylim(0, 0.82)
    ax2.set_ylabel(r"Accuracy ($r$)")
    top_legend(ax2, ncol=2, y=1.03)
    panel_label(ax2, "B", x=-0.17, y=1.22)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.bar(x8 - w/2, loco["r_SNP"],     width=w, color=C_SAGE,  edgecolor=C_DARK, lw=0.48, label="SNP (639.8k)")
    ax3.bar(x8 + w/2, loco["r_STR_DP5"], width=w, color=C_TERRA, edgecolor=C_DARK, lw=0.48, label=r"STR ($\mathrm{DP}\geq 5$, 77.9k)")
    ax3.set_xticks(x8); ax3.set_xticklabels([fmt_trait(t) for t in loco["Trait"].values], rotation=28, ha="right", fontsize=8.0)
    ax3.set_ylim(0, 0.42)
    ax3.set_ylabel(r"Accuracy ($r$)")
    top_legend(ax3, ncol=2, y=1.03)
    panel_label(ax3, "C", x=-0.17, y=1.22)

    save_fig(fig, "FigS5_Absolute_Genomic_Prediction_Accuracy_24Traits")

if __name__ == "__main__":
    make_fig_s1()
    make_fig_s2()
    make_fig_s3()
    make_fig_s4()
    make_fig_s5()
    print(f"\n=== ALL 5 SUPPLEMENTARY FIGURES REGENERATED IN {OUT_DIR}/ ===", flush=True)
