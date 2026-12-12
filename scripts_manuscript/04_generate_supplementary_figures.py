#!/usr/bin/env python3
"""
Phase 7 — Supplementary Figures (Fig S1 to Fig S5) for GigaScience
All data loaded directly from locked project outputs.
Saves 300-DPI PNG and editable vector PDF to results/07_phase7_figures/supplementary/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

OUT_DIR = "results/07_phase7_figures/supplementary"
REV_DIR = "results/06b_revisions"
GP_DIR  = "results/05_phase5_gp"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.labelsize": 8.5, "xtick.labelsize": 7.6, "ytick.labelsize": 7.6,
    "legend.fontsize": 7.3, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
})

C_BLUE, C_VERM, C_GREEN, C_ORANGE, C_PURPLE, C_SKY, C_GREY, C_LGREY, C_DARK = (
    "#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#666666", "#DCDCDC", "#222222"
)
CORE_8 = ["C16_0", "C16_1", "C18_0", "C18_1", "C18_2", "SFA", "MUFA", "lnOL"]
TRAITS_24 = [t for c in CORE_8 for t in (c, f"{c}_DAF150", f"{c}_DAF180")]

def save_fig(fig, stem):
    pdf_p = os.path.join(OUT_DIR, f"{stem}.pdf")
    png_p = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(pdf_p, format="pdf")
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    print(f"  [SAVED] {pdf_p} & {png_p}", flush=True)

def panel_label(ax, letter, x=-0.14, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold",
            va="top", ha="left", color=C_DARK)

# ==================================================================
# FIG S1: Population Structure (PCA, K=4 + Ref Cultivars) & STR Depth
# ==================================================================
def make_fig_s1():
    print("\n=== Generating Fig S1: PCA Structure & Sequencing Depth ===", flush=True)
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

    fig = plt.figure(figsize=(10.8, 3.9))
    gs = GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.30)

    # Panel A: PCA colored by K=4 cluster + 6 external reference cultivars
    ax1 = fig.add_subplot(gs[0])
    cl_colors = {1: C_BLUE, 2: C_VERM, 3: C_GREEN, 4: C_ORANGE}
    for k in [1, 2, 3, 4]:
        m = np.array([s in cl_df.index and int(cl_df.loc[s, "Cluster_K4"]) == k for s in samples_96])
        ax1.scatter(pc1[m], pc2[m], s=42, color=cl_colors[k], edgecolor="white", lw=0.5,
                    alpha=0.9, label=f"Panel90 Cluster {k} (n={m.sum()})")
    m_ref = np.array([s not in cl_df.index for s in samples_96])
    ax1.scatter(pc1[m_ref], pc2[m_ref], s=75, color=C_DARK, marker="*", edgecolor="white", lw=0.4,
                zorder=6, label=f"Reference cultivars (n={m_ref.sum()})")
    ax1.axhline(0, ls=":", lw=0.7, color=C_LGREY)
    ax1.axvline(0, ls=":", lw=0.7, color=C_LGREY)
    ax1.set_xlabel(f"PC1 ({var_pct[0]:.1f}% variance)")
    ax1.set_ylabel(f"PC2 ({var_pct[1]:.1f}% variance)")
    ax1.set_title("Genetic Structure of N = 96 Olive Accessions (K_SNP)")
    ax1.legend(frameon=False, loc="best", fontsize=7.0)
    panel_label(ax1, "A")

    # Panel B: Mean STR Sequencing Depth Distribution (Panel90 vs Reference)
    ax2 = fig.add_subplot(gs[1])
    dp_p90 = dp_df.loc[~m_ref, "Mean_STR_DP"].values
    dp_ref = dp_df.loc[m_ref, "Mean_STR_DP"].values
    bins = np.linspace(0, max(dp_df["Mean_STR_DP"].max() + 1, 20), 22)
    ax2.hist(dp_p90, bins=bins, color=C_SKY, edgecolor=C_DARK, lw=0.5, alpha=0.85,
             label=f"Panel90 (median={np.median(dp_p90):.1f}×)")
    ax2.hist(dp_ref, bins=bins, color=C_VERM, edgecolor=C_DARK, lw=0.5, alpha=0.85,
             label=f"Ref. cultivars (median={np.median(dp_ref):.1f}×)")
    ax2.axvline(5.0, ls="--", lw=1.2, color=C_BLUE, label="Primary QC threshold (DP≥5)")
    ax2.axvline(8.0, ls=":",  lw=1.2, color=C_VERM, label="Strict depth audit (DP≥8)")
    ax2.set_xlabel("Sample Mean STR Read Depth (×)")
    ax2.set_ylabel("Number of Accessions")
    ax2.set_title("Per-Sample Mean STR Sequencing Depth")
    ax2.legend(frameon=False, loc="upper right", fontsize=7.0)
    panel_label(ax2, "B")

    save_fig(fig, "FigS1_Population_Structure_and_STR_Depth")

# ==================================================================
# FIG S2: 24-Trait Phenotypic Correlation Heatmap & Eigenvalue Scree (M_eff)
# ==================================================================
def make_fig_s2():
    print("\n=== Generating Fig S2: 24-Trait Correlation & M_eff Scree ===", flush=True)
    ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
    R = ph96[TRAITS_24].corr().values
    eig = np.linalg.eigvalsh(R)[::-1]
    eig = np.maximum(eig, 0.0)
    cum_var = 100.0 * np.cumsum(eig) / eig.sum()

    fig = plt.figure(figsize=(11.6, 4.9))
    gs = GridSpec(1, 2, width_ratios=[1.35, 1.0], wspace=0.30)

    # Panel A: 24x24 Correlation Heatmap
    ax1 = fig.add_subplot(gs[0])
    im = ax1.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    ax1.set_xticks(np.arange(24)); ax1.set_yticks(np.arange(24))
    ax1.set_xticklabels(TRAITS_24, rotation=90, fontsize=6.4)
    ax1.set_yticklabels(TRAITS_24, fontsize=6.4)
    # Draw subtle 3x3 block separators for each of the 8 core traits
    for b in range(3, 24, 3):
        ax1.axhline(b - 0.5, color="white", lw=0.8)
        ax1.axvline(b - 0.5, color="white", lw=0.8)
    cb = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cb.set_label("Pearson r", fontsize=7.8)
    ax1.set_title("Pairwise Phenotypic Correlation Across 24 Traits (N ≤ 96)")
    panel_label(ax1, "A", x=-0.22)

    # Panel B: Eigenvalue Scree Plot + M_eff Summary
    ax2 = fig.add_subplot(gs[1])
    xs = np.arange(1, 25)
    ax2.bar(xs, eig, color=C_BLUE, edgecolor=C_DARK, lw=0.45, alpha=0.85, label="Eigenvalue (λ)")
    ax2.axhline(1.0, ls="--", lw=0.9, color=C_VERM, label="λ = 1 threshold")
    ax2.set_xlabel("Principal Component Index (24 Traits)")
    ax2.set_ylabel("Correlation Matrix Eigenvalue (λ)", color=C_BLUE)
    ax2.set_xlim(0.2, 24.8)
    ax2.set_title("Trait Redundancy & Effective Tests (M_eff)")

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.plot(xs, cum_var, color=C_ORANGE, marker="o", ms=3.2, lw=1.4, label="Cumulative variance (%)")
    ax2b.set_ylabel("Cumulative Variance Explained (%)", color=C_ORANGE)
    ax2b.set_ylim(0, 105)

    ax2.text(0.32, 0.55,
             "Multiple-Testing Burden:\n• Nominal traits: 24\n• Li–Ji M_eff = 6.06\n• Nyholt M_eff = 15.09\n• First 6 PCs explain\n  " + f"{cum_var[5]:.1f}% of variance",
             transform=ax2.transAxes, fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.38", fc="#FAFAFA", ec=C_GREY))
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2b.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, frameon=False, loc="center right", bbox_to_anchor=(0.98, 0.28), fontsize=7.0)
    panel_label(ax2, "B")

    save_fig(fig, "FigS2_24Trait_Correlation_and_Meff_Scree")

# ==================================================================
# FIG S3: Per-Call Depth Sensitivity Trajectories (DP>=5 -> DP>=8 -> DP>=10)
# ==================================================================
def make_fig_s3():
    print("\n=== Generating Fig S3: Depth Attenuation Trajectories ===", flush=True)
    u5 = pd.read_csv(os.path.join(REV_DIR, "R9_03_Uniform_Audit_DP5_Hits.csv"))
    u9 = u5.sort_values("P_96").groupby("LocusID", as_index=False).first().sort_values("P_96")
    t_hits = pd.read_csv(os.path.join(REV_DIR, "R10_03_Targeted_Hits_FDR05_DP5.csv"))
    t3_pairs = [
        ("C16_0_DAF180", "19:16089527",               "KAS (19:16089527)"),
        ("C16_1_DAF150", "CACTIH010007609.1:155431",  "ACCase (7609.1:155431)"),
        ("C18_2_DAF150", "21:12157293",               "DGAT1 (21:12157293)"),
    ]

    fig = plt.figure(figsize=(11.2, 4.1))
    gs = GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.30)

    # Panel A: 9 GW DP>=5 Loci trajectories
    ax1 = fig.add_subplot(gs[0])
    x = np.array([0, 1, 2])
    surv_set = {"CACTIH010007321.1:21599", "5:5911015", "3:31314311"}
    surv_cols = {"CACTIH010007321.1:21599": C_BLUE, "5:5911015": C_GREEN, "3:31314311": C_VERM}
    for _, r in u9.iterrows():
        lid = r["LocusID"]
        vals = [-np.log10(max(float(r[c]), 1e-12)) if pd.notna(r[c]) else np.nan for c in ("P_96", "P_DP8", "P_DP10")]
        if lid in surv_set:
            ax1.plot(x, vals, marker="o", ms=5.5, lw=2.0, color=surv_cols[lid], zorder=5,
                     label=f"{lid} ({r['Trait']}, P={int(r['PERIOD'])})")
        else:
            ax1.plot(x, vals, marker="x", ms=4.5, lw=1.0, ls="--", color=C_GREY, alpha=0.6, zorder=2)
    # Dummy legend for excluded
    ax1.plot([], [], marker="x", ls="--", color=C_GREY, lw=1.0, label="6 excluded / trans-tagged / C<5 loci")
    ax1.axhline(4.0, ls=":", lw=1.1, color=C_DARK, label="Depth robustness rule (P = 1×10⁻⁴)")
    ax1.set_xticks(x); ax1.set_xticklabels(["Primary\nDP ≥ 5", "Strict\nDP ≥ 8", "Stringent\nDP ≥ 10"])
    ax1.set_ylabel("Association Strength  −log₁₀(P)")
    ax1.set_title("Genome-Wide DP≥5 Discovery Loci (n = 9)")
    ax1.set_ylim(0, 9.2)
    ax1.legend(frameon=False, loc="upper right", fontsize=6.8)
    panel_label(ax1, "A")

    # Panel B: 3 Targeted Lipid Pathway Candidate Regions
    ax2 = fig.add_subplot(gs[1])
    t_cols = [C_BLUE, C_VERM, C_ORANGE]
    for (tr, lid, lbl), col in zip(t3_pairs, t_cols):
        r = t_hits[(t_hits["Trait"] == tr) & (t_hits["LocusID"] == lid)].iloc[0]
        vals = [-np.log10(max(float(r[c]), 1e-12)) for c in ("P_96", "P_DP8", "P_DP10")]
        cs = [int(r["Carriers_96"]), int(r["C_DP8"]), int(r["C_DP10"])]
        ax2.plot(x, vals, marker="o", ms=6.0, lw=2.0, color=col, label=f"{lbl} (C={cs[0]}→{cs[1]}→{cs[2]})")
        for xi, yi, ci in zip(x, vals, cs):
            ax2.text(xi, yi + 0.20, f"C={ci}", ha="center", va="bottom", fontsize=6.8, color=col, fontweight="bold")
    ax2.axhline(4.0, ls=":", lw=1.1, color=C_DARK, label="Depth robustness rule (P = 1×10⁻⁴)")
    ax2.set_xticks(x); ax2.set_xticklabels(["Primary\nDP ≥ 5", "Strict\nDP ≥ 8", "Stringent\nDP ≥ 10"])
    ax2.set_ylabel("Association Strength  −log₁₀(P)")
    ax2.set_title("Targeted Lipid Pathway Candidate Regions (n = 3)")
    ax2.set_ylim(0, 7.6)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.8)
    panel_label(ax2, "B")

    save_fig(fig, "FigS3_Depth_Sensitivity_Trajectories")

# ==================================================================
# FIG S4: 6-Tissue Expression Heatmap (Farga OE9) & Mari vs Shengeh
# ==================================================================
def make_fig_s4():
    print("\n=== Generating Fig S4: Candidate Gene Expression Atlas ===", flush=True)
    tpm6 = pd.read_csv(os.path.join(REV_DIR, "R6_01_Farga_OE9_6Tissue_Exonic_TPM.csv.gz")).set_index("Gene_ID")
    ms   = pd.read_csv(os.path.join(REV_DIR, "R6_02_Mari_vs_Shengeh_Exonic_TPM.csv.gz")).set_index("Gene_ID")
    tissues = ["Fruit", "Flower", "Leaf", "Stem", "Meristem", "Root"]

    genes = [
        ("OE9A120045", "KAS [Targeted STR+SNP]"),
        ("OE9A046773", "ACCase/BCCP [Targeted STR]"),
        ("OE9A119597", "DGAT1 [Targeted STR]"),
        ("OE9A114340", "ENR [Targeted SNP #1]"),
        ("OE9A089828", "FAD2-a [Targeted SNP]"),
        ("OE9A048475", "FAD2-b [Targeted SNP]"),
        ("OE9A096590", "Oleosin [Targeted SNP]"),
        ("OE9A042181", "Ca/H exch. [GW 5:5911015]"),
        ("OE9A024060", "F-box [GW 3:31314311]"),
    ]
    gids = [g[0] for g in genes if g[0] in tpm6.index]
    glbls = [g[1] for g in genes if g[0] in tpm6.index]

    mat = np.log2(tpm6.loc[gids, tissues].values.astype(float) + 1.0)
    raw_mat = tpm6.loc[gids, tissues].values.astype(float)

    fig = plt.figure(figsize=(11.2, 4.4))
    gs = GridSpec(1, 2, width_ratios=[1.45, 1.0], wspace=0.28)

    # Panel A: 6-Tissue Heatmap
    ax1 = fig.add_subplot(gs[0])
    im = ax1.imshow(mat, cmap="YlGnBu", aspect="auto")
    for i in range(len(gids)):
        for j in range(len(tissues)):
            v = raw_mat[i, j]
            txt_c = "white" if mat[i, j] > 0.6 * mat.max() else C_DARK
            ax1.text(j, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center",
                     fontsize=6.9, color=txt_c)
    ax1.set_xticks(np.arange(len(tissues))); ax1.set_xticklabels(tissues, fontsize=8.0)
    ax1.set_yticks(np.arange(len(gids))); ax1.set_yticklabels(glbls, fontsize=7.6)
    cb = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03)
    cb.set_label("log₂(Exonic TPM + 1)", fontsize=7.6)
    ax1.set_title("Farga OE9 6-Tissue Expression Atlas (Numbers = Raw TPM)")
    panel_label(ax1, "A", x=-0.38)

    # Panel B: Mari vs Shengeh Fruit Expression
    ax2 = fig.add_subplot(gs[1])
    y = np.arange(len(gids))[::-1]
    h = 0.36
    m_vals = [float(ms.loc[g, "Mari_TPM"]) if g in ms.index else 0.0 for g in gids]
    s_vals = [float(ms.loc[g, "Shengeh_TPM"]) if g in ms.index else 0.0 for g in gids]
    ax2.barh(y + h/2, np.log2(np.array(m_vals) + 1.0), height=h, color=C_BLUE, edgecolor=C_DARK, lw=0.45, label="Mari (high-oil fruit)")
    ax2.barh(y - h/2, np.log2(np.array(s_vals) + 1.0), height=h, color=C_ORANGE, edgecolor=C_DARK, lw=0.45, label="Shengeh (fruit)")
    ax2.set_yticks(y)
    ax2.set_yticklabels([g.split(" [")[0] for g in glbls[::-1]], fontsize=7.6)
    ax2.set_xlabel("Fruit Expression  log₂(Exonic TPM + 1)")
    ax2.set_title("Iranian Cultivar Fruit Expression (Mari vs. Shengeh)")
    ax2.legend(frameon=False, loc="lower right", fontsize=7.2)
    panel_label(ax2, "B", x=-0.22)

    save_fig(fig, "FigS4_Candidate_Gene_Expression_Atlas")

# ==================================================================
# FIG S5: Absolute Genomic Prediction Accuracy Across All 24 Traits (DP>=5)
# ==================================================================
def make_fig_s5():
    print("\n=== Generating Fig S5: Absolute Prediction Accuracy (24 Traits) ===", flush=True)
    cv1 = pd.read_csv(os.path.join(REV_DIR, "R12_03_CV1_24traits_DP5_N96_and_Panel90.csv"))
    cv1_96 = cv1[cv1["Cohort"] == "N96_Primary"].reset_index(drop=True)
    gp8 = pd.read_csv(os.path.join(REV_DIR, "R11_04_Genomic_Prediction_DP5_77883STRs.csv"))
    cv00 = gp8[gp8["Scenario"] == "CV00_NewGeno24"].reset_index(drop=True)
    loco = gp8[gp8["Scenario"] == "LeaveOneClusterOut"].reset_index(drop=True)

    fig = plt.figure(figsize=(11.8, 5.2))
    gs = GridSpec(2, 2, width_ratios=[1.35, 1.0], wspace=0.30, hspace=0.42)

    # Panel A: All 24 traits CV1 (Primary N<=96)
    ax1 = fig.add_subplot(gs[:, 0])
    y = np.arange(len(cv1_96))[::-1]
    h = 0.38
    ax1.barh(y + h/2, cv1_96["r_SNP"],     height=h, color=C_SKY,  edgecolor=C_DARK, lw=0.4, label="SNP GBLUP (639,796 SNPs)")
    ax1.barh(y - h/2, cv1_96["r_STR_DP5"], height=h, color=C_BLUE, edgecolor=C_DARK, lw=0.4, label="STR GBLUP (77,883 DP≥5 STRs)")
    ax1.set_yticks(y); ax1.set_yticklabels(cv1_96["Trait"].values, fontsize=7.1)
    ax1.set_xlim(0, 0.85)
    ax1.set_xlabel("Prediction Accuracy (Pearson r)")
    ax1.set_title("CV1 (5-Fold × 20, N ≤ 96): All 24 Fatty Acid Traits")
    ax1.legend(frameon=False, loc="lower right", fontsize=7.2)
    panel_label(ax1, "A", x=-0.24, y=1.03)

    # Panel B: CV00 (New Genotypes in 2024)
    ax2 = fig.add_subplot(gs[0, 1])
    x8 = np.arange(len(cv00))
    w = 0.38
    ax2.bar(x8 - w/2, cv00["r_SNP"],     width=w, color=C_SKY,  edgecolor=C_DARK, lw=0.45, label="SNP")
    ax2.bar(x8 + w/2, cv00["r_STR_DP5"], width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.45, label="STR (DP≥5)")
    ax2.set_xticks(x8); ax2.set_xticklabels(cv00["Trait"].values, rotation=25, ha="right", fontsize=7.4)
    ax2.set_ylim(0, 0.82)
    ax2.set_ylabel("Accuracy (r)")
    ax2.set_title("CV00: Predicting Unseen Genotypes in 2024 (N = 87)")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.2)
    panel_label(ax2, "B", x=-0.16, y=1.08)

    # Panel C: Leave-One-Cluster-Out (K=4, Suggestive)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.bar(x8 - w/2, loco["r_SNP"],     width=w, color=C_SKY,  edgecolor=C_DARK, lw=0.45, label="SNP")
    ax3.bar(x8 + w/2, loco["r_STR_DP5"], width=w, color=C_VERM, edgecolor=C_DARK, lw=0.45, label="STR (DP≥5)")
    ax3.set_xticks(x8); ax3.set_xticklabels(loco["Trait"].values, rotation=25, ha="right", fontsize=7.4)
    ax3.set_ylim(0, 0.42)
    ax3.set_ylabel("Accuracy (r)")
    ax3.set_title("Leave-One-Cluster-Out (K = 4, Suggestive)")
    ax3.legend(frameon=False, loc="upper left", fontsize=7.2)
    panel_label(ax3, "C", x=-0.16, y=1.08)

    save_fig(fig, "FigS5_Absolute_Genomic_Prediction_Accuracy_24Traits")

if __name__ == "__main__":
    make_fig_s1()
    make_fig_s2()
    make_fig_s3()
    make_fig_s4()
    make_fig_s5()
    print(f"\n=== ALL 5 SUPPLEMENTARY FIGURES GENERATED IN {OUT_DIR}/ ===", flush=True)
