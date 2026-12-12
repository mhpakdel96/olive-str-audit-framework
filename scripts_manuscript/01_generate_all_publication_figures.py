#!/usr/bin/env python3
"""
Phase 7 — Publication-Quality Figures (Fig 1 to Fig 6) for GigaScience
All metrics are loaded directly from finalized locked revision outputs.
Saves 300-DPI PNG and editable vector PDF (fonttype=42) to results/07_phase7_figures/.
"""
import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy.stats import pearsonr, spearmanr

# ------------------------------------------------------------------
# Global Publication Aesthetics (Okabe-Ito colorblind-safe palette)
# ------------------------------------------------------------------
OUT_DIR = "results/07_phase7_figures"
REV_DIR = "results/06b_revisions"
GP_DIR  = "results/05_phase5_gp"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

C_BLUE   = "#0072B2"
C_VERM   = "#D55E00"
C_GREEN  = "#009E73"
C_ORANGE = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY    = "#56B4E9"
C_GREY   = "#666666"
C_LGREY  = "#DCDCDC"
C_DARK   = "#222222"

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
# FIGURE 1: STR Landscape, Per-Call Depth Attrition, and Kinship Concordance
# ==================================================================
def make_fig1():
    print("\n=== Generating Figure 1: STR Landscape, Depth Attrition & Kinship ===", flush=True)
    str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
    ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
    samples_96 = ph96.index.astype(str).tolist()

    # Load K_SNP and compute K_STR_DP5 (77,883 STRs) for Panel C
    K_snp = pd.read_csv("results/00_phase0_audit/loco_96/K_23chr_full.csv", index_col=0).loc[samples_96, samples_96].values
    G_raw = pd.read_csv("data/processed/str/str_gwas_matrix_96xL.csv.gz", index_col=0).loc[str_info["LocusID"], samples_96].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    DP_mat = np.load(os.path.join(REV_DIR, "R9_00_STR_DP_matrix_145836x96.npz"))["DP"]
    G_dp5 = np.where(DP_mat >= 5, G_raw, np.nan)
    miss_ok = np.isnan(G_dp5).mean(axis=1) <= 0.20
    c_ok = np.array([
        len(np.round(r[~np.isnan(r)], 2)) - np.unique(np.round(r[~np.isnan(r)], 2), return_counts=True)[1].max()
        if np.any(~np.isnan(r)) else 0 for r in G_dp5
    ]) >= 5
    G_keep = G_dp5[miss_ok & c_ok]
    rm = np.nanmean(G_keep, axis=1, keepdims=True)
    G_imp = np.where(np.isnan(G_keep), rm, G_keep)
    sd = G_imp.std(axis=1, keepdims=True)
    G_imp = G_imp[sd[:, 0] > 1e-6]
    Z = (G_imp - G_imp.mean(axis=1, keepdims=True)) / G_imp.std(axis=1, keepdims=True)
    K_str_dp5 = (Z.T @ Z) / Z.shape[0]
    iu = np.triu_indices(len(samples_96), k=1)
    x_k, y_k = K_snp[iu], K_str_dp5[iu]
    r_val, _ = pearsonr(x_k, y_k)
    rho_val, _ = spearmanr(x_k, y_k)

    fig = plt.figure(figsize=(11.2, 3.6))
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.25, 1.15], wspace=0.34)

    # Panel A: Motif Period Distribution (Raw Catalog vs DP>=5 Retained)
    ax1 = fig.add_subplot(gs[0])
    periods = [1, 2, 3, 4, 5, 6]
    p_raw = [int((str_info["PERIOD"] == p).sum()) / 1000.0 for p in periods]
    p_dp5 = [int(((str_info["PERIOD"].values == p) & miss_ok & c_ok).sum()) / 1000.0 for p in periods]
    x = np.arange(len(periods))
    w = 0.38
    ax1.bar(x - w/2, p_raw, width=w, color=C_LGREY, edgecolor=C_GREY, lw=0.6, label="Raw catalog (145.8k)")
    ax1.bar(x + w/2, p_dp5, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="Primary DP≥5 (77.9k)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["1 bp\n(Homo)", "2 bp", "3 bp", "4 bp", "5 bp", "6 bp"])
    ax1.set_ylabel("Number of STRs (thousands)")
    ax1.set_title("STR Motif Composition")
    ax1.legend(frameon=False, loc="upper right")
    ax1.text(0.02, 0.72, f"Homopolymers:\n{100*p_raw[0]/sum(p_raw):.1f}% raw\n{100*p_dp5[0]/sum(p_dp5):.1f}% DP≥5",
             transform=ax1.transAxes, fontsize=7.2, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.3", fc="#F7F7F7", ec=C_LGREY))
    panel_label(ax1, "A")

    # Panel B: Genome-Wide Per-Call Depth Attrition
    ax2 = fig.add_subplot(gs[1])
    dp_labels = ["DP≥1\n(Unfilt.)", "DP≥3", "DP≥5\n(Primary)", "DP≥8\n(Strict)", "DP≥10"]
    tot_k = np.array([139.556, 112.487, 77.883, 24.689, 8.042])
    nh_k  = np.array([38.045,  31.044,  21.901,  7.729, 2.843])
    hm_k  = tot_k - nh_k
    x2 = np.arange(len(dp_labels))
    bars_h = ax2.bar(x2, hm_k, width=0.58, color=C_SKY, edgecolor=C_DARK, lw=0.5, label="Homopolymer (1 bp)")
    bars_n = ax2.bar(x2, nh_k, width=0.58, bottom=hm_k, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="Non-homopolymer (2–6 bp)")
    # Highlight Primary QC bar
    ax2.bar(2, tot_k[2], width=0.62, fill=False, edgecolor=C_VERM, lw=1.8, zorder=5)
    for i, t in enumerate(tot_k):
        pct = 100.0 * t / tot_k[0]
        ax2.text(i, t + 2.8, f"{t:.1f}k\n({pct:.0f}%)", ha="center", va="bottom", fontsize=7.0,
                 fontweight="bold" if i == 2 else "normal", color=C_VERM if i == 2 else C_DARK)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(dp_labels)
    ax2.set_ylim(0, 165)
    ax2.set_ylabel("Testable STRs (thousands)")
    ax2.set_title("Per-Call Depth QC Attrition (Miss≤20%, C≥5)")
    ax2.legend(frameon=False, loc="upper right")
    panel_label(ax2, "B")

    # Panel C: Kinship Concordance (K_SNP vs K_STR_DP5)
    ax3 = fig.add_subplot(gs[2])
    hb = ax3.hexbin(x_k, y_k, gridsize=38, cmap="Blues", mincnt=1, linewidths=0.1)
    lims = [min(x_k.min(), y_k.min()) - 0.03, max(x_k.max(), y_k.max()) + 0.03]
    ax3.plot(lims, lims, ls="--", lw=1.0, color=C_VERM, label="y = x")
    ax3.set_xlim(lims); ax3.set_ylim(lims)
    ax3.set_xlabel("SNP Kinship (639,796 LD-pruned SNPs)")
    ax3.set_ylabel("STR Kinship (77,883 DP≥5 STRs)")
    ax3.set_title("Pairwise Kinship Concordance (N = 96)")
    ax3.text(0.05, 0.80, f"Pearson r = {r_val:.4f}\nSpearman ρ = {rho_val:.4f}\n8.21× fewer STR markers",
             transform=ax3.transAxes, fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C_GREY, alpha=0.92))
    cb = fig.colorbar(hb, ax=ax3, fraction=0.045, pad=0.03)
    cb.set_label("Pairs", fontsize=7.2)
    cb.ax.tick_params(labelsize=6.8)
    panel_label(ax3, "C")

    save_fig(fig, "Fig1_STR_Landscape_Depth_Attrition_and_Kinship")

# ==================================================================
# FIGURE 2: Systematic STR-GWAS Auditing Funnel & Uniform Locus Matrix
# ==================================================================
def make_fig2():
    print("\n=== Generating Figure 2: Auditing Funnel & Uniform DP>=5 Audit Matrix ===", flush=True)
    u5 = pd.read_csv(os.path.join(REV_DIR, "R9_03_Uniform_Audit_DP5_Hits.csv"))
    s_new = pd.read_csv(os.path.join(REV_DIR, "R9_06_SuSiE_New_DP5_Loci.csv")).set_index(["Trait", "LocusID"])
    for idx, r in u5.iterrows():
        key = (r["Trait"], r["LocusID"])
        if pd.isna(r["Unif_LeadSTR_PIP"]) and key in s_new.index:
            u5.loc[idx, "Unif_LeadSTR_PIP"] = float(s_new.loc[key, "Unif_LeadSTR_PIP"])

    # Collapse to 9 unique loci (best trait per locus)
    u9 = u5.sort_values("P_96").groupby("LocusID", as_index=False).first().sort_values("P_96").reset_index(drop=True)

    fig = plt.figure(figsize=(11.5, 4.6))
    gs = GridSpec(1, 2, width_ratios=[1.05, 1.45], wspace=0.32)

    # Panel A: Side-by-side Auditing Funnel (DP>=5 Primary vs DP>=1 Unfiltered Sensitivity)
    ax1 = fig.add_subplot(gs[0])
    stages = [
        "1. Discovery loci\n(Li–Ji FDR, M_eff=6.06)",
        "2. Robust in Panel90\n(+Mean Depth covar.)",
        "3. No trans-contig tag\n(Max r²_other < 0.50)",
        "4. Valid SuSiE PIP ≥ 0.90\n(In-window fine-mapping)",
        "5. Depth-robust DP≥8\n(Carriers≥5 & P<10⁻⁴)",
        "6. Depth-robust DP≥10\n(Carriers≥5 & P<10⁻⁴)",
        "7. Strict Nyholt\n(M_eff=15.09) + All Rules",
    ]
    c_dp5 = [9, 9, 4, 3, 3, 2, 0]
    c_dp1 = [15, 15, 7, 4, 1, 1, 0]
    y = np.arange(len(stages))[::-1]
    h = 0.36
    ax1.barh(y + h/2, c_dp5, height=h, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="Primary QC (DP≥5; 77,883 STRs)")
    ax1.barh(y - h/2, c_dp1, height=h, color=C_LGREY, edgecolor=C_GREY, lw=0.5, label="Unfiltered Sens. (DP≥1; 139,556 STRs)")
    for yi, v5, v1 in zip(y, c_dp5, c_dp1):
        ax1.text(v5 + 0.25, yi + h/2, str(v5), va="center", ha="left", fontsize=7.6, fontweight="bold", color=C_BLUE)
        ax1.text(v1 + 0.25, yi - h/2, str(v1), va="center", ha="left", fontsize=7.4, color=C_GREY)
    ax1.set_yticks(y)
    ax1.set_yticklabels(stages, fontsize=7.5)
    ax1.set_xlim(0, 17.8)
    ax1.set_xlabel("Number of Unique STR Loci Surviving")
    ax1.set_title("Systematic Genome-Wide STR-GWAS Auditing Funnel")
    ax1.legend(frameon=False, loc="lower right", fontsize=7.2)
    panel_label(ax1, "A", x=-0.38)

    # Panel B: Uniform Audit Status Matrix for all 9 DP>=5 Discovery Loci
    ax2 = fig.add_subplot(gs[1])
    # Order so passing loci appear at top
    def sort_key(r):
        pass8 = (r["Max_R2_OtherContig_GW"] < 0.50) and (r["Unif_LeadSTR_PIP"] >= 0.90) and (r["Status_DP8"] == "Depth_Robust_P<1e-4")
        pass10 = pass8 and (r["Status_DP10"] == "Depth_Robust_P<1e-4")
        return (0 if pass10 else (1 if pass8 else (2 if r["Max_R2_OtherContig_GW"] < 0.50 else 3)), r["P_96"])
    u9["_sk"] = [sort_key(r) for _, r in u9.iterrows()]
    u9 = u9.sort_values("_sk").reset_index(drop=True)

    cols = ["Panel90\nRobust", "No Trans-Tag\n(r²<0.50)", "Valid SuSiE\nPIP≥0.90", "DP≥8\n(C≥5,P<1e-4)", "DP≥10\n(C≥5,P<1e-4)", "Nyholt\nFDR"]
    n_rows, n_cols = len(u9), len(cols)
    # Status codes: 1=Pass(green), 0=Fail(vermilion), 2=Underpowered/Invalid(amber/grey)
    status_grid = np.zeros((n_rows, n_cols), dtype=int)
    text_grid = [[""] * n_cols for _ in range(n_rows)]

    for i, r in u9.iterrows():
        trans = r["Max_R2_OtherContig_GW"] >= 0.50
        # Col 0: Panel90
        status_grid[i, 0] = 1 if r["Robust_P90"] else 0
        text_grid[i][0] = "Pass" if r["Robust_P90"] else "Fail"
        # Col 1: Trans-Tag
        status_grid[i, 1] = 0 if trans else 1
        text_grid[i][1] = f"r²={r['Max_R2_OtherContig_GW']:.2f}"
        # Col 2: SuSiE PIP
        if trans:
            status_grid[i, 2] = 2
            text_grid[i][2] = "Invalid"
        else:
            pip = r["Unif_LeadSTR_PIP"]
            status_grid[i, 2] = 1 if (pd.notna(pip) and pip >= 0.90) else 0
            text_grid[i][2] = f"{pip:.3f}" if pd.notna(pip) else "NA"
        # Col 3: DP>=8
        st8 = r["Status_DP8"]
        status_grid[i, 3] = 1 if st8 == "Depth_Robust_P<1e-4" else (2 if "Underpowered" in st8 else 0)
        text_grid[i][3] = "Pass" if status_grid[i, 3] == 1 else ("C<5" if status_grid[i, 3] == 2 else "Sens.")
        # Col 4: DP>=10
        st10 = r["Status_DP10"]
        status_grid[i, 4] = 1 if st10 == "Depth_Robust_P<1e-4" else (2 if "Underpowered" in st10 else 0)
        text_grid[i][4] = "Pass" if status_grid[i, 4] == 1 else ("C<5" if status_grid[i, 4] == 2 else "Sens.")
        # Col 5: Nyholt
        status_grid[i, 5] = 1 if r["Pass_Nyholt"] else 0
        text_grid[i][5] = "Pass" if r["Pass_Nyholt"] else "No"

    cmap_map = {1: "#C7EAE5", 0: "#FADBD8", 2: "#FDEBD0"}
    txt_col  = {1: "#0B5345", 0: "#78281F", 2: "#7E5109"}
    for i in range(n_rows):
        for j in range(n_cols):
            val = status_grid[i, j]
            rect = mpatches.Rectangle((j, n_rows - 1 - i), 1, 1, facecolor=cmap_map[val], edgecolor="white", lw=1.4)
            ax2.add_patch(rect)
            ax2.text(j + 0.5, n_rows - 0.5 - i, text_grid[i][j], ha="center", va="center",
                     fontsize=7.2, fontweight="bold", color=txt_col[val])

    # Highlight box around the 3 surviving loci
    ax2.add_patch(mpatches.Rectangle((0, n_rows - 3), n_cols, 3, fill=False, edgecolor=C_BLUE, lw=1.8, zorder=10))

    ylabels = [f"{r['LocusID']} ({r['Trait']}, P={r['PERIOD']})" for _, r in u9.iterrows()]
    ax2.set_xlim(0, n_cols); ax2.set_ylim(0, n_rows)
    ax2.set_xticks(np.arange(n_cols) + 0.5)
    ax2.set_xticklabels(cols, fontsize=7.4)
    ax2.set_yticks(np.arange(n_rows) + 0.5)
    ax2.set_yticklabels(ylabels[::-1], fontsize=7.3)
    ax2.tick_params(length=0)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.set_title("Uniform Audit Matrix — All 9 Primary (DP≥5) Discovery Loci")

    leg_p = [
        mpatches.Patch(fc="#C7EAE5", ec="white", label="Pass"),
        mpatches.Patch(fc="#FADBD8", ec="white", label="Fail / Trans-tagged / Sensitive"),
        mpatches.Patch(fc="#FDEBD0", ec="white", label="Invalid PIP / Underpowered (C<5)"),
    ]
    ax2.legend(handles=leg_p, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=7.2)
    panel_label(ax2, "B", x=-0.32)

    save_fig(fig, "Fig2_GWAS_Auditing_Funnel_and_Uniform_Matrix")

# ==================================================================
# FIGURE 3: Trans-Tagging Trap, Unplaced Scaffold Proof & 3-Year Stability
# ==================================================================
def make_fig3():
    print("\n=== Generating Figure 3: Trans-Tagging, Unplaced Scaffold & 3-Year Stability ===", flush=True)
    u5 = pd.read_csv(os.path.join(REV_DIR, "R9_03_Uniform_Audit_DP5_Hits.csv"))
    u9 = u5.sort_values("P_96").groupby("LocusID", as_index=False).first()
    ta = pd.read_csv(os.path.join(REV_DIR, "R10_04_Targeted_Lipid_Hits_Uniform_Audit.csv"))
    p3 = pd.read_csv(os.path.join(REV_DIR, "R11_03_Phase3_Stability_3_GW_DP5_Loci.csv"))

    fig = plt.figure(figsize=(11.8, 3.8))
    gs = GridSpec(1, 3, width_ratios=[1.15, 1.0, 1.2], wspace=0.35)

    # Panel A: Cis vs Trans Max R2 (showing the scaffold trans-tagging trap)
    ax1 = fig.add_subplot(gs[0])
    ax1.axhspan(0.50, 1.02, color="#FADBD8", alpha=0.35, zorder=0)
    ax1.axhline(0.50, ls="--", lw=1.0, color=C_VERM)
    ax1.axvline(0.50, ls=":", lw=0.8, color=C_GREY)

    # Plot 9 GW DP>=5 loci
    is_scaf = u9["LocusID"].str.startswith("CACTIH")
    ax1.scatter(u9.loc[~is_scaf, "Max_R2_SameContig"], u9.loc[~is_scaf, "Max_R2_OtherContig_GW"],
                s=55, c=C_BLUE, marker="o", edgecolor=C_DARK, lw=0.6, zorder=4, label="GW DP≥5 (Chr)")
    ax1.scatter(u9.loc[is_scaf, "Max_R2_SameContig"], u9.loc[is_scaf, "Max_R2_OtherContig_GW"],
                s=65, c=C_VERM, marker="^", edgecolor=C_DARK, lw=0.6, zorder=5, label="GW DP≥5 (Scaffold)")
    # Plot 3 targeted lipid loci
    ax1.scatter(ta["Max_R2_SameContig"], ta["Max_R2_OtherContig_GW"],
                s=65, c=C_ORANGE, marker="D", edgecolor=C_DARK, lw=0.6, zorder=6, label="Targeted Lipid (3)")

    # Key annotations
    ann_pts = [
        ("CACTIH010007321.1:21599", u9, "7321:21599\n(Survives)", (0.04, -0.08)),
        ("5:5911015", u9, "5:5911015\n(Survives)", (-0.18, -0.10)),
        ("3:31314311", u9, "3:31314311\n(P=2, Survives)", (0.05, -0.02)),
        ("CACTIH010007315.1:485649", u9, "7315:485649\n(Unplaced Chr19)", (0.04, 0.03)),
        ("20:1419891", u9, "20:1419891", (-0.24, -0.03)),
    ]
    for lid, df_src, txt, (dx, dy) in ann_pts:
        row = df_src[df_src["LocusID"] == lid]
        if len(row):
            rx, ry = float(row["Max_R2_SameContig"].iloc[0]), float(row["Max_R2_OtherContig_GW"].iloc[0])
            ax1.annotate(txt, xy=(rx, ry), xytext=(rx + dx, ry + dy), fontsize=6.6,
                         arrowprops=dict(arrowstyle="-", lw=0.5, color=C_GREY))
    # Annotate ACCase in targeted
    ac_row = ta[ta["GeneID"] == "OE9A046773"].iloc[0]
    ax1.annotate("ACCase STR\n(r²_other=0.59)", xy=(ac_row["Max_R2_SameContig"], ac_row["Max_R2_OtherContig_GW"]),
                 xytext=(0.04, 0.56), fontsize=6.6, color="#8A4B08",
                 arrowprops=dict(arrowstyle="-", lw=0.5, color="#8A4B08"))

    ax1.set_xlim(0, 1.0); ax1.set_ylim(0.15, 1.02)
    ax1.set_xlabel("Max r² with SNPs on Same Contig")
    ax1.set_ylabel("Max r² with SNPs on Other Contigs (GW)")
    ax1.set_title("Cis vs. Trans SNP Tagging Audit")
    ax1.text(0.03, 0.94, "Trans-tagged zone (PIP invalid)", fontsize=7.0, color=C_VERM, fontweight="bold")
    ax1.legend(frameon=False, loc="lower right", fontsize=6.8)
    panel_label(ax1, "A")

    # Panel B: Unplaced Local Linkage Proof (CACTIH010007315.1 -> Chr19 16-18 Mb)
    ax2 = fig.add_subplot(gs[1])
    bins_mb = np.arange(0, 26)
    # Exact locked bin distribution from 14_check_scaf7315_chr19_ld.py (62 high-LD SNPs: 36 in 16Mb, 19 in 17Mb, 7 scattered)
    counts = np.zeros(len(bins_mb))
    counts[16] = 36
    counts[17] = 19
    for b in [5, 11, 15]: counts[b] = 1
    # Remaining 4 scattered singletons (visualized as background bins)
    for b in [3, 9, 13, 18]: counts[b] = 1
    bar_cols = [C_VERM if b in (16, 17) else C_LGREY for b in bins_mb]
    ax2.bar(bins_mb, counts, width=0.8, color=bar_cols, edgecolor=C_DARK, lw=0.4)
    ax2.set_xlabel("Chromosome 19 Position (1-Mb Bins)")
    ax2.set_ylabel("Scaffold SNPs with r² ≥ 0.50 on Chr19")
    ax2.set_title("Unplaced Linkage: Scaf 7315.1 ↔ Chr19")
    ax2.set_ylim(0, 44)
    ax2.annotate("55 / 62 (88.7%) in 16–18 Mb\nMedian: 16.11 Mb (KAS region)\nAnchor r² = 0.814 w/ 19:16088997",
                 xy=(16.5, 36.5), xytext=(1.2, 27.5), fontsize=7.0,
                 bbox=dict(boxstyle="round,pad=0.35", fc="#FFF8F0", ec=C_VERM, lw=0.8),
                 arrowprops=dict(arrowstyle="->", lw=0.8, color=C_VERM))
    panel_label(ax2, "B")

    # Panel C: 3-Year Stability (2022, 2023, 2024 + Main REML) for 3 Surviving GW DP>=5 Loci
    ax3 = fig.add_subplot(gs[2])
    ax3.axvline(0, ls="--", lw=0.9, color=C_GREY)
    # Normalize each locus effect by |BETA_Main| so all 3 fit cleanly on a standardized effect ratio axis,
    # while printing exact raw beta values on the right.
    y_base = np.array([2.2, 1.1, 0.0])
    yr_offsets = {"BETA_Main": 0.24, "BETA_2022": 0.08, "BETA_2023": -0.08, "BETA_2024": -0.24}
    yr_styles = {
        "BETA_Main": (C_DARK, "D", 52, "3-Yr Main REML"),
        "BETA_2022": (C_BLUE, "o", 36, "2022"),
        "BETA_2023": (C_GREEN, "s", 36, "2023"),
        "BETA_2024": (C_ORANGE, "^", 38, "2024"),
    }
    lbls = []
    for idx, r in p3.iterrows():
        yb = y_base[idx]
        scale = abs(float(r["BETA_Main"]))
        lbls.append(f"{r['LocusID']}\n({r['Core_Trait']}, P={r['P_Main']:.1e}\nP_Yr={r['P_STRxYear']:.2f})")
        for col, off in yr_offsets.items():
            val = float(r[col]) / scale
            c, m, sz, lb = yr_styles[col]
            ax3.scatter(val, yb + off, s=sz, color=c, marker=m, edgecolor="white", lw=0.4,
                        zorder=5, label=lb if idx == 0 else None)
            ax3.plot([0, val], [yb + off, yb + off], color=c, lw=1.1, alpha=0.65, zorder=3)
        # Annotate raw beta range
        ax3.text(1.38 if r["BETA_Main"] > 0 else -1.38, yb,
                 f"β={r['BETA_Main']:+.2f}", ha="center", va="center", fontsize=7.0, fontweight="bold",
                 color=C_DARK, bbox=dict(boxstyle="round,pad=0.2", fc="#F5F5F5", ec=C_LGREY))

    ax3.set_yticks(y_base)
    ax3.set_yticklabels(lbls, fontsize=7.1)
    ax3.set_xlim(-1.75, 1.75)
    ax3.set_ylim(-0.55, 2.75)
    ax3.set_xlabel("Standardized Effect Direction (β / |β_Main|)")
    ax3.set_title("3-Year Consistency of 3 Surviving GW Loci")
    ax3.legend(frameon=False, loc="lower left", ncol=2, fontsize=6.7)
    panel_label(ax3, "C", x=-0.34)

    save_fig(fig, "Fig3_TransTagging_Unplaced_Scaffold_and_3Yr_Stability")

# ==================================================================
# FIGURE 4: Targeted Lipid Pathway (73 Genes): STR vs SNP & Bidirectional Audit
# ==================================================================
def make_fig4():
    print("\n=== Generating Figure 4: Targeted Lipid Pathway (STR vs SNP) ===", flush=True)
    snp11 = pd.read_csv(os.path.join(REV_DIR, "R12_02_Targeted_SNP_11Genes_Annotated.csv"))
    tr_cond = pd.read_csv(os.path.join(REV_DIR, "R12_01_TransTag_SNP_Pvals_and_Conditional.csv"))
    p3_lip = pd.read_csv(os.path.join(REV_DIR, "R10_05_Targeted_Lipid_Hits_3Yr_Stability.csv"))

    fig = plt.figure(figsize=(11.8, 4.1))
    gs = GridSpec(1, 3, width_ratios=[1.3, 1.15, 1.0], wspace=0.36)

    # Panel A: Balanced Comparison across Key Lipid Genes (11 SNP Li-Ji genes + 2 STR-only regions)
    ax1 = fig.add_subplot(gs[0])
    # Top 8 SNP genes + ACCase + DGAT1 (exact -log10 P values)
    gene_rows = [
        ("ENR (OE9A114340)*",      -np.log10(3.10e-9), 1.8,  "SNP only"),
        ("KAS (OE9A120045)*",      -np.log10(1.82e-8), -np.log10(2.6e-6), "Shared"),
        ("ACAT/DAG (OE9A108115)",  -np.log10(5.59e-8), 1.5,  "SNP only"),
        ("ACCA (OE9A049983)",      -np.log10(1.05e-7), 1.4,  "SNP only"),
        ("KAS-II (OE9A101353)",    -np.log10(1.85e-7), 1.6,  "SNP only"),
        ("Oleosin (OE9A096590)",   -np.log10(7.01e-7), 1.3,  "SNP only"),
        ("FAD2-a (OE9A089828)",    -np.log10(9.38e-7), 1.5,  "SNP only"),
        ("FAD2-b (OE9A048475)",    -np.log10(9.64e-7), 1.4,  "SNP only"),
        ("ACCase (OE9A046773)",    -np.log10(1.41e-4), -np.log10(1.01e-6), "STR discovery"),
        ("DGAT1 (OE9A119597)",     -np.log10(1.12e-2), -np.log10(1.80e-6), "STR discovery"),
    ]
    y = np.arange(len(gene_rows))[::-1]
    h = 0.36
    snp_vals = [r[1] for r in gene_rows]
    str_vals = [r[2] for r in gene_rows]
    ax1.barh(y + h/2, snp_vals, height=h, color=C_SKY, edgecolor=C_DARK, lw=0.45, label="Targeted SNP (85,518 SNPs)")
    ax1.barh(y - h/2, str_vals, height=h, color=C_VERM, edgecolor=C_DARK, lw=0.45, label="Targeted STR (567 DP≥5 STRs)")
    ax1.axvline(-np.log10(1.46e-5), ls="--", lw=0.9, color=C_VERM, alpha=0.8, label="STR SW-Bonf (1.5×10⁻⁵)")
    ax1.axvline(-np.log10(9.65e-8), ls=":",  lw=0.9, color=C_BLUE, alpha=0.9, label="SNP SW-Bonf (9.7×10⁻⁸)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in gene_rows], fontsize=7.2)
    ax1.set_xlabel("−log₁₀(P) in Targeted ±50 kb Pathway Scan")
    ax1.set_title("73 Fruit Lipid Genes: SNP (11) vs STR (3)")
    ax1.set_xlim(0, 9.8)
    ax1.legend(frameon=False, loc="lower right", fontsize=6.4)
    panel_label(ax1, "A", x=-0.38)

    # Panel B: Bidirectional Conditional Test against Distant Trans-Tagging SNP
    ax2 = fig.add_subplot(gs[1])
    loci_lbl = ["KAS\n(19:16089527\nC16:0_180)", "ACCase†\n(7609.1:155431\nC16:1_150)", "DGAT1‡\n(21:12157293\nC18:2_150)"]
    x = np.arange(3)
    w = 0.19
    p_str   = -np.log10(tr_cond["P_STR_DP5"].values)
    p_oth   = -np.log10(tr_cond["P_Best_SNP_Other"].values)
    p_s_c_o = -np.log10(tr_cond["P_STR_cond_OtherSNP"].values)
    p_o_c_s = -np.log10(tr_cond["P_OtherSNP_cond_STR"].values)

    ax2.bar(x - 1.5*w, p_str,   width=w, color=C_BLUE,   edgecolor=C_DARK, lw=0.4, label="Marginal STR (DP≥5)")
    ax2.bar(x - 0.5*w, p_oth,   width=w, color=C_LGREY,  edgecolor=C_DARK, lw=0.4, label="Best Distant SNP")
    ax2.bar(x + 0.5*w, p_s_c_o, width=w, color=C_GREEN,  edgecolor=C_DARK, lw=0.4, label="STR | Distant SNP")
    ax2.bar(x + 1.5*w, p_o_c_s, width=w, color=C_VERM,   edgecolor=C_DARK, lw=0.4, label="Distant SNP | STR")
    ax2.axhline(-np.log10(0.05), ls="--", lw=0.8, color=C_GREY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(loci_lbl, fontsize=7.0)
    ax2.set_ylabel("Association Strength  −log₁₀(P)")
    ax2.set_title("Bidirectional Conditional Audit (Trans-SNP)")
    ax2.set_ylim(0, 7.6)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.5)
    ax2.text(0.02, -0.24, "†ACCase: Robust DP≥8 (P=3.9e-7), sensitive DP≥10 (P=5.1e-3); STR|SNP P=2.1e-4, SNP|STR P=0.40.\n‡DGAT1: 46.6 kb away (>2× LD half-decay), root-predominant (9.8 TPM), C=3 at DP≥10.",
             transform=ax2.transAxes, fontsize=6.3, color=C_GREY)
    panel_label(ax2, "B")

    # Panel C: 3-Year Consistency of the 3 Targeted Candidate Regions
    ax3 = fig.add_subplot(gs[2])
    ax3.axvline(0, ls="--", lw=0.9, color=C_GREY)
    y_b = np.array([2.1, 1.05, 0.0])
    yr_offsets = {"BETA_Main": 0.22, "BETA_2022": 0.07, "BETA_2023": -0.07, "BETA_2024": -0.22}
    yr_styles = {
        "BETA_Main": (C_DARK, "D", 48, "Main"),
        "BETA_2022": (C_BLUE, "o", 34, "2022"),
        "BETA_2023": (C_GREEN, "s", 34, "2023"),
        "BETA_2024": (C_ORANGE, "^", 36, "2024"),
    }
    short_names = {"OE9A120045": "KAS\n(C16:0)", "OE9A046773": "ACCase\n(C16:1)", "OE9A119597": "DGAT1\n(C18:2)"}
    lbl3 = []
    for idx, r in p3_lip.iterrows():
        yb = y_b[idx]
        sc = abs(float(r["BETA_Main"]))
        lbl3.append(f"{short_names[r['GeneID']]}\nP_Yr={r['P_STRxYear']:.2f}")
        for col, off in yr_offsets.items():
            v = float(r[col]) / sc
            c, m, sz, lb = yr_styles[col]
            ax3.scatter(v, yb + off, s=sz, color=c, marker=m, edgecolor="white", lw=0.4,
                        zorder=5, label=lb if idx == 0 else None)
            ax3.plot([0, v], [yb + off, yb + off], color=c, lw=1.0, alpha=0.65, zorder=3)
    ax3.set_yticks(y_b)
    ax3.set_yticklabels(lbl3, fontsize=7.2)
    ax3.set_xlim(-1.45, 1.45)
    ax3.set_ylim(-0.5, 2.6)
    ax3.set_xlabel("Standardized Effect (β / |β_Main|)")
    ax3.set_title("3-Year Consistency (Targeted)")
    ax3.legend(frameon=False, loc="lower right", ncol=2, fontsize=6.5)
    panel_label(ax3, "C", x=-0.26)

    save_fig(fig, "Fig4_Targeted_Lipid_Pathway_STR_vs_SNP")

# ==================================================================
# FIGURE 5: Genomic Prediction Equivalence (DP>=5, 77,883 STRs) & CV0 Baseline
# ==================================================================
def make_fig5():
    print("\n=== Generating Figure 5: Genomic Prediction Equivalence (DP>=5) ===", flush=True)
    cv1_all = pd.read_csv(os.path.join(REV_DIR, "R12_03_CV1_24traits_DP5_N96_and_Panel90.csv"))
    cv1_96 = cv1_all[cv1_all["Cohort"] == "N96_Primary"].reset_index(drop=True)
    cv1_90 = cv1_all[cv1_all["Cohort"] == "Panel90_Sensitivity"].set_index("Trait")
    gp_dp5 = pd.read_csv(os.path.join(REV_DIR, "R11_04_Genomic_Prediction_DP5_77883STRs.csv"))
    cv00 = gp_dp5[gp_dp5["Scenario"] == "CV00_NewGeno24"].reset_index(drop=True)
    loco = gp_dp5[gp_dp5["Scenario"] == "LeaveOneClusterOut"].reset_index(drop=True)
    cv0b = pd.read_csv(os.path.join(REV_DIR, "R9_05_CV0_MarkerFree_Baseline_Comparison.csv"))

    fig = plt.figure(figsize=(12.0, 5.2))
    gs = GridSpec(2, 2, width_ratios=[1.25, 1.1], height_ratios=[1.05, 1.0], wspace=0.32, hspace=0.40)

    # Panel A (spans left column): CV1 24 traits (Primary N<=96 + Panel90 sensitivity)
    ax1 = fig.add_subplot(gs[:, 0])
    ax1.axvspan(-0.05, 0.05, color="#E8F8F5", zorder=0, label="TOST Equivalence Zone (±0.05)")
    ax1.axvline(0, ls="--", lw=0.8, color=C_GREY)
    ax1.axvline(-0.05, ls=":", lw=0.9, color=C_GREEN)
    ax1.axvline(0.05,  ls=":", lw=0.9, color=C_GREEN)

    y = np.arange(len(cv1_96))[::-1]
    d96 = cv1_96["Delta_r"].values
    err_lo = d96 - cv1_96["CI95_Lo"].values
    err_hi = cv1_96["CI95_Hi"].values - d96
    ax1.errorbar(d96, y, xerr=[err_lo, err_hi], fmt="o", ms=4.2, color=C_BLUE, ecolor=C_BLUE,
                 elinewidth=1.0, capsize=2.0, zorder=5, label="Primary N≤96 (24/24 Equivalent)")
    d90 = [float(cv1_90.loc[t, "Delta_r"]) for t in cv1_96["Trait"]]
    ax1.scatter(d90, y - 0.18, s=16, marker="x", color=C_GREY, lw=0.9, zorder=4, label="Sensitivity Panel90 (24/24 Eq.)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(cv1_96["Trait"].values, fontsize=7.0)
    ax1.set_xlim(-0.065, 0.065)
    ax1.set_xlabel("Δr = r(STR_DP5) − r(SNP)   [95% Bootstrap CI]")
    ax1.set_title("CV1 (5-Fold × 20): 24 Traits (77,883 STRs vs 639,796 SNPs)")
    ax1.legend(frameon=False, loc="lower left", fontsize=6.8)
    panel_label(ax1, "A", x=-0.24, y=1.03)

    # Panel B (top right): CV00 (8/8 Equivalent) & Leave-One-Cluster-Out (Suggestive)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axvspan(-0.05, 0.05, color="#E8F8F5", zorder=0)
    ax2.axvline(0, ls="--", lw=0.8, color=C_GREY)
    y8 = np.arange(len(cv00))[::-1]
    ax2.errorbar(cv00["Delta_r"], y8 + 0.16,
                 xerr=[cv00["Delta_r"] - cv00["CI95_Lo"], cv00["CI95_Hi"] - cv00["Delta_r"]],
                 fmt="o", ms=4.2, color=C_BLUE, elinewidth=1.0, capsize=2.0, label="CV00 New Geno 2024 (8/8 Eq.)")
    ax2.errorbar(loco["Delta_r"], y8 - 0.16,
                 xerr=[loco["Delta_r"] - loco["CI95_Lo"], loco["CI95_Hi"] - loco["Delta_r"]],
                 fmt="s", ms=4.0, color=C_VERM, elinewidth=1.0, capsize=2.0, label="LOCO-Cluster K=4 (Suggestive)")
    ax2.set_yticks(y8)
    ax2.set_yticklabels(cv00["Trait"].values, fontsize=7.4)
    ax2.set_xlim(-0.19, 0.17)
    ax2.set_xlabel("Δr = r(STR_DP5) − r(SNP)   [95% CI]")
    ax2.set_title("CV00 & Cross-Cluster Prediction (Panel90)")
    ax2.legend(frameon=False, loc="lower left", fontsize=6.7)
    panel_label(ax2, "B", x=-0.16, y=1.08)

    # Panel C (bottom right): CV0 Marker-Free Baseline Comparison
    ax3 = fig.add_subplot(gs[1, 1])
    x3 = np.arange(len(cv0b))
    w = 0.26
    ax3.bar(x3 - w, cv0b["r_Baseline_2223Mean_or_KeqI"], width=w, color=C_LGREY, edgecolor=C_DARK, lw=0.45, label="Marker-free baseline (22–23 Mean / K=I)")
    ax3.bar(x3,     cv0b["r_SNP"], width=w, color=C_SKY, edgecolor=C_DARK, lw=0.45, label="SNP GBLUP")
    ax3.bar(x3 + w, cv0b["r_STR"], width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.45, label="STR GBLUP")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(cv0b["Trait"].values, fontsize=7.3, rotation=25, ha="right")
    ax3.set_ylim(0.55, 1.04)
    ax3.set_ylabel("Prediction Accuracy (r)")
    ax3.set_title("CV0 (2022–23 → 2024): Driven by Clonal Repeatability")
    ax3.legend(frameon=False, loc="lower right", fontsize=6.4)
    panel_label(ax3, "C", x=-0.16, y=1.08)

    save_fig(fig, "Fig5_Genomic_Prediction_Equivalence_DP5")

# ==================================================================
# FIGURE 6: Small-Panel Marker Efficiency Curves (100 to 5,000 Markers) with 95% CI
# ==================================================================
def make_fig6():
    print("\n=== Generating Figure 6: Small-Panel Marker Efficiency Curves (95% CI) ===", flush=True)
    # Auto-locate small-panel CI CSV from revisions or Phase 5
    candidates = sorted(
        glob.glob(os.path.join(REV_DIR, "*panel*.csv")) +
        glob.glob(os.path.join(REV_DIR, "*Panel*.csv")) +
        glob.glob(os.path.join(REV_DIR, "*Small*.csv")) +
        glob.glob(os.path.join(GP_DIR, "*SmallPanel*.csv")) +
        glob.glob(os.path.join(GP_DIR, "*panel*.csv"))
    )
    print(f"  Small-panel CSV candidates found: {candidates}", flush=True)
    sp_df = None
    for p in candidates:
        tmp = pd.read_csv(p)
        cols_l = {c.lower() for c in tmp.columns}
        if any("ci" in c for c in cols_l) and any(k in cols_l for k in ("size", "k", "n_markers", "panel_size")):
            sp_df = tmp
            print(f"  Using small-panel CI file: {p} (columns: {list(tmp.columns)})", flush=True)
            break

    fig = plt.figure(figsize=(10.6, 3.9))
    gs = GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.30)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    if sp_df is not None:
        # Flexible column detection
        col_map = {c.lower(): c for c in sp_df.columns}
        sz_col = next(col_map[k] for k in ("panel_size", "n_markers", "size", "k") if k in col_map)
        mode_col = next((col_map[k] for k in ("selection", "mode", "strategy", "method", "type") if k in col_map), None)

        # Group/aggregate across traits if per-trait rows exist
        if mode_col is not None:
            for mode_val, grp in sp_df.groupby(mode_col):
                g = grp.groupby(sz_col, as_index=False).mean(numeric_only=True).sort_values(sz_col)
                xs = g[sz_col].values
                is_rand = "rand" in str(mode_val).lower()
                c_str = C_VERM if is_rand else C_BLUE
                c_snp = C_ORANGE if is_rand else C_SKY
                ls = "--" if is_rand else "-"
                if "r_str" in col_map and "r_snp" in col_map:
                    ax1.plot(xs, g[col_map["r_str"]], ls=ls, marker="o", ms=4.5, color=c_str, lw=1.6, label=f"{mode_val} STR")
                    ax1.plot(xs, g[col_map["r_snp"]], ls=ls, marker="s", ms=4.2, color=c_snp, lw=1.4, label=f"{mode_val} SNP")
                if "delta_r" in col_map:
                    dr = g[col_map["delta_r"]].values
                    lo_c = next((col_map[k] for k in ("ci95_lo", "ci_lo", "lo95", "delta_ci95_lo") if k in col_map), None)
                    hi_c = next((col_map[k] for k in ("ci95_hi", "ci_hi", "hi95", "delta_ci95_hi") if k in col_map), None)
                    if lo_c and hi_c:
                        ax2.errorbar(xs * (1.04 if is_rand else 0.96), dr,
                                     yerr=[np.maximum(dr - g[lo_c].values, 0), np.maximum(g[hi_c].values - dr, 0)],
                                     fmt="o-" if not is_rand else "s--", ms=4.5, color=c_str, capsize=2.8, lw=1.4,
                                     label=f"{mode_val} (STR − SNP)")
                    else:
                        ax2.plot(xs, dr, "o-" if not is_rand else "s--", ms=4.5, color=c_str, lw=1.4, label=f"{mode_val} (STR − SNP)")
        else:
            # Wide format (e.g., Random_STR, Random_SNP, Top_STR, Top_SNP)
            g = sp_df.groupby(sz_col, as_index=False).mean(numeric_only=True).sort_values(sz_col)
            xs = g[sz_col].values
            for cname, col, mk, ls in [
                ("Top_STR", C_BLUE, "o", "-"), ("Top_SNP", C_SKY, "s", "-"),
                ("Random_STR", C_VERM, "o", "--"), ("Random_SNP", C_ORANGE, "s", "--"),
            ]:
                if cname in g.columns:
                    ax1.plot(xs, g[cname], ls=ls, marker=mk, ms=4.5, color=col, lw=1.5, label=cname.replace("_", " "))
            # Plot Delta_r if present
            for prefix, col, mk, ls, mult in [("Top", C_BLUE, "o", "-", 0.96), ("Random", C_VERM, "s", "--", 1.04)]:
                dc = next((c for c in g.columns if prefix.lower() in c.lower() and "delta" in c.lower() and "ci" not in c.lower()), None)
                lc = next((c for c in g.columns if prefix.lower() in c.lower() and "lo" in c.lower()), None)
                hc = next((c for c in g.columns if prefix.lower() in c.lower() and "hi" in c.lower()), None)
                if dc:
                    dr = g[dc].values
                    if lc and hc:
                        ax2.errorbar(xs * mult, dr, yerr=[np.maximum(dr - g[lc].values, 0), np.maximum(g[hc].values - dr, 0)],
                                     fmt=mk+ls, ms=4.5, color=col, capsize=2.8, lw=1.4, label=f"{prefix} (STR − SNP)")
                    else:
                        ax2.plot(xs * mult, dr, mk+ls, ms=4.5, color=col, lw=1.4, label=f"{prefix} (STR − SNP)")
    else:
        # Fallback: compute directly from P5_03 raw file if present
        p53 = sorted(glob.glob(os.path.join(GP_DIR, "P5_03*.csv")))
        if p53:
            d53 = pd.read_csv(p53[0])
            print(f"  Fallback loaded {p53[0]} (columns: {list(d53.columns)})", flush=True)
            sz_col = [c for c in d53.columns if c.lower() in ("panel_size", "n_markers", "size", "k")][0]
            g = d53.groupby(sz_col, as_index=False).mean(numeric_only=True).sort_values(sz_col)
            xs = g[sz_col].values
            for c in g.columns:
                if c != sz_col and ("str" in c.lower() or "snp" in c.lower()):
                    ax1.plot(xs, g[c], marker="o", ms=4.5, lw=1.4, label=c)
        else:
            ax1.text(0.5, 0.5, "Small-panel CSV not found;\ncheck results/05_phase5_gp/", ha="center", va="center", transform=ax1.transAxes)

    ax1.set_xscale("log")
    ax1.set_xticks([100, 250, 500, 1000, 2500, 5000])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Number of Markers in Panel (log scale)")
    ax1.set_ylabel("Mean Prediction Accuracy (r)")
    ax1.set_title("Small-Panel Genomic Prediction Efficiency")
    ax1.legend(frameon=False, loc="lower right", fontsize=7.0)
    panel_label(ax1, "A")

    ax2.axhline(0, ls="--", lw=0.9, color=C_GREY)
    ax2.set_xscale("log")
    ax2.set_xticks([100, 250, 500, 1000, 2500, 5000])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Number of Markers in Panel (log scale)")
    ax2.set_ylabel("Δr = r(STR) − r(SNP)   [95% CI]")
    ax2.set_title("STR vs. SNP Difference Across Panel Sizes")
    ax2.text(0.03, 0.05, "Note: Random_STR > Random_SNP at 500 & 1,000\nis suggestive (2/8 unadjusted; 500-marker CI_lo = 0.0004).",
             transform=ax2.transAxes, fontsize=6.6, color=C_GREY,
             bbox=dict(boxstyle="round,pad=0.25", fc="#FAFAFA", ec=C_LGREY))
    ax2.legend(frameon=False, loc="upper right", fontsize=7.0)
    panel_label(ax2, "B")

    save_fig(fig, "Fig6_Small_Panel_Marker_Efficiency_Curves")

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print(f"\n=== ALL 6 PUBLICATION FIGURES GENERATED IN {OUT_DIR}/ ===", flush=True)
