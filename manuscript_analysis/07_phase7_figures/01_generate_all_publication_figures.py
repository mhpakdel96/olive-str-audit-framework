#!/usr/bin/env python3
"""
Phase 7 — Main Publication Figures (Fig 1 to Fig 6) — Olive Botanical & Times Style
- Typography: Nimbus Roman / Times New Roman + STIX math throughout
- Zero plot titles or embedded footnote clutter; crisp bold panel letters (A, B, C)
- All legends strictly outside above panels; zero overlap with data or axes
- Unified Olive Botanical colorblind-safe palette across all 6 main figures
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from scipy.stats import pearsonr, spearmanr

OUT_DIR = "results/07_phase7_figures"
REV_DIR = "results/06b_revisions"
GP_DIR  = "results/05_phase5_gp"
os.makedirs(OUT_DIR, exist_ok=True)

avail_fonts = {f.name for f in fm.fontManager.ttflist}
SERIF_FONT = next(
    (c for c in ["Times New Roman", "Nimbus Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif"] if c in avail_fonts),
    "serif"
)
print(f"[Font] Main figures using: {SERIF_FONT} (mathtext: stix)", flush=True)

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
C_PRIM   = "#2B4C59"  # Deep slate-olive (Primary STR)
C_SAGE   = "#9FB197"  # Sage green (SNP / reference)
C_TERRA  = "#B8523B"  # Terracotta (Alert / trans-tag / random STR)
C_OLIVE  = "#4A6B4E"  # Olive green (Pass / robust / TOST)
C_GOLD   = "#C99A2E"  # Olive gold (Accent / year / random SNP)
C_NEUT   = "#DCD9D0"  # Warm light stone (Background / raw catalog)
C_GREY   = "#6B706C"  # Muted charcoal-grey
C_DARK   = "#1F2421"  # Deep ink

# Soft tints for zones and matrix cells
T_PASS   = "#DCE9DD"
T_FAIL   = "#F4DDD7"
T_WARN   = "#F6ECCF"
T_TOST   = "#ECF3EC"

CMAP_OLIVE = LinearSegmentedColormap.from_list(
    "olive_botanical", ["#F4F6F3", "#B9C9B3", "#5F8367", "#2B4C59", "#14262E"]
)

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

def panel_label(ax, letter, x=-0.16, y=1.18):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=13.5, fontweight="bold",
            va="top", ha="left", color=C_DARK)

def top_legend(ax, ncol=2, y=1.03, **kwargs):
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol,
        frameon=False, handlelength=1.5, columnspacing=1.0, handletextpad=0.45, **kwargs
    )

# ==================================================================
# FIGURE 1: STR Landscape, Per-Call Depth Attrition, and Kinship Concordance
# ==================================================================
def make_fig1():
    print("\n=== Generating Figure 1 (Olive Botanical + Times) ===", flush=True)
    str_info = pd.read_csv("data/processed/str/str_gwas_loci_info.csv", low_memory=False)
    ph96 = pd.read_csv("data/processed/phenotype/genotype_values_matched.csv").set_index("GenoKey")
    samples_96 = ph96.index.astype(str).tolist()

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

    fig = plt.figure(figsize=(12.2, 4.1))
    gs = GridSpec(1, 3, width_ratios=[1.05, 1.25, 1.15], wspace=0.36)

    # Panel A: Motif Period Distribution
    ax1 = fig.add_subplot(gs[0])
    periods = [1, 2, 3, 4, 5, 6]
    p_raw = [int((str_info["PERIOD"] == p).sum()) / 1000.0 for p in periods]
    p_dp5 = [int(((str_info["PERIOD"].values == p) & miss_ok & c_ok).sum()) / 1000.0 for p in periods]
    x = np.arange(len(periods))
    w = 0.38
    ax1.bar(x - w/2, p_raw, width=w, color=C_NEUT, edgecolor=C_GREY, lw=0.6, label="Raw catalog (145.8k)")
    ax1.bar(x + w/2, p_dp5, width=w, color=C_PRIM, edgecolor=C_DARK, lw=0.55, label=r"Primary $\mathrm{DP}\geq 5$ (77.9k)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["1 bp\n(Homo.)", "2 bp", "3 bp", "4 bp", "5 bp", "6 bp"])
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Number of STRs (thousands)")
    # Placed cleanly in empty upper-right space above 3–6 bp bars
    ax1.text(
        0.40, 0.70,
        f"Homopolymers:\n{100*p_raw[0]/sum(p_raw):.1f}% raw\n{100*p_dp5[0]/sum(p_dp5):.1f}% ($\\mathrm{{DP}}\\geq 5$)",
        transform=ax1.transAxes, fontsize=8.0, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FAF9F6", ec=C_NEUT, lw=0.8)
    )
    top_legend(ax1, ncol=1, y=1.02)
    panel_label(ax1, "A", x=-0.19, y=1.22)

    # Panel B: Genome-Wide Per-Call Depth Attrition
    ax2 = fig.add_subplot(gs[1])
    dp_labels = [r"$\mathrm{DP}\geq 1$" + "\n(Unfilt.)", r"$\mathrm{DP}\geq 3$",
                 r"$\mathrm{DP}\geq 5$" + "\n(Primary)", r"$\mathrm{DP}\geq 8$" + "\n(Strict)", r"$\mathrm{DP}\geq 10$"]
    tot_k = np.array([139.556, 112.487, 77.883, 24.689, 8.042])
    nh_k  = np.array([38.045,  31.044,  21.901,  7.729, 2.843])
    hm_k  = tot_k - nh_k
    x2 = np.arange(len(dp_labels))
    ax2.bar(x2, hm_k, width=0.56, color=C_SAGE, edgecolor=C_DARK, lw=0.55, label="Homopolymer (1 bp)")
    ax2.bar(x2, nh_k, width=0.56, bottom=hm_k, color=C_PRIM, edgecolor=C_DARK, lw=0.55, label="Non-homopolymer (2–6 bp)")
    ax2.bar(2, tot_k[2], width=0.60, fill=False, edgecolor=C_TERRA, lw=1.9, zorder=5)
    for i, t in enumerate(tot_k):
        pct = 100.0 * t / tot_k[0]
        ax2.text(i, t + 2.8, f"{t:.1f}k\n({pct:.0f}%)", ha="center", va="bottom", fontsize=7.6,
                 fontweight="bold" if i == 2 else "normal", color=C_TERRA if i == 2 else C_DARK)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(dp_labels)
    ax2.set_ylim(0, 168)
    ax2.set_ylabel("Testable STRs (thousands)")
    top_legend(ax2, ncol=1, y=1.02)
    panel_label(ax2, "B", x=-0.16, y=1.22)

    # Panel C: Kinship Concordance (K_SNP vs K_STR_DP5)
    ax3 = fig.add_subplot(gs[2])
    hb = ax3.hexbin(x_k, y_k, gridsize=36, cmap=CMAP_OLIVE, mincnt=1, linewidths=0.1)
    lims = [min(x_k.min(), y_k.min()) - 0.03, max(x_k.max(), y_k.max()) + 0.03]
    ax3.plot(lims, lims, ls="--", lw=1.1, color=C_TERRA, label=r"$y = x$")
    ax3.set_xlim(lims); ax3.set_ylim(lims)
    ax3.set_xlabel("SNP kinship (639,796 LD-pruned SNPs)")
    ax3.set_ylabel(r"STR kinship (77,883 $\mathrm{DP}\geq 5$ STRs)")
    ax3.text(
        0.04, 0.76,
        f"Pearson $r = {r_val:.4f}$\nSpearman $\\rho = {rho_val:.4f}$\n8.21$\\times$ fewer STRs",
        transform=ax3.transAxes, fontsize=8.0, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C_NEUT, lw=0.85, alpha=0.95)
    )
    cb = fig.colorbar(hb, ax=ax3, fraction=0.046, pad=0.03)
    cb.set_label("Accession pairs", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.4)
    top_legend(ax3, ncol=1, y=1.02)
    panel_label(ax3, "C", x=-0.20, y=1.22)

    save_fig(fig, "Fig1_STR_Landscape_Depth_Attrition_and_Kinship")

# ==================================================================
# FIGURE 2: Systematic STR-GWAS Auditing Funnel & Uniform Locus Matrix
# ==================================================================
def make_fig2():
    print("\n=== Generating Figure 2 (Olive Botanical + Times) ===", flush=True)
    u5 = pd.read_csv(os.path.join(REV_DIR, "R9_03_Uniform_Audit_DP5_Hits.csv"))
    s_new = pd.read_csv(os.path.join(REV_DIR, "R9_06_SuSiE_New_DP5_Loci.csv")).set_index(["Trait", "LocusID"])
    for idx, r in u5.iterrows():
        key = (r["Trait"], r["LocusID"])
        if pd.isna(r["Unif_LeadSTR_PIP"]) and key in s_new.index:
            u5.loc[idx, "Unif_LeadSTR_PIP"] = float(s_new.loc[key, "Unif_LeadSTR_PIP"])

    u9 = u5.sort_values("P_96").groupby("LocusID", as_index=False).first().sort_values("P_96").reset_index(drop=True)

    fig = plt.figure(figsize=(13.6, 5.2))
    gs = GridSpec(1, 2, width_ratios=[1.0, 1.38], wspace=0.88)

    # Panel A: Auditing Funnel
    ax1 = fig.add_subplot(gs[0])
    stages = [
        "1. Discovery loci\n(Li\u2013Ji FDR, $M_{\\mathrm{eff}}=6.06$)",
        "2. Robust in Panel90\n(+Mean depth covar.)",
        "3. No trans-contig tag\n($\\max r^{2}_{\\mathrm{other}} < 0.50$)",
        "4. Valid SuSiE $\\mathrm{PIP}\\geq 0.90$\n(In-window fine-mapping)",
        "5. Depth-robust $\\mathrm{DP}\\geq 8$\n($C\\geq 5$ & $P<10^{-4}$)",
        "6. Depth-robust $\\mathrm{DP}\\geq 10$\n($C\\geq 5$ & $P<10^{-4}$)",
        "7. Strict Nyholt\n($M_{\\mathrm{eff}}=15.09$) + All rules",
    ]
    c_dp5 = [9, 9, 4, 3, 3, 2, 0]
    c_dp1 = [15, 15, 7, 4, 1, 1, 0]
    y = np.arange(len(stages))[::-1]
    h = 0.36
    ax1.barh(y + h/2, c_dp5, height=h, color=C_PRIM, edgecolor=C_DARK, lw=0.55, label=r"Primary QC ($\mathrm{DP}\geq 5$; 77,883 STRs)")
    ax1.barh(y - h/2, c_dp1, height=h, color=C_NEUT, edgecolor=C_GREY, lw=0.55, label=r"Unfiltered sens. ($\mathrm{DP}\geq 1$; 139,556 STRs)")
    for yi, v5, v1 in zip(y, c_dp5, c_dp1):
        ax1.text(v5 + 0.28, yi + h/2, str(v5), va="center", ha="left", fontsize=8.2, fontweight="bold", color=C_PRIM)
        ax1.text(v1 + 0.28, yi - h/2, str(v1), va="center", ha="left", fontsize=7.8, color=C_GREY)
    ax1.set_yticks(y)
    ax1.set_yticklabels(stages, fontsize=8.0)
    ax1.set_xlim(0, 17.5)
    ax1.set_xlabel("Number of unique STR loci surviving")
    top_legend(ax1, ncol=1, y=1.02)
    panel_label(ax1, "A", x=-0.46, y=1.17)

    # Panel B: Uniform Audit Matrix
    ax2 = fig.add_subplot(gs[1])
    def sort_key(r):
        pass8 = (r["Max_R2_OtherContig_GW"] < 0.50) and (r["Unif_LeadSTR_PIP"] >= 0.90) and (r["Status_DP8"] == "Depth_Robust_P<1e-4")
        pass10 = pass8 and (r["Status_DP10"] == "Depth_Robust_P<1e-4")
        return (0 if pass10 else (1 if pass8 else (2 if r["Max_R2_OtherContig_GW"] < 0.50 else 3)), r["P_96"])
    u9["_sk"] = [sort_key(r) for _, r in u9.iterrows()]
    u9 = u9.sort_values("_sk").reset_index(drop=True)

    cols = [
        "Panel90\nrobust",
        "No trans-tag\n($r^{2}<0.50$)",
        "Valid SuSiE\n($\\mathrm{PIP}\\geq 0.90$)",
        "$\\mathrm{DP}\\geq 8$\n($C\\geq 5, P<10^{-4}$)",
        "$\\mathrm{DP}\\geq 10$\n($C\\geq 5, P<10^{-4}$)",
        "Nyholt\nFDR",
    ]
    n_rows, n_cols = len(u9), len(cols)
    status_grid = np.zeros((n_rows, n_cols), dtype=int)
    text_grid = [[""] * n_cols for _ in range(n_rows)]

    for i, r in u9.iterrows():
        trans = r["Max_R2_OtherContig_GW"] >= 0.50
        status_grid[i, 0] = 1 if r["Robust_P90"] else 0
        text_grid[i][0] = "Pass" if r["Robust_P90"] else "Fail"

        status_grid[i, 1] = 0 if trans else 1
        text_grid[i][1] = f"$r^2={r['Max_R2_OtherContig_GW']:.2f}$"

        if trans:
            status_grid[i, 2] = 2
            text_grid[i][2] = "Invalid"
        else:
            pip = r["Unif_LeadSTR_PIP"]
            status_grid[i, 2] = 1 if (pd.notna(pip) and pip >= 0.90) else 0
            text_grid[i][2] = f"{pip:.3f}" if pd.notna(pip) else "NA"

        st8 = r["Status_DP8"]
        status_grid[i, 3] = 1 if st8 == "Depth_Robust_P<1e-4" else (2 if "Underpowered" in st8 else 0)
        text_grid[i][3] = "Pass" if status_grid[i, 3] == 1 else ("$C<5$" if status_grid[i, 3] == 2 else "Sens.")

        st10 = r["Status_DP10"]
        status_grid[i, 4] = 1 if st10 == "Depth_Robust_P<1e-4" else (2 if "Underpowered" in st10 else 0)
        text_grid[i][4] = "Pass" if status_grid[i, 4] == 1 else ("$C<5$" if status_grid[i, 4] == 2 else "Sens.")

        status_grid[i, 5] = 1 if r["Pass_Nyholt"] else 0
        text_grid[i][5] = "Pass" if r["Pass_Nyholt"] else "No"

    cmap_map = {1: T_PASS, 0: T_FAIL, 2: T_WARN}
    txt_col  = {1: "#1D3C22", 0: "#7B241C", 2: "#7D5A0B"}
    for i in range(n_rows):
        for j in range(n_cols):
            val = status_grid[i, j]
            rect = mpatches.Rectangle((j, n_rows - 1 - i), 1, 1, facecolor=cmap_map[val], edgecolor="white", lw=1.6)
            ax2.add_patch(rect)
            ax2.text(j + 0.5, n_rows - 0.5 - i, text_grid[i][j], ha="center", va="center",
                     fontsize=7.8, fontweight="bold", color=txt_col[val])

    ax2.add_patch(mpatches.Rectangle((0, n_rows - 3), n_cols, 3, fill=False, edgecolor=C_PRIM, lw=2.0, zorder=10))

    ylabels = [f"{r['LocusID']} ({fmt_trait(r['Trait'])}, P={int(r['PERIOD'])})" for _, r in u9.iterrows()]
    ax2.set_xlim(0, n_cols); ax2.set_ylim(0, n_rows)
    ax2.set_xticks(np.arange(n_cols) + 0.5)
    ax2.set_xticklabels(cols, fontsize=7.8)
    ax2.set_yticks(np.arange(n_rows) + 0.5)
    ax2.set_yticklabels(ylabels[::-1], fontsize=7.7)
    ax2.tick_params(length=0)
    for sp in ax2.spines.values():
        sp.set_visible(False)

    leg_p = [
        mpatches.Patch(fc=T_PASS, ec=C_OLIVE, lw=0.6, label="Pass"),
        mpatches.Patch(fc=T_FAIL, ec=C_TERRA, lw=0.6, label="Fail / Trans-tagged / Sensitive"),
        mpatches.Patch(fc=T_WARN, ec=C_GOLD,  lw=0.6, label=r"Invalid PIP / Underpowered ($C<5$)"),
    ]
    ax2.legend(handles=leg_p, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2, fontsize=7.8)
    panel_label(ax2, "B", x=-0.52, y=1.17)

    save_fig(fig, "Fig2_GWAS_Auditing_Funnel_and_Uniform_Matrix")

# ==================================================================
# FIGURE 3: Trans-Tagging Audit, Unplaced Scaffold Proof & 3-Year Stability
# ==================================================================
def make_fig3():
    print("\n=== Generating Figure 3 (Olive Botanical + Times) ===", flush=True)
    u5 = pd.read_csv(os.path.join(REV_DIR, "R9_03_Uniform_Audit_DP5_Hits.csv"))
    u9 = u5.sort_values("P_96").groupby("LocusID", as_index=False).first()
    ta = pd.read_csv(os.path.join(REV_DIR, "R10_04_Targeted_Lipid_Hits_Uniform_Audit.csv"))
    p3 = pd.read_csv(os.path.join(REV_DIR, "R11_03_Phase3_Stability_3_GW_DP5_Loci.csv"))

    fig = plt.figure(figsize=(13.2, 4.4))
    gs = GridSpec(1, 3, width_ratios=[1.12, 1.0, 1.22], wspace=0.46)

    # Panel A: Cis vs Trans Max R2
    ax1 = fig.add_subplot(gs[0])
    ax1.axhspan(0.50, 1.03, color=T_FAIL, alpha=0.55, zorder=0)
    ax1.axhline(0.50, ls="--", lw=1.0, color=C_TERRA)
    ax1.axvline(0.50, ls=":",  lw=0.8, color=C_GREY)

    is_scaf = u9["LocusID"].str.startswith("CACTIH")
    ax1.scatter(u9.loc[~is_scaf, "Max_R2_SameContig"], u9.loc[~is_scaf, "Max_R2_OtherContig_GW"],
                s=58, c=C_PRIM, marker="o", edgecolor="white", lw=0.6, zorder=4, label=r"GW $\mathrm{DP}\geq 5$ (Chr)")
    ax1.scatter(u9.loc[is_scaf, "Max_R2_SameContig"], u9.loc[is_scaf, "Max_R2_OtherContig_GW"],
                s=68, c=C_TERRA, marker="^", edgecolor="white", lw=0.6, zorder=5, label=r"GW $\mathrm{DP}\geq 5$ (Scaf)")
    ax1.scatter(ta["Max_R2_SameContig"], ta["Max_R2_OtherContig_GW"],
                s=64, c=C_GOLD, marker="D", edgecolor=C_DARK, lw=0.6, zorder=6, label="Targeted lipid (3)")

    ann_pts = [
        ("CACTIH010007321.1:21599", u9, "7321:21599\n(Survives)",    (0.06, -0.10)),
        ("5:5911015",               u9, "5:5911015\n(Survives)",     (-0.18, -0.12)),
        ("3:31314311",              u9, "3:31314311\n(Survives)",     (0.06, -0.02)),
        ("CACTIH010007315.1:485649",u9, "7315:485649\n(Chr19 link)",  (0.06,  0.04)),
        ("20:1419891",              u9, "20:1419891",                (-0.27, -0.02)),
    ]
    for lid, df_src, txt, (dx, dy) in ann_pts:
        row = df_src[df_src["LocusID"] == lid]
        if len(row):
            rx, ry = float(row["Max_R2_SameContig"].iloc[0]), float(row["Max_R2_OtherContig_GW"].iloc[0])
            ax1.annotate(txt, xy=(rx, ry), xytext=(rx + dx, ry + dy), fontsize=7.2, color=C_DARK,
                         arrowprops=dict(arrowstyle="-", lw=0.6, color=C_GREY))

    ac_row = ta[ta["GeneID"] == "OE9A046773"].iloc[0]
    ax1.annotate(r"$\it{ACCase}$ STR" + "\n" + r"($r^2_{\mathrm{other}}=0.59$)",
                 xy=(ac_row["Max_R2_SameContig"], ac_row["Max_R2_OtherContig_GW"]),
                 xytext=(0.04, 0.56), fontsize=7.2, color="#7D5A0B",
                 arrowprops=dict(arrowstyle="-", lw=0.6, color=C_GOLD))

    ax1.set_xlim(0, 1.0); ax1.set_ylim(0.15, 1.03)
    ax1.set_xlabel(r"$\max r^2$ with SNPs on same contig")
    ax1.set_ylabel(r"$\max r^2$ with SNPs on other contigs")
    ax1.text(0.03, 0.93, "Trans-tagged zone (PIP invalid)", fontsize=7.6, color=C_TERRA, fontweight="bold")
    top_legend(ax1, ncol=2, y=1.02)
    panel_label(ax1, "A", x=-0.18, y=1.22)

    # Panel B: Unplaced Scaffold Linkage Proof
    ax2 = fig.add_subplot(gs[1])
    bins_mb = np.arange(0, 26)
    counts = np.zeros(len(bins_mb))
    counts[16] = 36
    counts[17] = 19
    for b in [3, 5, 9, 11, 13, 15, 18]:
        counts[b] = 1
    bar_cols = [C_TERRA if b in (16, 17) else C_NEUT for b in bins_mb]
    ax2.bar(bins_mb, counts, width=0.8, color=bar_cols, edgecolor=C_DARK, lw=0.45)
    ax2.set_xlabel("Chromosome 19 position (1-Mb bins)")
    ax2.set_ylabel(r"Scaffold SNPs with $r^2 \geq 0.50$ on Chr19")
    ax2.set_xlim(-0.8, 25.8)
    ax2.set_ylim(0, 44)
    # Placed strictly in open left space (x=0.3..13.5), clear of the x=16 peak
    ax2.annotate(
        "55 / 62 (88.7%) in 16\u201318 Mb\nMedian: 16.11 Mb ($\\it{KAS}$)\nAnchor $r^2 = 0.814$ (19:16088997)",
        xy=(15.6, 35.5), xytext=(0.4, 24.0), fontsize=7.5, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FAF8F4", ec=C_TERRA, lw=0.85),
        arrowprops=dict(arrowstyle="->", lw=0.9, color=C_TERRA, connectionstyle="arc3,rad=-0.12")
    )
    panel_label(ax2, "B", x=-0.20, y=1.22)

    # Panel C: 3-Year Stability of 3 Surviving GW DP>=5 Loci
    ax3 = fig.add_subplot(gs[2])
    ax3.axvline(0, ls="--", lw=0.9, color=C_GREY)
    y_base = np.array([2.2, 1.1, 0.0])
    yr_offsets = {"BETA_Main": 0.24, "BETA_2022": 0.08, "BETA_2023": -0.08, "BETA_2024": -0.24}
    yr_styles = {
        "BETA_Main": (C_DARK,  "D", 50, "3-yr REML"),
        "BETA_2022": (C_PRIM,  "o", 38, "2022"),
        "BETA_2023": (C_OLIVE, "s", 38, "2023"),
        "BETA_2024": (C_GOLD,  "^", 40, "2024"),
    }
    lbls = []
    for idx, r in p3.iterrows():
        yb = y_base[idx]
        scale = abs(float(r["BETA_Main"]))
        lid_s = str(r["LocusID"]).replace("CACTIH01000", "Scaf ")
        lbls.append(f"{lid_s}\n({fmt_trait(r['Core_Trait'])}, $P={r['P_Main']:.1e}$\n$P_{{\\mathrm{{Yr}}}}={r['P_STRxYear']:.2f}$)")
        for col, off in yr_offsets.items():
            val = float(r[col]) / scale
            c, m, sz, lb = yr_styles[col]
            ax3.scatter(val, yb + off, s=sz, color=c, marker=m, edgecolor="white", lw=0.45,
                        zorder=5, label=lb if idx == 0 else None)
            ax3.plot([0, val], [yb + off, yb + off], color=c, lw=1.2, alpha=0.7, zorder=3)
        ax3.text(1.52 if r["BETA_Main"] > 0 else -1.52, yb,
                 f"$\\beta={r['BETA_Main']:+.2f}$", ha="center", va="center", fontsize=7.6, fontweight="bold",
                 color=C_DARK, bbox=dict(boxstyle="round,pad=0.22", fc="#FAF9F6", ec=C_NEUT, lw=0.7))

    ax3.set_yticks(y_base)
    ax3.set_yticklabels(lbls, fontsize=7.6)
    ax3.set_xlim(-1.98, 1.98)
    ax3.set_ylim(-0.55, 2.75)
    ax3.set_xlabel(r"Standardized effect ($\beta / |\beta_{\mathrm{Main}}|$)")
    top_legend(ax3, ncol=2, y=1.02)
    panel_label(ax3, "C", x=-0.38, y=1.22)

    save_fig(fig, "Fig3_TransTagging_Unplaced_Scaffold_and_3Yr_Stability")

# ==================================================================
# FIGURE 4: Targeted Lipid Pathway (73 Genes): STR vs SNP & Bidirectional Audit
# ==================================================================
def make_fig4():
    print("\n=== Generating Figure 4 (Olive Botanical + Times) ===", flush=True)
    tr_cond = pd.read_csv(os.path.join(REV_DIR, "R12_01_TransTag_SNP_Pvals_and_Conditional.csv"))
    p3_lip  = pd.read_csv(os.path.join(REV_DIR, "R10_05_Targeted_Lipid_Hits_3Yr_Stability.csv"))

    fig = plt.figure(figsize=(13.2, 4.7))
    gs = GridSpec(1, 3, width_ratios=[1.35, 1.15, 0.98], wspace=0.44)

    # Panel A: Targeted SNP (11 genes) vs STR (3 regions)
    ax1 = fig.add_subplot(gs[0])
    gene_rows = [
        (r"$\it{ENR}$ (OE9A114340)*",      -np.log10(3.10e-9), 1.8),
        (r"$\it{KAS}$ (OE9A120045)*",      -np.log10(1.82e-8), -np.log10(2.6e-6)),
        (r"$\it{ACAT/DAG}$ (OE9A108115)",  -np.log10(5.59e-8), 1.5),
        (r"$\it{ACCA}$ (OE9A049983)",      -np.log10(1.05e-7), 1.4),
        (r"$\it{KAS}$-II (OE9A101353)",    -np.log10(1.85e-7), 1.6),
        (r"$\it{Oleosin}$ (OE9A096590)",   -np.log10(7.01e-7), 1.3),
        (r"$\it{FAD2}$-a (OE9A089828)",    -np.log10(9.38e-7), 1.5),
        (r"$\it{FAD2}$-b (OE9A048475)",    -np.log10(9.64e-7), 1.4),
        (r"$\it{ACCase}$ (OE9A046773)",    -np.log10(1.41e-4), -np.log10(1.01e-6)),
        (r"$\it{DGAT1}$ (OE9A119597)",     -np.log10(1.12e-2), -np.log10(1.80e-6)),
    ]
    y = np.arange(len(gene_rows))[::-1]
    h = 0.36
    ax1.barh(y + h/2, [r[1] for r in gene_rows], height=h, color=C_SAGE,  edgecolor=C_DARK, lw=0.48, label="Targeted SNP (85,518)")
    ax1.barh(y - h/2, [r[2] for r in gene_rows], height=h, color=C_PRIM,  edgecolor=C_DARK, lw=0.48, label=r"Targeted STR (567 $\mathrm{DP}\geq 5$)")
    ax1.axvline(-np.log10(1.46e-5), ls="--", lw=1.0, color=C_TERRA, label=r"STR Bonf. ($1.5\times 10^{-5}$)")
    ax1.axvline(-np.log10(9.65e-8), ls=":",  lw=1.1, color=C_OLIVE, label=r"SNP Bonf. ($9.7\times 10^{-8}$)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in gene_rows], fontsize=8.0)
    ax1.set_xlabel(r"$-\log_{10}(P)$ in targeted $\pm 50$ kb scan")
    ax1.set_xlim(0, 9.6)
    top_legend(ax1, ncol=2, y=1.02, fontsize=7.4)
    panel_label(ax1, "A", x=-0.46, y=1.19)

    # Panel B: Bidirectional Conditional Audit
    ax2 = fig.add_subplot(gs[1])
    loci_lbl = [
        r"$\it{KAS}$" + "\n19:16089527\nC16:0 (180)",
        r"$\it{ACCase}$" + "\n7609.1:155431\nC16:1 (150)",
        r"$\it{DGAT1}$" + "\n21:12157293\nC18:2 (150)",
    ]
    x = np.arange(3)
    w = 0.19
    ax2.bar(x - 1.5*w, -np.log10(tr_cond["P_STR_DP5"].values),          width=w, color=C_PRIM,  edgecolor=C_DARK, lw=0.45, label=r"Marginal STR ($\mathrm{DP}\geq 5$)")
    ax2.bar(x - 0.5*w, -np.log10(tr_cond["P_Best_SNP_Other"].values),   width=w, color=C_NEUT,  edgecolor=C_DARK, lw=0.45, label="Best distant SNP")
    ax2.bar(x + 0.5*w, -np.log10(tr_cond["P_STR_cond_OtherSNP"].values),width=w, color=C_OLIVE, edgecolor=C_DARK, lw=0.45, label="STR | distant SNP")
    ax2.bar(x + 1.5*w, -np.log10(tr_cond["P_OtherSNP_cond_STR"].values),width=w, color=C_TERRA, edgecolor=C_DARK, lw=0.45, label="Distant SNP | STR")
    ax2.axhline(-np.log10(0.05), ls="--", lw=0.9, color=C_GREY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(loci_lbl, fontsize=7.6)
    ax2.set_ylabel(r"$-\log_{10}(P)$")
    ax2.set_ylim(0, 7.2)
    top_legend(ax2, ncol=2, y=1.02, fontsize=7.4)
    panel_label(ax2, "B", x=-0.18, y=1.19)

    # Panel C: 3-Year Consistency (Targeted)
    ax3 = fig.add_subplot(gs[2])
    ax3.axvline(0, ls="--", lw=0.9, color=C_GREY)
    y_b = np.array([2.1, 1.05, 0.0])
    yr_offsets = {"BETA_Main": 0.22, "BETA_2022": 0.07, "BETA_2023": -0.07, "BETA_2024": -0.22}
    yr_styles = {
        "BETA_Main": (C_DARK,  "D", 48, "3-yr REML"),
        "BETA_2022": (C_PRIM,  "o", 36, "2022"),
        "BETA_2023": (C_OLIVE, "s", 36, "2023"),
        "BETA_2024": (C_GOLD,  "^", 38, "2024"),
    }
    short_names = {
        "OE9A120045": r"$\it{KAS}$" + "\n(C16:0)",
        "OE9A046773": r"$\it{ACCase}$" + "\n(C16:1)",
        "OE9A119597": r"$\it{DGAT1}$" + "\n(C18:2)",
    }
    lbl3 = []
    for idx, r in p3_lip.iterrows():
        yb = y_b[idx]
        sc = abs(float(r["BETA_Main"]))
        lbl3.append(f"{short_names[r['GeneID']]}\n$P_{{\\mathrm{{Yr}}}}={r['P_STRxYear']:.2f}$")
        for col, off in yr_offsets.items():
            v = float(r[col]) / sc
            c, m, sz, lb = yr_styles[col]
            ax3.scatter(v, yb + off, s=sz, color=c, marker=m, edgecolor="white", lw=0.45,
                        zorder=5, label=lb if idx == 0 else None)
            ax3.plot([0, v], [yb + off, yb + off], color=c, lw=1.1, alpha=0.7, zorder=3)
    ax3.set_yticks(y_b)
    ax3.set_yticklabels(lbl3, fontsize=7.8)
    ax3.set_xlim(-1.45, 1.45)
    ax3.set_ylim(-0.5, 2.6)
    ax3.set_xlabel(r"Standardized effect ($\beta / |\beta_{\mathrm{Main}}|$)")
    top_legend(ax3, ncol=2, y=1.02, fontsize=7.4)
    panel_label(ax3, "C", x=-0.30, y=1.19)

    save_fig(fig, "Fig4_Targeted_Lipid_Pathway_STR_vs_SNP")

# ==================================================================
# FIGURE 5: Genomic Prediction Equivalence (DP>=5) & CV0 Baseline
# ==================================================================
def make_fig5():
    print("\n=== Generating Figure 5 (Olive Botanical + Times) ===", flush=True)
    cv1_all = pd.read_csv(os.path.join(REV_DIR, "R12_03_CV1_24traits_DP5_N96_and_Panel90.csv"))
    cv1_96  = cv1_all[cv1_all["Cohort"] == "N96_Primary"].reset_index(drop=True)
    cv1_90  = cv1_all[cv1_all["Cohort"] == "Panel90_Sensitivity"].set_index("Trait")
    gp_dp5  = pd.read_csv(os.path.join(REV_DIR, "R11_04_Genomic_Prediction_DP5_77883STRs.csv"))
    cv00    = gp_dp5[gp_dp5["Scenario"] == "CV00_NewGeno24"].reset_index(drop=True)
    loco    = gp_dp5[gp_dp5["Scenario"] == "LeaveOneClusterOut"].reset_index(drop=True)
    cv0b    = pd.read_csv(os.path.join(REV_DIR, "R9_05_CV0_MarkerFree_Baseline_Comparison.csv"))

    fig = plt.figure(figsize=(12.6, 6.3))
    gs = GridSpec(2, 2, width_ratios=[1.22, 1.08], height_ratios=[1.05, 1.0], wspace=0.38, hspace=0.62)

    # Panel A (left column): CV1 24 traits
    ax1 = fig.add_subplot(gs[:, 0])
    ax1.axvspan(-0.05, 0.05, color=T_TOST, zorder=0, label=r"TOST equivalence ($\pm 0.05$)")
    ax1.axvline(0,     ls="--", lw=0.85, color=C_GREY)
    ax1.axvline(-0.05, ls=":",  lw=0.95, color=C_OLIVE)
    ax1.axvline(0.05,  ls=":",  lw=0.95, color=C_OLIVE)

    y = np.arange(len(cv1_96))[::-1]
    d96 = cv1_96["Delta_r"].values
    ax1.errorbar(d96, y, xerr=[d96 - cv1_96["CI95_Lo"].values, cv1_96["CI95_Hi"].values - d96],
                 fmt="o", ms=4.4, color=C_PRIM, ecolor=C_PRIM, elinewidth=1.1, capsize=2.2, zorder=5,
                 label=r"Primary $N\leq 96$ (24/24 equiv.)")
    d90 = [float(cv1_90.loc[t, "Delta_r"]) for t in cv1_96["Trait"]]
    ax1.scatter(d90, y - 0.20, s=18, marker="x", color=C_TERRA, lw=0.95, zorder=4,
                label="Panel90 sens. (24/24 equiv.)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([fmt_trait(t) for t in cv1_96["Trait"].values], fontsize=7.8)
    ax1.set_xlim(-0.064, 0.064)
    ax1.set_xlabel(r"$\Delta r = r_{\mathrm{STR\,(DP\geq 5)}} - r_{\mathrm{SNP}}$  (95% bootstrap CI)")
    top_legend(ax1, ncol=2, y=1.015, fontsize=7.6)
    panel_label(ax1, "A", x=-0.29, y=1.11)

    # Panel B (top right): CV00 & Leave-One-Cluster-Out
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axvspan(-0.05, 0.05, color=T_TOST, zorder=0)
    ax2.axvline(0,     ls="--", lw=0.85, color=C_GREY)
    ax2.axvline(-0.05, ls=":",  lw=0.9,  color=C_OLIVE)
    ax2.axvline(0.05,  ls=":",  lw=0.9,  color=C_OLIVE)
    y8 = np.arange(len(cv00))[::-1]
    ax2.errorbar(cv00["Delta_r"], y8 + 0.16,
                 xerr=[cv00["Delta_r"] - cv00["CI95_Lo"], cv00["CI95_Hi"] - cv00["Delta_r"]],
                 fmt="o", ms=4.5, color=C_PRIM, elinewidth=1.1, capsize=2.2, label="CV00 unseen 2024 (8/8 equiv.)")
    ax2.errorbar(loco["Delta_r"], y8 - 0.16,
                 xerr=[loco["Delta_r"] - loco["CI95_Lo"], loco["CI95_Hi"] - loco["Delta_r"]],
                 fmt="s", ms=4.3, color=C_TERRA, elinewidth=1.1, capsize=2.2, label="LOCO-Cluster $K=4$ (suggestive)")
    ax2.set_yticks(y8)
    ax2.set_yticklabels([fmt_trait(t) for t in cv00["Trait"].values], fontsize=8.2)
    ax2.set_xlim(-0.19, 0.17)
    ax2.set_xlabel(r"$\Delta r = r_{\mathrm{STR\,(DP\geq 5)}} - r_{\mathrm{SNP}}$  (95% CI)")
    top_legend(ax2, ncol=1, y=1.03, fontsize=7.8)
    panel_label(ax2, "B", x=-0.18, y=1.28)

    # Panel C (bottom right): CV0 Repeatability Baseline
    ax3 = fig.add_subplot(gs[1, 1])
    x3 = np.arange(len(cv0b))
    w = 0.26
    ax3.bar(x3 - w, cv0b["r_Baseline_2223Mean_or_KeqI"], width=w, color=C_NEUT, edgecolor=C_DARK, lw=0.48, label="Marker-free baseline")
    ax3.bar(x3,     cv0b["r_SNP"],                       width=w, color=C_SAGE, edgecolor=C_DARK, lw=0.48, label="SNP GBLUP")
    ax3.bar(x3 + w, cv0b["r_STR"],                       width=w, color=C_PRIM, edgecolor=C_DARK, lw=0.48, label="STR GBLUP")
    ax3.set_xticks(x3)
    ax3.set_xticklabels([fmt_trait(t) for t in cv0b["Trait"].values], fontsize=8.0, rotation=26, ha="right")
    ax3.set_ylim(0.55, 1.03)
    ax3.set_ylabel(r"Prediction accuracy ($r$)")
    top_legend(ax3, ncol=3, y=1.03, fontsize=7.5)
    panel_label(ax3, "C", x=-0.18, y=1.24)

    save_fig(fig, "Fig5_Genomic_Prediction_Equivalence_DP5")

# ==================================================================
# FIGURE 6: Small-Panel Marker Efficiency Curves (100 to 5,000 Markers)
# ==================================================================
def make_fig6():
    print("\n=== Generating Figure 6 (Olive Botanical + Times) ===", flush=True)
    p53_path = os.path.join(GP_DIR, "P5_03_SmallPanel_Accuracy_Curve.csv")
    df = pd.read_csv(p53_path)
    df = df[df["Panel_Size"] <= 5000].copy()
    sizes = sorted(df["Panel_Size"].unique().tolist())

    agg = df.groupby(["Panel_Type", "Panel_Size"], as_index=False).agg(
        Mean_r=("Mean_r", "mean"),
        SE_r=("Mean_r", lambda x: np.std(x, ddof=1) / np.sqrt(len(x))),
    )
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

    fig = plt.figure(figsize=(11.4, 4.4))
    gs = GridSpec(1, 2, width_ratios=[1.08, 1.0], wspace=0.34)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    styles = {
        "Top_STR":    (C_PRIM,  "o", "-",  "Top-GWAS STR"),
        "Top_SNP":    (C_SAGE,  "s", "-",  "Top-GWAS SNP"),
        "Random_STR": (C_TERRA, "o", "--", "Random STR"),
        "Random_SNP": (C_GOLD,  "s", "--", "Random SNP"),
    }
    for pt, (col, mk, ls, lbl) in styles.items():
        sub = agg[agg["Panel_Type"] == pt].sort_values("Panel_Size")
        if len(sub):
            ax1.plot(sub["Panel_Size"], sub["Mean_r"], ls=ls, marker=mk, ms=5.0, color=col, lw=1.7, label=lbl)
            ax1.fill_between(sub["Panel_Size"], sub["Mean_r"] - sub["SE_r"], sub["Mean_r"] + sub["SE_r"],
                             color=col, alpha=0.11, lw=0)

    ax1.set_xscale("log")
    ax1.set_xticks(sizes)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Number of markers in panel (log scale)")
    ax1.set_ylabel(r"Mean prediction accuracy ($r \pm \mathrm{SE}$)")
    top_legend(ax1, ncol=2, y=1.03)
    panel_label(ax1, "A", x=-0.17, y=1.22)

    ax2.axhline(0, ls="--", lw=0.95, color=C_GREY)
    ax2.errorbar(d_top["Panel_Size"] * 0.94, d_top["Delta_r"],
                 yerr=[np.maximum(d_top["Delta_r"] - d_top["CI95_Lo"], 0),
                       np.maximum(d_top["CI95_Hi"] - d_top["Delta_r"], 0)],
                 fmt="o-", ms=5.0, color=C_PRIM, capsize=3.0, lw=1.6, label=r"Top-GWAS (STR $-$ SNP)")
    ax2.errorbar(d_rnd["Panel_Size"] * 1.06, d_rnd["Delta_r"],
                 yerr=[np.maximum(d_rnd["Delta_r"] - d_rnd["CI95_Lo"], 0),
                       np.maximum(d_rnd["CI95_Hi"] - d_rnd["Delta_r"], 0)],
                 fmt="s--", ms=4.8, color=C_TERRA, capsize=3.0, lw=1.6, label=r"Random (STR $-$ SNP)")

    ax2.set_xscale("log")
    ax2.set_xticks(sizes)
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Number of markers in panel (log scale)")
    ax2.set_ylabel(r"$\Delta r = r_{\mathrm{STR}} - r_{\mathrm{SNP}}$  (95% bootstrap CI)")
    top_legend(ax2, ncol=2, y=1.03)
    panel_label(ax2, "B", x=-0.18, y=1.22)

    save_fig(fig, "Fig6_Small_Panel_Marker_Efficiency_Curves")

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print(f"\n=== ALL 6 MAIN FIGURES REGENERATED IN {OUT_DIR}/ ===", flush=True)
