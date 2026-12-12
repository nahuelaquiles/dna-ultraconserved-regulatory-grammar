#!/usr/bin/env python3
"""
Phase 7D: Generate all 6 publication-grade multi-panel figures (.png + .svg)
directly from verified data/*.csv tables under dna_grammar_manuscript/,
incorporating all Genome Biology peer-review statistical and visual revisions.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu, fisher_exact
from statsmodels.stats.multitest import multipletests

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

from _dna_utils import PROJECT_ROOT
BASE = str(PROJECT_ROOT)
DATA = os.path.join(BASE, "data")
ASSETS = os.path.join(BASE, "assets")
os.makedirs(ASSETS, exist_ok=True)

PAL = {
    "navy": "#1B4F72",
    "blue": "#2E86C1",
    "sky": "#5DADE2",
    "teal": "#148F77",
    "green": "#229954",
    "amber": "#D68910",
    "orange": "#CA6F1E",
    "red": "#C0392B",
    "crimson": "#922B21",
    "purple": "#7D3C98",
    "gray": "#5D6D7E",
    "lightgray": "#ABB2B9",
    "pale": "#EAEDED",
}


def save_pair(fig, stem):
    png_path = os.path.join(ASSETS, f"{stem}.png")
    svg_path = os.path.join(ASSETS, f"{stem}.svg")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png ({os.path.getsize(png_path):,} B) and .svg ({os.path.getsize(svg_path):,} B)")


def add_panel_label(ax, label, x=-0.13, y=1.08):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=12.5, fontweight="bold",
            va="top", ha="left", color="#111111")


# ==============================================================================
# FIGURE 1: Hypothesis 1 — Genome-Wide Memorization, AUROC & 3-Model Concordance
# ==============================================================================
def make_fig1():
    mem = pd.read_csv(f"{DATA}/evo2_genomewide_memorization.csv")
    t1 = pd.read_csv(f"{DATA}/theorem1_memorization_diagnostics.csv")
    bzA = pd.read_csv(f"{DATA}/borzoi_panelA_three_model_concordance.csv")
    corr = pd.read_csv(f"{DATA}/three_model_concordance_correlations.csv")

    fig = plt.figure(figsize=(15.6, 5.0))
    gs = gridspec.GridSpec(1, 4, width_ratios=[1.38, 1.18, 1.08, 1.05], wspace=0.52)

    # Panel A: Evo 2 KO penalty distribution across cohorts
    axA = fig.add_subplot(gs[0])
    groups_spec = [
        ("Bejerano\n(n=325)", mem[mem["category"] == "UCE_bejerano_nonexonic"], PAL["navy"]),
        ("Pilot\n(n=12)", mem[mem["category"] == "UCE_study2_anchor"], PAL["blue"]),
        ("Neutral\n(n=60)", mem[mem["category"] == "neutral_clean_control"], PAL["gray"]),
        ("LINE-1\n(n=20)", mem[(mem["category"] == "repeat_control") & (mem["subcategory"] == "LINE_L1")], PAL["amber"]),
        ("ERVL\n(n=20)", mem[(mem["category"] == "repeat_control") & (mem["subcategory"] == "LTR_ERVL_MaLR")], PAL["orange"]),
        ("Alu\n(n=20)", mem[(mem["category"] == "repeat_control") & (mem["subcategory"] == "SINE_Alu")], PAL["red"]),
    ]
    data_vals = [np.clip(g["ko_dll_mean_nats"].values, -1.0, None) for _, g, _ in groups_spec]
    labels = [lbl for lbl, _, _ in groups_spec]
    colors = [c for _, _, c in groups_spec]
    bp = axA.boxplot(data_vals, positions=np.arange(len(groups_spec)), widths=0.52,
                     patch_artist=True, showfliers=False,
                     medianprops=dict(color="white", linewidth=1.6),
                     whiskerprops=dict(linewidth=0.9), capprops=dict(linewidth=0.9))
    rng = np.random.default_rng(42)
    for idx, (patch, vals, c, (_, g, _)) in enumerate(zip(bp["boxes"], data_vals, colors, groups_spec)):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
        patch.set_edgecolor("#222222")
        jitter = rng.normal(0, 0.08, size=len(vals))
        axA.scatter(np.full(len(vals), idx) + jitter, vals, s=7, color=c, alpha=0.38,
                    edgecolors="none", rasterized=True)
        mem_pct = 100.0 * g["is_memorized"].mean()
        y_top = np.percentile(vals, 95) if len(vals) > 5 else np.max(vals)
        axA.text(idx, min(y_top + 2.2, 33.0), f"{mem_pct:.0f}%", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color=c)

    axA.set_xticks(np.arange(len(groups_spec)))
    axA.set_xticklabels(labels, fontsize=7.1, rotation=0, ha="center")
    axA.set_ylabel("Mean Evo 2-7B KO penalty (nats)")
    axA.set_ylim(-2.0, 36.5)
    axA.set_title("Evo 2 KO & Memorization Rate", pad=10)
    axA.text(0.98, 0.96, "% = memorized", transform=axA.transAxes, ha="right", va="top",
             fontsize=7.5, style="italic", color="#444444")
    add_panel_label(axA, "A", x=-0.16)

    # Panel B: AUROC heatmap
    axB = fig.add_subplot(gs[1])
    mat_cols = ["auroc_phylop100", "auroc_evo2_ko_mean", "auroc_evo2_ko_max", "auroc_evo2_info", "auroc_jaspar500"]
    col_labels = ["phyloP\n100way", "Evo 2\nKO avg", "Evo 2\nKO max", "Evo 2\ninfo", "JASPAR\n>=500"]
    row_labels = ["UCE vs.\nNeutral", "UCE vs.\nRepeats", "UCE vs.\nAll Ctrls", "VISTA+\nvs. Neg"]
    mat = t1[mat_cols].values
    im = axB.imshow(mat, cmap="RdBu_r", vmin=0.0, vmax=1.0, aspect="auto")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            txt_col = "white" if (v < 0.25 or v > 0.78) else "#111111"
            axB.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8.3,
                     fontweight="bold" if (v <= 0.2 or v >= 0.8) else "normal", color=txt_col)
    axB.set_xticks(np.arange(len(col_labels)))
    axB.set_xticklabels(col_labels, fontsize=7.0)
    axB.set_yticks(np.arange(len(row_labels)))
    axB.set_yticklabels(row_labels, fontsize=7.8)
    axB.set_title("Discrimination AUROC Matrix", pad=10)
    cbar = fig.colorbar(im, ax=axB, fraction=0.046, pad=0.03)
    cbar.set_label("AUROC", fontsize=7.8, labelpad=2)
    cbar.ax.tick_params(labelsize=7.2)
    add_panel_label(axB, "B", x=-0.22)

    grp_colors = {
        "Class_I_Known_Motif": PAL["navy"],
        "Dark_Syntax_SubJ500": PAL["teal"],
        "Dark_Syntax_ZeroJ400": PAL["purple"],
        "Class_III_Evo2_Blind": PAL["sky"],
        "Repeat_Control": PAL["red"],
        "Neutral_Clean_Control": PAL["gray"],
    }
    grp_short = {
        "Class_I_Known_Motif": "Class I (Known)",
        "Dark_Syntax_SubJ500": "Dark (SubJ500)",
        "Dark_Syntax_ZeroJ400": "Dark (ZeroJ400)",
        "Class_III_Evo2_Blind": "Class III (Blind)",
        "Repeat_Control": "Repeat Control",
        "Neutral_Clean_Control": "Neutral Control",
    }

    # Panel C: AlphaGenome vs Borzoi chromatin concordance (including within-UCE n=16)
    axC = fig.add_subplot(gs[2])
    for grp, g in bzA.groupby("group"):
        axC.scatter(g["ag_chromatin_max"], g["bz_chromatin_max"],
                    s=46, color=grp_colors.get(grp, PAL["gray"]),
                    edgecolor="white", linewidth=0.6, alpha=0.92,
                    label=grp_short.get(grp, grp))
    r_all = corr[(corr["subset"] == "All_24") & (corr["metric_x"] == "ag_chromatin_max")].iloc[0]
    r_nr = corr[(corr["subset"] == "NonRepeat_20") & (corr["metric_x"] == "ag_chromatin_max")].iloc[0]
    r_uce = corr[(corr["subset"] == "UCE_Words_16") & (corr["metric_x"] == "ag_chromatin_max")].iloc[0]
    axC.set_xscale("log")
    axC.set_yscale("log")
    axC.set_xlabel("AlphaGenome max chromatin")
    axC.set_ylabel("Borzoi max chromatin |logFC|")
    axC.set_title("AlphaGenome vs. Borzoi", pad=10)
    axC.text(0.04, 0.96,
             f"All (n=24): \u03c1={r_all['spearman_rho']:.2f}, p={r_all['p_value']:.3f}\n"
             f"Non-rep (n=20): \u03c1={r_nr['spearman_rho']:.2f}, p={r_nr['p_value']:.3f}\n"
             f"UCE-only (n=16): \u03c1={r_uce['spearman_rho']:.2f}, p={r_uce['p_value']:.2f}",
             transform=axC.transAxes, ha="left", va="top", fontsize=6.9,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
    add_panel_label(axC, "C", x=-0.22)

    # Panel D: Evo 2-7B vs AlphaGenome decoupling
    axD = fig.add_subplot(gs[3])
    for grp, g in bzA.groupby("group"):
        axD.scatter(g["evo2_ko_dll_nats"], g["ag_chromatin_max"],
                    s=46, color=grp_colors.get(grp, PAL["gray"]),
                    edgecolor="white", linewidth=0.6, alpha=0.92,
                    label=grp_short.get(grp, grp))
    r_e2 = corr[(corr["subset"] == "All_24") & (corr["metric_x"] == "evo2_ko_dll_nats") & (corr["metric_y"] == "ag_chromatin_max")].iloc[0]
    axD.set_yscale("log")
    axD.set_xlabel("Evo 2-7B KO penalty (nats)")
    axD.set_ylabel("AlphaGenome max chromatin")
    axD.set_title("Evo 2 vs. AlphaGenome", pad=10)
    axD.text(0.04, 0.96,
             f"All (n=24): \u03c1={r_e2['spearman_rho']:.2f}, p={r_e2['p_value']:.2f}\n(Decoupled)",
             transform=axD.transAxes, ha="left", va="top", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
    add_panel_label(axD, "D", x=-0.22)

    handles, leg_labels = axC.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.52, -0.09), fontsize=8.0, handletextpad=0.4, columnspacing=1.1)

    save_pair(fig, "fig1_theorem1_memorization_and_concordance")


# ==============================================================================
# FIGURE 2: Cryptanalysis, FFT Periodogram, Dark Taxonomy & lentiMPRA 6-mers
# ==============================================================================
def make_fig2():
    qft = pd.read_csv(f"{DATA}/qft_fft_periodogram.csv")
    cry = pd.read_csv(f"{DATA}/cryptanalytic_forensics_summary.csv")
    words = pd.read_csv(f"{DATA}/genomewide_grammar_words.csv")
    kmers = pd.read_csv(f"{DATA}/dark_syntax_recurrent_kmers.csv")
    mpra = pd.read_csv(f"{DATA}/lentimpra_dark_kmer_gc_controlled.csv")
    if "q_fdr_15" not in mpra.columns:
        mpra["q_fdr_15"] = multipletests(mpra["p_kmer_gc_controlled"].values, method="fdr_bh")[1]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0))
    plt.subplots_adjust(wspace=0.30, hspace=0.38)

    # Panel A: Discrete Fourier (FFT) 10.5 bp periodogram
    axA = axes[0, 0]
    u = qft[qft["group"] == "UCE_bejerano_all"].sort_values("period_bp")
    n = qft[qft["group"] == "neutral_clean"].sort_values("period_bp")
    axA.plot(u["period_bp"], u["ww_power"], color=PAL["navy"], lw=2.0, label="UCE WW (n=325)")
    axA.plot(u["period_bp"], u["ww_ushuffle_null"], color=PAL["sky"], lw=1.4, ls="--", label="UCE WW uShuffle null")
    axA.plot(n["period_bp"], n["ww_power"], color=PAL["gray"], lw=1.4, ls=":", label="Neutral WW (n=60)")
    axA.plot(u["period_bp"], u["evo2_info_power"], color=PAL["red"], lw=1.8, label="UCE Evo 2 info")
    axA.axvline(10.5, color="#333333", ls="-.", lw=1.0, alpha=0.75)
    axA.annotate("10.5 bp trend\n(detrended p_perm = 0.086, ns)\nEvo 2 info = 0.63",
                 xy=(10.5, 1.99), xytext=(11.8, 2.12),
                 fontsize=7.4, fontweight="bold", color=PAL["navy"],
                 arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=1.0))
    axA.set_xlim(2.5, 25.0)
    axA.set_ylim(0.35, 2.55)
    axA.set_xlabel("Period (bp)")
    axA.set_ylabel("Normalized FFT power")
    axA.set_title("Discrete Fourier (FFT) Periodogram", pad=8)
    axA.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.5)
    add_panel_label(axA, "A")

    # Panel B: Cryptanalytic H6 block entropy vs dinucleotide null + equal-bp excess MI callout
    axB = axes[0, 1]
    order_g = ["UCE_bejerano_nonmem", "UCE_bejerano_memorized", "neutral_clean",
               "repeat_LTR_ERVL", "repeat_LINE_L1", "repeat_SINE_Alu"]
    short_g = ["UCE\nNon-Mem", "UCE\nMemorized", "Clean\nNeutral", "LTR/\nERVL", "LINE-1", "SINE/\nAlu"]
    sub = cry.set_index("group").loc[order_g]
    x = np.arange(len(order_g))
    w = 0.36
    axB.bar(x - w/2, sub["H6_bits_per_bp"], w, color=PAL["teal"], edgecolor="#222222", lw=0.7, label="Observed $H_6$")
    axB.bar(x + w/2, sub["H6_null_bits_per_bp"], w, color=PAL["lightgray"], edgecolor="#222222", lw=0.7, label="uShuffle null $H_6$")
    for i, (obs, nul) in enumerate(zip(sub["H6_bits_per_bp"], sub["H6_null_bits_per_bp"])):
        diff = obs - nul
        axB.text(i, max(obs, nul) + 0.010, f"{diff:+.2f}", ha="center", va="bottom",
                 fontsize=7.5, fontweight="bold" if abs(diff) > 0.05 else "normal",
                 color=PAL["crimson"] if diff < -0.05 else "#333333")
    axB.text(0.03, 0.25,
             "Equal-bp (4.5 kb) excess MI (lags 10–50):\n"
             "• SINE/Alu: +0.00775 bits (95% CI 0.0074–0.0081)\n"
             "• LTR/ERVL: +0.00053 bits | LINE-1: +0.00021\n"
             "• UCE Non-Mem: +0.00001 bits (near zero)",
             transform=axB.transAxes, ha="left", va="bottom", fontsize=7.0,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#CCCCCC", alpha=0.94))
    axB.set_xticks(x)
    axB.set_xticklabels(short_g, fontsize=8.0)
    axB.set_ylim(1.62, 2.02)
    axB.set_ylabel("6-mer Shannon entropy (bits/bp)")
    axB.set_title("SINE/Alu 6-mer Entropy Deficit & Excess MI", pad=8)
    axB.legend(loc="lower left", frameon=True, facecolor="white", fontsize=7.6)
    add_panel_label(axB, "B")

    # Panel C: 5-Tier Dark-Syntax Taxonomy
    axC = axes[1, 0]
    bej = words[(words["category"] == "UCE_bejerano_nonexonic") & (~words["is_repeatmasker"])]
    tier_spec = [
        ("Class_IIb_ChIP_Dark_SubJ500", "Sub-thresh ChIP+ (J400–499)", PAL["teal"]),
        ("Class_I_Known_Motif", "Known Motif (JASPAR>=500)", PAL["navy"]),
        ("Class_IIb_ChIP_Dark_ZeroJ400", "Strictly Motifless (ZeroJ400)", PAL["purple"]),
        ("Class_IIa_SubThresh_Dark_J400_499", "Sub-thresh No-ChIP (J400–499)", PAL["amber"]),
        ("Class_IV_Unconserved", "Unconserved (phyloP<2)", PAL["gray"]),
    ]
    counts = [int((bej["taxonomy_5tier"] == k).sum()) for k, _, _ in tier_spec]
    total_nr = len(bej)
    pcts = [100.0 * c / total_nr for c in counts]
    y_pos = np.arange(len(tier_spec))
    bars = axC.barh(y_pos, counts, color=[col for _, _, col in tier_spec],
                    edgecolor="#222222", lw=0.7, height=0.62)
    for bar, cnt, pct in zip(bars, counts, pcts):
        axC.text(cnt + 14, bar.get_y() + bar.get_height()/2, f"{cnt} ({pct:.1f}%)",
                 va="center", ha="left", fontsize=8.1, fontweight="bold")
    axC.set_yticks(y_pos)
    axC.set_yticklabels([lbl for _, lbl, _ in tier_spec], fontsize=8.0)
    axC.invert_yaxis()
    axC.set_xlim(0, max(counts) * 1.32)
    axC.set_xlabel("Non-repeat Bejerano FDR grammar words (n = 1,065)")
    axC.set_title("Calibrated Word Taxonomy (78/325 UCEs)", pad=8)
    axC.text(0.97, 0.10,
             "Sub-threshold (<J500): 723 (67.9%)\nStrictly motifless (ZeroJ400): 70 (6.6%)\n76/78 word-bearing UCEs memorized",
             transform=axC.transAxes, ha="right", va="bottom", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#F4F6F6", edgecolor=PAL["teal"]))
    add_panel_label(axC, "C")

    # Panel D: Top 5 BH-FDR<0.05 Dark 6-mers in GC-controlled human lentiMPRA (with 15-test BH-FDR!)
    axD = axes[1, 1]
    top5 = kmers[kmers["q_fdr"] < 0.05]["canonical_6mer"].tolist()
    enrich_map = dict(zip(kmers["canonical_6mer"], kmers["fold_enrichment"]))
    ct_spec = [("WTC11", PAL["purple"], -0.24), ("HepG2", PAL["blue"], 0.0), ("K562", PAL["amber"], 0.24)]
    y_base = np.arange(len(top5))
    axD.axvline(0.0, color="#333333", lw=0.9, ls="--")
    for ct, col, off in ct_spec:
        sub_m = mpra[mpra["cell_type"] == ct].set_index("canonical_6mer").loc[top5]
        betas = sub_m["beta_kmer_gc_controlled"].values
        ci = 1.96 * sub_m["se_kmer"].values
        pvals = sub_m["p_kmer_gc_controlled"].values
        qvals = sub_m["q_fdr_15"].values
        axD.errorbar(betas, y_base + off, xerr=ci, fmt="o", color=col, markersize=5.5,
                     capsize=3, elinewidth=1.4, label=ct)
        for j, (b, c_i, p, q) in enumerate(zip(betas, ci, pvals, qvals)):
            if q < 1e-3:
                star = "***"
            elif q < 1e-2:
                star = "**"
            elif q < 0.05:
                star = "*"
            elif p < 0.05:
                star = "†"
            else:
                star = ""
            if star:
                x_txt = b + c_i + 0.008 if b >= 0 else b - c_i - 0.008
                ha = "left" if b >= 0 else "right"
                axD.text(x_txt, y_base[j] + off, star, va="center", ha=ha, fontsize=7.6, color=col, fontweight="bold")
    axD.set_yticks(y_base)
    axD.set_yticklabels([f"{k} ({enrich_map[k]:.1f}\u00d7)" for k in top5], fontsize=8.3, fontweight="bold")
    axD.set_ylim(4.95, -0.55)
    axD.set_xlim(-0.23, 0.23)
    axD.set_xlabel("GC-controlled human lentiMPRA effect (\u03b2 log2 RNA/DNA \u00b1 95% CI)")
    axD.set_title("Candidate Dark 6-mers in Human lentiMPRA", pad=8)
    axD.text(0.02, 0.025, "15-test BH-FDR: * q<0.05, ** q<0.01, *** q<1e-3; \u2020 nominal p<0.05",
             transform=axD.transAxes, ha="left", va="bottom", fontsize=6.6, color="#444444")
    axD.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.6)
    add_panel_label(axD, "D")

    save_pair(fig, "fig2_cryptanalysis_dark_syntax_mpra")


# ==============================================================================
# FIGURE 3: Human gnomAD v4 Purifying Selection, GWAS/ClinVar & VISTA In Vivo
# ==============================================================================
def make_fig3():
    loc = pd.read_csv(f"{DATA}/gnomad_locus_selection.csv")
    comp = pd.read_csv(f"{DATA}/gnomad_compartment_selection_summary.csv")
    gw = pd.read_csv(f"{DATA}/gwas_uce_mapped_variants.csv")
    vista = pd.read_csv(f"{DATA}/vista_invivo_benchmark_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0))
    plt.subplots_adjust(wspace=0.30, hspace=0.40)

    # Panel A: gnomAD v4 Locus SNV density + CpG-confounded Memorization Paradox
    axA = axes[0, 0]
    bej = loc[loc["category"] == "UCE_bejerano_nonexonic"]
    neu = loc[loc["category"] == "neutral_clean_control"]
    grp_data = [
        ("UCE Non-Mem\n(n=239)", bej[~bej["is_memorized"]]["core_snv_per_kb"].values, PAL["navy"]),
        ("UCE Mem\n(n=86)", bej[bej["is_memorized"]]["core_snv_per_kb"].values, PAL["red"]),
        ("UCE Flank\n(n=325)", bej["flank200_snv_per_kb"].values, PAL["amber"]),
        ("Neutral\n(n=60)", neu["core_snv_per_kb"].values, PAL["gray"]),
    ]
    bp = axA.boxplot([d for _, d, _ in grp_data], positions=np.arange(len(grp_data)),
                     widths=0.52, patch_artist=True, showfliers=False,
                     medianprops=dict(color="white", lw=1.7))
    rng = np.random.default_rng(7)
    for i, (patch, (_, vals, col)) in enumerate(zip(bp["boxes"], grp_data)):
        patch.set_facecolor(col)
        patch.set_alpha(0.84)
        patch.set_edgecolor("#222222")
        axA.scatter(np.full(len(vals), i) + rng.normal(0, 0.08, len(vals)), vals,
                    s=8, color=col, alpha=0.32, edgecolors="none", rasterized=True)
        axA.text(i, np.median(vals) + 4, f"{np.median(vals):.1f}", ha="center", va="bottom",
                 fontsize=7.6, color="white", fontweight="bold")
    axA.plot([0, 0, 1, 1], [308, 316, 316, 308], lw=0.9, color="#222222")
    axA.text(0.55, 319, "Raw p = 1.95e-3\nCpG/flank-adj p = 0.67 (ns)", ha="center", va="bottom",
             fontsize=6.9, fontweight="bold", color=PAL["crimson"])
    axA.plot([0, 0, 3, 3], [364, 372, 372, 364], lw=0.9, color="#222222")
    axA.text(1.5, 375, "All UCE vs. Neutral: p = 1.15e-6", ha="center", va="bottom", fontsize=7.5, color="#222222")
    axA.set_xticks(np.arange(len(grp_data)))
    axA.set_xticklabels([l for l, _, _ in grp_data], fontsize=8.0)
    axA.set_ylim(60, 408)
    axA.set_ylabel("Human gnomAD v4 SNVs / kb")
    axA.set_title("Human Purifying Selection & CpG Confounding", pad=8)
    add_panel_label(axA, "A")

    # Panel B: Compartment non-CpG SNVs & Indel depletion (paired within-UCE & cluster bootstrap)
    axB = axes[0, 1]
    c_order = [
        ("Neutral_Clean_Core", "Neutral\nCore"),
        ("UCE_Outer_Flank_100bp", "UCE\n±100bp"),
        ("UCE_Core_Flanking_NonWord", "UCE Core\nNon-Word"),
        ("UCE_ClassI_KnownMotif", "Class I\nKnown"),
        ("UCE_ClassII_Dark_All", "Class II\nDark All"),
        ("UCE_ClassII_Dark_ZeroJ400", "Dark\nZeroJ400"),
    ]
    c_sub = comp.set_index("compartment").loc[[k for k, _ in c_order]]
    x = np.arange(len(c_order))
    axB2 = axB.twinx()
    axB2.spines["top"].set_visible(False)
    w = 0.38
    axB.bar(x - w/2, c_sub["snv_noncpg_per_kb"], w, color=PAL["blue"], edgecolor="#222222", lw=0.7)
    axB2.bar(x + w/2, c_sub["indel_per_kb"], w, color=PAL["teal"], edgecolor="#222222", lw=0.7)
    for i, (s, ind) in enumerate(zip(c_sub["snv_noncpg_per_kb"], c_sub["indel_per_kb"])):
        axB.text(i - w/2, s + 2.5, f"{s:.0f}", ha="center", va="bottom", fontsize=7.2, color=PAL["navy"], fontweight="bold")
        axB2.text(i + w/2, ind + 0.6, f"{ind:.1f}", ha="center", va="bottom", fontsize=7.2, color=PAL["teal"], fontweight="bold")
    axB.set_xticks(x)
    axB.set_xticklabels([lbl for _, lbl in c_order], fontsize=7.6)
    axB.set_ylim(100, 228)
    axB2.set_ylim(0, 44)
    axB.set_ylabel("Non-CpG SNVs / kb", color=PAL["navy"])
    axB2.set_ylabel("Indels / kb", color=PAL["teal"])
    axB.set_title("Dark-Syntax Compartment Selection", pad=8)
    axB.text(0.02, 0.96,
             "Locus-level Dark Indel depletion:\n"
             "• Paired within-UCE (n=71): p = 0.011\n"
             "• vs Neutral Core boot RR = 0.75 (p = 0.035)",
             transform=axB.transAxes, ha="left", va="top", fontsize=6.9, fontweight="bold",
             color=PAL["teal"], bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=PAL["teal"], alpha=0.94))
    handles = [Patch(facecolor=PAL["blue"], edgecolor="#222222", label="Non-CpG SNVs/kb"),
               Patch(facecolor=PAL["teal"], edgecolor="#222222", label="Indels/kb")]
    axB.legend(handles=handles, loc="upper right", frameon=True, facecolor="white", fontsize=7.2)
    add_panel_label(axB, "B")

    # Panel C: GWAS flanking variants & Poisson null baseline
    axC = axes[1, 0]
    dists_kb = gw["distance_to_uce_bp"].values / 1000.0
    bins = np.linspace(0, 50, 26)
    axC.hist(dists_kb, bins=bins, color=PAL["purple"], alpha=0.82, edgecolor="white", lw=0.6)
    axC.axvline(0.0, color=PAL["crimson"], lw=2.0, ls="-")
    axC.axvspan(0, 5.0, color=PAL["amber"], alpha=0.14, label="±5 kb flank (48 unique rsIDs; 97 pairs)")
    axC.annotate("0 GWAS hits in 85.96 kb cores\n(Poisson null E=1.24, P=0.289, ns)",
                 xy=(0.2, 65), xytext=(5.5, 67),
                 fontsize=7.6, fontweight="bold", color=PAL["crimson"],
                 arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.2))
    axC.text(0.97, 0.94,
             "Nearest UKB/GWAS flanking loci:\n"
             "• rs2909 (TSHZ3, 249 bp): FEV1/FVC\n"
             "• rs10255943 (FOXP2, 412 bp): Insomnia\n"
             "• rs71149745 (FOXP2, 675 bp): UKB IGF-1\n"
             "Total ±50 kb: 364 unique rsIDs (1,033 pairs)",
             transform=axC.transAxes, ha="right", va="top", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#CCCCCC"))
    axC.set_ylim(0, 108)
    axC.set_xlabel("Distance from UCE boundary (kb)")
    axC.set_ylabel("GWAS Catalog SNP-trait-UCE pairs")
    axC.set_title("GWAS Variants Flanking Non-Exonic UCEs", pad=8)
    axC.legend(loc="center right", bbox_to_anchor=(0.98, 0.56), frameon=True, facecolor="white", fontsize=7.2)
    add_panel_label(axC, "C")

    # Panel D: VISTA in vivo enhancer validation AUROCs (with 8-metric BH-FDR!)
    axD = axes[1, 1]
    v_keep = ["remap_chip_n_tfs", "encode_chip_n_tfs", "phylop100_mean",
              "ko_dll_max_nats", "ko_dll_mean_nats", "n_fdr_grammar_words",
              "info_bits_mean", "jaspar500_frac"]
    v_sub = vista.set_index("metric").loc[v_keep].reset_index()
    v_sub["q_fdr_8"] = multipletests(v_sub["mwu_p"].values, method="fdr_bh")[1]
    y = np.arange(len(v_sub))
    bar_cols = [PAL["teal"] if q < 0.05 else (PAL["sky"] if p < 0.05 else PAL["lightgray"])
                for p, q in zip(v_sub["mwu_p"], v_sub["q_fdr_8"])]
    axD.axvline(0.5, color="#333333", ls="--", lw=1.0)
    axD.barh(y, v_sub["auroc"] - 0.5, left=0.5, color=bar_cols, edgecolor="#222222", lw=0.7, height=0.62)
    for i, row in v_sub.iterrows():
        if row["q_fdr_8"] < 0.05:
            sig = f"* q={row['q_fdr_8']:.3f}"
        elif row["mwu_p"] < 0.05:
            sig = f"† q={row['q_fdr_8']:.2f}"
        else:
            sig = "ns"
        x_t = row["auroc"] + 0.005 if row["auroc"] >= 0.5 else row["auroc"] - 0.005
        ha = "left" if row["auroc"] >= 0.5 else "right"
        axD.text(x_t, i, f"{row['auroc']:.3f} ({sig})", va="center", ha=ha, fontsize=7.4,
                 fontweight="bold" if row["q_fdr_8"] < 0.05 else "normal")
    axD.set_yticks(y)
    axD.set_yticklabels(v_sub["label"], fontsize=7.9)
    axD.set_ylim(8.25, -0.60)
    axD.set_xlim(0.36, 0.72)
    axD.set_xlabel("AUROC (VISTA+ n=143 vs. VISTA- n=127)")
    axD.set_title("In Vivo Transgenic Enhancer Benchmark", pad=8)
    axD.text(0.02, 0.025, "* q<0.05 (8-test BH-FDR); \u2020 nominal p<0.05", transform=axD.transAxes,
             ha="left", va="bottom", fontsize=6.7, color="#444444")
    add_panel_label(axD, "D")

    save_pair(fig, "fig3_human_population_clinical_vista")


# ==============================================================================
# FIGURE 4: AlphaGenome 1 Mb Multimodal Dark-Syntax Validation (Exp A, N=72)
# ==============================================================================
def make_fig4():
    expA = pd.read_csv(f"{DATA}/alphagenome_expA_dark_syntax_validation.csv")
    ea_fdr = pd.read_csv(f"{DATA}/peer_review_expA_fdr_audit.csv")
    neu = expA[expA["group"] == "Neutral_Clean_Control"]

    grp_order = [
        ("Class_I_Known_Motif", "Class I\nKnown\n(n=12)", PAL["navy"]),
        ("Dark_Syntax_SubJ500", "Dark\nSubJ500\n(n=16)", PAL["teal"]),
        ("Dark_Syntax_ZeroJ400", "Dark\nZeroJ400\n(n=18)", PAL["purple"]),
        ("Class_III_Evo2_Blind", "Class III\nBlind\n(n=8)", PAL["sky"]),
        ("Repeat_Control", "Repeat\nControl\n(n=9)", PAL["red"]),
        ("Neutral_Clean_Control", "Neutral\nControl\n(n=9)", PAL["gray"]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0))
    plt.subplots_adjust(wspace=0.28, hspace=0.40)
    rng = np.random.default_rng(19)

    def box_strip(ax, col, mod_key, ylabel, title, log_y=True, ymax_mult=2.5):
        vals_list = [expA[expA["group"] == k][col].values for k, _, _ in grp_order]
        neu_med = np.median(neu[col].values)
        bp = ax.boxplot(vals_list, positions=np.arange(len(grp_order)), widths=0.52,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", lw=1.6))
        sub_f = ea_fdr[ea_fdr["modality"] == mod_key].set_index("group")
        for i, (patch, vals, (k, _, c)) in enumerate(zip(bp["boxes"], vals_list, grp_order)):
            patch.set_facecolor(c)
            patch.set_alpha(0.84)
            patch.set_edgecolor("#222222")
            ax.scatter(np.full(len(vals), i) + rng.normal(0, 0.08, len(vals)), vals,
                       s=18, color=c, alpha=0.65, edgecolor="white", lw=0.4)
            fold = np.median(vals) / neu_med
            if k != "Neutral_Clean_Control":
                p2 = sub_f.loc[k, "p_two_sided"]
                q15 = sub_f.loc[k, "q_fdr_15"]
                if q15 < 0.01:
                    sig = "**"
                elif q15 < 0.05:
                    sig = "*"
                elif p2 < 0.05:
                    sig = "†"
                else:
                    sig = "ns"
                y_pos = np.max(vals) * (1.22 if log_y else 1.07)
                ax.text(i, y_pos, f"{fold:.2f}\u00d7\n({sig})", ha="center", va="bottom",
                        fontsize=7.3, fontweight="bold" if q15 < 0.05 else "normal",
                        color=c if q15 < 0.05 else "#555555")
        if log_y:
            ax.set_yscale("log")
        ax.set_xticks(np.arange(len(grp_order)))
        ax.set_xticklabels([l for _, l, _ in grp_order], fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ymin, ymax = ax.get_ylim()
        if log_y:
            ax.set_ylim(ymin * 0.56, ymax * ymax_mult)
        else:
            ax.set_ylim(ymin, ymax * ymax_mult)

    box_strip(axes[0, 0], "RNA_SEQ_max_abs", "RNA_SEQ", "1 Mb RNA-seq max |effect|",
              "Long-Range Transcriptional Impact (RNA-seq)", log_y=True, ymax_mult=2.8)
    axes[0, 0].text(0.02, 0.03, "Two-sided 15-test BH-FDR: ** q<0.01, * q<0.05, † nominal p<0.05",
                    transform=axes[0, 0].transAxes, fontsize=6.7, color="#444444")
    add_panel_label(axes[0, 0], "A")

    box_strip(axes[0, 1], "CONTACT_MAPS_max_abs", "CONTACT_MAPS", "1 Mb 3D Contact Map max |effect|",
              "3D Chromatin Looping Impact (Contact Maps)", log_y=True, ymax_mult=2.6)
    axes[0, 1].text(0.98, 0.03, "ZeroJ400 vs. Class I: p = 5.28e-5",
                    transform=axes[0, 1].transAxes, ha="right", fontsize=7.0, style="italic", color=PAL["purple"])
    add_panel_label(axes[0, 1], "B")

    box_strip(axes[1, 0], "chromatin_max_abs", "Max_Chromatin", "Max chromatin |effect| (ATAC/DNase/ChIP)",
              "Local Chromatin Disruption (ns vs. Neutral)", log_y=True, ymax_mult=2.6)
    axes[1, 0].text(0.98, 0.03, "Direct ZeroJ400 vs. Class I: p = 0.0016",
                    transform=axes[1, 0].transAxes, ha="right", fontsize=7.0, style="italic", color=PAL["purple"])
    add_panel_label(axes[1, 0], "C")

    # Panel D: Signed LoF Polarity vs Repeat De-Repression (with Fisher exact p vs Repeat)
    axD = axes[1, 1]
    y = np.arange(len(grp_order))
    rep_atac_lof = int((expA[expA["group"] == "Repeat_Control"]["ATAC_signed_top"] < 0).sum())
    rep_dnase_lof = int((expA[expA["group"] == "Repeat_Control"]["DNASE_signed_top"] < 0).sum())
    rep_n = int((expA["group"] == "Repeat_Control").sum())
    atac_lof = [100.0 * (expA[expA["group"] == k]["ATAC_signed_top"] < 0).mean() for k, _, _ in grp_order]
    dnase_lof = [100.0 * (expA[expA["group"] == k]["DNASE_signed_top"] < 0).mean() for k, _, _ in grp_order]
    h = 0.34
    axD.barh(y - h/2, atac_lof, h, color=PAL["navy"], edgecolor="#222222", lw=0.7, label="ATAC-seq LoF (< 0)")
    axD.barh(y + h/2, dnase_lof, h, color=PAL["teal"], edgecolor="#222222", lw=0.7, label="DNase-seq LoF (< 0)")
    for i, ((k, _, _), al, dl) in enumerate(zip(grp_order, atac_lof, dnase_lof)):
        sub_k = expA[expA["group"] == k]
        ka = int((sub_k["ATAC_signed_top"] < 0).sum()); kd = int((sub_k["DNASE_signed_top"] < 0).sum()); nk = len(sub_k)
        pa = fisher_exact([[ka, nk-ka], [rep_atac_lof, rep_n-rep_atac_lof]]).pvalue
        pdn = fisher_exact([[kd, nk-kd], [rep_dnase_lof, rep_n-rep_dnase_lof]]).pvalue
        sa = " *" if (k != "Repeat_Control" and pa < 0.05) else ""
        sd = " *" if (k != "Repeat_Control" and pdn < 0.05) else ""
        axD.text(al + 1.5, i - h/2, f"{al:.0f}%{sa}", va="center", ha="left", fontsize=7.5, fontweight="bold",
                 color=PAL["crimson"] if al == 0 else PAL["navy"])
        axD.text(dl + 1.5, i + h/2, f"{dl:.0f}%{sd}", va="center", ha="left", fontsize=7.5, fontweight="bold",
                 color=PAL["crimson"] if dl == 0 else PAL["teal"])
    axD.axvline(50.0, color="#666666", ls="--", lw=0.9)
    axD.set_yticks(y)
    axD.set_yticklabels([l.replace("\n", " ") for _, l, _ in grp_order], fontsize=7.7)
    axD.invert_yaxis()
    axD.set_xlim(0, 92)
    axD.set_xlabel("Fraction of knockouts with Loss-of-Function polarity (%)")
    axD.set_title("UCE LoF Polarity vs. 0% Repeat LoF", pad=8)
    axD.text(0.98, 0.24, "* Fisher p <= 0.012 vs. Repeat (0%)\n(ns vs. Neutral n=9)",
             transform=axD.transAxes, ha="right", va="bottom", fontsize=6.9, color="#444444")
    axD.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.6)
    add_panel_label(axD, "D")

    save_pair(fig, "fig4_alphagenome_multimodal_dark_syntax")


# ==============================================================================
# FIGURE 5: 1 bp Helical-Phase Sweeps & Hypothesis 2 (Z2 Symmetry, 3 Loci in Both Models)
# ==============================================================================
def make_fig5():
    sw = pd.read_csv(f"{DATA}/alphagenome_expB_helical_sweeps.csv")
    bzB = pd.read_csv(f"{DATA}/borzoi_panelB_helical_crossval.csv")
    agC = pd.read_csv(f"{DATA}/alphagenome_expC_epistasis_summary.csv")
    bzC = pd.read_csv(f"{DATA}/borzoi_panelC_z2_symmetry_crossval.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))
    plt.subplots_adjust(wspace=0.30, hspace=0.40)

    # Panel A: AlphaGenome 1 bp helical sweeps (with 50-test UCE BH-FDR!)
    axA = axes[0, 0]
    for s_id, col_m, lbl, c, marker in [
        ("BTRC_ins1", "CHIP_HISTONE_max_abs", "BTRC Histone (F=13.50, q=0.027)", PAL["teal"], "s"),
        ("HOXD13_ins1", "DNASE_matched_abs", "HOXD13 DNase (F=8.64, q=0.046)", PAL["navy"], "o"),
        ("BTRC_ins1", "CHIP_TF_max_abs", "BTRC ChIP-TF (F=6.08, q=0.126)", PAL["amber"], "^"),
    ]:
        sub = sw[(sw["sweep_id"] == s_id) & (sw["shift_bp"].between(-12, 12))].sort_values("shift_bp")
        axA.plot(sub["shift_bp"].values, sub[col_m].values, marker=marker, markersize=4.5, lw=1.6, color=c, label=lbl, alpha=0.9)
    for px in [-10.5, 10.5]:
        axA.axvline(px, color=PAL["green"], ls="--", lw=1.0, alpha=0.65)
    for px in [-5.25, 5.25]:
        axA.axvline(px, color=PAL["red"], ls=":", lw=1.1, alpha=0.65)
    for px, txt, col in [(-5.25, "180°", PAL["red"]), (5.25, "180°", PAL["red"]), (-10.5, "360°", PAL["green"]), (10.5, "360°", PAL["green"])]:
        axA.text(px, 1.13, txt, ha="center", va="bottom", fontsize=7.4, color=col, fontweight="bold")
    axA.text(0.02, 0.975, "Neutral chr2 sweep (n=9): all ns (p >= 0.088)",
             transform=axA.transAxes, ha="left", va="top", fontsize=7.0, style="italic", color="#444444")
    axA.set_xlim(-12.8, 12.8)
    axA.set_ylim(0.0, 1.35)
    axA.set_xlabel("Spacer shift Δ bp (deletion < 0, insertion > 0)")
    axA.set_ylabel("AlphaGenome |effect|")
    axA.set_title("1 bp Helical-Phase Harmonic Fits (AlphaGenome)", pad=8)
    axA.legend(loc="upper right", bbox_to_anchor=(0.99, 0.80), frameon=True, facecolor="white", fontsize=7.0)
    add_panel_label(axA, "A")

    # Panel B: Four-replicate Borzoi sparse spacing sweeps
    axB = axes[0, 1]
    pax = bzB[bzB["sweep_id"] == "PAX6_ins1"].sort_values("shift_bp")
    btr = bzB[bzB["sweep_id"] == "BTRC_ins1"].sort_values("shift_bp")
    axB.plot(pax["shift_bp"], pax["bz_ATAC_max"], marker="o", ms=5.5, lw=2.0, color=PAL["navy"], label="PAX6 ATAC (n=13)")
    axB.plot(pax["shift_bp"], pax["bz_DNASE_max"], marker="s", ms=4.5, lw=1.5, ls="--", color=PAL["sky"], label="PAX6 DNase (n=13)")
    axB.plot(btr["shift_bp"], btr["bz_ATAC_max"], marker="^", ms=6.0, lw=2.0, color=PAL["crimson"], label="BTRC ATAC (n=4)")
    for px in [-10, 10]:
        axB.axvline(px, color=PAL["green"], ls="--", lw=1.0, alpha=0.65)
    for px in [-5, 5]:
        axB.axvline(px, color=PAL["red"], ls=":", lw=1.1, alpha=0.65)
    axB.annotate("180° peak\n(+6 bp ATAC)", xy=(6, 0.06985), xytext=(9.0, 0.077),
                 fontsize=7.4, fontweight="bold", color=PAL["navy"],
                 arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=1.0))
    axB.annotate("360° trough\n(-10 bp)", xy=(-10, 0.02615), xytext=(-9.5, 0.011),
                 fontsize=7.4, fontweight="bold", color=PAL["green"],
                 arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=1.0))
    axB.text(0.98, 0.04, "Sparse 10.5 bp harmonic F-test: ns\n(PAX6 p=0.39; BTRC n=4 p=0.46)",
             transform=axB.transAxes, ha="right", va="bottom", fontsize=6.9, style="italic", color="#444444",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.9))
    axB.set_xlim(-11.5, 16.5)
    axB.set_ylim(0.005, 0.098)
    axB.set_xlabel("Spacer shift Δ bp (deletion < 0, insertion > 0)")
    axB.set_ylabel("Borzoi max |logFC|")
    axB.set_title("Sparse Spacing Sweeps (Borzoi 4-Rep)", pad=8)
    axB.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.2)
    add_panel_label(axB, "B")

    # Panel C: Hypothesis 2 Z2 Symmetry & Order in AlphaGenome
    axC = axes[1, 0]
    ops = ["KO_AB", "Swap_BA", "RC_A_B", "A_RC_B", "Invert_Full_Span"]
    op_labels = ["KO_AB\n(Ref Loss)", "Swap(B,A)\n(Order)", "RC(A), B\n(Chirality)", "A, RC(B)\n(Chirality)", "Inv(A·s·B)\n(Z₂ Flip)"]
    pairs_spec = [
        ("PAX6_w310_w330", "ATAC", "PAX6 w310-w330 (ATAC)", PAL["navy"]),
        ("IRX6_w250_w280", "DNASE", "IRX6 w250-w280 (DNase)", PAL["teal"]),
        ("HOXD13_w630_w660", "DNASE", "HOXD13 w630-w660 (DNase)", PAL["amber"]),
    ]
    x = np.arange(len(ops))
    w = 0.25
    axC.axhline(0, color="#333333", lw=0.8)
    axC.axhline(-100, color="#888888", lw=0.8, ls="--")
    for idx, (pname, mod, lbl, col) in enumerate(pairs_spec):
        row = agC[(agC["pair_name"] == pname) & (agC["modality"] == mod)].iloc[0]
        denom = abs(row["dAB"])
        vals = [
            100.0 * row["dAB"] / denom,
            100.0 * row["Swap_BA_signed"] / denom,
            100.0 * row["RC_A_B_signed"] / denom,
            100.0 * row["A_RC_B_signed"] / denom,
            100.0 * row["Invert_Full_signed"] / denom,
        ]
        axC.bar(x + (idx - 1)*w, vals, w, color=col, edgecolor="#222222", lw=0.6, label=lbl)
        for j, v in enumerate(vals):
            if j in (1, 4):
                va = "bottom" if v >= 0 else "top"
                off = 3.5 if v >= 0 else -4.5
                axC.text(x[j] + (idx - 1)*w, v + off, f"{v:.0f}%", ha="center", va=va,
                         fontsize=6.8, fontweight="bold", color=col)
    axC.set_xticks(x)
    axC.set_xticklabels(op_labels, fontsize=7.5)
    axC.set_ylim(-152, 52)
    axC.set_ylabel("Signed chromatin change (% of |KO_AB|)")
    axC.set_title("Hypothesis 2: Z₂ Symmetry & Order (AlphaGenome)", pad=8)
    axC.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.1)
    add_panel_label(axC, "C")

    # Panel D: Hypothesis 2 independent cross-validation in Borzoi (ALL 3 LOCI!)
    axD = axes[1, 1]
    bz_pairs = [
        ("PAX6_w310_w330", "PAX6 w310-w330 (Z₂ preserved)", PAL["navy"]),
        ("IRX6_w250_w280", "IRX6 w250-w280 (Divergent)", PAL["teal"]),
        ("HOXD13_w630_w660", "HOXD13 w630-w660 (Mixed)", PAL["amber"]),
    ]
    w3 = 0.25
    axD.axhline(0, color="#333333", lw=0.8)
    axD.axhline(-100, color="#888888", lw=0.8, ls="--")
    for idx, (pname, lbl, col) in enumerate(bz_pairs):
        sub = bzC[bzC["pair_name"] == pname].set_index("operation")
        denom = abs(sub.loc["KO_AB", "bz_top_chrom_log_fc"])
        vals = [100.0 * sub.loc[op, "bz_top_chrom_log_fc"] / denom for op in ops]
        axD.bar(x + (idx - 1)*w3, vals, w3, color=col, edgecolor="#222222", lw=0.6, label=lbl)
        for j, v in enumerate(vals):
            if j in (1, 4):
                va = "bottom" if v >= 0 else "top"
                off = 3.5 if v >= 0 else -4.5
                axD.text(x[j] + (idx - 1)*w3, v + off, f"{v:.0f}%", ha="center", va=va,
                         fontsize=6.8, fontweight="bold", color=col)
    axD.set_xticks(x)
    axD.set_xticklabels(op_labels, fontsize=7.5)
    axD.set_ylim(-152, 105)
    axD.set_ylabel("Signed top chromatin logFC (% of |KO_AB|)")
    axD.set_title("Hypothesis 2 Cross-Validation (Borzoi, 3 Loci)", pad=8)
    axD.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.0)
    add_panel_label(axD, "D")

    save_pair(fig, "fig5_helical_phase_and_z2_symmetry")


# ==============================================================================
# FIGURE 6: Forward DNA Simulations (S1 Multi-Shuffle & S2 Complete 90-SNV) + MPRA
# ==============================================================================
def make_fig6():
    ms_sum = pd.read_csv(f"{DATA}/alphagenome_expD_S1_multishuffle_summary.csv").set_index("donor")
    s2 = pd.read_csv(f"{DATA}/alphagenome_expD_S2_ecc_saturation.csv")
    s2_sum = pd.read_csv(f"{DATA}/alphagenome_expD_S2_ecc_summary.csv").set_index("target_word")
    mpra_lib = pd.read_csv(f"{DATA}/mpra_library_summary.csv")

    fig = plt.figure(figsize=(15.4, 5.1))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.32, 1.22, 0.96], wspace=0.46)

    # Panel A: S1 Signed Native vs 5-Replicate uShuffle Mean ± SD (ZERO invalid ratios!)
    axA = fig.add_subplot(gs[0])
    donors = [
        ("PAX6", "PAX6 (60 bp)", PAL["navy"], "Net: +2.75 ATAC\n(Borzoi 912× logD2)"),
        ("IRX6", "IRX6 (60 bp)", PAL["teal"], "Net: +1.62 DNase\n(Borzoi 198× logD2)"),
        ("HOXD13", "HOXD13 (60 bp)", PAL["blue"], "Net: +0.43 ATAC\n+0.21 DNase"),
        ("uc108_ZeroJ400", "uc.108 ZeroJ400", PAL["purple"], "Net: -0.16 ATAC\n(Context-dependent)"),
        ("CRY1_Repeat", "CRY1 Repeat", PAL["red"], "Net: +0.06 / -0.01\n(Matches uShuffle)"),
    ]
    y = np.arange(len(donors))
    h = 0.20
    axA.axvline(0.0, color="#222222", lw=1.0)
    for i, (dkey, lbl, col, note) in enumerate(donors):
        r = ms_sum.loc[dkey]
        # 4 grouped horizontal bars per donor: Native ATAC, uShuffle ATAC (mean±SD), Native DNase, uShuffle DNase (mean±SD)
        axA.barh(i - 1.5*h, r["nat_ATAC"], h, color=col, edgecolor="#222222", lw=0.6)
        axA.barh(i - 0.5*h, r["shuf_ATAC_mean"], h, xerr=r["shuf_ATAC_sd"], color=PAL["lightgray"],
                 edgecolor="#333333", lw=0.5, error_kw=dict(ecolor="#444444", lw=0.8, capsize=2))
        axA.barh(i + 0.5*h, r["nat_DNASE"], h, color=col, alpha=0.45, edgecolor="#222222", lw=0.6, hatch="//")
        axA.barh(i + 1.5*h, r["shuf_DNASE_mean"], h, xerr=r["shuf_DNASE_sd"], color=PAL["pale"],
                 edgecolor="#333333", lw=0.5, hatch="//", error_kw=dict(ecolor="#444444", lw=0.8, capsize=2))
        x_right = max(r["nat_ATAC"], r["nat_DNASE"], r["shuf_ATAC_mean"] + r["shuf_ATAC_sd"], r["shuf_DNASE_mean"] + r["shuf_DNASE_sd"])
        axA.text(max(x_right + 0.10, 1.45) if dkey != "PAX6" else 3.10, i, note,
                 va="center", ha="left", fontsize=6.7, fontweight="bold" if dkey in ("PAX6", "IRX6") else "normal",
                 color=col)
    axA.set_yticks(y)
    axA.set_yticklabels([lbl for _, lbl, _, _ in donors], fontsize=7.9)
    axA.set_ylim(5.55, -0.58)
    axA.set_xlim(-1.1, 4.95)
    axA.set_xlabel("Signed AlphaGenome desert shift (Native vs. 5-rep uShuffle mean ± SD)")
    axA.set_title("S1: Signed Desert Transplantation", pad=10)
    leg_h = [
        Patch(facecolor=PAL["navy"], edgecolor="#222222", label="Native ATAC"),
        Patch(facecolor=PAL["lightgray"], edgecolor="#333333", label="uShuffle ATAC (n=5)"),
        Patch(facecolor=PAL["navy"], alpha=0.45, edgecolor="#222222", hatch="//", label="Native DNase"),
        Patch(facecolor=PAL["pale"], edgecolor="#333333", hatch="//", label="uShuffle DNase (n=5)"),
    ]
    axA.legend(handles=leg_h, loc="lower center", bbox_to_anchor=(0.54, 0.01), frameon=True, facecolor="white", fontsize=6.4, ncol=2)
    add_panel_label(axA, "A", x=-0.20)

    # Panel B: S2 Complete 90-SNV Saturation Mutagenesis (Positions 1-10 across all 3 words!)
    axB = fig.add_subplot(gs[1])
    t_spec = [
        ("PAX6_w350", f"PAX6 w350 (\u03b7={s2_sum.loc['PAX6_w350','snv_to_ko10_median']:.2f}; 6.7% \u22650.8)", PAL["navy"], "o"),
        ("uc108_w290", f"uc.108 w290 (\u03b7={s2_sum.loc['uc108_w290','snv_to_ko10_median']:.2f}; low KO)", PAL["purple"], "s"),
        ("CRY1_top_repeat", f"CRY1 Repeat (\u03b7={s2_sum.loc['CRY1_top_repeat','snv_to_ko10_median']:.2f}; 40% \u22650.8)", PAL["red"], "^"),
    ]
    axB.axhline(1.0, color=PAL["red"], ls="--", lw=0.9, alpha=0.65)
    axB.axhline(0.8, color=PAL["orange"], ls="-.", lw=0.8, alpha=0.65)
    axB.axhline(0.5, color=PAL["teal"], ls=":", lw=1.0, alpha=0.8)
    for tw, lbl, col, mk in t_spec:
        sub = s2[s2["target_word"] == tw]
        pos_agg = sub.groupby("word_pos_0based")["snv_to_ko10_ratio"].agg(["mean", "min", "max"]).reset_index()
        x_p = pos_agg["word_pos_0based"].values + 1
        axB.plot(x_p, pos_agg["mean"], marker=mk, ms=5.0, lw=1.8, color=col, label=lbl)
        axB.fill_between(x_p, pos_agg["min"], pos_agg["max"], color=col, alpha=0.13)
    axB.text(0.98, 0.96,
             "Complete 30/30 SNVs each (n=90):\n"
             "Allele tail (\u22650.8): 2/30 vs 12/30 (p=0.0048)\n"
             "Position-clustered: 2/10 vs 5/10 (p=0.35, ns)\n"
             "Full-word median MWU: p = 0.46 (ns)",
             transform=axB.transAxes, ha="right", va="top", fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
    axB.set_xticks(np.arange(1, 11))
    axB.set_xlim(0.5, 10.5)
    axB.set_ylim(0.0, 1.95)
    axB.set_xlabel("Position within 10 bp grammar word (bp)")
    axB.set_ylabel("Single-SNV / Full-10bp-KO ratio")
    axB.set_title("S2: Complete 90-SNV Saturation Mutagenesis", pad=10)
    axB.legend(loc="lower left", frameon=True, facecolor="white", fontsize=6.7)
    add_panel_label(axB, "B", x=-0.16)

    # Panel C: Synthesis-Ready 230 nt lentiMPRA Library (427 constructs x 15 BCs = 6,405 oligos)
    axC = fig.add_subplot(gs[2])
    mod_names = {
        "Mod1_DarkSyntax_Catalog": "Mod 1: Dark Catalog",
        "Mod2_Helical_Phase_1bp": "Mod 2: 1 bp Helical",
        "Mod3_Z2_Syntax_Logic": "Mod 3: Z₂ & Logic",
        "Mod4_NeutralDesert_Transplant": "Mod 4: Desert S1",
        "Mod5_ECC_SNV_Saturation": "Mod 5: 90-SNV + 3 WT",
    }
    mod_cols = [PAL["teal"], PAL["navy"], PAL["purple"], PAL["blue"], PAL["amber"]]
    y_m = np.arange(len(mpra_lib))
    tot_c = int(mpra_lib["n_constructs"].sum())
    tot_o = int(mpra_lib["n_barcoded_oligos"].sum())
    n_bc = int(round(tot_o / tot_c))
    axC.barh(y_m, mpra_lib["n_barcoded_oligos"], color=mod_cols, edgecolor="#222222", lw=0.7, height=0.60)
    max_o = int(mpra_lib["n_barcoded_oligos"].max())
    for i, row in mpra_lib.iterrows():
        axC.text(row["n_barcoded_oligos"] + max_o * 0.025, i,
                 f"{int(row['n_constructs'])}\u00d7{n_bc} = {int(row['n_barcoded_oligos']):,}",
                 va="center", ha="left", fontsize=7.3, fontweight="bold")
    axC.set_yticks(y_m)
    axC.set_yticklabels([mod_names[m] for m in mpra_lib["module"]], fontsize=7.7)
    axC.invert_yaxis()
    axC.set_xlim(0, max_o * 1.58)
    axC.set_xlabel(f"Barcoded 230 nt oligos ({n_bc} BCs/construct)")
    axC.set_title("Prospective lentiMPRA Design", pad=10)
    axC.text(0.98, 0.36,
             f"Total: {tot_c} constructs\n{tot_o:,} synthesis oligos\n(422 unique 170 bp inserts)\n100% Gibson & SbfI free",
             transform=axC.transAxes, ha="right", va="center", fontsize=6.8,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F6F6", edgecolor="#555555"))
    add_panel_label(axC, "C", x=-0.26)

    save_pair(fig, "fig6_simulations_and_mpra_library")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("All 6 publication figures regenerated cleanly.")
