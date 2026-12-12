#!/usr/bin/env python3
"""
Phase 7D-Audit: Compile all peer-review statistical audit tables reproducibly to data/.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm

np.random.seed(42)
from _dna_utils import DATA_DIR as OUT_DATA, CACHE_DIR

# 1. Neutral chr2 sweep harmonic F-test in Experiment B + full 50+10 BH-FDR
eb = pd.read_csv(OUT_DATA / "alphagenome_expB_helical_sweeps.csv")
eb_f = pd.read_csv(OUT_DATA / "alphagenome_expB_harmonic_f_tests.csv")
neut = eb[eb["sweep_id"] == "Neutral_chr2_ctrl"].copy()
print("=== 1. EXPERIMENT B NEUTRAL CHR2 SWEEP HARMONIC F-TESTS (n=" + str(len(neut)) + ") ===")
neut_rows = []
metrics_b = [
    "ATAC_max_abs", "DNASE_max_abs", "CHIP_TF_max_abs", "CHIP_HISTONE_max_abs",
    "RNA_SEQ_max_abs", "CONTACT_MAPS_max_abs", "chromatin_max_abs",
    "ATAC_matched_abs", "DNASE_matched_abs", "CHIP_TF_matched_abs"
]
d = neut["shift_bp"].to_numpy(dtype=float)
# Match exact 4-term nested H0 (1 + d + |d| + d^2) vs H1 (+ cos(2pi*d/10.5) + sin(2pi*d/10.5)) used in script 07
X0 = np.column_stack([np.ones_like(d), d, np.abs(d), d**2])
X1 = np.column_stack([X0, np.cos(2*np.pi*d/10.5), np.sin(2*np.pi*d/10.5)])
for mc in metrics_b:
    if mc not in neut.columns: continue
    y = neut[mc].to_numpy(dtype=float)
    b0, _, _, _ = np.linalg.lstsq(X0, y, rcond=None)
    b1, _, _, _ = np.linalg.lstsq(X1, y, rcond=None)
    ss_tot = np.sum((y - y.mean())**2)
    ss0 = np.sum((y - X0 @ b0)**2)
    ss1 = np.sum((y - X1 @ b1)**2)
    r2_0 = 1 - ss0/ss_tot if ss_tot > 0 else 0.0
    r2_1 = 1 - ss1/ss_tot if ss_tot > 0 else 0.0
    df1, df2 = 2, len(d) - X1.shape[1]
    F = ((ss0 - ss1)/df1) / (ss1/df2) if (df2 > 0 and ss1 > 0) else np.nan
    pF = 1 - stats.f.cdf(F, df1, df2) if np.isfinite(F) else np.nan
    neut_rows.append({"sweep_id": "Neutral_chr2_ctrl", "metric": mc, "n": len(d), "r2_h0": round(r2_0, 4), "r2_h1": round(r2_1, 4), "delta_r2": round(r2_1-r2_0, 4), "F_stat": round(F, 4), "p_F": round(pF, 6)})
df_neut_f = pd.DataFrame(neut_rows)
print(df_neut_f.to_string(index=False))

# Combine with eb_f and compute BH-FDR across all 50 UCE tests and all 60 tests
eb_all = pd.concat([eb_f[["sweep_id", "metric", "n", "r2_h0", "r2_h1", "delta_r2", "F_stat", "p_F"]], df_neut_f], ignore_index=True)
eb_all["q_fdr_60"] = multipletests(eb_all["p_F"].values, method="fdr_bh")[1]
eb_uce = eb_f.copy()
eb_uce["q_fdr_50"] = multipletests(eb_uce["p_F"].values, method="fdr_bh")[1]
eb_all = eb_all.merge(eb_uce[["sweep_id", "metric", "q_fdr_50"]], on=["sweep_id", "metric"], how="left")
eb_all.to_csv(OUT_DATA / "peer_review_expB_fdr_audit.csv", index=False)
print("\nTop 8 Experiment B harmonic F-tests (with 50-test UCE & 60-test all BH-FDR):")
print(eb_all.sort_values("p_F").head(8).to_string(index=False))

# 2. S2 Complete 90-SNV Fisher exact tests for extreme-tail hypersensitivity (>=0.80) and buffering (<0.50)
s2 = pd.read_csv(OUT_DATA / "alphagenome_expD_S2_ecc_saturation.csv")
print("\n=== 2. SIMULATION S2 COMPLETE 90-SNV HYPERSENSITIVITY & BUFFERING TESTS ===")
for thresh, lbl in [(0.80, "ge_0.80 (avalanche tail)"), (0.50, "lt_0.50 (buffered)")]:
    counts = {}
    for w in ["PAX6_w350", "uc108_w290", "CRY1_top_repeat"]:
        arr = s2[s2["target_word"] == w]["snv_to_ko10_ratio"].values
        k = int((arr >= thresh).sum()) if "ge" in lbl else int((arr < thresh).sum())
        counts[w] = (k, len(arr))
    or_pc, p_pc = stats.fisher_exact([[counts["PAX6_w350"][0], counts["PAX6_w350"][1]-counts["PAX6_w350"][0]],
                                      [counts["CRY1_top_repeat"][0], counts["CRY1_top_repeat"][1]-counts["CRY1_top_repeat"][0]]])
    or_pu, p_pu = stats.fisher_exact([[counts["PAX6_w350"][0], counts["PAX6_w350"][1]-counts["PAX6_w350"][0]],
                                      [counts["uc108_w290"][0], counts["uc108_w290"][1]-counts["uc108_w290"][0]]])
    print(f"  {lbl:26s}: PAX6={counts['PAX6_w350']}, uc108={counts['uc108_w290']}, CRY1={counts['CRY1_top_repeat']} | Fisher PAX6 vs CRY1 p={p_pc:.4e} (OR={or_pc:.3f}) | PAX6 vs uc108 p={p_pu:.4e} (OR={or_pu:.3f})")

# Position 1-5 vs 6-10 in CRY1
cry = s2[s2["target_word"] == "CRY1_top_repeat"]
c15 = cry[cry["word_pos_0based"] < 5]["snv_to_ko10_ratio"].values
c610 = cry[cry["word_pos_0based"] >= 5]["snv_to_ko10_ratio"].values
print(f"  CRY1 pos 1-5 (n=15): med={np.median(c15):.4f}, >=0.80={(c15>=0.8).sum()}/15 vs pos 6-10 (n=15): med={np.median(c610):.4f}, >=0.80={(c610>=0.8).sum()}/15, MWU p={stats.mannwhitneyu(c15, c610).pvalue:.4e}")

# 3. VISTA 8-metric BH-FDR (exact 8 plotted metrics in Fig 3D)
vs = pd.read_csv(OUT_DATA / "vista_invivo_benchmark_summary.csv")
plotted8 = ["remap_chip_n_tfs", "encode_chip_n_tfs", "phylop100_mean", "ko_dll_max_nats", "ko_dll_mean_nats", "n_fdr_grammar_words", "phylop470_mean", "jaspar500_frac"]
v8 = vs[vs["metric"].isin(plotted8)].copy()
v8["q_fdr_8"] = multipletests(v8["mwu_p"].values, method="fdr_bh")[1]
print("\n=== 3. VISTA 8-METRIC BH-FDR (FIG 3D) ===")
print(v8[["metric", "auroc", "mwu_p", "q_fdr_8"]].sort_values("mwu_p").to_string(index=False))

# 4. Save clean consolidated peer-review audit summary CSVs
# (a) Exp A 15-test BH-FDR
expA = pd.read_csv(OUT_DATA / "alphagenome_expA_dark_syntax_validation.csv")
rows_a = []
neut_g = "Neutral_Clean_Control"
other_gs = [g for g in expA["group"].unique() if g != neut_g]
for mod_name, mcol in [("RNA_SEQ", "RNA_SEQ_max_abs"), ("CONTACT_MAPS", "CONTACT_MAPS_max_abs"), ("Max_Chromatin", "chromatin_max_abs"), ("ATAC", "ATAC_max_abs"), ("DNASE", "DNASE_max_abs")]:
    nv = expA[expA["group"] == neut_g][mcol].dropna()
    for g in other_gs:
        gv = expA[expA["group"] == g][mcol].dropna()
        _, p2 = stats.mannwhitneyu(gv, nv, alternative="two-sided")
        _, p1 = stats.mannwhitneyu(gv, nv, alternative="greater")
        rows_a.append({"modality": mod_name, "group": g, "n_variants": len(gv), "n_unique_loci": expA[expA["group"]==g]["locus_id"].nunique(),
                       "median": round(float(gv.median()), 6), "neutral_median": round(float(nv.median()), 6),
                       "fold_vs_neutral": round(float(gv.median()/nv.median()), 3), "p_two_sided": p2, "p_one_sided": p1})
df_ea = pd.DataFrame(rows_a)
m15 = df_ea["modality"].isin(["RNA_SEQ", "CONTACT_MAPS", "Max_Chromatin"])
df_ea.loc[m15, "q_fdr_15"] = multipletests(df_ea.loc[m15, "p_two_sided"], method="fdr_bh")[1]
df_ea.to_csv(OUT_DATA / "peer_review_expA_fdr_audit.csv", index=False)

# (b) lentiMPRA 15-test BH-FDR
lmp = pd.read_csv(OUT_DATA / "lentimpra_dark_kmer_gc_controlled.csv")
lmp["q_fdr_15"] = multipletests(lmp["p_kmer_gc_controlled"].values, method="fdr_bh")[1]
lmp.to_csv(OUT_DATA / "lentimpra_dark_kmer_gc_controlled.csv", index=False)

# (c) Check exact total AlphaGenome & Borzoi unique variants now
ag_files = [
    "alphagenome_expA_dark_syntax_validation.csv",
    "alphagenome_expB_helical_sweeps.csv",
    "alphagenome_expC_syntax_and_logic.csv",
    "alphagenome_expD_S1_transplantation.csv",
    "alphagenome_expD_S2_ecc_saturation.csv",
]
ag_dfs = [pd.read_csv(OUT_DATA / f) for f in ag_files]
tot_ag_main = sum(len(d) for d in ag_dfs)
uniq_ag_main = len(set().union(*[set(zip(d["chrom"], d["pos_1based"], d["ref"], d["alt"])) for d in ag_dfs]))
ms = pd.read_csv(OUT_DATA / "alphagenome_expD_S1_multishuffle_audit.csv")
extra_shuf = ms[ms["construct_type"] == "uShuffle_k2"]
bz_files = [
    "borzoi_panelA_three_model_concordance.csv",
    "borzoi_panelB_helical_crossval.csv",
    "borzoi_panelC_z2_symmetry_crossval.csv",
    "borzoi_panelD_transplantation_crossval.csv",
]
tot_bz = sum(len(pd.read_csv(OUT_DATA / f)) for f in bz_files)
print(f"\n=== 4. UPDATED VARIANT TOTALS ===")
print(f"  AlphaGenome primary suite (Exp A-D): {tot_ag_main} evaluations across {uniq_ag_main} unique alleles (+ {len(extra_shuf)} multi-shuffle ensemble replicates = {tot_ag_main + 21} total scored variants)")
print(f"  Borzoi 4-replicate suite (Panels A-D): {tot_bz} variants (A=24, B=17, C=15, D=6)")

# (d) Check per-enzyme freedom on current MPRA constructs
mpra_c = pd.read_csv(OUT_DATA / "mpra_construct_catalog.csv")
enz = {"BsmBI": ["CGTCTC", "GAGACG"], "BsaI": ["GGTCTC", "GAGACC"], "EcoRI": ["GAATTC"], "XbaI": ["TCTAGA"], "SbfI": ["CCTGCAGG"], "AgeI": ["ACCGGT"], "SfiI_prefix": ["GGCC"]}
print("\n=== 5. PER-ENZYME FREEDOM ON MPRA CONSTRUCTS (n=" + str(len(mpra_c)) + ") ===")
for ename, motifs in enz.items():
    has_e = mpra_c["element_seq_170bp"].apply(lambda s: any(m in s for m in motifs))
    print(f"  {ename:12s}: free={(~has_e).sum()}/{len(mpra_c)} ({100*(~has_e).mean():.2f}%), hits={has_e.sum()}")
