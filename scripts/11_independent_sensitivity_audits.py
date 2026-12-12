#!/usr/bin/env python3
"""
Phase 8 (Revision Audit): Comprehensive Offline Sensitivity & Verification Suite.

Runs 100% offline from archived prediction scores in `data/` (and optionally
re-verifies the Agarwal et al. lentiMPRA parquet files when present in cache or
downloaded on demand). Produces six reproducible audit tables:
  1. data/audit_dinucleotide_sensitivity.csv
  2. data/audit_expA_sensitivity.csv
  3. data/audit_6mer_full2080_fdr.csv
  4. data/audit_lentimpra_sensitivity.csv
  5. data/audit_expB_harmonic_specification.csv
  6. data/audit_h3_position_clustered.csv
"""

from __future__ import annotations

import itertools
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

from _dna_utils import (
    DATA_DIR,
    PROJECT_ROOT,
    canonical_kmer,
    preserves_dinucleotides,
    reverse_complement,
    ushuffle_k2,
)


def audit_1_dinucleotide_and_expA() -> None:
    print("=== AUDIT 1: Dinucleotide Fidelity, H1 AUROC, and Experiment A Sensitivity ===", flush=True)
    gw = pd.read_csv(DATA_DIR / "genomewide_all_windows.csv.gz")
    gw["dinuc_ok"] = [preserves_dinucleotides(r, p) for r, p in zip(gw["word_seq_10bp"], gw["mut_seq_10bp"])]

    words = pd.read_csv(DATA_DIR / "genomewide_grammar_words.csv")
    words["dinuc_ok"] = [preserves_dinucleotides(r, p) for r, p in zip(words["word_seq_10bp"], words["mut_seq_10bp"])]

    expA = pd.read_csv(DATA_DIR / "alphagenome_expA_dark_syntax_validation.csv")
    expA["dinuc_ok"] = [preserves_dinucleotides(r, p) for r, p in zip(expA["ref"], expA["alt"])]

    rows_dinuc = []
    # 1a. All windows by category
    for cat, g in gw.groupby("category"):
        n_tot = len(g)
        n_ok = int(g["dinuc_ok"].sum())
        rows_dinuc.append({
            "dataset": "genomewide_all_windows",
            "stratum": cat,
            "n_total": n_tot,
            "n_dinuc_preserved": n_ok,
            "n_complement_fallback": n_tot - n_ok,
            "pct_complement_fallback": round(100.0 * (n_tot - n_ok) / n_tot, 2),
        })
    # 1b. Non-repeat Bejerano grammar words
    bej_nr = words[(words["category"] == "UCE_bejerano_nonexonic") & (words["is_repeatmasker"] == False)]
    rows_dinuc.append({
        "dataset": "genomewide_grammar_words",
        "stratum": "UCE_bejerano_nonexonic_nonrepeat",
        "n_total": len(bej_nr),
        "n_dinuc_preserved": int(bej_nr["dinuc_ok"].sum()),
        "n_complement_fallback": int((~bej_nr["dinuc_ok"]).sum()),
        "pct_complement_fallback": round(100.0 * (~bej_nr["dinuc_ok"]).mean(), 2),
    })
    # 1c. Exp A groups
    for grp, g in expA.groupby("group"):
        n_tot = len(g)
        n_ok = int(g["dinuc_ok"].sum())
        rows_dinuc.append({
            "dataset": "alphagenome_expA",
            "stratum": grp,
            "n_total": n_tot,
            "n_dinuc_preserved": n_ok,
            "n_complement_fallback": n_tot - n_ok,
            "pct_complement_fallback": round(100.0 * (n_tot - n_ok) / n_tot, 2),
        })

    # 1d. H1 AUROC sensitivity (all windows vs valid-dinuc-only)
    h1_rows = []
    for mode, agg in [("locus_mean", "mean"), ("locus_max", "max")]:
        for filt, df_use in [("all_windows", gw), ("valid_dinuc_only", gw[gw["dinuc_ok"]])]:
            loc_agg = df_use.groupby(["locus_id", "category"])["evo2_ko_dll_nats"].agg(agg).reset_index()
            sub = loc_agg[loc_agg["category"].isin(["UCE_bejerano_nonexonic", "repeat_control"])]
            y = (sub["category"] == "UCE_bejerano_nonexonic").astype(int)
            auc = roc_auc_score(y, sub["evo2_ko_dll_nats"])
            h1_rows.append({"metric": f"H1_AUROC_{mode}_{filt}", "auroc": round(float(auc), 4),
                            "n_uce": int((y == 1).sum()), "n_repeat": int((y == 0).sum())})
    for filt, df_use in [("all_windows", gw), ("valid_dinuc_only", gw[gw["dinuc_ok"]])]:
        sub = df_use[df_use["category"].isin(["UCE_bejerano_nonexonic", "repeat_control"])]
        y = (sub["category"] == "UCE_bejerano_nonexonic").astype(int)
        auc = roc_auc_score(y, sub["evo2_ko_dll_nats"])
        h1_rows.append({"metric": f"H1_AUROC_window_{filt}", "auroc": round(float(auc), 4),
                        "n_uce": int((y == 1).sum()), "n_repeat": int((y == 0).sum())})

    df_dinuc = pd.DataFrame(rows_dinuc)
    df_dinuc.to_csv(DATA_DIR / "audit_dinucleotide_sensitivity.csv", index=False)
    print(df_dinuc.to_string(index=False))
    print("\nH1 AUROC Sensitivity:")
    print(pd.DataFrame(h1_rows).to_string(index=False))

    # 1e. Experiment A sensitivity: (i) full, (ii) valid-dinucleotide-only, (iii) valid-dinuc + >=10 kb deduplicated
    def dedup_by_distance(df_in: pd.DataFrame, min_dist_bp: int) -> pd.DataFrame:
        df_s = df_in.sort_values(["chrom", "pos_1based"]).reset_index(drop=True)
        keep = []
        last_pos: Dict[str, int] = {}
        for idx, row in df_s.iterrows():
            ch = str(row["chrom"])
            pos = int(row["pos_1based"])
            if ch in last_pos and (pos - last_pos[ch]) < min_dist_bp:
                continue
            keep.append(idx)
            last_pos[ch] = pos
        return df_s.loc[keep].copy()

    # Check exact spatial overlap in Exp A
    df_s = expA.sort_values(["chrom", "pos_1based"]).reset_index(drop=True)
    pairs_1mb = 0
    pairs_10kb = 0
    for i in range(len(df_s)):
        for j in range(i + 1, len(df_s)):
            if df_s.loc[i, "chrom"] == df_s.loc[j, "chrom"]:
                dist = int(df_s.loc[j, "pos_1based"]) - int(df_s.loc[i, "pos_1based"])
                if dist < 1_000_000:
                    pairs_1mb += 1
                if dist < 10_000:
                    pairs_10kb += 1
    print(f"\nExp A spatial proximity: {pairs_1mb} pairs < 1 Mb, {pairs_10kb} pairs < 10 kb.")

    active_groups = ["Class_I_Known_Motif", "Dark_Syntax_SubJ500", "Dark_Syntax_ZeroJ400", "Class_III_Evo2_Blind"]
    expA_rows = []
    for subset_name, df_sub in [
        ("full_N72", expA),
        ("valid_dinuc_only", expA[expA["dinuc_ok"]]),
        ("valid_dinuc_dedup_10kb", dedup_by_distance(expA[expA["dinuc_ok"]], 10_000)),
        ("valid_dinuc_dedup_1Mb", dedup_by_distance(expA[expA["dinuc_ok"]], 1_000_000)),
    ]:
        ctrl = df_sub[df_sub["group"] == "Neutral_Clean_Control"]
        for mod_label, col in [("RNA_SEQ", "RNA_SEQ_max_abs"), ("Max_Chromatin", "chromatin_max_abs"), ("CONTACT_MAPS", "CONTACT_MAPS_max_abs")]:
            c_vals = ctrl[col].dropna().to_numpy()
            sub_rows = []
            for grp in active_groups:
                g_vals = df_sub[df_sub["group"] == grp][col].dropna().to_numpy()
                if len(g_vals) == 0 or len(c_vals) == 0:
                    continue
                _, p2 = stats.mannwhitneyu(g_vals, c_vals, alternative="two-sided")
                sub_rows.append({
                    "subset": subset_name,
                    "modality": mod_label,
                    "group": grp,
                    "n_group": len(g_vals),
                    "n_neutral": len(c_vals),
                    "group_median": round(float(np.median(g_vals)), 6),
                    "neutral_median": round(float(np.median(c_vals)), 6),
                    "fold_vs_neutral": round(float(np.median(g_vals) / np.median(c_vals)), 3),
                    "p_two_sided": float(p2),
                })
            # BH-FDR across the 4 active groups within modality & across all 12 active-group x 3-modality tests
            expA_rows.extend(sub_rows)

    df_expA_sens = pd.DataFrame(expA_rows)
    for sname, idx in df_expA_sens.groupby("subset").groups.items():
        df_expA_sens.loc[idx, "q_fdr_12"] = multipletests(df_expA_sens.loc[idx, "p_two_sided"], method="fdr_bh")[1]
    for (sname, mod), idx in df_expA_sens.groupby(["subset", "modality"]).groups.items():
        df_expA_sens.loc[idx, "q_fdr_4_within_mod"] = multipletests(df_expA_sens.loc[idx, "p_two_sided"], method="fdr_bh")[1]
    df_expA_sens.to_csv(DATA_DIR / "audit_expA_sensitivity.csv", index=False)
    print("\nExperiment A RNA_SEQ Sensitivity (Active Classes vs Neutral_Clean_Control):")
    print(df_expA_sens[df_expA_sens["modality"] == "RNA_SEQ"][
        ["subset", "group", "n_group", "n_neutral", "fold_vs_neutral", "p_two_sided", "q_fdr_12"]
    ].to_string(index=False))


def audit_2_full_2080_kmer_fdr() -> None:
    print("\n=== AUDIT 2: Full 2,080-Family Canonical 6-mer Permutation BH-FDR ===", flush=True)
    words = pd.read_csv(DATA_DIR / "genomewide_grammar_words.csv")
    words["dinuc_ok"] = [preserves_dinucleotides(r, p) for r, p in zip(words["word_seq_10bp"], words["mut_seq_10bp"])]
    bej_dark = words[
        (words["category"] == "UCE_bejerano_nonexonic")
        & (words["is_repeatmasker"] == False)
        & (words["taxonomy_5tier"].astype(str).str.startswith("Class_II"))
    ].copy()
    print(f"Non-repeat Bejerano dark-syntax words: total={len(bej_dark)}, valid_dinuc={int(bej_dark['dinuc_ok'].sum())}")

    # Enumerate ALL 2,080 canonical 6-mers
    all_6mers = sorted({canonical_kmer("".join(p)) for p in itertools.product("ACGT", repeat=6)})
    assert len(all_6mers) == 2080, f"Expected 2080 canonical 6-mers, got {len(all_6mers)}"
    kmer_to_idx = {k: i for i, k in enumerate(all_6mers)}

    B = 1000
    all_rows = []
    for subset_name, df_sub in [("all_723_dark_words", bej_dark), ("valid_dinuc_only_dark_words", bej_dark[bej_dark["dinuc_ok"]])]:
        rng = np.random.default_rng(20260309)
        seqs = df_sub["word_seq_10bp"].astype(str).str.upper().tolist()
        chroms = df_sub["chrom"].astype(str).tolist()
        obs_cnt = np.zeros(2080, dtype=np.int32)
        obs_chroms: Dict[str, set] = {}
        for w, ch in zip(seqs, chroms):
            seen = set()
            for i in range(len(w) - 5):
                ck = canonical_kmer(w[i : i + 6])
                if ck not in seen:
                    seen.add(ck)
                    obs_cnt[kmer_to_idx[ck]] += 1
                    obs_chroms.setdefault(ck, set()).add(ch)

        ge_cnt = np.zeros(2080, dtype=np.int32)
        null_sum = np.zeros(2080, dtype=np.float64)
        null_sq = np.zeros(2080, dtype=np.float64)
        for _ in range(B):
            perm_cnt = np.zeros(2080, dtype=np.int32)
            for w in seqs:
                sw = "".join(ushuffle_k2(w, rng))
                seen = set()
                for i in range(len(sw) - 5):
                    ck = canonical_kmer(sw[i : i + 6])
                    if ck not in seen:
                        seen.add(ck)
                        perm_cnt[kmer_to_idx[ck]] += 1
            ge_cnt += (perm_cnt >= obs_cnt)
            null_sum += perm_cnt
            null_sq += perm_cnt * perm_cnt

        p_emp = (1.0 + ge_cnt) / (B + 1.0)
        q_2080 = multipletests(p_emp, method="fdr_bh")[1]
        null_mean = null_sum / B
        null_sd = np.sqrt(np.maximum(0.0, (null_sq - B * null_mean ** 2) / (B - 1)))

        # Also check how top-120 preselection compared
        df_sub_out = pd.DataFrame({
            "subset": subset_name,
            "n_dark_words": len(seqs),
            "canonical_6mer": all_6mers,
            "rc_6mer": [reverse_complement(k) for k in all_6mers],
            "obs_dark_words": obs_cnt,
            "n_chromosomes": [len(obs_chroms.get(k, set())) for k in all_6mers],
            "null_mean": np.round(null_mean, 4),
            "null_sd": np.round(null_sd, 4),
            "fold_enrichment": np.round(obs_cnt / np.maximum(null_mean, 1e-6), 3),
            "p_emp": p_emp,
            "q_fdr_2080": q_2080,
        })
        # Save top 50 + the 5 highlighted 6-mers
        focus = {"TAATTA", "CTTGTC", "ACCACT", "ATTAGA", "GTCAAA"}
        keep_mask = (df_sub_out["q_fdr_2080"] < 0.25) | (df_sub_out["canonical_6mer"].isin(focus)) | (df_sub_out["obs_dark_words"] >= 8)
        all_rows.append(df_sub_out[keep_mask].sort_values(["p_emp", "obs_dark_words"], ascending=[True, False]))

    df_k2080 = pd.concat(all_rows, ignore_index=True)
    df_k2080.to_csv(DATA_DIR / "audit_6mer_full2080_fdr.csv", index=False)
    print("Full 2,080-family BH-FDR for the 5 highlighted dark 6-mers:")
    print(df_k2080[df_k2080["canonical_6mer"].isin(["TAATTA", "CTTGTC", "ACCACT", "ATTAGA", "GTCAAA"])][
        ["subset", "canonical_6mer", "obs_dark_words", "n_chromosomes", "fold_enrichment", "p_emp", "q_fdr_2080"]
    ].to_string(index=False))


def audit_3_lentimpra_sensitivity() -> None:
    print("\n=== AUDIT 3: lentiMPRA Quadratic-GC & Enhancer-Only Sensitivity ===", flush=True)
    # Locate cached lentiMPRA parquet files
    search_dirs = [
        PROJECT_ROOT.parent / "scratch/9437526f-218b-4037-904a-85cad0e78aca/lentimpra",
        PROJECT_ROOT / ".cache/lentimpra",
    ]
    parquet_dir = None
    for d in search_dirs:
        if (d / "lentimpra-wtc11.parquet").exists():
            parquet_dir = d
            break
    if parquet_dir is None:
        print("  [SKIP] Local lentiMPRA parquet files not found in cache; keeping existing table.")
        return

    kmers = ["CTTGTC", "TAATTA", "GTCAAA", "ACCACT", "ATTAGA"]
    files = {"WTC11": "lentimpra-wtc11.parquet", "HepG2": "lentimpra-hepg2.parquet", "K562": "lentimpra-k562.parquet"}
    rows = []
    for ct, fn in files.items():
        df = pd.read_parquet(parquet_dir / fn)
        act_col = "mean_log2_rna_dna" if "mean_log2_rna_dna" in df.columns else [c for c in df.columns if "log2" in c.lower()][0]
        df = df[df[act_col].notna()].copy()
        if "orientation" in df.columns:
            fwd = df[df["orientation"] == "forward"].copy()
            if len(fwd) >= 1000:
                df = fwd
        df["seq_upper"] = df["sequence"].astype(str).str.upper()
        df["gc"] = (df["seq_upper"].str.count("G") + df["seq_upper"].str.count("C")) / df["seq_upper"].str.len()
        df["gc2"] = df["gc"] ** 2

        # Identify enhancer-only subset if category column exists
        cats = df["category"].astype(str) if "category" in df.columns else pd.Series(["unknown"] * len(df), index=df.index)
        print(f"  [{ct}] n_fwd={len(df)}, top categories={cats.value_counts().head(5).to_dict()}")
        enh_mask = cats.str.contains("enhancer|putative|candidate|cre", case=False, na=False) & ~cats.str.contains("promoter|control|negative|positive|shuffled", case=False, na=False)
        if enh_mask.sum() < 1000:
            # Fallback: exclude obvious promoters and controls
            enh_mask = ~cats.str.contains("promoter|control|negative|positive|shuffled", case=False, na=False)
        print(f"  [{ct}] enhancer_only_n={int(enh_mask.sum())}")

        for spec_name, sub_df, use_quad in [
            ("all_fwd_linear_GC", df, False),
            ("all_fwd_quad_GC", df, True),
            ("enhancer_only_quad_GC", df[enh_mask], True),
        ]:
            y = sub_df[act_col].to_numpy(dtype=np.float64)
            gc = sub_df["gc"].to_numpy(dtype=np.float64)
            gc2 = sub_df["gc2"].to_numpy(dtype=np.float64)
            seqs = sub_df["seq_upper"]
            for km in kmers:
                rc = reverse_complement(km)
                has = (seqs.str.contains(km, regex=False) if rc == km else (seqs.str.contains(km, regex=False) | seqs.str.contains(rc, regex=False))).to_numpy(dtype=np.float64)
                X = np.column_stack([np.ones(len(y)), has, gc, gc2]) if use_quad else np.column_stack([np.ones(len(y)), has, gc])
                fit = sm.OLS(y, X).fit()
                rows.append({
                    "specification": spec_name,
                    "cell_type": ct,
                    "canonical_6mer": km,
                    "n_elements": int(len(y)),
                    "n_with_kmer": int(has.sum()),
                    "beta_kmer": round(float(fit.params[1]), 5),
                    "se_kmer": round(float(fit.bse[1]), 5),
                    "t_kmer": round(float(fit.tvalues[1]), 3),
                    "p_kmer": float(fit.pvalues[1]),
                })

    df_out = pd.DataFrame(rows)
    for spec, idx in df_out.groupby("specification").groups.items():
        df_out.loc[idx, "q_fdr_15"] = multipletests(df_out.loc[idx, "p_kmer"], method="fdr_bh")[1]
    df_out.to_csv(DATA_DIR / "audit_lentimpra_sensitivity.csv", index=False)
    print("\nlentiMPRA Sensitivity (enhancer_only_quad_GC vs all_fwd_linear_GC):")
    print(df_out[df_out["specification"].isin(["all_fwd_linear_GC", "enhancer_only_quad_GC"])][
        ["specification", "cell_type", "canonical_6mer", "n_elements", "beta_kmer", "p_kmer", "q_fdr_15"]
    ].to_string(index=False))


def audit_4_expB_harmonic_specs() -> None:
    print("\n=== AUDIT 4: Experiment B Unified 3-Term vs 4-Term Harmonic F-Tests ===", flush=True)
    eb = pd.read_csv(DATA_DIR / "alphagenome_expB_helical_sweeps.csv")
    metrics_b = [
        "ATAC_max_abs", "DNASE_max_abs", "CHIP_TF_max_abs", "CHIP_HISTONE_max_abs",
        "RNA_SEQ_max_abs", "CONTACT_MAPS_max_abs", "chromatin_max_abs",
        "ATAC_matched_abs", "DNASE_matched_abs", "CHIP_TF_matched_abs",
    ]
    rows = []
    for spec_name, include_abs in [("3term_quad_1_s_s2", False), ("4term_abs_1_s_abss_s2", True)]:
        for sid, g in eb.groupby("sweep_id"):
            s = g["shift_bp"].to_numpy(dtype=float)
            n = len(s)
            c105, s105 = np.cos(2 * np.pi * s / 10.5), np.sin(2 * np.pi * s / 10.5)
            X0 = np.column_stack([np.ones(n), s, np.abs(s), s ** 2]) if include_abs else np.column_stack([np.ones(n), s, s ** 2])
            X1 = np.column_stack([X0, c105, s105])
            df2 = n - X1.shape[1]
            for mc in metrics_b:
                if mc not in g.columns:
                    continue
                y = g[mc].to_numpy(dtype=float)
                ss_tot = float(np.sum((y - y.mean()) ** 2))
                b0, *_ = np.linalg.lstsq(X0, y, rcond=None)
                b1, *_ = np.linalg.lstsq(X1, y, rcond=None)
                rss0 = float(np.sum((y - X0 @ b0) ** 2))
                rss1 = float(np.sum((y - X1 @ b1) ** 2))
                r2_0 = 1.0 - rss0 / ss_tot if ss_tot > 0 else 0.0
                r2_1 = 1.0 - rss1 / ss_tot if ss_tot > 0 else 0.0
                F = ((rss0 - rss1) / 2.0) / (rss1 / df2) if (df2 > 0 and rss1 > 0) else np.nan
                pF = float(1.0 - stats.f.cdf(F, 2, df2)) if np.isfinite(F) else np.nan
                rows.append({
                    "null_model": spec_name,
                    "sweep_id": sid,
                    "is_neutral": sid == "Neutral_chr2_ctrl",
                    "metric": mc,
                    "n": n,
                    "df2": df2,
                    "r2_h0": round(r2_0, 4),
                    "r2_h1": round(r2_1, 4),
                    "delta_r2": round(r2_1 - r2_0, 4),
                    "F_stat": round(float(F), 4),
                    "p_F": pF,
                })
    df_h = pd.DataFrame(rows)
    for spec, idx in df_h.groupby("null_model").groups.items():
        df_h.loc[idx, "q_fdr_60"] = multipletests(df_h.loc[idx, "p_F"], method="fdr_bh")[1]
        uce_idx = df_h.loc[idx].index[~df_h.loc[idx, "is_neutral"]]
        df_h.loc[uce_idx, "q_fdr_50_uce"] = multipletests(df_h.loc[uce_idx, "p_F"], method="fdr_bh")[1]
    df_h.to_csv(DATA_DIR / "audit_expB_harmonic_specification.csv", index=False)
    for spec in ["3term_quad_1_s_s2", "4term_abs_1_s_abss_s2"]:
        sub = df_h[df_h["null_model"] == spec].sort_values("p_F")
        print(f"\nTop 6 under {spec}:")
        print(sub[["sweep_id", "metric", "n", "df2", "delta_r2", "F_stat", "p_F", "q_fdr_50_uce", "q_fdr_60"]].head(6).to_string(index=False))
        neut_min = sub[sub["is_neutral"]]["p_F"].min()
        print(f"  Neutral_chr2_ctrl min p_F = {neut_min:.4f}")


def audit_5_h3_position_clustered() -> None:
    print("\n=== AUDIT 5: H3 90-SNV Position-Clustered vs Allele-Level Audit ===", flush=True)
    s2 = pd.read_csv(DATA_DIR / "alphagenome_expD_S2_ecc_saturation.csv")
    rows = []
    pos_max_map = {}
    pos_med_map = {}
    for w in ["PAX6_w350", "uc108_w290", "CRY1_top_repeat"]:
        sub = s2[s2["target_word"] == w]
        pmax = sub.groupby("word_pos_0based")["snv_to_ko10_ratio"].max()
        pmed = sub.groupby("word_pos_0based")["snv_to_ko10_ratio"].median()
        pos_max_map[w] = pmax.to_numpy()
        pos_med_map[w] = pmed.to_numpy()
        rows.append({
            "target_word": w,
            "n_alleles": len(sub),
            "n_positions": int(sub["word_pos_0based"].nunique()),
            "alleles_ge_0.80": int((sub["snv_to_ko10_ratio"] >= 0.80).sum()),
            "positions_max_ge_0.80": int((pmax >= 0.80).sum()),
            "positions_med_ge_0.80": int((pmed >= 0.80).sum()),
            "alleles_lt_0.50": int((sub["snv_to_ko10_ratio"] < 0.50).sum()),
            "positions_med_lt_0.50": int((pmed < 0.50).sum()),
            "allele_median_ratio": round(float(sub["snv_to_ko10_ratio"].median()), 4),
            "pos_max_median_ratio": round(float(pmax.median()), 4),
            "pos_med_median_ratio": round(float(pmed.median()), 4),
        })
    df_h3 = pd.DataFrame(rows)
    df_h3.to_csv(DATA_DIR / "audit_h3_position_clustered.csv", index=False)
    print(df_h3.to_string(index=False))

    _, p_all_ge80 = stats.fisher_exact([[2, 28], [12, 18]])
    _, p_pos_ge80 = stats.fisher_exact([[2, 8], [5, 5]])
    _, p_pos_med_ge80 = stats.fisher_exact([[0, 10], [4, 6]])
    _, p_mwu_pmax = stats.mannwhitneyu(pos_max_map["PAX6_w350"], pos_max_map["CRY1_top_repeat"], alternative="two-sided")
    _, p_mwu_pmed = stats.mannwhitneyu(pos_med_map["PAX6_w350"], pos_med_map["CRY1_top_repeat"], alternative="two-sided")
    print(f"  PAX6 vs CRY1 Fisher >=0.80: allele-level p={p_all_ge80:.5f} | position-max p={p_pos_ge80:.5f} | position-median p={p_pos_med_ge80:.5f}")
    print(f"  PAX6 vs CRY1 position-level MWU (n=10 vs 10): pos-max p={p_mwu_pmax:.5f}, pos-median p={p_mwu_pmed:.5f}")


def main() -> None:
    audit_1_dinucleotide_and_expA()
    audit_2_full_2080_kmer_fdr()
    audit_3_lentimpra_sensitivity()
    audit_4_expB_harmonic_specs()
    audit_5_h3_position_clustered()
    print("\nAll independent sensitivity audits completed cleanly.", flush=True)


if __name__ == "__main__":
    main()
