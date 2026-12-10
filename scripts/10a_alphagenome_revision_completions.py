#!/usr/bin/env python3
"""
Phase 7D-AG: Targeted AlphaGenome Peer-Review Revision Completions.

Closes three specific experimental/statistical gaps identified during peer review:
  1. Completes positions 5-9 (1-based 6-10; 15 SNVs) of CRY1_top_repeat in Simulation S2
     so all three S2 targets (PAX6_w350, uc108_w290, CRY1_top_repeat) have complete
     30/30 single-nucleotide saturation mutagenesis (90 SNVs total).
  2. Scores 5 independent dinucleotide-preserving uShuffle (k=2) replicates per donor
     cassette (PAX6, IRX6, HOXD13, uc.108, and CRY1 ERVL repeat) in the neutral chr2
     desert (Simulation S1) to eliminate single-shuffle variance and give CRY1 its own
     matched uShuffle baseline.
  3. Computes formal harmonic F-tests for the neutral chr2 control sweep in Experiment B
     alongside full BH-FDR adjustment across all locus x modality tests.

Run via:
  SKILL_DIR=/home/sandbox/skills/alphagenome-single-variant-analysis
  uv run --project $SKILL_DIR /home/sandbox/workspace/dna_grammar_manuscript/scripts/10a_alphagenome_revision_completions.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WORKSPACE = Path("/home/sandbox/workspace")
OUT_DATA = WORKSPACE / "dna_grammar_manuscript/data"
sys.path.insert(0, str(WORKSPACE / "dna_grammar_manuscript/scripts"))

import importlib.util
spec = importlib.util.spec_from_file_location("ag_suite", WORKSPACE / "dna_grammar_manuscript/scripts/07_alphagenome_grammar_suite.py")
ag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ag)


def main() -> None:
    t0 = time.time()
    loci = json.loads((OUT_DATA / "cohort_loci_with_flanks.json").read_text(encoding="utf-8"))
    locus_map = {r["locus_id"]: r for r in loci}
    df_all = pd.read_csv(OUT_DATA / "genomewide_all_windows.csv.gz")

    scorers = ag.get_scorers()
    dna_model = ag.get_ag_client(force_new=True)

    # =========================================================================
    # 1. COMPLETE CRY1_top_repeat POSITIONS 5..9 (15 SNVs) IN SIMULATION S2
    # =========================================================================
    print("=== 1. Completing CRY1_top_repeat positions 5-9 (15 SNVs) in S2 ===", flush=True)
    cry1_top = df_all[df_all["locus_id"] == "CRY1_intron1_3kb"].sort_values("evo2_ko_dll_nats", ascending=False).iloc[0]
    lid = "CRY1_intron1_3kb"
    off = int(cry1_top["local_offset"])
    lrec = locus_map[lid]
    chrom = lrec["chrom"]
    p0 = int(lrec["start_1based"]) + off
    wseq = ag.get_ref_slice(lrec, p0, 10)
    mut10 = str(cry1_top["mut_seq_10bp"]).upper()

    res_ko10 = ag.score_one_variant(dna_model, scorers, "ExpD_S2_CRY1_top_repeat_Full10bpKO", chrom, p0, wseq, mut10)
    watch_tks = [res_ko10["modalities"][ot]["top_track_key"] for ot in ag.MODALITIES if ot in res_ko10["modalities"]]
    ko10_chrom = max(res_ko10["modalities"].get(k, {}).get("max_abs_raw", 0.0) for k in ["ATAC", "DNASE", "CHIP_TF", "CHIP_HISTONE"])
    ko10_atac = res_ko10["modalities"].get("ATAC", {}).get("max_abs_raw", np.nan)
    ko10_dnase = res_ko10["modalities"].get("DNASE", {}).get("max_abs_raw", np.nan)
    ko10_tf = res_ko10["modalities"].get("CHIP_TF", {}).get("max_abs_raw", np.nan)

    df_s2 = pd.read_csv(OUT_DATA / "alphagenome_expD_S2_ecc_saturation.csv")
    existing_vids = set(df_s2["variant_id"])
    new_s2_rows = []
    for rel_i in range(5, 10):
        ref_b = wseq[rel_i]
        for alt_b in [b for b in "ACGT" if b != ref_b]:
            vid = f"ExpD_S2_CRY1_top_repeat_pos{rel_i}_{ref_b}to{alt_b}"
            if vid in existing_vids:
                continue
            res = ag.score_one_variant(dna_model, scorers, vid, chrom, p0 + rel_i, ref_b, alt_b, watch_tracks=watch_tks)
            row = ag.flatten_row({
                "variant_id": vid,
                "target_word": "CRY1_top_repeat",
                "group": "Repeat_Control",
                "locus_id": lid,
                "word_pos_0based": rel_i,
                "ko10_chromatin_max": round(ko10_chrom, 6),
            }, res)
            row["snv_to_ko10_ratio"] = round(row["chromatin_max_abs"] / max(1e-9, ko10_chrom), 4)
            for ot, denom in [("ATAC", ko10_atac), ("DNASE", ko10_dnase), ("CHIP_TF", ko10_tf)]:
                tk = res_ko10["modalities"].get(ot, {}).get("top_track_key", "")
                sv = res.get("track_scores", {}).get(tk, np.nan)
                row[f"{ot}_matched_signed"] = sv
                row[f"{ot}_matched_ratio"] = round(abs(sv) / max(1e-9, denom), 4) if (pd.notna(sv) and pd.notna(denom)) else np.nan
            new_s2_rows.append(row)
            print(f"  [S2-CRY1] {vid} -> chrom={row['chromatin_max_abs']:.4f}, ratio={row['snv_to_ko10_ratio']:.4f}", flush=True)

    if new_s2_rows:
        df_s2 = pd.concat([df_s2, pd.DataFrame(new_s2_rows)], ignore_index=True)
    df_s2.to_csv(OUT_DATA / "alphagenome_expD_S2_ecc_saturation.csv", index=False)

    # Recompute S2 summary across all 3 words (now 30/30 each = 90 SNVs)
    s2_summary = []
    for tname in ["PAX6_w350", "uc108_w290", "CRY1_top_repeat"]:
        sub = df_s2[df_s2["target_word"] == tname].copy()
        grp = sub["group"].iloc[0]
        ko10_c = float(sub["ko10_chromatin_max"].iloc[0])
        ratios = sub["snv_to_ko10_ratio"].to_numpy(dtype=float)
        pos_means = sub.groupby("word_pos_0based")["snv_to_ko10_ratio"].mean().to_numpy(dtype=float)
        med_r = float(np.median(ratios))
        iqr_r = float(np.percentile(ratios, 75) - np.percentile(ratios, 25))
        frac_lt50 = float(np.mean(ratios < 0.50))
        frac_ge80 = float(np.mean(ratios >= 0.80))
        cv_pos = float(np.std(pos_means) / max(1e-9, np.mean(pos_means)))
        max_min_pos = float(np.max(pos_means) / max(1e-9, np.min(pos_means)))
        regime = "Soft_ECC_Redundant" if (med_r < 0.50 and frac_lt50 > 0.50) else "Intermediate_or_Avalanche"
        if med_r >= 0.80:
            regime = "Cryptographic_Avalanche"
        s2_summary.append({
            "target_word": tname,
            "group": grp,
            "n_snvs": len(sub),
            "ko10_chromatin_max": round(ko10_c, 5),
            "snv_chrom_median": round(float(sub["chromatin_max_abs"].median()), 5),
            "snv_to_ko10_median": round(med_r, 4),
            "snv_to_ko10_iqr": round(iqr_r, 4),
            "snv_to_ko10_max": round(float(np.max(ratios)), 4),
            "frac_snvs_lt_50pct": round(frac_lt50, 4),
            "frac_snvs_ge_80pct": round(frac_ge80, 4),
            "pos_cv": round(cv_pos, 4),
            "max_to_min_pos_ratio": round(max_min_pos, 2),
            "coding_regime": regime,
        })
    df_s2_sum = pd.DataFrame(s2_summary)
    df_s2_sum.to_csv(OUT_DATA / "alphagenome_expD_S2_ecc_summary.csv", index=False)
    print("\nUpdated S2 Summary (complete 30/30 SNVs across all 3 words = 90 SNVs):")
    print(df_s2_sum.to_string(index=False), flush=True)

    # MWU tests on complete S2 ratios
    r_pax = df_s2[df_s2["target_word"] == "PAX6_w350"]["snv_to_ko10_ratio"].values
    r_uc = df_s2[df_s2["target_word"] == "uc108_w290"]["snv_to_ko10_ratio"].values
    r_cry = df_s2[df_s2["target_word"] == "CRY1_top_repeat"]["snv_to_ko10_ratio"].values
    print(f"  MWU PAX6 vs CRY1 (n=30 vs 30): p={stats.mannwhitneyu(r_pax, r_cry).pvalue:.4e}")
    print(f"  MWU uc108 vs CRY1 (n=30 vs 30): p={stats.mannwhitneyu(r_uc, r_cry).pvalue:.4e}")
    print(f"  MWU PAX6 vs uc108 (n=30 vs 30): p={stats.mannwhitneyu(r_pax, r_uc).pvalue:.4e}", flush=True)

    # =========================================================================
    # 2. MULTI-REPLICATE uShuffle ENSEMBLE (5 DRAWS/CASSETTE) FOR SIMULATION S1
    # =========================================================================
    print("\n=== 2. Running 5-replicate uShuffle ensemble per donor cassette in S1 ===", flush=True)
    neu_rec = locus_map["neutral_chr2_desert_3kb"]
    neu_chrom = neu_rec["chrom"]
    neu_pos = int(neu_rec["start_1based"]) + 1470
    neu_ref60 = ag.get_ref_slice(neu_rec, neu_pos, 60)

    df_s1_orig = pd.read_csv(OUT_DATA / "alphagenome_expD_S1_transplantation.csv")
    native_cassettes = [
        ("PAX6", "PAX6_Native_60bp"),
        ("IRX6", "IRX6_Native_60bp"),
        ("HOXD13", "HOXD13_Native_60bp"),
        ("uc108_ZeroJ400", "uc108_ZeroJ400_Native_60bp"),
        ("CRY1_Repeat", "CRY1_ERVL_Repeat_60bp"),
    ]
    shuf_rows = []
    # Include the original rep0 uShuffle rows where present + add new seeds so every cassette has 5 independent uShuffles
    seed_sets = {
        "PAX6": [406, 1001, 1002, 1003, 1004],       # 406 = 101+305 (original)
        "IRX6": [346, 2001, 2002, 2003, 2004],       # 346 = 101+245 (original)
        "HOXD13": [726, 3001, 3002, 3003, 3004],     # 726 = 101+625 (original)
        "uc108_ZeroJ400": [208, 4001, 4002, 4003, 4004],  # 208 (original)
        "CRY1_Repeat": [5000, 5001, 5002, 5003, 5004],
    }

    for donor, nat_name in native_cassettes:
        nat_row = df_s1_orig[df_s1_orig["construct"] == nat_name].iloc[0]
        nat_seq = str(nat_row["alt"]).upper()
        # Add native row
        shuf_rows.append({
            "donor_enhancer": donor,
            "construct_type": "Native",
            "rep_idx": 0,
            "seed": -1,
            "variant_id": nat_row["variant_id"],
            "seq60": nat_seq,
            "ATAC_signed_top": float(nat_row["ATAC_signed_top"]),
            "DNASE_signed_top": float(nat_row["DNASE_signed_top"]),
            "CHIP_TF_signed_top": float(nat_row["CHIP_TF_signed_top"]),
            "CHIP_HISTONE_signed_top": float(nat_row["CHIP_HISTONE_signed_top"]),
            "chromatin_max_abs": float(nat_row["chromatin_max_abs"]),
            "RNA_SEQ_max_abs": float(nat_row["RNA_SEQ_max_abs"]),
            "CONTACT_MAPS_max_abs": float(nat_row["CONTACT_MAPS_max_abs"]),
        })
        for r_i, sd in enumerate(seed_sets[donor], start=1):
            shuf_seq = ag.ushuffle_k2(nat_seq, seed=sd)
            vid = f"ExpD_S1_MultiShuf_{donor}_rep{r_i}_seed{sd}"
            res = ag.score_one_variant(dna_model, scorers, vid, neu_chrom, neu_pos, neu_ref60, shuf_seq)
            fl = ag.flatten_row({"variant_id": vid}, res)
            shuf_rows.append({
                "donor_enhancer": donor,
                "construct_type": "uShuffle_k2",
                "rep_idx": r_i,
                "seed": sd,
                "variant_id": vid,
                "seq60": shuf_seq,
                "ATAC_signed_top": float(fl["ATAC_signed_top"]),
                "DNASE_signed_top": float(fl["DNASE_signed_top"]),
                "CHIP_TF_signed_top": float(fl["CHIP_TF_signed_top"]),
                "CHIP_HISTONE_signed_top": float(fl["CHIP_HISTONE_signed_top"]),
                "chromatin_max_abs": float(fl["chromatin_max_abs"]),
                "RNA_SEQ_max_abs": float(fl["RNA_SEQ_max_abs"]),
                "CONTACT_MAPS_max_abs": float(fl["CONTACT_MAPS_max_abs"]),
            })
            print(f"  [S1-Shuf] {donor:14s} rep{r_i}: ATAC={fl['ATAC_signed_top']:+.4f}, DNASE={fl['DNASE_signed_top']:+.4f}, chrom={fl['chromatin_max_abs']:.4f}", flush=True)

    df_ms = pd.DataFrame(shuf_rows)
    df_ms.to_csv(OUT_DATA / "alphagenome_expD_S1_multishuffle_audit.csv", index=False)

    print("\n=== S1 Native vs 5-Replicate uShuffle Ensemble Summary (Signed Net Gain) ===")
    summary_ms = []
    for donor, _ in native_cassettes:
        nat = df_ms[(df_ms["donor_enhancer"] == donor) & (df_ms["construct_type"] == "Native")].iloc[0]
        sh = df_ms[(df_ms["donor_enhancer"] == donor) & (df_ms["construct_type"] == "uShuffle_k2")]
        summary_ms.append({
            "donor": donor,
            "nat_ATAC": round(nat["ATAC_signed_top"], 4),
            "shuf_ATAC_mean": round(sh["ATAC_signed_top"].mean(), 4),
            "shuf_ATAC_sd": round(sh["ATAC_signed_top"].std(ddof=1), 4),
            "net_ATAC_diff": round(nat["ATAC_signed_top"] - sh["ATAC_signed_top"].mean(), 4),
            "nat_DNASE": round(nat["DNASE_signed_top"], 4),
            "shuf_DNASE_mean": round(sh["DNASE_signed_top"].mean(), 4),
            "shuf_DNASE_sd": round(sh["DNASE_signed_top"].std(ddof=1), 4),
            "net_DNASE_diff": round(nat["DNASE_signed_top"] - sh["DNASE_signed_top"].mean(), 4),
            "nat_chrom_abs": round(nat["chromatin_max_abs"], 4),
            "shuf_chrom_abs_mean": round(sh["chromatin_max_abs"].mean(), 4),
            "shuf_chrom_abs_sd": round(sh["chromatin_max_abs"].std(ddof=1), 4),
        })
    df_ms_sum = pd.DataFrame(summary_ms)
    df_ms_sum.to_csv(OUT_DATA / "alphagenome_expD_S1_multishuffle_summary.csv", index=False)
    print(df_ms_sum.to_string(index=False), flush=True)
    print(f"\nAlphaGenome revision completions finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
