#!/usr/bin/env python3
"""
Phase 7D-BZ: Targeted Borzoi Four-Replicate Peer-Review Revision Completions.

Closes two specific cross-validation gaps identified during peer review:
  1. Panel D matched uShuffle controls: scores 48 bp centered dinucleotide-shuffled
     controls for BOTH IRX6 (`BZ_D_Transplant48_IRX6_uShuffle_60bp`) and CRY1
     (`BZ_D_Transplant48_CRY1_uShuffle_60bp`), eliminating the unmatched PAX6 uShuffle
     comparator flagged by peer review.
  2. Panel C HOXD13 cross-validation: scores all 5 syntax operations (`KO_AB`, `Swap_BA`,
     `RC_A_B`, `A_RC_B`, `Invert_Full_Span`) on `HOXD13_w630_w660` in four-replicate Borzoi
     to verify whether the billboard commutativity and duplex-inversion sensitivity seen
     in AlphaGenome replicate independently in Borzoi.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import toolapi_borzoi

from _dna_utils import PROJECT_ROOT, DATA_DIR as OUT_DATA, CACHE_DIR
WORKSPACE = PROJECT_ROOT.parent
sys.path.insert(0, str(WORKSPACE / "dna_grammar_manuscript/scripts"))

import importlib.util
spec = importlib.util.spec_from_file_location("bz_suite", WORKSPACE / "dna_grammar_manuscript/scripts/07b_borzoi_cross_validation.py")
bz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bz)


def main() -> None:
    t0 = time.time()
    loci = json.loads((OUT_DATA / "cohort_loci_with_flanks.json").read_text(encoding="utf-8"))
    locus_map = {r["locus_id"]: r for r in loci}
    client = toolapi_borzoi.Borzoi()

    # =========================================================================
    # 1. PANEL D: MATCHED IRX6_uShuffle AND CRY1_uShuffle CONTROLS (48 bp)
    # =========================================================================
    print("=== 1. Borzoi Panel D Matched uShuffle Controls (IRX6 & CRY1) ===", flush=True)
    neu_rec = locus_map["neutral_chr2_desert_3kb"]
    neu_chrom = neu_rec["chrom"]
    neu_pos = int(neu_rec["start_1based"]) + 1476
    neu_ref48 = bz.get_ref_slice(neu_rec, neu_pos, 48)

    df_bz_d = pd.read_csv(OUT_DATA / "borzoi_panelD_transplantation_crossval.csv")
    df_ag_s1 = pd.read_csv(OUT_DATA / "alphagenome_expD_S1_transplantation.csv")
    df_ag_ms = pd.read_csv(OUT_DATA / "alphagenome_expD_S1_multishuffle_audit.csv")

    existing_d = set(df_bz_d["variant_id"])
    new_d = []

    # IRX6_uShuffle_60bp from original S1 table
    r_irx = df_ag_s1[df_ag_s1["construct"] == "IRX6_uShuffle_60bp"].iloc[0]
    vid_irx = "BZ_D_Transplant48_IRX6_uShuffle_60bp"
    if vid_irx not in existing_d:
        alt48 = str(r_irx["alt"])[6:54]
        res = bz.score_borzoi_variant(client, vid_irx, neu_chrom, neu_pos, neu_ref48, alt48, replicates=4)
        new_d.append(bz.flatten_bz({
            "variant_id": vid_irx,
            "construct": "IRX6_uShuffle_60bp",
            "ag_ATAC_signed": float(r_irx["ATAC_signed_top"]),
            "ag_DNASE_signed": float(r_irx["DNASE_signed_top"]),
        }, res))
        print(f"  [Panel D] IRX6_uShuffle_60bp -> bz_chrom={new_d[-1]['bz_chromatin_max']:.5f}, dnase={new_d[-1]['bz_DNASE_max']:.5f}, log_d2={new_d[-1]['bz_max_log_d2']:.5f}", flush=True)

    # CRY1_ERVL_Repeat_uShuffle_60bp from rep1 of multishuffle table
    r_cry = df_ag_ms[(df_ag_ms["donor_enhancer"] == "CRY1_Repeat") & (df_ag_ms["rep_idx"] == 1)].iloc[0]
    vid_cry = "BZ_D_Transplant48_CRY1_ERVL_uShuffle_60bp"
    if vid_cry not in existing_d:
        alt48 = str(r_cry["seq60"])[6:54]
        res = bz.score_borzoi_variant(client, vid_cry, neu_chrom, neu_pos, neu_ref48, alt48, replicates=4)
        new_d.append(bz.flatten_bz({
            "variant_id": vid_cry,
            "construct": "CRY1_ERVL_uShuffle_60bp",
            "ag_ATAC_signed": float(r_cry["ATAC_signed_top"]),
            "ag_DNASE_signed": float(r_cry["DNASE_signed_top"]),
        }, res))
        print(f"  [Panel D] CRY1_ERVL_uShuffle_60bp -> bz_chrom={new_d[-1]['bz_chromatin_max']:.5f}, dnase={new_d[-1]['bz_DNASE_max']:.5f}, log_d2={new_d[-1]['bz_max_log_d2']:.5f}", flush=True)

    if new_d:
        df_bz_d = pd.concat([df_bz_d, pd.DataFrame(new_d)], ignore_index=True)
        df_bz_d.to_csv(OUT_DATA / "borzoi_panelD_transplantation_crossval.csv", index=False)

    print("\nUpdated Borzoi Panel D (N=" + str(len(df_bz_d)) + "):")
    print(df_bz_d[["construct", "bz_ATAC_max", "bz_DNASE_max", "bz_CHIP_max", "bz_chromatin_max", "bz_max_log_d2", "bz_top_chrom_log_fc"]].to_string(index=False), flush=True)

    # =========================================================================
    # 2. PANEL C: HOXD13_w630_w660 CROSS-VALIDATION (5 OPERATIONS)
    # =========================================================================
    print("\n=== 2. Borzoi Panel C HOXD13_w630_w660 Cross-Validation ===", flush=True)
    df_ag_c = pd.read_csv(OUT_DATA / "alphagenome_expC_syntax_and_logic.csv")
    df_bz_c = pd.read_csv(OUT_DATA / "borzoi_panelC_z2_symmetry_crossval.csv")
    existing_c = set(df_bz_c["variant_id"])
    ops_keep = ["KO_AB", "Swap_BA", "RC_A_B", "A_RC_B", "Invert_Full_Span"]
    sub_hox = df_ag_c[(df_ag_c["pair_name"] == "HOXD13_w630_w660") & (df_ag_c["operation"].isin(ops_keep))]
    new_c = []
    for r in sub_hox.itertuples(index=False):
        vid = f"BZ_C_{r.pair_name}_{r.operation}"
        if vid in existing_c:
            continue
        res = bz.score_borzoi_variant(client, vid, r.chrom, int(r.pos_1based), str(r.ref), str(r.alt), replicates=4)
        new_c.append(bz.flatten_bz({
            "variant_id": vid,
            "pair_name": r.pair_name,
            "operation": r.operation,
            "ag_ATAC_matched": r.ATAC_matched_signed,
            "ag_DNASE_matched": r.DNASE_matched_signed,
        }, res))
        print(f"  [Panel C] {r.pair_name:16s} {r.operation:17s} bz_chrom={new_c[-1]['bz_chromatin_max']:.5f} bz_top_lfc={new_c[-1]['bz_top_chrom_log_fc']:+.5f} log_d2={new_c[-1]['bz_max_log_d2']:.4f}", flush=True)

    if new_c:
        df_bz_c = pd.concat([df_bz_c, pd.DataFrame(new_c)], ignore_index=True)
        df_bz_c.to_csv(OUT_DATA / "borzoi_panelC_z2_symmetry_crossval.csv", index=False)

    print("\nUpdated Borzoi Panel C (N=" + str(len(df_bz_c)) + "):")
    print(df_bz_c[["pair_name", "operation", "bz_ATAC_max", "bz_DNASE_max", "bz_CHIP_max", "bz_chromatin_max", "bz_max_log_d2", "bz_top_chrom_log_fc"]].to_string(index=False), flush=True)
    print(f"\nBorzoi revision completions finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
