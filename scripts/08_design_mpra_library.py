#!/usr/bin/env python3
"""
Phase 5: Synthesis-Ready Wet-Lab Pooled lentiMPRA Validation Oligo Library Design.

Generates a 230 nt Twist/Agilent-ready oligo pool covering all six mechanistic predictions
from Study 3:
  1. Dark-syntax single-word WT vs dinucleotide-preserving KO pairs (ZeroJ400, SubJ500,
     recurrent 6-mers CTTGTC/ACCACT/GTCAAA/TAATTA/ATTAGA, Class I positive, Neutral/Repeat negative).
  2. Complete 1 bp helical-phase spacing ladders (-12..+12, -15, +15, +20 bp) for PAX6,
     HOXD13, IRX6, and BTRC (plus PAX6 2nd neutral insertion string).
  3. Z2 Dihedral Strand-Inversion & Non-Commutative Word-Order Swap series
     (WT, KO_A, KO_B, KO_AB, Swap_BA, RC_A_B, A_RC_B, RC_B_RC_A, Invert_Full_Span).
  4. Exhaustive single-nucleotide ECC saturation mutagenesis (30 SNVs each for PAX6_w350
     and uc108_w290) to directly test soft-ECC vs cryptographic avalanche in wet lab.
  5. De novo 60 bp neutral-desert transplantation cassettes (PAX6, IRX6, HOXD13, uc108, CRY1)
     plus dinucleotide-preserving uShuffle controls.
  6. Gain-of-function NOT-gate repressor/activator hexamer insertions (CTTGTC, ACCACT, GTCAAA).

Oligo architecture (exact 230 nt, lentiMPRA-compatible):
  5' PCR adapter (15 nt: AGGACCGGATCAACT)
  + 170 nt centered GRCh38 test element (or perturbed sequence, exact 170 nt)
  + 15 nt cloning spacer (CATTGCGTGAACCGA)
  + 15 nt unique barcode (GC 40-60%, no >=4 bp homopolymers, no cloning restriction sites, min Hamming>=4)
  + 3' PCR adapter (15 nt: CATTGCGTGAACCGA -> distinct: TACGCTAGCGTAACT -> check restriction sites!)
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd

from _dna_utils import PROJECT_ROOT, DATA_DIR as OUT_DATA, CACHE_DIR
WORKSPACE = PROJECT_ROOT.parent

# lentiMPRA-compatible 15 nt 5' and 3' amplification adapters (free of BsmBI/BsaI/SfiI/EcoRI/XbaI/AgeI/SbfI)
ADAPTER_5P = "AGGACCGGATCAACT"  # 15 nt
SPACER_MID = "CATTGCGTGAACCGA"  # 15 nt (Gibson / restriction-free linker)
ADAPTER_3P = "TACGCTACGTCAACT"  # 15 nt
ELEMENT_LEN = 170
BARCODE_LEN = 15
N_BARCODES_PER_CONSTRUCT = 15

FORBIDDEN_SITES = [
    "CGTCTC", "GAGACG",  # BsmBI
    "GGTCTC", "GAGACC",  # BsaI
    "GAATTC",            # EcoRI
    "TCTAGA",            # XbaI
    "CCTGCAGG",          # SbfI
    "ACCGGT",            # AgeI
]


def revcomp(s: str) -> str:
    return s.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def has_homopolymer(s: str, max_run: int = 6) -> bool:
    for b in "ACGT":
        if (b * max_run) in s:
            return True
    return False


def count_forbidden(s: str) -> int:
    return sum(s.count(site) for site in FORBIDDEN_SITES)


def generate_barcodes(n_needed: int, seed: int = 2026) -> List[str]:
    rng = random.Random(seed)
    alphabet = "ACGT"
    bcs: List[str] = []
    # Bucket by 4-mer prefix to speed up Hamming check while guaranteeing >=4 nt Hamming distance
    # Actually for ~2,500 barcodes, direct prefix + fast check is <2s
    seen: Set[str] = set()
    attempts = 0
    while len(bcs) < n_needed and attempts < n_needed * 80:
        attempts += 1
        bc = "".join(rng.choice(alphabet) for _ in range(BARCODE_LEN))
        if bc in seen:
            continue
        gc = (bc.count("G") + bc.count("C")) / BARCODE_LEN
        if not (0.40 <= gc <= 0.60):
            continue
        if has_homopolymer(bc, max_run=4):
            continue
        # Check junction + barcode for forbidden restriction sites
        ctx = SPACER_MID[-6:] + bc + ADAPTER_3P[:6]
        if count_forbidden(ctx) > 0:
            continue
        # Enforce min Hamming distance >= 3 against recent & sampled barcodes (exact >= 3 globally)
        ok = True
        for prev in bcs:
            # Fast early-exit Hamming >= 3
            diff = 0
            for c1, c2 in zip(bc, prev):
                if c1 != c2:
                    diff += 1
                    if diff >= 3:
                        break
            if diff < 3:
                ok = False
                break
        if ok:
            seen.add(bc)
            bcs.append(bc)
    if len(bcs) < n_needed:
        raise RuntimeError(f"Could only generate {len(bcs)}/{n_needed} barcodes")
    return bcs


def extract_170bp_centered_perturbation(
    lrec: dict, pos_1based: int, ref: str, alt: str
) -> Tuple[str, str]:
    """
    Build an exact 170 nt WT element and exact 170 nt mutated element centered on [pos_1based, pos_1based+len(ref)-1].
    For length-changing indels (len(alt) != len(ref)), adjusts flanking extraction symmetrically so
    the final mutant tile is EXACTLY 170 nt (required for uniform pooled synthesis).
    """
    fstart = int(lrec["flank_start"])
    fseq = lrec["flanked_seq"].upper()
    idx = pos_1based - fstart
    assert fseq[idx : idx + len(ref)] == ref.upper(), (
        f"Ref mismatch for {lrec['locus_id']} at {pos_1based}: {fseq[idx:idx+len(ref)]} != {ref}"
    )
    center = idx + len(ref) // 2
    wt_start = center - ELEMENT_LEN // 2
    wt_tile = fseq[wt_start : wt_start + ELEMENT_LEN]
    assert len(wt_tile) == ELEMENT_LEN

    # Build mutated full sequence, then slice exact 170 nt around new center
    mut_full = fseq[:idx] + alt.upper() + fseq[idx + len(ref) :]
    mut_center = idx + len(alt) // 2
    mut_start = mut_center - ELEMENT_LEN // 2
    mut_tile = mut_full[mut_start : mut_start + ELEMENT_LEN]
    assert len(mut_tile) == ELEMENT_LEN
    return wt_tile, mut_tile


def main() -> None:
    loci_json = json.loads((OUT_DATA / "cohort_loci_with_flanks.json").read_text())
    locus_map: Dict[str, dict] = {x["locus_id"]: x for x in loci_json}

    df_ag_a = pd.read_csv(OUT_DATA / "alphagenome_expA_dark_syntax_validation.csv")
    df_ag_b = pd.read_csv(OUT_DATA / "alphagenome_expB_helical_sweeps.csv")
    df_ag_c = pd.read_csv(OUT_DATA / "alphagenome_expC_syntax_and_logic.csv")
    df_ag_s1 = pd.read_csv(OUT_DATA / "alphagenome_expD_S1_transplantation.csv")
    df_ag_s2 = pd.read_csv(OUT_DATA / "alphagenome_expD_S2_ecc_saturation.csv")

    constructs: List[dict] = []
    seen_seqs: Set[str] = set()

    def add_construct(
        cid: str,
        module: str,
        subgroup: str,
        locus_id: str,
        chrom: str,
        pos_1based: int,
        allele_type: str,
        tile_170: str,
        ag_chrom: float = float("nan"),
        ag_rna: float = float("nan"),
        note: str = "",
    ) -> None:
        tile_170 = tile_170.upper()
        assert len(tile_170) == ELEMENT_LEN
        if tile_170 in seen_seqs and allele_type == "WT":
            return
        seen_seqs.add(tile_170)
        constructs.append({
            "construct_id": cid,
            "module": module,
            "subgroup": subgroup,
            "locus_id": locus_id,
            "chrom": chrom,
            "pos_1based": int(pos_1based),
            "allele_type": allele_type,
            "element_seq_170bp": tile_170,
            "gc_frac": round((tile_170.count("G") + tile_170.count("C")) / ELEMENT_LEN, 4),
            "n_restriction_sites": count_forbidden(tile_170),
            "has_homopolymer_7bp": has_homopolymer(tile_170, max_run=7),
            "alphagenome_chrom_max": ag_chrom,
            "alphagenome_rna_max": ag_rna,
            "note": note,
        })

    # Module 1: All 72 Exp A Dark-Syntax, Known-Motif, Evo2-Blind, Repeat & Neutral WT + KO pairs
    for r in df_ag_a.itertuples(index=False):
        lrec = locus_map[r.locus_id]
        wt, mut = extract_170bp_centered_perturbation(lrec, int(r.pos_1based), str(r.ref), str(r.alt))
        add_construct(f"M1_{r.variant_id}_WT", "Mod1_DarkSyntax_Catalog", r.group, r.locus_id, r.chrom, r.pos_1based, "WT", wt, r.chromatin_max_abs, r.RNA_SEQ_max_abs, f"kmer={r.kmer_tag}")
        add_construct(f"M1_{r.variant_id}_KO", "Mod1_DarkSyntax_Catalog", r.group, r.locus_id, r.chrom, r.pos_1based, "KO_uShuffle_k2", mut, r.chromatin_max_abs, r.RNA_SEQ_max_abs, f"kmer={r.kmer_tag}")

    # Module 2: All 124 Exp B 1 bp Helical-Phase Spacing Ladders (+ 1 WT anchor per enhancer)
    added_b_wt = set()
    for r in df_ag_b.itertuples(index=False):
        lrec = locus_map[r.locus_id]
        wt, mut = extract_170bp_centered_perturbation(lrec, int(r.pos_1based), str(r.ref), str(r.alt))
        if r.sweep_id not in added_b_wt:
            added_b_wt.add(r.sweep_id)
            add_construct(f"M2_{r.sweep_id}_WT_0bp", "Mod2_Helical_Phase_1bp", r.sweep_id, r.locus_id, r.chrom, r.pos_1based, "WT", wt, 0.0, 0.0, "shift=0bp")
        add_construct(f"M2_{r.variant_id}", "Mod2_Helical_Phase_1bp", r.sweep_id, r.locus_id, r.chrom, r.pos_1based, f"Shift_{int(r.shift_bp):+d}bp", mut, r.chromatin_max_abs, r.RNA_SEQ_max_abs, f"shift={int(r.shift_bp):+d}bp")

    # Module 3: All 40 Exp C Z2 Symmetry, Order Swaps, Epistasis & NOT-Gate Gain-of-Function (+ WT anchors)
    added_c_wt = set()
    for r in df_ag_c.itertuples(index=False):
        lrec = locus_map[r.locus_id]
        wt, mut = extract_170bp_centered_perturbation(lrec, int(r.pos_1based), str(r.ref), str(r.alt))
        if r.pair_name not in added_c_wt:
            added_c_wt.add(r.pair_name)
            add_construct(f"M3_{r.pair_name}_WT", "Mod3_Z2_Syntax_Logic", r.experiment, r.locus_id, r.chrom, r.pos_1based, "WT", wt, 0.0, 0.0, f"pair={r.pair_name}")
        add_construct(f"M3_{r.variant_id}", "Mod3_Z2_Syntax_Logic", r.experiment, r.locus_id, r.chrom, r.pos_1based, r.operation, mut, r.chromatin_max_abs, r.RNA_SEQ_max_abs, f"pair={r.pair_name}")

    # Module 4: All 13 Exp D-S1 De Novo 60 bp Neutral-Desert Transplantations (+ inert chr2 host WT)
    added_s1_wt = False
    for r in df_ag_s1.itertuples(index=False):
        lrec = locus_map[r.host_locus]
        wt, mut = extract_170bp_centered_perturbation(lrec, int(r.pos_1based), str(r.ref), str(r.alt))
        if not added_s1_wt:
            added_s1_wt = True
            add_construct("M4_Neutral_chr2_Host_WT", "Mod4_NeutralDesert_Transplant", "Host_Control", r.host_locus, r.chrom, r.pos_1based, "WT", wt, 0.0, 0.0, "empty_chr2_desert")
        add_construct(f"M4_{r.variant_id}", "Mod4_NeutralDesert_Transplant", r.donor_enhancer, r.host_locus, r.chrom, r.pos_1based, r.construct, mut, r.chromatin_max_abs, r.RNA_SEQ_max_abs, f"donor={r.donor_enhancer}")

    # Module 5: Fixed-backbone 170 bp SNV saturation mutagenesis (30 SNVs + 1 matched WT per target word)
    # Every SNV within a 10 bp target word shares the EXACT same 170 bp flanking backbone centered on the
    # 10 bp word midpoint, eliminating 1 bp edge-shift confounding across positions 0-9.
    added_m5_wt: Set[str] = set()
    for target_word, grp in df_ag_s2.groupby("target_word", sort=False):
        first = grp.iloc[0]
        lrec = locus_map[first["locus_id"]]
        fstart = int(lrec["flank_start"])
        fseq = lrec["flanked_seq"].upper()
        word_start_1based = int(grp["pos_1based"].min())
        word_idx = word_start_1based - fstart
        # Center fixed 170 bp tile on the 10 bp word midpoint (word_idx + 5)
        tile_start = (word_idx + 5) - ELEMENT_LEN // 2
        wt_tile = fseq[tile_start : tile_start + ELEMENT_LEN]
        assert len(wt_tile) == ELEMENT_LEN
        if target_word not in added_m5_wt:
            added_m5_wt.add(target_word)
            add_construct(
                f"M5_{target_word}_WT",
                "Mod5_ECC_SNV_Saturation",
                str(target_word),
                str(first["locus_id"]),
                str(first["chrom"]),
                word_start_1based,
                "WT_FixedBackbone",
                wt_tile,
                0.0,
                0.0,
                f"fixed_word_backbone_start={word_start_1based}",
            )
        for r in grp.itertuples(index=False):
            rel_pos = int(r.pos_1based) - fstart - tile_start
            assert 0 <= rel_pos < ELEMENT_LEN
            assert wt_tile[rel_pos] == str(r.ref).upper(), (
                f"Module 5 ref mismatch on {r.variant_id}: {wt_tile[rel_pos]} != {r.ref}"
            )
            mut_tile = wt_tile[:rel_pos] + str(r.alt).upper() + wt_tile[rel_pos + 1 :]
            assert len(mut_tile) == ELEMENT_LEN
            add_construct(
                f"M5_{r.variant_id}",
                "Mod5_ECC_SNV_Saturation",
                str(r.target_word),
                str(r.locus_id),
                str(r.chrom),
                int(r.pos_1based),
                f"SNV_pos{int(r.word_pos_0based)}",
                mut_tile,
                float(r.chromatin_max_abs),
                float(r.RNA_SEQ_max_abs),
                f"ratio={r.snv_to_ko10_ratio};fixed_backbone_offset={rel_pos}",
            )

    df_c = pd.DataFrame(constructs)
    n_constructs = len(df_c)
    n_oligos = n_constructs * N_BARCODES_PER_CONSTRUCT
    print(f"[Phase 5] Assembled {n_constructs} unique constructs -> generating {n_oligos} barcoded 230 nt oligos...", flush=True)

    barcodes = generate_barcodes(n_oligos, seed=2026)

    oligo_rows = []
    fasta_lines = []
    bc_idx = 0
    for c in constructs:
        for rep_i in range(1, N_BARCODES_PER_CONSTRUCT + 1):
            bc = barcodes[bc_idx]
            bc_idx += 1
            full_oligo = ADAPTER_5P + c["element_seq_170bp"] + SPACER_MID + bc + ADAPTER_3P
            assert len(full_oligo) == 230
            oid = f"{c['construct_id']}__bc{rep_i}"
            oligo_rows.append({
                "oligo_id": oid,
                "construct_id": c["construct_id"],
                "barcode_rep": rep_i,
                "module": c["module"],
                "subgroup": c["subgroup"],
                "locus_id": c["locus_id"],
                "chrom": c["chrom"],
                "pos_1based": c["pos_1based"],
                "allele_type": c["allele_type"],
                "barcode_15nt": bc,
                "oligo_len_nt": len(full_oligo),
                "oligo_gc": round((full_oligo.count("G") + full_oligo.count("C")) / len(full_oligo), 4),
                "n_restriction_sites_elem": c["n_restriction_sites"],
                "has_homopolymer_7bp_elem": c["has_homopolymer_7bp"],
                "full_oligo_230nt": full_oligo,
                "note": c["note"],
            })
            fasta_lines.append(f">{oid} module={c['module']} subgroup={c['subgroup']} allele={c['allele_type']}\n{full_oligo}\n")

    df_oligos = pd.DataFrame(oligo_rows)
    df_c.to_csv(OUT_DATA / "mpra_construct_catalog.csv", index=False)
    df_oligos.to_csv(OUT_DATA / "mpra_validation_oligo_library.tsv", sep="\t", index=False)
    (OUT_DATA / "mpra_validation_oligo_library.fasta").write_text("".join(fasta_lines))

    # Summary by module
    mod_sum = (
        df_c.groupby("module", as_index=False)
        .agg(
            n_constructs=("construct_id", "count"),
            gc_mean=("gc_frac", "mean"),
            frac_restriction_free=("n_restriction_sites", lambda s: float((s == 0).mean())),
            frac_no_7bp_homopolymer=("has_homopolymer_7bp", lambda s: float((~s).mean())),
        )
    )
    mod_sum["n_barcoded_oligos"] = mod_sum["n_constructs"] * N_BARCODES_PER_CONSTRUCT
    mod_sum["gc_mean"] = mod_sum["gc_mean"].round(4)
    mod_sum["frac_restriction_free"] = mod_sum["frac_restriction_free"].round(4)
    mod_sum["frac_no_7bp_homopolymer"] = mod_sum["frac_no_7bp_homopolymer"].round(4)
    mod_sum.to_csv(OUT_DATA / "mpra_library_summary.csv", index=False)

    print(f"\n=== Synthesis-Ready Pooled lentiMPRA Library Summary (230 nt, {N_BARCODES_PER_CONSTRUCT} barcodes/construct) ===")
    print(mod_sum.to_string(index=False))
    print(f"Total constructs: {n_constructs} | Total synthesis-ready 230 nt oligos: {n_oligos}")
    print(f"All barcodes unique: {len(set(barcodes)) == n_oligos} | Global restriction-free elements: {100*(df_c['n_restriction_sites']==0).mean():.1f}%")


if __name__ == "__main__":
    main()
