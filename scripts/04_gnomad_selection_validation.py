#!/usr/bin/env python3
"""
Phase 3A: Independent Human Population Genetics Validation (gnomAD v4).
Queries gnomAD v4 via the bundled gnomad-database skill wrapper across:
  - 325 strictly non-exonic Bejerano UCEs (+100 bp flanks)
  - 12 Study 2 long phastCons UCE anchors (+100 bp flanks)
  - 60 RepeatMasker-free neutral intergenic controls (+100 bp flanks)
Tests:
  1. Between-class purifying selection (UCE vs clean neutral; memorized vs non-memorized UCE).
  2. Within-UCE purifying selection comparing:
       - Class I Known-Motif FDR words (JASPAR >= 500)
       - Class II Dark-Syntax FDR words (0 JASPAR >= 500; split into ZeroJ400 vs SubJ500)
       - Inter-word helical spacers (10-40 bp spans between adjacent FDR words)
       - Remaining flanking UCE core bases (non-word, non-spacer UCE core)
       - Immediate outer +/-100 bp flanks outside the UCE
  3. CpG-stratified and phyloP100-matched within-UCE tests (controlling for mutability & vertebrate conservation).
  4. Indel depletion & non-multiple-of-10 bp indel depletion inside inter-word spacers.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

socket.setdefaulttimeout(30)

from _dna_utils import PROJECT_ROOT, DATA_DIR as OUT_DATA, CACHE_DIR
WORKSPACE = PROJECT_ROOT.parent
SCRATCH = WORKSPACE / "scratch/9437526f-218b-4037-904a-85cad0e78aca"
CACHE_DIR = SCRATCH / "gnomad_v4_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

GNOMAD_SCRIPT = os.environ.get("GNOMAD_SCRIPT", str(Path.home() / "skills/gnomad-database/scripts/search_variants.py"))
FLANK_BP = 100


def fetch_gnomad_region(locus_id: str, chrom: str, start: int, end: int) -> List[dict]:
    cache_path = CACHE_DIR / f"{locus_id}.json"
    if cache_path.exists() and cache_path.stat().st_size > 20:
        try:
            d = json.loads(cache_path.read_text())
            if isinstance(d, dict) and "variants" in d:
                return d["variants"]
        except Exception:
            pass

    chrom_clean = chrom.replace("chr", "")
    tmp_out = CACHE_DIR / f"{locus_id}.raw.json"

    for attempt in range(5):
        try:
            cmd = [
                "python3",
                GNOMAD_SCRIPT,
                "--chrom",
                chrom_clean,
                "--start",
                str(start),
                "--end",
                str(end),
                "--output",
                str(tmp_out),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 10:
                raw = json.loads(tmp_out.read_text())
                variants = (
                    raw.get("data", {}).get("region", {}).get("variants", [])
                    if isinstance(raw, dict)
                    else []
                )
                # Keep compact essential fields to save space
                compact = []
                for v in variants:
                    vid = v.get("variant_id", "")
                    parts = vid.split("-")
                    if len(parts) != 4:
                        continue
                    pos = int(parts[1])
                    ref = parts[2]
                    alt = parts[3]
                    g = v.get("genome") or {}
                    e = v.get("exome") or {}
                    ac = g.get("ac") if g.get("ac") is not None else (e.get("ac") or 0)
                    an = g.get("an") if g.get("an") is not None else (e.get("an") or 0)
                    af = g.get("af") if g.get("af") is not None else (e.get("af") or 0.0)
                    if ac is None or ac <= 0:
                        continue
                    compact.append(
                        {
                            "variant_id": vid,
                            "pos": pos,
                            "ref": ref,
                            "alt": alt,
                            "ac": int(ac),
                            "an": int(an),
                            "af": float(af),
                            "hom": int(g.get("homozygote_count") or 0),
                            "rsid": (v.get("rsids") or [""])[0],
                            "consequence": v.get("consequence") or "",
                        }
                    )
                cache_path.write_text(
                    json.dumps(
                        {
                            "locus_id": locus_id,
                            "chrom": chrom,
                            "query_start": start,
                            "query_end": end,
                            "n_raw": len(variants),
                            "variants": compact,
                        }
                    )
                )
                try:
                    tmp_out.unlink()
                except Exception:
                    pass
                return compact
            else:
                wait = 2.0 * (attempt + 1)
                print(
                    f"  [retry {attempt+1}] {locus_id} rc={res.returncode} err={res.stderr[:120]!r}",
                    flush=True,
                )
                time.sleep(wait)
        except Exception as exc:
            wait = 2.0 * (attempt + 1)
            print(f"  [retry {attempt+1}] {locus_id} exc={exc}", flush=True)
            time.sleep(wait)

    # Mark failed retrieval explicitly (do not treat as zero variants)
    cache_path.write_text(
        json.dumps(
            {
                "locus_id": locus_id,
                "chrom": chrom,
                "query_start": start,
                "query_end": end,
                "error": True,
                "variants": None,
            }
        )
    )
    return []


def compute_cpg_mask(seq: str) -> np.ndarray:
    s = seq.upper()
    n = len(s)
    m = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        if s[i] == "C" and s[i + 1] == "G":
            m[i] = True
            m[i + 1] = True
    return m


def fisher_or_rate(obs_a: int, bp_a: int, obs_b: int, bp_b: int) -> Tuple[float, float]:
    if bp_a <= 0 or bp_b <= 0:
        return np.nan, np.nan
    table = [[obs_a, max(0, bp_a - obs_a)], [obs_b, max(0, bp_b - obs_b)]]
    odds, pval = stats.fisher_exact(table)
    return float(odds), float(pval)


def main() -> None:
    t_start = time.time()
    df_mem = pd.read_csv(OUT_DATA / "evo2_genomewide_memorization.csv")
    df_words = pd.read_csv(OUT_DATA / "genomewide_grammar_words.csv")
    loci_json = json.loads((OUT_DATA / "cohort_loci_with_flanks.json").read_text())
    locus_seq_map = {x["locus_id"]: x for x in loci_json}
    p1b_npz = np.load(SCRATCH / "phase1b_per_base.npz")

    # Target loci: all 325 Bejerano UCEs + 12 Study 2 UCEs + 60 clean neutral controls + Study 2 neutral control
    target_cats = {
        "UCE_bejerano_nonexonic",
        "UCE_study2_anchor",
        "neutral_clean_control",
    }
    df_sub = df_mem[
        df_mem["category"].isin(target_cats)
        | (df_mem["locus_id"] == "neutral_chr2_desert_3kb")
    ].copy()
    print(f"[Phase 3A] Querying gnomAD v4 across {len(df_sub)} loci (+/-{FLANK_BP} bp flanks)...", flush=True)

    # Query gnomAD v4 with checkpointing + polite 4-worker concurrency
    from concurrent.futures import ThreadPoolExecutor, as_completed

    variants_by_locus: Dict[str, List[dict]] = {}
    failed_loci: List[str] = []
    cached_hits = 0
    to_fetch = []

    for row in df_sub.itertuples(index=False):
        lid = row.locus_id
        q_start = max(1, int(row.start_1based) - FLANK_BP)
        q_end = int(row.end_1based) + FLANK_BP
        cpath = CACHE_DIR / f"{lid}.json"
        if cpath.exists() and cpath.stat().st_size > 20:
            try:
                cdata = json.loads(cpath.read_text())
                if isinstance(cdata, dict) and not cdata.get("error") and isinstance(cdata.get("variants"), list):
                    variants_by_locus[lid] = cdata["variants"]
                    cached_hits += 1
                    continue
            except Exception:
                pass
        to_fetch.append((lid, row.chrom, q_start, q_end))

    print(f"  Already cached: {cached_hits}/{len(df_sub)}; fetching {len(to_fetch)} remaining with 4 workers...", flush=True)

    done_fetch = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            ex.submit(fetch_gnomad_region, lid, chrom, qs, qe): lid
            for (lid, chrom, qs, qe) in to_fetch
        }
        for fut in as_completed(futs):
            lid = futs[fut]
            done_fetch += 1
            try:
                vs = fut.result()
                cpath = CACHE_DIR / f"{lid}.json"
                cdata = json.loads(cpath.read_text()) if cpath.exists() else {"error": True}
                if cdata.get("error"):
                    failed_loci.append(lid)
                else:
                    variants_by_locus[lid] = vs
            except Exception as exc:
                print(f"  [worker err] {lid}: {exc}", flush=True)
                failed_loci.append(lid)
            if done_fetch % 25 == 0 or done_fetch == len(to_fetch):
                elapsed = time.time() - t_start
                print(
                    f"  Progress: {cached_hits + done_fetch}/{len(df_sub)} loci ({elapsed:.1f}s elapsed, newly_fetched={done_fetch}, failed={len(failed_loci)})",
                    flush=True,
                )

    print(
        f"[Phase 3A] Retrieval complete: {len(variants_by_locus)}/{len(df_sub)} succeeded, {len(failed_loci)} failed.",
        flush=True,
    )

    # Index grammar words by locus_id
    words_by_locus: Dict[str, pd.DataFrame] = {
        lid: grp for lid, grp in df_words.groupby("locus_id")
    }

    # Accumulators for base-level stratified compartment analysis (Bejerano 325 non-exonic UCEs)
    compartments = [
        "UCE_ClassI_KnownMotif",
        "UCE_ClassII_Dark_All",
        "UCE_ClassII_Dark_ZeroJ400",
        "UCE_ClassII_Dark_SubJ500",
        "UCE_InterWord_Spacer",
        "UCE_Core_Flanking_NonWord",
        "UCE_Outer_Flank_100bp",
        "Neutral_Clean_Core",
    ]

    def make_acc():
        return {
            "total_bp": 0,
            "cpg_bp": 0,
            "noncpg_bp": 0,
            "snv_all": 0,
            "snv_cpg": 0,
            "snv_noncpg": 0,
            "snv_singleton": 0,
            "snv_rare_1e4": 0,
            "snv_common_1e3": 0,
            "snv_sites_unique": 0,
            "indel_all": 0,
            "indel_non10": 0,
            "indel_mult10": 0,
            "phylop_sum": 0.0,
            "phylop_n": 0,
            "af_sum": 0.0,
        }

    acc = {c: make_acc() for c in compartments}
    # Also stratify Bejerano UCE core bases by phyloP100 bins for phyloP-matched comparison:
    # bin 0: <4, bin 1: [4,6), bin 2: [6,8), bin 3: >=8
    phylop_bins = ["lt4", "4_to_6", "6_to_8", "ge8"]
    phylop_acc: Dict[Tuple[str, str], dict] = {}
    for comp in ["UCE_ClassI_KnownMotif", "UCE_ClassII_Dark_All", "UCE_InterWord_Spacer", "UCE_Core_Flanking_NonWord"]:
        for b in phylop_bins:
            phylop_acc[(comp, b)] = make_acc()

    locus_rows: List[dict] = []
    word_rows: List[dict] = []

    for row in df_sub.itertuples(index=False):
        lid = row.locus_id
        if lid not in variants_by_locus:
            continue
        vs = variants_by_locus[lid]
        c_start = int(row.start_1based)
        c_end = int(row.end_1based)
        core_len = c_end - c_start + 1
        seq_entry = locus_seq_map[lid]
        flanked_seq = seq_entry["flanked_seq"].upper()
        flank_left = c_start - int(seq_entry["flank_start"])
        # Extract [core_start - 100 .. core_end + 100] from flanked_seq
        reg_start = c_start - FLANK_BP
        reg_end = c_end + FLANK_BP
        s_off = flank_left - FLANK_BP
        e_off = flank_left + core_len + FLANK_BP
        reg_seq = flanked_seq[s_off:e_off]
        if len(reg_seq) != (core_len + 2 * FLANK_BP):
            # Fallback pad if edge case
            core_seq = seq_entry["core_seq"].upper()
            reg_seq = ("N" * FLANK_BP) + core_seq + ("N" * FLANK_BP)

        cpg_mask = compute_cpg_mask(reg_seq)
        p100 = p1b_npz[f"{lid}__phylop100"] if f"{lid}__phylop100" in p1b_npz else np.full(core_len, np.nan)

        # Build variant lookup by 1-based position
        snvs_by_pos: Dict[int, List[dict]] = {}
        indels_by_pos: Dict[int, List[dict]] = {}
        for v in vs:
            p = v["pos"]
            if p < reg_start or p > reg_end:
                continue
            if len(v["ref"]) == 1 and len(v["alt"]) == 1:
                snvs_by_pos.setdefault(p, []).append(v)
            else:
                indels_by_pos.setdefault(p, []).append(v)

        # Locus-level core & outer-flank stats
        core_snvs = [v for p in range(c_start, c_end + 1) for v in snvs_by_pos.get(p, [])]
        core_indels = [v for p in range(c_start, c_end + 1) for v in indels_by_pos.get(p, [])]
        flank_snvs = [
            v
            for p in list(range(reg_start, c_start)) + list(range(c_end + 1, reg_end + 1))
            for v in snvs_by_pos.get(p, [])
        ]
        flank_indels = [
            v
            for p in list(range(reg_start, c_start)) + list(range(c_end + 1, reg_end + 1))
            for v in indels_by_pos.get(p, [])
        ]
        core_cpg_bp = int(cpg_mask[FLANK_BP : FLANK_BP + core_len].sum())
        core_snv_single = sum(1 for v in core_snvs if v["ac"] == 1)
        core_snv_common = sum(1 for v in core_snvs if v["af"] >= 1e-3)
        flank_snv_single = sum(1 for v in flank_snvs if v["ac"] == 1)

        locus_rows.append(
            {
                "locus_id": lid,
                "category": row.category,
                "subcategory": row.subcategory,
                "chrom": row.chrom,
                "start_1based": c_start,
                "end_1based": c_end,
                "core_len_bp": core_len,
                "core_cpg_bp": core_cpg_bp,
                "core_snv_count": len(core_snvs),
                "core_snv_per_kb": round(1000.0 * len(core_snvs) / core_len, 3),
                "core_indel_count": len(core_indels),
                "core_indel_per_kb": round(1000.0 * len(core_indels) / core_len, 3),
                "core_singleton_frac": round(core_snv_single / len(core_snvs), 4) if core_snvs else np.nan,
                "core_common_1e3_count": core_snv_common,
                "core_mean_af": float(np.mean([v["af"] for v in core_snvs])) if core_snvs else 0.0,
                "flank200_snv_count": len(flank_snvs),
                "flank200_snv_per_kb": round(1000.0 * len(flank_snvs) / (2 * FLANK_BP), 3),
                "flank200_indel_count": len(flank_indels),
                "flank200_singleton_frac": round(flank_snv_single / len(flank_snvs), 4) if flank_snvs else np.nan,
                "phylop100_mean": row.phylop100_mean,
                "is_memorized": row.is_memorized,
                "ko_dll_mean_nats": row.ko_dll_mean_nats,
                "vista_tested": row.vista_tested,
                "vista_positive": row.vista_positive,
            }
        )

        # Compartment assignment for Clean Neutral Core vs Bejerano 325 UCEs
        def add_pos_to_acc(target_acc: dict, gpos: int, rel_reg_idx: int, phylop_val: float):
            is_cpg = bool(cpg_mask[rel_reg_idx])
            target_acc["total_bp"] += 1
            if is_cpg:
                target_acc["cpg_bp"] += 1
            else:
                target_acc["noncpg_bp"] += 1
            if not np.isnan(phylop_val):
                target_acc["phylop_sum"] += float(phylop_val)
                target_acc["phylop_n"] += 1

            slist = snvs_by_pos.get(gpos, [])
            if slist:
                target_acc["snv_sites_unique"] += 1
                for v in slist:
                    target_acc["snv_all"] += 1
                    if is_cpg:
                        target_acc["snv_cpg"] += 1
                    else:
                        target_acc["snv_noncpg"] += 1
                    if v["ac"] == 1:
                        target_acc["snv_singleton"] += 1
                    if v["af"] < 1e-4:
                        target_acc["snv_rare_1e4"] += 1
                    if v["af"] >= 1e-3:
                        target_acc["snv_common_1e3"] += 1
                    target_acc["af_sum"] += v["af"]

            ilist = indels_by_pos.get(gpos, [])
            for v in ilist:
                target_acc["indel_all"] += 1
                dlen = abs(len(v["ref"]) - len(v["alt"]))
                if dlen > 0 and (dlen % 10 == 0):
                    target_acc["indel_mult10"] += 1
                else:
                    target_acc["indel_non10"] += 1

        if row.category == "neutral_clean_control":
            for i in range(core_len):
                pv = float(p100[i]) if i < len(p100) else np.nan
                add_pos_to_acc(acc["Neutral_Clean_Core"], c_start + i, FLANK_BP + i, pv)
            continue

        # Record per-word gnomAD metrics for all UCEs (Bejerano + Study 2)
        wdf = words_by_locus.get(lid)
        if wdf is not None and len(wdf) > 0:
            for wr in wdf.itertuples(index=False):
                ws = int(wr.genomic_start)
                we = int(wr.genomic_end)
                wlen = we - ws + 1
                wsnvs = [v for p in range(ws, we + 1) for v in snvs_by_pos.get(p, [])]
                windels = [v for p in range(ws, we + 1) for v in indels_by_pos.get(p, [])]
                w_cpg = 0
                for p in range(ws, we + 1):
                    ridx = p - reg_start
                    if 0 <= ridx < len(cpg_mask) and cpg_mask[ridx]:
                        w_cpg += 1
                word_rows.append(
                    {
                        "word_id": wr.word_id,
                        "locus_id": lid,
                        "category": row.category,
                        "taxonomy_5tier": wr.taxonomy_5tier,
                        "chrom": row.chrom,
                        "genomic_start": ws,
                        "genomic_end": we,
                        "word_len_bp": wlen,
                        "cpg_bp": w_cpg,
                        "phylop100_mean": wr.phylop100_mean,
                        "evo2_ko_dll_nats": wr.evo2_ko_dll_nats,
                        "snv_count": len(wsnvs),
                        "snv_singleton": sum(1 for v in wsnvs if v["ac"] == 1),
                        "snv_common_1e3": sum(1 for v in wsnvs if v["af"] >= 1e-3),
                        "indel_count": len(windels),
                        "max_af": max([v["af"] for v in wsnvs], default=0.0),
                    }
                )

        if row.category != "UCE_bejerano_nonexonic":
            continue

        # Label each base of Bejerano UCE core:
        # Priority: ClassI / ClassII_Dark_ZeroJ400 / ClassII_Dark_SubJ500 -> InterWord_Spacer -> Core_Flanking_NonWord
        base_label = ["UCE_Core_Flanking_NonWord"] * core_len
        word_intervals: List[Tuple[int, int]] = []
        if wdf is not None and len(wdf) > 0:
            for wr in wdf.itertuples(index=False):
                if wr.is_repeatmasker:
                    continue
                ws = max(c_start, int(wr.genomic_start))
                we = min(c_end, int(wr.genomic_end))
                if ws > we:
                    continue
                word_intervals.append((ws - c_start, we - c_start))
                t5 = str(wr.taxonomy_5tier)
                if t5 == "Class_I_Known_Motif":
                    lbl = "UCE_ClassI_KnownMotif"
                elif t5 in ("Class_IIa_Strict_Dark_ZeroJ400", "Class_IIb_ChIP_Dark_ZeroJ400"):
                    lbl = "UCE_ClassII_Dark_ZeroJ400"
                elif t5.startswith("Class_II"):
                    lbl = "UCE_ClassII_Dark_SubJ500"
                else:
                    lbl = "UCE_Core_Flanking_NonWord"
                for idx_b in range(ws - c_start, we - c_start + 1):
                    # Keep highest-priority word label
                    if base_label[idx_b] == "UCE_Core_Flanking_NonWord":
                        base_label[idx_b] = lbl

            # Identify inter-word spacers (10 to 40 bp gaps between consecutive words in same UCE)
            word_intervals.sort()
            for (s1, e1), (s2, e2) in zip(word_intervals[:-1], word_intervals[1:]):
                gap = s2 - e1 - 1
                if 3 <= gap <= 40:
                    for idx_b in range(e1 + 1, s2):
                        if base_label[idx_b] == "UCE_Core_Flanking_NonWord":
                            base_label[idx_b] = "UCE_InterWord_Spacer"

        for i in range(core_len):
            gpos = c_start + i
            ridx = FLANK_BP + i
            pv = float(p100[i]) if i < len(p100) else np.nan
            lbl = base_label[i]
            add_pos_to_acc(acc[lbl], gpos, ridx, pv)
            if lbl in ("UCE_ClassII_Dark_ZeroJ400", "UCE_ClassII_Dark_SubJ500"):
                add_pos_to_acc(acc["UCE_ClassII_Dark_All"], gpos, ridx, pv)
                comp_bin = "UCE_ClassII_Dark_All"
            else:
                comp_bin = lbl

            if not np.isnan(pv) and comp_bin in (
                "UCE_ClassI_KnownMotif",
                "UCE_ClassII_Dark_All",
                "UCE_InterWord_Spacer",
                "UCE_Core_Flanking_NonWord",
            ):
                if pv < 4.0:
                    pb = "lt4"
                elif pv < 6.0:
                    pb = "4_to_6"
                elif pv < 8.0:
                    pb = "6_to_8"
                else:
                    pb = "ge8"
                add_pos_to_acc(phylop_acc[(comp_bin, pb)], gpos, ridx, pv)

        # Outer +/-100 bp flanks
        for gpos in list(range(reg_start, c_start)) + list(range(c_end + 1, reg_end + 1)):
            ridx = gpos - reg_start
            add_pos_to_acc(acc["UCE_Outer_Flank_100bp"], gpos, ridx, np.nan)

    # Save per-locus and per-word tables
    df_loc = pd.DataFrame(locus_rows)
    df_loc.to_csv(OUT_DATA / "gnomad_locus_selection.csv", index=False)
    df_wout = pd.DataFrame(word_rows)
    df_wout.to_csv(OUT_DATA / "gnomad_word_selection.csv", index=False)

    # Summarize compartment table
    comp_rows = []
    for c in compartments:
        a = acc[c]
        bp = max(1, a["total_bp"])
        snv = a["snv_all"]
        comp_rows.append(
            {
                "compartment": c,
                "total_bp": a["total_bp"],
                "cpg_bp": a["cpg_bp"],
                "noncpg_bp": a["noncpg_bp"],
                "cpg_frac": round(a["cpg_bp"] / bp, 4),
                "mean_phylop100": round(a["phylop_sum"] / a["phylop_n"], 3) if a["phylop_n"] > 0 else np.nan,
                "snv_count": snv,
                "snv_per_kb": round(1000.0 * snv / bp, 2),
                "snv_sites_per_kb": round(1000.0 * a["snv_sites_unique"] / bp, 2),
                "snv_cpg_per_kb": round(1000.0 * a["snv_cpg"] / max(1, a["cpg_bp"]), 2),
                "snv_noncpg_per_kb": round(1000.0 * a["snv_noncpg"] / max(1, a["noncpg_bp"]), 2),
                "singleton_count": a["snv_singleton"],
                "singleton_frac": round(a["snv_singleton"] / snv, 4) if snv > 0 else np.nan,
                "rare_lt1e4_frac": round(a["snv_rare_1e4"] / snv, 4) if snv > 0 else np.nan,
                "common_ge1e3_count": a["snv_common_1e3"],
                "common_ge1e3_per_kb": round(1000.0 * a["snv_common_1e3"] / bp, 3),
                "indel_count": a["indel_all"],
                "indel_per_kb": round(1000.0 * a["indel_all"] / bp, 2),
                "indel_non10_count": a["indel_non10"],
                "indel_mult10_count": a["indel_mult10"],
            }
        )
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(OUT_DATA / "gnomad_compartment_selection_summary.csv", index=False)

    # Save phyloP-stratified table
    pb_rows = []
    for (comp, pb), a in phylop_acc.items():
        bp = max(1, a["total_bp"])
        snv = a["snv_all"]
        pb_rows.append(
            {
                "compartment": comp,
                "phylop100_bin": pb,
                "total_bp": a["total_bp"],
                "snv_count": snv,
                "snv_per_kb": round(1000.0 * snv / bp, 2),
                "snv_noncpg_per_kb": round(1000.0 * a["snv_noncpg"] / max(1, a["noncpg_bp"]), 2),
                "singleton_frac": round(a["snv_singleton"] / snv, 4) if snv > 0 else np.nan,
                "indel_per_kb": round(1000.0 * a["indel_all"] / bp, 2),
            }
        )
    df_pb = pd.DataFrame(pb_rows)
    df_pb.to_csv(OUT_DATA / "gnomad_phylop_stratified_selection.csv", index=False)

    # Statistical hypothesis tests
    test_rows = []
    def add_test(name: str, metric: str, val_a, val_b, stat_val, pval, note=""):
        test_rows.append(
            {
                "test": name,
                "metric": metric,
                "group_a": round(float(val_a), 4) if pd.notna(val_a) else np.nan,
                "group_b": round(float(val_b), 4) if pd.notna(val_b) else np.nan,
                "effect_or_stat": round(float(stat_val), 4) if pd.notna(stat_val) else np.nan,
                "p_value": float(pval),
                "note": note,
            }
        )

    # 1. Locus-level MWU: Bejerano 325 UCEs vs 60 clean neutral controls
    bej_loc = df_loc[df_loc["category"] == "UCE_bejerano_nonexonic"]
    neu_loc = df_loc[df_loc["category"] == "neutral_clean_control"]
    for col in ["core_snv_per_kb", "core_indel_per_kb", "core_singleton_frac"]:
        a_v = bej_loc[col].dropna()
        b_v = neu_loc[col].dropna()
        u, p = stats.mannwhitneyu(a_v, b_v, alternative="two-sided")
        add_test("BejeranoUCE_vs_CleanNeutral", col, a_v.median(), b_v.median(), a_v.median() / max(1e-6, b_v.median()), p, f"n={len(a_v)} vs {len(b_v)}")

    # 2. Locus-level paired Wilcoxon: Bejerano UCE core vs own +/-100 bp outer flank
    w_stat, p_pair = stats.wilcoxon(bej_loc["core_snv_per_kb"], bej_loc["flank200_snv_per_kb"])
    add_test("BejeranoUCE_Core_vs_OuterFlank100bp", "snv_per_kb_paired", bej_loc["core_snv_per_kb"].median(), bej_loc["flank200_snv_per_kb"].median(), bej_loc["core_snv_per_kb"].median() / max(1e-6, bej_loc["flank200_snv_per_kb"].median()), p_pair, f"paired n={len(bej_loc)}")

    # 3. Memorized vs Non-memorized Bejerano UCEs
    mem_loc = bej_loc[bej_loc["is_memorized"] == True]
    nmem_loc = bej_loc[bej_loc["is_memorized"] == False]
    u, p = stats.mannwhitneyu(mem_loc["core_snv_per_kb"], nmem_loc["core_snv_per_kb"], alternative="two-sided")
    add_test("MemorizedUCE_vs_NonMemUCE", "core_snv_per_kb", mem_loc["core_snv_per_kb"].median(), nmem_loc["core_snv_per_kb"].median(), mem_loc["core_snv_per_kb"].median() / max(1e-6, nmem_loc["core_snv_per_kb"].median()), p, f"n={len(mem_loc)} vs {len(nmem_loc)}")

    # 4. VISTA Positive vs Negative Bejerano UCEs
    vpos = bej_loc[bej_loc["vista_positive"] == True]
    vneg = bej_loc[(bej_loc["vista_tested"] == True) & (bej_loc["vista_positive"] == False)]
    u, p = stats.mannwhitneyu(vpos["core_snv_per_kb"], vneg["core_snv_per_kb"], alternative="two-sided")
    add_test("VISTA_Pos_vs_VISTA_Neg_UCE", "core_snv_per_kb", vpos["core_snv_per_kb"].median(), vneg["core_snv_per_kb"].median(), vpos["core_snv_per_kb"].median() / max(1e-6, vneg["core_snv_per_kb"].median()), p, f"n={len(vpos)} vs {len(vneg)}")

    # 5. Compartment base-level Fisher tests (non-CpG SNV sites & Indels)
    pairs = [
        ("UCE_ClassII_Dark_All", "Neutral_Clean_Core"),
        ("UCE_ClassII_Dark_ZeroJ400", "Neutral_Clean_Core"),
        ("UCE_ClassI_KnownMotif", "Neutral_Clean_Core"),
        ("UCE_ClassII_Dark_All", "UCE_Outer_Flank_100bp"),
        ("UCE_ClassII_Dark_All", "UCE_Core_Flanking_NonWord"),
        ("UCE_ClassII_Dark_ZeroJ400", "UCE_Core_Flanking_NonWord"),
        ("UCE_ClassI_KnownMotif", "UCE_Core_Flanking_NonWord"),
        ("UCE_ClassII_Dark_All", "UCE_ClassI_KnownMotif"),
        ("UCE_InterWord_Spacer", "Neutral_Clean_Core"),
        ("UCE_InterWord_Spacer", "UCE_Outer_Flank_100bp"),
        ("UCE_InterWord_Spacer", "UCE_Core_Flanking_NonWord"),
    ]
    for ca, cb in pairs:
        aa, ab = acc[ca], acc[cb]
        # Non-CpG SNV rate
        or_nc, p_nc = fisher_or_rate(aa["snv_noncpg"], aa["noncpg_bp"], ab["snv_noncpg"], ab["noncpg_bp"])
        add_test(f"{ca}_vs_{cb}", "nonCpG_snv_per_kb", 1000.0 * aa["snv_noncpg"] / max(1, aa["noncpg_bp"]), 1000.0 * ab["snv_noncpg"] / max(1, ab["noncpg_bp"]), or_nc, p_nc, "Fisher exact")
        # Indel rate
        or_id, p_id = fisher_or_rate(aa["indel_all"], aa["total_bp"], ab["indel_all"], ab["total_bp"])
        add_test(f"{ca}_vs_{cb}", "indel_per_kb", 1000.0 * aa["indel_all"] / max(1, aa["total_bp"]), 1000.0 * ab["indel_all"] / max(1, ab["total_bp"]), or_id, p_id, "Fisher exact")
        # Singleton fraction
        if aa["snv_all"] > 0 and ab["snv_all"] > 0:
            tbl_s = [[aa["snv_singleton"], aa["snv_all"] - aa["snv_singleton"]], [ab["snv_singleton"], ab["snv_all"] - ab["snv_singleton"]]]
            or_s, p_s = stats.fisher_exact(tbl_s)
            add_test(f"{ca}_vs_{cb}", "singleton_frac", aa["snv_singleton"] / aa["snv_all"], ab["snv_singleton"] / ab["snv_all"], or_s, p_s, "Fisher exact")

    df_tests = pd.DataFrame(test_rows)
    df_tests.to_csv(OUT_DATA / "gnomad_selection_statistical_tests.csv", index=False)

    print("\n=== gnomAD v4 Compartment Selection Summary (Bejerano 325 UCEs vs Neutral 60) ===", flush=True)
    print(
        df_comp[
            [
                "compartment",
                "total_bp",
                "mean_phylop100",
                "snv_per_kb",
                "snv_noncpg_per_kb",
                "snv_cpg_per_kb",
                "singleton_frac",
                "common_ge1e3_per_kb",
                "indel_per_kb",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("\n=== Key gnomAD v4 Statistical Tests ===", flush=True)
    print(df_tests.head(25).to_string(index=False), flush=True)
    print(f"\n[Phase 3A] Complete in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
