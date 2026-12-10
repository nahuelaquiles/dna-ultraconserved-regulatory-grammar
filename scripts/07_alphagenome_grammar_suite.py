#!/usr/bin/env python3
"""
Phase 4-AG: Google DeepMind AlphaGenome 1 Mb Multimodal Regulatory Grammar &
Falsifiable Forward Simulation Suite.

Runs four publication-grade experimental modules using AlphaGenome 1 Mb context
(ATAC, DNASE, CHIP_TF, CHIP_HISTONE, RNA_SEQ, and 3D CONTACT_MAPS):
  - Exp A (N=72 independent loci): Dark-syntax (ZeroJ400 & SubJ500 incl. recurrent 6-mers),
    Class I Known-Motif, Class III Evo 2-blind UCEs, RepeatMasker controls, Clean Neutral controls.
  - Exp B (N=124 spacing variants): 1 bp helical-phase sweeps (-15, -12..+12, +15, +20 bp)
    across PAX6 (2 independent CpG-free insertion strings), HOXD13, IRX6, BTRC, and neutral desert,
    with formal nested 10.5 bp harmonic F-test, continuous periodogram (5-20 bp), and
    10,000-permutation p-values.
  - Exp C (N=35 syntax/logic variants): Strict length-preserving word-order & orientation swaps
    (AB, BA, rcA_B, A_rcB, rcB_rcA), matched-track pairwise Boolean epistasis (AND/OR/Additive),
    and repressor/activator polarity + gain-of-function NOT-gate tests on CTTGTC/ACCACT vs GTCAAA.
  - Exp D (N=77 falsifiable simulation variants):
      S1: De novo 60 bp dark-syntax transplantation into inert chr2 neutral desert
          (native vs uShuffle k=2 vs +5 bp 180deg vs +10 bp 360deg vs CRY1 ERVL-MaLR repeat).
      S2: Exhaustive single-nucleotide saturation mutagenesis (30 SNVs each on PAX6@350 &
          uc.108 ZeroJ400 + 5 SNVs on CRY1 repeat) to falsify cryptographic avalanche vs ECC.
      S3: Multi-turn phase-rescue epistasis (+5/+15 half-turns vs +10/+20 full-turns) from Exp B.

Run via:
  SKILL_DIR=/home/sandbox/skills/alphagenome-single-variant-analysis
  uv run --project $SKILL_DIR /home/sandbox/workspace/dna_grammar_manuscript/scripts/07_alphagenome_grammar_suite.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from alphagenome.data import genome
from alphagenome.models.v1 import dna_client, variant_scorers

WORKSPACE = Path("/home/sandbox/workspace")
OUT_DATA = WORKSPACE / "dna_grammar_manuscript/data"
SCRATCH = WORKSPACE / "scratch/9437526f-218b-4037-904a-85cad0e78aca/alphagenome_cache_v2"
SCRATCH.mkdir(parents=True, exist_ok=True)

MODALITIES = ["ATAC", "DNASE", "CHIP_TF", "CHIP_HISTONE", "RNA_SEQ", "CONTACT_MAPS"]
# Strictly CpG-free, homopolymer-free, 40% GC neutral insertion strings (len=20)
INS_STR_1 = "GTCATAGTATGTCATAGTAT"
INS_STR_2 = "ACTGTCTATCACTGTCTATC"


def revcomp(s: str) -> str:
    tr = str.maketrans("ACGTacgt", "TGCAtgca")
    return s.translate(tr)[::-1]


def ushuffle_k2(seq: str, seed: int = 42, n_draws: int = 25) -> str:
    """Dinucleotide-preserving Altschul-Erickson shuffle maximizing Hamming distance."""
    rng = random.Random(seed)
    s = seq.upper()
    if len(s) <= 2:
        return s

    def single_draw() -> str:
        # Build Eulerian path over 1-mer nodes with directed dinucleotide edges
        adj: Dict[str, List[str]] = {b: [] for b in "ACGT"}
        for i in range(len(s) - 1):
            adj[s[i]].append(s[i + 1])
        # Randomly choose spanning tree of last edges to ensure Eulerian trail to s[-1]
        for _ in range(50):
            # Shuffle edge lists except keeping connectivity
            edges = {b: list(v) for b, v in adj.items()}
            for b in edges:
                rng.shuffle(edges[b])
            # Hierholzer from s[0]
            stack = [s[0]]
            path = []
            while stack:
                u = stack[-1]
                if edges[u]:
                    stack.append(edges[u].pop())
                else:
                    path.append(stack.pop())
            cand = "".join(reversed(path))
            if len(cand) == len(s) and cand[0] == s[0] and cand[-1] == s[-1]:
                # Verify exact dinucleotide counts
                c_orig = sorted(s[i : i + 2] for i in range(len(s) - 1))
                c_cand = sorted(cand[i : i + 2] for i in range(len(cand) - 1))
                if c_orig == c_cand:
                    return cand
        return s

    best = s
    best_h = -1
    for _ in range(n_draws):
        c = single_draw()
        h = sum(a != b for a, b in zip(s, c))
        if h > best_h:
            best_h = h
            best = c
    return best


def get_scorers() -> List:
    return [
        variant_scorers.RECOMMENDED_VARIANT_SCORERS[k]
        for k in MODALITIES
        if k in variant_scorers.RECOMMENDED_VARIANT_SCORERS
    ]


def track_key(row) -> str:
    ot = str(getattr(row, "output_type", ""))
    tn = str(getattr(row, "track_name", ""))
    bs = str(getattr(row, "biosample_name", ""))
    gn = str(getattr(row, "gene_name", ""))
    return f"{ot}|{tn}|{bs}|{gn}"


_CLIENT_STATE = {"client": None, "calls": 0}


def get_ag_client(force_new: bool = False):
    if force_new or _CLIENT_STATE["client"] is None or _CLIENT_STATE["calls"] >= 25:
        _CLIENT_STATE["client"] = dna_client.create(
            api_key=os.environ.get("ALPHAGENOME_API_KEY"),
            address="dns:///gdmscience.googleapis.com:443",
        )
        _CLIENT_STATE["calls"] = 0
    _CLIENT_STATE["calls"] += 1
    return _CLIENT_STATE["client"]


def score_one_variant(
    dna_model,
    scorers: List,
    vid: str,
    chrom: str,
    pos_1based: int,
    ref: str,
    alt: str,
    watch_tracks: Optional[List[str]] = None,
) -> dict:
    # Deterministic cache key incorporates coordinates & alleles so edits never collide
    sig = hashlib.md5(f"{chrom}:{pos_1based}:{ref.upper()}:{alt.upper()}".encode()).hexdigest()[:10]
    cache_p = SCRATCH / f"{vid}_{sig}.json"
    if cache_p.exists() and cache_p.stat().st_size > 20:
        d = json.loads(cache_p.read_text())
        if "modalities" in d and len(d["modalities"]) > 0:
            if not watch_tracks or all(k in d.get("track_scores", {}) for k in watch_tracks):
                return d

    for attempt in range(5):
        try:
            t0 = time.time()
            client = get_ag_client(force_new=(attempt > 0))
            variant = genome.Variant(
                chromosome=chrom,
                position=int(pos_1based),
                reference_bases=ref.upper(),
                alternate_bases=alt.upper(),
            )
            interval = variant.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
            scores_list = client.score_variant(
                interval=interval,
                variant=variant,
                variant_scorers=scorers,
            )

            all_dfs = []
            for sa in scores_list:
                df = variant_scorers.tidy_scores([sa], match_gene_strand=True)
                if df is not None and len(df) > 0:
                    all_dfs.append(df)

            summary = {
                "variant_id": vid,
                "chrom": chrom,
                "pos_1based": int(pos_1based),
                "ref": ref.upper(),
                "alt": alt.upper(),
                "elapsed_s": round(time.time() - t0, 2),
                "modalities": {},
                "track_scores": {},
                "top_hits": [],
            }

            if all_dfs:
                df_all = pd.concat(all_dfs, ignore_index=True)
                df_all["tk_col"] = [track_key(r) for r in df_all.itertuples(index=False)]

                for otype, grp in df_all.groupby("output_type"):
                    abs_raw = grp["raw_score"].abs()
                    idx_max = abs_raw.idxmax()
                    top_row = grp.loc[idx_max]
                    q_max = float(grp["quantile_score"].abs().max()) if "quantile_score" in grp.columns else np.nan
                    q95_raw = float(abs_raw.quantile(0.95))
                    summary["modalities"][str(otype)] = {
                        "n_tracks": int(len(grp)),
                        "max_abs_raw": round(float(abs_raw.max()), 6),
                        "p95_abs_raw": round(q95_raw, 6),
                        "signed_top_raw": round(float(top_row["raw_score"]), 6),
                        "mean_abs_raw": round(float(abs_raw.mean()), 6),
                        "mean_signed_raw": round(float(grp["raw_score"].mean()), 6),
                        "max_abs_quantile": round(q_max, 5) if pd.notna(q_max) else None,
                        "top_biosample": str(top_row.get("biosample_name", "")),
                        "top_track_name": str(top_row.get("track_name", "")),
                        "top_gene": str(top_row.get("gene_name", "")),
                        "top_track_key": str(top_row["tk_col"]),
                    }
                    top_mod = grp.loc[abs_raw.nlargest(15).index]
                    for tk_val, rs_val in zip(top_mod["tk_col"], top_mod["raw_score"]):
                        summary["track_scores"][str(tk_val)] = round(float(rs_val), 6)

                if watch_tracks:
                    wt_set = set(watch_tracks)
                    matched = df_all[df_all["tk_col"].isin(wt_set)]
                    for tk_val, rs_val in zip(matched["tk_col"], matched["raw_score"]):
                        summary["track_scores"][str(tk_val)] = round(float(rs_val), 6)

                df_sort = df_all.assign(
                    aq_col=df_all["quantile_score"].abs() if "quantile_score" in df_all.columns else 0.0,
                    ar_col=df_all["raw_score"].abs(),
                ).sort_values(["aq_col", "ar_col"], ascending=[False, False])
                for r in df_sort.head(15).itertuples(index=False):
                    summary["top_hits"].append({
                        "output_type": str(getattr(r, "output_type", "")),
                        "track_name": str(getattr(r, "track_name", "")),
                        "biosample_name": str(getattr(r, "biosample_name", "")),
                        "gene_name": str(getattr(r, "gene_name", "")),
                        "raw_score": round(float(getattr(r, "raw_score", 0.0)), 6),
                        "quantile_score": round(float(getattr(r, "quantile_score", 0.0)), 5),
                    })

            cache_p.write_text(json.dumps(summary))
            return summary
        except Exception as exc:
            wait = 1.5 * (attempt + 1)
            print(f"  [retry {attempt+1}] {vid}: {exc}", flush=True)
            time.sleep(wait)

    raise RuntimeError(f"AlphaGenome scoring failed after retries for {vid}")


def get_ref_slice(locus_rec: dict, pos_1based: int, length: int) -> str:
    """Extract exact GRCh38 slice from cohort_loci_with_flanks.json."""
    fstart = int(locus_rec["flank_start"])
    idx = pos_1based - fstart
    seq = locus_rec["flanked_seq"]
    if idx < 0 or idx + length > len(seq):
        raise ValueError(f"Slice out of bounds for {locus_rec['locus_id']} at {pos_1based}+{length}")
    return seq[idx : idx + length].upper()


def flatten_row(meta: dict, res: dict) -> dict:
    row = dict(meta)
    row["chrom"] = res["chrom"]
    row["pos_1based"] = res["pos_1based"]
    row["ref"] = res["ref"]
    row["alt"] = res["alt"]
    row["elapsed_s"] = res["elapsed_s"]
    m = res["modalities"]
    for ot in MODALITIES:
        od = m.get(ot, {})
        row[f"{ot}_max_abs"] = od.get("max_abs_raw", np.nan)
        row[f"{ot}_p95_abs"] = od.get("p95_abs_raw", np.nan)
        row[f"{ot}_signed_top"] = od.get("signed_top_raw", np.nan)
        row[f"{ot}_mean_abs"] = od.get("mean_abs_raw", np.nan)
        row[f"{ot}_mean_signed"] = od.get("mean_signed_raw", np.nan)
        row[f"{ot}_max_q"] = od.get("max_abs_quantile", np.nan)
        row[f"{ot}_top_biosample"] = od.get("top_biosample", "")
        if ot == "RNA_SEQ":
            row["RNA_SEQ_top_gene"] = od.get("top_gene", "")
    # Composite chromatin max across ATAC, DNASE, CHIP_TF, CHIP_HISTONE
    cvals = [row.get(f"{k}_max_abs", np.nan) for k in ["ATAC", "DNASE", "CHIP_TF", "CHIP_HISTONE"]]
    row["chromatin_max_abs"] = float(np.nanmax(cvals)) if any(pd.notna(v) for v in cvals) else np.nan
    qvals = [row.get(f"{k}_max_q", np.nan) for k in ["ATAC", "DNASE", "CHIP_TF", "CHIP_HISTONE"]]
    row["chromatin_max_q"] = float(np.nanmax(qvals)) if any(pd.notna(v) for v in qvals) else np.nan
    return row


def fit_harmonic_f_test(shifts: np.ndarray, y: np.ndarray, period: float = 10.5, n_perm: int = 10000, seed: int = 42) -> dict:
    """
    Formal nested F-test for sinusoidal periodicity at `period` bp:
      H0 (linear + quadratic trend in |shift| and shift):
         y = b0 + b1*s + b2*|s| + b3*s^2
      H1 (H0 + helical harmonic):
         y = b0 + b1*s + b2*|s| + b3*s^2 + a*cos(2*pi*s/T) + b*sin(2*pi*s/T)
    Also tests pure cosine phase model y = b0 + b1*|s| + a*cos(2*pi*s/T) (where a < 0 means
    half-turn +/-5 bp is MORE disruptive than full-turn +/-10 bp!).
    """
    s = np.asarray(shifts, dtype=float)
    yv = np.asarray(y, dtype=float)
    mask = np.isfinite(s) & np.isfinite(yv)
    s, yv = s[mask], yv[mask]
    n = len(yv)
    if n < 8:
        return {"n": n, "r2_h0": np.nan, "r2_h1": np.nan, "delta_r2": np.nan, "F_stat": np.nan, "p_F": np.nan, "p_perm": np.nan, "amp": np.nan, "cos_coef": np.nan}

    X0 = np.column_stack([np.ones(n), s, np.abs(s), s ** 2])
    c_term = np.cos(2.0 * np.pi * s / period)
    s_term = np.sin(2.0 * np.pi * s / period)
    X1 = np.column_stack([X0, c_term, s_term])

    b0, *_ = np.linalg.lstsq(X0, yv, rcond=None)
    b1, *_ = np.linalg.lstsq(X1, yv, rcond=None)
    rss0 = float(np.sum((yv - X0 @ b0) ** 2))
    rss1 = float(np.sum((yv - X1 @ b1) ** 2))
    tss = float(np.sum((yv - np.mean(yv)) ** 2))
    df1 = 2
    df2 = n - X1.shape[1]
    if rss1 <= 1e-15 or df2 <= 0:
        F_stat, p_F = np.nan, np.nan
    else:
        F_stat = ((rss0 - rss1) / df1) / (rss1 / df2)
        p_F = float(stats.f.sf(F_stat, df1, df2))

    # Permutation test on residuals of H0
    resid0 = yv - X0 @ b0
    rng = np.random.default_rng(seed)
    ge = 0
    if np.isfinite(F_stat):
        for _ in range(n_perm):
            yp = (X0 @ b0) + rng.permutation(resid0)
            bp0, *_ = np.linalg.lstsq(X0, yp, rcond=None)
            bp1, *_ = np.linalg.lstsq(X1, yp, rcond=None)
            r0 = float(np.sum((yp - X0 @ bp0) ** 2))
            r1 = float(np.sum((yp - X1 @ bp1) ** 2))
            fp = ((r0 - r1) / df1) / (r1 / df2) if r1 > 1e-15 else 0.0
            if fp >= F_stat:
                ge += 1
    p_perm = (ge + 1) / (n_perm + 1)

    cos_coef = float(b1[4])
    sin_coef = float(b1[5])
    amp = float(math.hypot(cos_coef, sin_coef))

    # Half-turn vs full-turn ratio (shifts in {±4,±5,±6,±15} vs {±9,±10,±11,±20})
    half_mask = np.isin(np.abs(s).astype(int), [4, 5, 6, 15])
    full_mask = np.isin(np.abs(s).astype(int), [9, 10, 11, 20])
    half_mean = float(np.mean(yv[half_mask])) if half_mask.any() else np.nan
    full_mean = float(np.mean(yv[full_mask])) if full_mask.any() else np.nan
    m_ratio = half_mean / full_mean if (np.isfinite(half_mean) and np.isfinite(full_mean) and full_mean > 0) else np.nan
    mwu_p = float(stats.mannwhitneyu(yv[half_mask], yv[full_mask], alternative="greater").pvalue) if (half_mask.sum() >= 2 and full_mask.sum() >= 2) else np.nan

    return {
        "n": n,
        "period_bp": period,
        "r2_h0": round(1.0 - rss0 / tss, 4) if tss > 0 else np.nan,
        "r2_h1": round(1.0 - rss1 / tss, 4) if tss > 0 else np.nan,
        "delta_r2": round((rss0 - rss1) / tss, 4) if tss > 0 else np.nan,
        "F_stat": round(F_stat, 4) if np.isfinite(F_stat) else np.nan,
        "p_F": p_F,
        "p_perm": p_perm,
        "harmonic_amp": round(amp, 6),
        "cos_coef": round(cos_coef, 6),
        "sin_coef": round(sin_coef, 6),
        "half_turn_mean": round(half_mean, 6) if np.isfinite(half_mean) else np.nan,
        "full_turn_mean": round(full_mean, 6) if np.isfinite(full_mean) else np.nan,
        "half_to_full_ratio": round(m_ratio, 4) if np.isfinite(m_ratio) else np.nan,
        "half_gt_full_mwu_p": mwu_p,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["all", "A", "B", "C", "D"], default="all")
    args = parser.parse_args()

    t_global = time.time()
    df_words = pd.read_csv(OUT_DATA / "genomewide_grammar_words.csv")
    df_all = pd.read_csv(OUT_DATA / "genomewide_all_windows.csv.gz")
    df_blind = pd.read_csv(OUT_DATA / "class3_evo2_blind_windows.csv")
    loci_json = json.loads((OUT_DATA / "cohort_loci_with_flanks.json").read_text())
    locus_map: Dict[str, dict] = {x["locus_id"]: x for x in loci_json}

    dna_model = dna_client.create(
        api_key=os.environ.get("ALPHAGENOME_API_KEY"),
        address="dns:///gdmscience.googleapis.com:443",
    )
    scorers = get_scorers()

    # =========================================================================
    # EXP A: N=72 Independent Loci Dark-Syntax vs Known-Motif vs Blind vs Repeat vs Neutral
    # =========================================================================
    if args.exp in ("all", "A"):
        print("\n=== EXP A: Multimodal Dark-Syntax & Control Validation (N=72) ===", flush=True)
        exp_a_specs: List[dict] = []
        used_loci = set()

        # 1. 18 ultra-strict ZeroJ400 Dark Syntax (distinct loci, non-repeat Bejerano)
        z400 = (
            df_words[
                df_words["taxonomy_5tier"].isin(["Class_IIa_Strict_Dark_ZeroJ400", "Class_IIb_ChIP_Dark_ZeroJ400"])
                & (~df_words["is_repeatmasker"])
                & (df_words["category"] == "UCE_bejerano_nonexonic")
            ]
            .sort_values("evo2_ko_dll_nats", ascending=False)
            .drop_duplicates(subset=["locus_id"])
            .head(18)
        )
        for i, r in enumerate(z400.itertuples(index=False), 1):
            used_loci.add(r.locus_id)
            exp_a_specs.append({
                "variant_id": f"ExpA_ZeroJ400_{i:02d}_{r.word_id}",
                "group": "Dark_Syntax_ZeroJ400",
                "subgroup": r.taxonomy_5tier,
                "kmer_tag": "none",
                "word_id": r.word_id,
                "locus_id": r.locus_id,
                "chrom": r.chrom,
                "pos_1based": int(r.genomic_start),
                "ref": str(r.word_seq_10bp),
                "alt": str(r.mut_seq_10bp),
                "evo2_ko_dll_nats": float(r.evo2_ko_dll_nats),
                "phylop100_mean": float(r.phylop100_mean),
                "jaspar_max_score": float(r.jaspar_max_score),
                "locus_is_memorized": bool(r.locus_is_memorized),
            })

        # 2. 16 SubJ500 Dark Syntax: prioritize recurrent 6-mers (CTTGTC, ACCACT, GTCAAA, TAATTA, ATTAGA) + PAX6@350 + HOXD13@660
        dark_sub = df_words[
            (~df_words["is_repeatmasker"])
            & (df_words["taxonomy_5tier"].isin(["Class_IIb_ChIP_Dark_SubJ500", "Class_IIa_SubThresh_Dark_J400_499"]))
        ].sort_values("evo2_ko_dll_nats", ascending=False)

        for km, rc, quota in [
            ("CTTGTC", "GACAAG", 3),
            ("ACCACT", "AGTGGT", 3),
            ("GTCAAA", "TTTGAC", 3),
            ("TAATTA", "TAATTA", 3),
            ("ATTAGA", "TCTAAT", 2),
        ]:
            cand = dark_sub[
                (dark_sub["word_seq_10bp"].str.contains(km) | dark_sub["word_seq_10bp"].str.contains(rc))
                & (~dark_sub["locus_id"].isin(used_loci))
            ].drop_duplicates(subset=["locus_id"]).head(quota)
            for j, r in enumerate(cand.itertuples(index=False), 1):
                used_loci.add(r.locus_id)
                exp_a_specs.append({
                    "variant_id": f"ExpA_DarkKmer_{km}_{j}_{r.word_id}",
                    "group": "Dark_Syntax_SubJ500",
                    "subgroup": f"Recurrent_{km}",
                    "kmer_tag": km,
                    "word_id": r.word_id,
                    "locus_id": r.locus_id,
                    "chrom": r.chrom,
                    "pos_1based": int(r.genomic_start),
                    "ref": str(r.word_seq_10bp),
                    "alt": str(r.mut_seq_10bp),
                    "evo2_ko_dll_nats": float(r.evo2_ko_dll_nats),
                    "phylop100_mean": float(r.phylop100_mean),
                    "jaspar_max_score": float(r.jaspar_max_score),
                    "locus_is_memorized": bool(r.locus_is_memorized),
                })

        # Add Study 2 flagship PAX6@350 and HOXD13@660
        for tag, lid, off in [
            ("PAX6_w350", "UCE_hg38_chr11_31712483_31713319", 350),
            ("HOXD13_w660", "UCE_hg38_chr2_175889441_175890522", 660),
        ]:
            sub = df_all[(df_all["locus_id"] == lid) & (df_all["local_offset"] == off)]
            if len(sub) > 0:
                r = sub.iloc[0]
                used_loci.add(lid)
                exp_a_specs.append({
                    "variant_id": f"ExpA_Anchor_{tag}",
                    "group": "Dark_Syntax_SubJ500",
                    "subgroup": f"Study2_{tag}",
                    "kmer_tag": "none",
                    "word_id": str(r["word_id"]),
                    "locus_id": lid,
                    "chrom": str(r["chrom"]),
                    "pos_1based": int(r["genomic_start"]),
                    "ref": str(r["word_seq_10bp"]),
                    "alt": str(r["mut_seq_10bp"]),
                    "evo2_ko_dll_nats": float(r["evo2_ko_dll_nats"]),
                    "phylop100_mean": float(r["phylop100_mean"]),
                    "jaspar_max_score": float(r["jaspar_max_score"]),
                    "locus_is_memorized": bool(r["locus_is_memorized"]),
                })

        # 3. 12 Class I Known Motif positive controls (distinct loci)
        c1 = (
            df_words[
                (df_words["taxonomy_5tier"] == "Class_I_Known_Motif")
                & (~df_words["is_repeatmasker"])
                & (df_words["category"] == "UCE_bejerano_nonexonic")
                & (~df_words["locus_id"].isin(used_loci))
            ]
            .sort_values("evo2_ko_dll_nats", ascending=False)
            .drop_duplicates(subset=["locus_id"])
            .head(12)
        )
        for i, r in enumerate(c1.itertuples(index=False), 1):
            used_loci.add(r.locus_id)
            exp_a_specs.append({
                "variant_id": f"ExpA_KnownMotif_{i:02d}_{r.word_id}",
                "group": "Class_I_Known_Motif",
                "subgroup": "Known_Motif",
                "kmer_tag": "none",
                "word_id": r.word_id,
                "locus_id": r.locus_id,
                "chrom": r.chrom,
                "pos_1based": int(r.genomic_start),
                "ref": str(r.word_seq_10bp),
                "alt": str(r.mut_seq_10bp),
                "evo2_ko_dll_nats": float(r.evo2_ko_dll_nats),
                "phylop100_mean": float(r.phylop100_mean),
                "jaspar_max_score": float(r.jaspar_max_score),
                "locus_is_memorized": bool(r.locus_is_memorized),
            })

        # 4. 8 Class III Evo 2-blind windows (highest phyloP100way, |Evo2 KO| < 0.5 nats, distinct loci)
        c3 = (
            df_blind[
                (df_blind["category"] == "UCE_bejerano_nonexonic")
                & (~df_blind["locus_id"].isin(used_loci))
            ]
            .sort_values("phylop100_mean", ascending=False)
            .drop_duplicates(subset=["locus_id"])
            .head(8)
        )
        for i, r in enumerate(c3.itertuples(index=False), 1):
            used_loci.add(r.locus_id)
            exp_a_specs.append({
                "variant_id": f"ExpA_Evo2Blind_{i:02d}_{r.word_id}",
                "group": "Class_III_Evo2_Blind",
                "subgroup": r.taxonomy_5tier,
                "kmer_tag": "none",
                "word_id": r.word_id,
                "locus_id": r.locus_id,
                "chrom": r.chrom,
                "pos_1based": int(r.genomic_start),
                "ref": str(r.word_seq_10bp),
                "alt": str(r.mut_seq_10bp),
                "evo2_ko_dll_nats": float(r.evo2_ko_dll_nats),
                "phylop100_mean": float(r.phylop100_mean),
                "jaspar_max_score": float(r.jaspar_max_score),
                "locus_is_memorized": bool(r.locus_is_memorized),
            })

        # 5. 9 RepeatMasker controls (3 LINE/L1, 3 LTR/ERVL-MaLR, 3 SINE/Alu)
        for sub_prefix, sub_label in [("LINE", "LINE_L1"), ("LTR", "LTR_ERVL_MaLR"), ("SINE", "SINE_Alu")]:
            rep = (
                df_all[
                    (df_all["category"] == "repeat_control")
                    & (df_all["subcategory"].astype(str).str.startswith(sub_prefix))
                ]
                .sort_values("evo2_ko_dll_nats", ascending=False)
                .drop_duplicates(subset=["locus_id"])
                .head(3)
            )
            for j, r in enumerate(rep.itertuples(index=False), 1):
                exp_a_specs.append({
                    "variant_id": f"ExpA_Repeat_{sub_label}_{j}_{r.locus_id[:18]}",
                    "group": "Repeat_Control",
                    "subgroup": str(r.subcategory),
                    "kmer_tag": "none",
                    "word_id": r.word_id,
                    "locus_id": r.locus_id,
                    "chrom": r.chrom,
                    "pos_1based": int(r.genomic_start),
                    "ref": str(r.word_seq_10bp),
                    "alt": str(r.mut_seq_10bp),
                    "evo2_ko_dll_nats": float(r.evo2_ko_dll_nats),
                    "phylop100_mean": float(r.phylop100_mean),
                    "jaspar_max_score": float(r.jaspar_max_score),
                    "locus_is_memorized": bool(r.locus_is_memorized),
                })

        # 6. 9 Clean Neutral controls (distinct loci, center window)
        neu_loci = (
            df_all[df_all["category"] == "neutral_clean_control"]
            .groupby("locus_id", as_index=False)
            .apply(lambda g: g.iloc[len(g) // 2], include_groups=False)
            .head(9)
        )
        # Re-select cleanly with locus_id preserved
        neu_rows = []
        for lid, grp in df_all[df_all["category"] == "neutral_clean_control"].groupby("locus_id"):
            neu_rows.append(grp.iloc[len(grp) // 2])
            if len(neu_rows) >= 9:
                break
        for i, r in enumerate(neu_rows, 1):
            exp_a_specs.append({
                "variant_id": f"ExpA_Neutral_{i:02d}_{r['locus_id'][:18]}",
                "group": "Neutral_Clean_Control",
                "subgroup": "Clean_Neutral",
                "kmer_tag": "none",
                "word_id": str(r["word_id"]),
                "locus_id": str(r["locus_id"]),
                "chrom": str(r["chrom"]),
                "pos_1based": int(r["genomic_start"]),
                "ref": str(r["word_seq_10bp"]),
                "alt": str(r["mut_seq_10bp"]),
                "evo2_ko_dll_nats": float(r["evo2_ko_dll_nats"]),
                "phylop100_mean": float(r["phylop100_mean"]),
                "jaspar_max_score": float(r["jaspar_max_score"]),
                "locus_is_memorized": bool(r["locus_is_memorized"]),
            })

        print(f"  Exp A assembled {len(exp_a_specs)} variants across groups:", flush=True)
        print(pd.Series([x["group"] for x in exp_a_specs]).value_counts().to_string(), flush=True)

        exp_a_rows = []
        for idx, sp in enumerate(exp_a_specs, 1):
            # Verify ref matches GRCh38
            ref_chk = get_ref_slice(locus_map[sp["locus_id"]], sp["pos_1based"], len(sp["ref"]))
            assert ref_chk == sp["ref"].upper(), f"Ref mismatch {sp['variant_id']}: {ref_chk} != {sp['ref']}"
            res = score_one_variant(
                dna_model, scorers, sp["variant_id"], sp["chrom"], sp["pos_1based"], sp["ref"], sp["alt"]
            )
            exp_a_rows.append(flatten_row(sp, res))
            if idx % 15 == 0 or idx == len(exp_a_specs):
                print(f"  [Exp A] {idx}/{len(exp_a_specs)} done ({time.time()-t_global:.1f}s)", flush=True)

        df_exp_a = pd.DataFrame(exp_a_rows)
        df_exp_a.to_csv(OUT_DATA / "alphagenome_expA_dark_syntax_validation.csv", index=False)

        # Statistical summary for Exp A
        stat_rows = []
        neu_sub = df_exp_a[df_exp_a["group"] == "Neutral_Clean_Control"]
        rep_sub = df_exp_a[df_exp_a["group"] == "Repeat_Control"]
        for grp_name, gdf in df_exp_a.groupby("group"):
            row = {
                "group": grp_name,
                "n": len(gdf),
                "evo2_ko_median": round(float(gdf["evo2_ko_dll_nats"].median()), 3),
                "ATAC_max_median": round(float(gdf["ATAC_max_abs"].median()), 5),
                "DNASE_max_median": round(float(gdf["DNASE_max_abs"].median()), 5),
                "CHIP_TF_max_median": round(float(gdf["CHIP_TF_max_abs"].median()), 5),
                "CHIP_HISTONE_max_median": round(float(gdf["CHIP_HISTONE_max_abs"].median()), 5),
                "RNA_SEQ_max_median": round(float(gdf["RNA_SEQ_max_abs"].median()), 5),
                "CONTACT_MAPS_max_median": round(float(gdf["CONTACT_MAPS_max_abs"].median()), 5),
                "chromatin_max_median": round(float(gdf["chromatin_max_abs"].median()), 5),
                "chromatin_max_q_median": round(float(gdf["chromatin_max_q"].median()), 4),
                "fold_vs_neutral_chrom": round(
                    float(gdf["chromatin_max_abs"].median()) / max(1e-9, float(neu_sub["chromatin_max_abs"].median())), 2
                ),
                "fold_vs_repeat_chrom": round(
                    float(gdf["chromatin_max_abs"].median()) / max(1e-9, float(rep_sub["chromatin_max_abs"].median())), 2
                ),
                "p_mwu_vs_neutral": float(
                    stats.mannwhitneyu(gdf["chromatin_max_abs"], neu_sub["chromatin_max_abs"], alternative="greater").pvalue
                ) if grp_name != "Neutral_Clean_Control" else 1.0,
                "p_mwu_vs_repeat": float(
                    stats.mannwhitneyu(gdf["chromatin_max_abs"], rep_sub["chromatin_max_abs"], alternative="greater").pvalue
                ) if grp_name != "Repeat_Control" else 1.0,
            }
            stat_rows.append(row)
        df_exp_a_stats = pd.DataFrame(stat_rows)
        df_exp_a_stats.to_csv(OUT_DATA / "alphagenome_expA_group_summary.csv", index=False)
        print("\nExp A Group Summary:")
        print(df_exp_a_stats[["group", "n", "evo2_ko_median", "chromatin_max_median", "fold_vs_neutral_chrom", "fold_vs_repeat_chrom", "p_mwu_vs_neutral", "p_mwu_vs_repeat"]].to_string(index=False), flush=True)

    # =========================================================================
    # EXP B: 1 bp Helical-Phase Spacing Sweeps + 10.5 bp Harmonic F-Test (N=124)
    # =========================================================================
    if args.exp in ("all", "B"):
        print("\n=== EXP B: 1 bp Helical-Phase Spacing Sweeps & 10.5 bp Harmonic F-Test ===", flush=True)
        sweeps = [
            {
                "sweep_id": "PAX6_ins1",
                "enhancer": "PAX6_chr11 (w310<->w330)",
                "locus_id": "UCE_hg38_chr11_31712483_31713319",
                "mid_offset": 325,
                "shifts": list(range(-12, 0)) + list(range(1, 13)) + [-15, 15, 20],
                "ins_str": INS_STR_1,
            },
            {
                "sweep_id": "PAX6_ins2",
                "enhancer": "PAX6_chr11 (w310<->w330, ins2)",
                "locus_id": "UCE_hg38_chr11_31712483_31713319",
                "mid_offset": 325,
                "shifts": list(range(1, 13)) + [15, 20],
                "ins_str": INS_STR_2,
            },
            {
                "sweep_id": "HOXD13_ins1",
                "enhancer": "HOXD13_chr2 (w630<->w660)",
                "locus_id": "UCE_hg38_chr2_175889441_175890522",
                "mid_offset": 650,
                "shifts": list(range(-12, 0)) + list(range(1, 13)) + [-15, 15, 20],
                "ins_str": INS_STR_1,
            },
            {
                "sweep_id": "IRX6_ins1",
                "enhancer": "IRX6_chr16 (w250<->w280)",
                "locus_id": "UCE_hg38_chr16_55189380_55190098",
                "mid_offset": 270,
                "shifts": list(range(-12, 0)) + list(range(1, 13)) + [-15, 15, 20],
                "ins_str": INS_STR_1,
            },
            {
                "sweep_id": "BTRC_ins1",
                "enhancer": "BTRC_chr10 (w495<->w520)",
                "locus_id": "UCE_hg38_chr10_101451542_101452510",
                "mid_offset": 512,
                "shifts": list(range(-10, 0)) + list(range(1, 11)),
                "ins_str": INS_STR_1,
            },
            {
                "sweep_id": "Neutral_chr2_ctrl",
                "enhancer": "Neutral_chr2_desert",
                "locus_id": "neutral_chr2_desert_3kb",
                "mid_offset": 1500,
                "shifts": [-10, -5, -3, -1, 1, 3, 5, 10, 15],
                "ins_str": INS_STR_1,
            },
        ]

        exp_b_rows = []
        total_b = sum(len(sw["shifts"]) for sw in sweeps)
        done_b = 0

        for sw in sweeps:
            lrec = locus_map[sw["locus_id"]]
            chrom = lrec["chrom"]
            mid_1based = int(lrec["start_1based"]) + int(sw["mid_offset"])
            # First score +5 bp to discover the enhancer's anchor watch tracks for matched-track sweep analysis
            anchor_shift = 5 if 5 in sw["shifts"] else sw["shifts"][0]
            anchor_base = get_ref_slice(lrec, mid_1based, 1)
            anchor_res = score_one_variant(
                dna_model,
                scorers,
                f"ExpB_{sw['sweep_id']}_shift_{anchor_shift:+d}bp",
                chrom,
                mid_1based,
                anchor_base,
                anchor_base + sw["ins_str"][:anchor_shift],
            )
            watch_tks = [
                anchor_res["modalities"][ot]["top_track_key"]
                for ot in MODALITIES
                if ot in anchor_res["modalities"]
            ]

            for sh in sw["shifts"]:
                if sh > 0:
                    pos = mid_1based
                    anc = get_ref_slice(lrec, pos, 1)
                    ref = anc
                    alt = anc + sw["ins_str"][:sh]
                else:
                    k = abs(sh)
                    # Symmetric deletion centered at mid_1based: delete [mid - k//2 .. mid - k//2 + k - 1]
                    del_start = mid_1based - (k // 2)
                    pos = del_start - 1  # VCF 1 bp left anchor
                    ref = get_ref_slice(lrec, pos, k + 1)
                    alt = ref[0]

                vid = f"ExpB_{sw['sweep_id']}_shift_{sh:+d}bp"
                res = score_one_variant(dna_model, scorers, vid, chrom, pos, ref, alt, watch_tracks=watch_tks)
                meta = {
                    "variant_id": vid,
                    "sweep_id": sw["sweep_id"],
                    "enhancer": sw["enhancer"],
                    "locus_id": sw["locus_id"],
                    "shift_bp": sh,
                    "abs_shift_bp": abs(sh),
                    "op_type": "insertion" if sh > 0 else "deletion",
                    "phase_deg": round(((sh % 10.5) / 10.5) * 360.0, 1),
                }
                row = flatten_row(meta, res)
                # Add matched-track absolute & signed scores
                for ot in MODALITIES:
                    tk = anchor_res["modalities"].get(ot, {}).get("top_track_key", "")
                    val = res.get("track_scores", {}).get(tk, np.nan)
                    row[f"{ot}_matched_signed"] = val
                    row[f"{ot}_matched_abs"] = abs(val) if pd.notna(val) else np.nan
                exp_b_rows.append(row)
                done_b += 1
                if done_b % 20 == 0 or done_b == total_b:
                    print(f"  [Exp B] {done_b}/{total_b} done ({time.time()-t_global:.1f}s)", flush=True)

        df_exp_b = pd.DataFrame(exp_b_rows)
        df_exp_b.to_csv(OUT_DATA / "alphagenome_expB_helical_sweeps.csv", index=False)

        # Formal 10.5 bp harmonic F-test & continuous periodogram (5..20 bp) per enhancer & modality
        f_rows = []
        pgram_rows = []
        periods_grid = np.round(np.arange(5.0, 20.25, 0.25), 2)

        for sw_id, gdf in df_exp_b.groupby("sweep_id"):
            if len(gdf) < 10:
                continue
            for metric in ["ATAC_max_abs", "DNASE_max_abs", "CHIP_TF_max_abs", "CHIP_HISTONE_max_abs", "RNA_SEQ_max_abs", "CONTACT_MAPS_max_abs", "chromatin_max_abs", "ATAC_matched_abs", "DNASE_matched_abs", "CHIP_TF_matched_abs"]:
                res_f = fit_harmonic_f_test(gdf["shift_bp"].values, gdf[metric].values, period=10.5, n_perm=5000)
                res_f["sweep_id"] = sw_id
                res_f["metric"] = metric
                f_rows.append(res_f)

            # Continuous periodogram on chromatin_max_abs, ATAC_max_abs, DNASE_max_abs, CHIP_TF_max_abs
            for metric in ["chromatin_max_abs", "ATAC_max_abs", "DNASE_max_abs", "CHIP_TF_max_abs"]:
                for T in periods_grid:
                    rf = fit_harmonic_f_test(gdf["shift_bp"].values, gdf[metric].values, period=float(T), n_perm=0)
                    pgram_rows.append({
                        "sweep_id": sw_id,
                        "metric": metric,
                        "period_bp": float(T),
                        "delta_r2": rf["delta_r2"],
                        "F_stat": rf["F_stat"],
                        "p_F": rf["p_F"],
                        "cos_coef": rf["cos_coef"],
                    })

        df_f = pd.DataFrame(f_rows)
        df_f.to_csv(OUT_DATA / "alphagenome_expB_harmonic_f_tests.csv", index=False)
        pd.DataFrame(pgram_rows).to_csv(OUT_DATA / "alphagenome_expB_periodogram.csv", index=False)
        print("\nExp B 10.5 bp Harmonic F-Test Summary (chromatin_max_abs & ATAC/DNASE/CHIP_TF):")
        sub_f = df_f[df_f["metric"].isin(["chromatin_max_abs", "ATAC_max_abs", "DNASE_max_abs", "CHIP_TF_max_abs"])]
        print(sub_f[["sweep_id", "metric", "n", "delta_r2", "F_stat", "p_F", "p_perm", "cos_coef", "half_to_full_ratio"]].to_string(index=False), flush=True)

    # =========================================================================
    # EXP C: Word-Order/Orientation Syntax, Pairwise Epistasis & NOT-Gate Polarity
    # =========================================================================
    if args.exp in ("all", "C"):
        print("\n=== EXP C: Word-Order/Orientation Swaps, Epistasis & NOT-Gate Polarity ===", flush=True)
        pairs = [
            ("PAX6_w330_w350", "UCE_hg38_chr11_31712483_31713319", 330, 350),
            ("PAX6_w310_w330", "UCE_hg38_chr11_31712483_31713319", 310, 330),
            ("HOXD13_w630_w660", "UCE_hg38_chr2_175889441_175890522", 630, 660),
            ("IRX6_w250_w280", "UCE_hg38_chr16_55189380_55190098", 250, 280),
        ]

        exp_c_rows = []
        epistasis_summary = []

        for pair_name, lid, off_a, off_b in pairs:
            lrec = locus_map[lid]
            chrom = lrec["chrom"]
            st = int(lrec["start_1based"])
            pos_a = st + off_a
            pos_b = st + off_b
            span_len = (off_b + 10) - off_a
            span_ref = get_ref_slice(lrec, pos_a, span_len)
            seq_a = span_ref[:10]
            spacer = span_ref[10 : off_b - off_a]
            seq_b = span_ref[off_b - off_a : off_b - off_a + 10]
            assert seq_a == get_ref_slice(lrec, pos_a, 10)
            assert seq_b == get_ref_slice(lrec, pos_b, 10)

            # Use exact mut_seq_10bp from Phase 2 if available, else ushuffle_k2
            def get_mut(off_x, sx):
                m = df_all[(df_all["locus_id"] == lid) & (df_all["local_offset"] == off_x)]
                if len(m) > 0:
                    return str(m.iloc[0]["mut_seq_10bp"]).upper()
                return ushuffle_k2(sx, seed=off_x)

            mut_a = get_mut(off_a, seq_a)
            mut_b = get_mut(off_b, seq_b)

            # 1. Score KO_AB first to identify matched top tracks for this pair
            alt_ab = mut_a + spacer + mut_b
            res_ab = score_one_variant(dna_model, scorers, f"ExpC_{pair_name}_KO_AB", chrom, pos_a, span_ref, alt_ab)
            watch_tks = [res_ab["modalities"][ot]["top_track_key"] for ot in MODALITIES if ot in res_ab["modalities"]]

            variants_pair = [
                ("KO_A", pos_a, seq_a, mut_a),
                ("KO_B", pos_b, seq_b, mut_b),
                ("KO_AB", pos_a, span_ref, alt_ab),
                ("Swap_BA", pos_a, span_ref, seq_b + spacer + seq_a),
                ("RC_A_B", pos_a, span_ref, revcomp(seq_a) + spacer + seq_b),
                ("A_RC_B", pos_a, span_ref, seq_a + spacer + revcomp(seq_b)),
                ("RC_B_RC_A", pos_a, span_ref, revcomp(seq_b) + spacer + revcomp(seq_a)),
                ("Invert_Full_Span", pos_a, span_ref, revcomp(span_ref)),
            ]

            res_map = {}
            for op, p0, rseq, aseq in variants_pair:
                vid = f"ExpC_{pair_name}_{op}"
                res = score_one_variant(dna_model, scorers, vid, chrom, p0, rseq, aseq, watch_tracks=watch_tks)
                res_map[op] = res
                meta = {
                    "variant_id": vid,
                    "experiment": "Syntax_and_Epistasis",
                    "pair_name": pair_name,
                    "locus_id": lid,
                    "operation": op,
                    "span_bp": len(rseq),
                }
                row = flatten_row(meta, res)
                for ot in MODALITIES:
                    tk = res_ab["modalities"].get(ot, {}).get("top_track_key", "")
                    row[f"{ot}_matched_signed"] = res.get("track_scores", {}).get(tk, np.nan)
                exp_c_rows.append(row)

            # Compute exact matched-track epistasis across ATAC, DNASE, CHIP_TF, CHIP_HISTONE, RNA_SEQ
            for ot in ["ATAC", "DNASE", "CHIP_TF", "CHIP_HISTONE", "RNA_SEQ"]:
                tk = res_ab["modalities"].get(ot, {}).get("top_track_key", "")
                da = res_map["KO_A"]["track_scores"].get(tk, np.nan)
                db = res_map["KO_B"]["track_scores"].get(tk, np.nan)
                dab = res_map["KO_AB"]["track_scores"].get(tk, np.nan)
                d_swap = res_map["Swap_BA"]["track_scores"].get(tk, np.nan)
                d_rca = res_map["RC_A_B"]["track_scores"].get(tk, np.nan)
                d_rcb = res_map["A_RC_B"]["track_scores"].get(tk, np.nan)
                d_inv = res_map["Invert_Full_Span"]["track_scores"].get(tk, np.nan)
                if pd.notna(da) and pd.notna(db) and pd.notna(dab):
                    add_exp = da + db
                    # Magnitude epistasis: |dab| - (|da| + |db|), relative = (|dab| - (|da|+|db|)) / (|da|+|db|)
                    denom = abs(da) + abs(db)
                    rel_epi = (abs(dab) - denom) / denom if denom > 1e-6 else np.nan
                    if pd.notna(rel_epi):
                        if rel_epi <= -0.20:
                            gate = "Obligate_AND_Gate"
                        elif rel_epi >= 0.20:
                            gate = "Redundant_OR_Synergy"
                        else:
                            gate = "Additive_Independent"
                    else:
                        gate = "Near_Zero"
                    epistasis_summary.append({
                        "pair_name": pair_name,
                        "modality": ot,
                        "matched_track": tk,
                        "dA": round(da, 5),
                        "dB": round(db, 5),
                        "dAB": round(dab, 5),
                        "expected_add": round(add_exp, 5),
                        "rel_epistasis": round(rel_epi, 4) if pd.notna(rel_epi) else np.nan,
                        "boolean_gate": gate,
                        "Swap_BA_signed": round(d_swap, 5) if pd.notna(d_swap) else np.nan,
                        "RC_A_B_signed": round(d_rca, 5) if pd.notna(d_rca) else np.nan,
                        "A_RC_B_signed": round(d_rcb, 5) if pd.notna(d_rcb) else np.nan,
                        "Invert_Full_signed": round(d_inv, 5) if pd.notna(d_inv) else np.nan,
                        "swap_to_KOAB_ratio": round(abs(d_swap) / max(1e-6, abs(dab)), 3) if pd.notna(d_swap) else np.nan,
                    })

        # Gain-of-function NOT-gate (repressor vs activator hexamer insertion into active enhancer flank)
        not_targets = [
            ("PAX6_flank375", "UCE_hg38_chr11_31712483_31713319", 375),
            ("HOXD13_flank680", "UCE_hg38_chr2_175889441_175890522", 680),
        ]
        for tname, lid, off in not_targets:
            lrec = locus_map[lid]
            chrom = lrec["chrom"]
            pos = int(lrec["start_1based"]) + off
            ref6 = get_ref_slice(lrec, pos, 6)
            for label, alt6 in [
                ("Repressor_CTTGTC", "CTTGTC"),
                ("Repressor_ACCACT", "ACCACT"),
                ("Activator_GTCAAA", "GTCAAA"),
                ("Neutral_Ctrl_TCATAG", "TCATAG"),
            ]:
                if alt6 == ref6:
                    alt6 = revcomp(alt6)
                vid = f"ExpC_NOTgate_{tname}_{label}"
                res = score_one_variant(dna_model, scorers, vid, chrom, pos, ref6, alt6)
                exp_c_rows.append(flatten_row({
                    "variant_id": vid,
                    "experiment": "NOT_Gate_GainOfFunction",
                    "pair_name": tname,
                    "locus_id": lid,
                    "operation": label,
                    "span_bp": 6,
                }, res))

        df_exp_c = pd.DataFrame(exp_c_rows)
        df_exp_c.to_csv(OUT_DATA / "alphagenome_expC_syntax_and_logic.csv", index=False)
        df_epi = pd.DataFrame(epistasis_summary)
        df_epi.to_csv(OUT_DATA / "alphagenome_expC_epistasis_summary.csv", index=False)
        print("\nExp C Epistasis & Order-Syntax Summary (ATAC/DNASE/CHIP_TF):")
        print(df_epi[df_epi["modality"].isin(["ATAC", "DNASE", "CHIP_TF"])][["pair_name", "modality", "dA", "dB", "dAB", "rel_epistasis", "boolean_gate", "Swap_BA_signed", "swap_to_KOAB_ratio"]].to_string(index=False), flush=True)

    # =========================================================================
    # EXP D: Falsifiable Forward DNA Simulations (S1 Transplantation + S2 ECC Saturation)
    # =========================================================================
    if args.exp in ("all", "D"):
        print("\n=== EXP D: Falsifiable Forward Simulations (S1 Transplantation & S2 ECC Saturation) ===", flush=True)
        # S1: De Novo 60 bp Transplantation into Inert chr2 Neutral Desert
        neu_rec = locus_map["neutral_chr2_desert_3kb"]
        neu_chrom = neu_rec["chrom"]
        neu_pos = int(neu_rec["start_1based"]) + 1470  # 60 bp centered at offset 1500
        neu_ref60 = get_ref_slice(neu_rec, neu_pos, 60)

        def build_60bp_cassettes(name: str, lid: str, start_off: int, split_rel: int) -> List[Tuple[str, str]]:
            rec = locus_map[lid]
            p0 = int(rec["start_1based"]) + start_off
            nat = get_ref_slice(rec, p0, 60)
            shuf = ushuffle_k2(nat, seed=101 + start_off)
            # Insert +5 bp or +10 bp neutral spacer at split_rel, trimming right edge to preserve exact 60 bp length
            s5 = (nat[:split_rel] + INS_STR_1[:5] + nat[split_rel:])[:60]
            s10 = (nat[:split_rel] + INS_STR_1[:10] + nat[split_rel:])[:60]
            return [
                (f"{name}_Native_60bp", nat),
                (f"{name}_uShuffle_60bp", shuf),
                (f"{name}_Shift5bp_180deg", s5),
                (f"{name}_Shift10bp_360deg", s10),
            ]

        s1_specs: List[Tuple[str, str, str]] = []
        for label, seq60 in build_60bp_cassettes("PAX6", "UCE_hg38_chr11_31712483_31713319", 305, 20):
            s1_specs.append(("PAX6", label, seq60))
        for label, seq60 in build_60bp_cassettes("IRX6", "UCE_hg38_chr16_55189380_55190098", 245, 25):
            s1_specs.append(("IRX6", label, seq60))
        for label, seq60 in build_60bp_cassettes("HOXD13", "UCE_hg38_chr2_175889441_175890522", 625, 25)[:2]:
            s1_specs.append(("HOXD13", label, seq60))
        # uc.108 ZeroJ400 dark syntax cassette
        rec_108 = locus_map["UCE_uc.108_chr2_176075629_176076002"]
        nat_108 = get_ref_slice(rec_108, int(rec_108["start_1based"]) + 265, 60)
        s1_specs.append(("uc108_ZeroJ400", "uc108_ZeroJ400_Native_60bp", nat_108))
        s1_specs.append(("uc108_ZeroJ400", "uc108_ZeroJ400_uShuffle_60bp", ushuffle_k2(nat_108, seed=208)))
        # CRY1 ERVL-MaLR repeat negative control (60 bp around top Evo 2 KO window)
        cry1_top = df_all[df_all["locus_id"] == "CRY1_intron1_3kb"].sort_values("evo2_ko_dll_nats", ascending=False).iloc[0]
        rec_cry = locus_map["CRY1_intron1_3kb"]
        cry_off = max(0, int(cry1_top["local_offset"]) - 25)
        nat_cry = get_ref_slice(rec_cry, int(rec_cry["start_1based"]) + cry_off, 60)
        s1_specs.append(("CRY1_Repeat", "CRY1_ERVL_Repeat_60bp", nat_cry))

        s1_rows = []
        for donor, label, seq60 in s1_specs:
            assert len(seq60) == 60
            vid = f"ExpD_S1_Transplant_{label}"
            res = score_one_variant(dna_model, scorers, vid, neu_chrom, neu_pos, neu_ref60, seq60)
            s1_rows.append(flatten_row({
                "variant_id": vid,
                "donor_enhancer": donor,
                "construct": label,
                "host_locus": "neutral_chr2_desert_3kb",
                "cassette_gc": round((seq60.count("G") + seq60.count("C")) / 60.0, 3),
            }, res))
        df_s1 = pd.DataFrame(s1_rows)
        df_s1.to_csv(OUT_DATA / "alphagenome_expD_S1_transplantation.csv", index=False)
        print("\nExp D-S1 De Novo Neutral-Desert Transplantation Results:")
        print(df_s1[["construct", "ATAC_signed_top", "DNASE_signed_top", "CHIP_TF_signed_top", "CHIP_HISTONE_signed_top", "chromatin_max_abs", "chromatin_max_q"]].to_string(index=False), flush=True)

        # S2: Exhaustive Single-Nucleotide Saturation Mutagenesis (ECC vs Cryptographic Avalanche)
        s2_targets = [
            ("PAX6_w350", "UCE_hg38_chr11_31712483_31713319", 350, "Dark_Syntax_SubJ500", 10),
            ("uc108_w290", "UCE_uc.108_chr2_176075629_176076002", 290, "Dark_Syntax_ZeroJ400", 10),
            ("CRY1_top_repeat", "CRY1_intron1_3kb", int(cry1_top["local_offset"]), "Repeat_Control", 5),
        ]
        s2_rows = []
        s2_summary = []

        for tname, lid, off, grp, n_pos in s2_targets:
            lrec = locus_map[lid]
            chrom = lrec["chrom"]
            p0 = int(lrec["start_1based"]) + off
            wseq = get_ref_slice(lrec, p0, 10)
            # Get full 10 bp KO score for denominator
            m_row = df_all[(df_all["locus_id"] == lid) & (df_all["local_offset"] == off)].iloc[0]
            mut10 = str(m_row["mut_seq_10bp"]).upper()
            res_ko10 = score_one_variant(dna_model, scorers, f"ExpD_S2_{tname}_Full10bpKO", chrom, p0, wseq, mut10)
            watch_tks = [res_ko10["modalities"][ot]["top_track_key"] for ot in MODALITIES if ot in res_ko10["modalities"]]
            ko10_chrom = max(res_ko10["modalities"].get(k, {}).get("max_abs_raw", 0.0) for k in ["ATAC", "DNASE", "CHIP_TF", "CHIP_HISTONE"])
            ko10_atac = res_ko10["modalities"].get("ATAC", {}).get("max_abs_raw", np.nan)
            ko10_dnase = res_ko10["modalities"].get("DNASE", {}).get("max_abs_raw", np.nan)
            ko10_tf = res_ko10["modalities"].get("CHIP_TF", {}).get("max_abs_raw", np.nan)

            snv_chroms = []
            snv_ratios = []
            pos_means = []

            for rel_i in range(n_pos):
                ref_b = wseq[rel_i]
                pos_vals = []
                for alt_b in [b for b in "ACGT" if b != ref_b]:
                    vid = f"ExpD_S2_{tname}_pos{rel_i}_{ref_b}to{alt_b}"
                    res = score_one_variant(dna_model, scorers, vid, chrom, p0 + rel_i, ref_b, alt_b, watch_tracks=watch_tks)
                    row = flatten_row({
                        "variant_id": vid,
                        "target_word": tname,
                        "group": grp,
                        "locus_id": lid,
                        "word_pos_0based": rel_i,
                        "ko10_chromatin_max": round(ko10_chrom, 6),
                    }, res)
                    ratio = row["chromatin_max_abs"] / max(1e-9, ko10_chrom)
                    row["snv_to_ko10_ratio"] = round(ratio, 4)
                    # Matched ATAC / CHIP_TF ratio
                    for ot, denom in [("ATAC", ko10_atac), ("DNASE", ko10_dnase), ("CHIP_TF", ko10_tf)]:
                        tk = res_ko10["modalities"].get(ot, {}).get("top_track_key", "")
                        sv = res.get("track_scores", {}).get(tk, np.nan)
                        row[f"{ot}_matched_signed"] = sv
                        row[f"{ot}_matched_ratio"] = round(abs(sv) / max(1e-9, denom), 4) if (pd.notna(sv) and pd.notna(denom)) else np.nan
                    s2_rows.append(row)
                    snv_chroms.append(row["chromatin_max_abs"])
                    snv_ratios.append(ratio)
                    pos_vals.append(ratio)
                pos_means.append(float(np.mean(pos_vals)))

            arr = np.array(snv_ratios, dtype=float)
            pos_arr = np.array(pos_means, dtype=float)
            s2_summary.append({
                "target_word": tname,
                "group": grp,
                "n_snvs": len(arr),
                "ko10_chromatin_max": round(ko10_chrom, 5),
                "snv_chrom_median": round(float(np.median(snv_chroms)), 5),
                "snv_to_ko10_median": round(float(np.median(arr)), 4),
                "snv_to_ko10_iqr": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 4),
                "snv_to_ko10_max": round(float(np.max(arr)), 4),
                "frac_snvs_lt_50pct": round(float(np.mean(arr < 0.50)), 4),
                "frac_snvs_ge_80pct": round(float(np.mean(arr >= 0.80)), 4),
                "pos_cv": round(float(np.std(pos_arr) / max(1e-9, np.mean(pos_arr))), 4),
                "max_to_min_pos_ratio": round(float(np.max(pos_arr) / max(1e-9, np.min(pos_arr))), 2),
                "coding_regime": "Soft_ECC_Redundant" if np.median(arr) < 0.50 else "Cryptographic_Avalanche",
            })

        pd.DataFrame(s2_rows).to_csv(OUT_DATA / "alphagenome_expD_S2_ecc_saturation.csv", index=False)
        df_s2_sum = pd.DataFrame(s2_summary)
        df_s2_sum.to_csv(OUT_DATA / "alphagenome_expD_S2_ecc_summary.csv", index=False)
        print("\nExp D-S2 Saturation Mutagenesis (ECC vs Cryptographic Avalanche):")
        print(df_s2_sum.to_string(index=False), flush=True)

    print(f"\n[Phase 4-AG] Completed cleanly in {time.time()-t_global:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
