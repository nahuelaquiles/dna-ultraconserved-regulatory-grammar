#!/usr/bin/env python3
"""Phase 2: Genome-Wide Evo 2-7B Bidirectional Memorization Audit & Clean-Calibrated 10 bp KO Census.

Runs across all 459 GRCh38 loci (325 strictly non-exonic Bejerano UCEs, 12 Study 2 long UCE anchors,
60 clean RepeatMasker-free neutral controls, 60 RepeatMasker-stratified retrotransposon controls,
and 2 Study 2 benchmark controls):
  1. Bidirectional `evo2/forward` (+/-1,000 bp flanks) extracting per-base forward & reverse surprisal
     (bits), Shannon entropy, information content (2 - H), preference margin, verbatim memorization
     fraction (<0.5 bits/base), 20 bp rolling min surprisal, and forward-vs-reverse strand asymmetry.
  2. Bidirectional sliding 10 bp dinucleotide-preserving (`uShuffle k=2`, maximal-Hamming) knockout
     mutagenesis via batched `evo2/score` (+/-500 bp flanks, step=10 bp; step=5 bp on Study 2 anchors).
  3. Genome-wide empirical null calibration against all clean RepeatMasker-free windows in the 60
     matched neutral controls -> exact empirical p-values, Benjamini-Hochberg FDR (q < 0.05), and
     a reviewer-proof 5-tier grammar taxonomy separating Ultra-Strict Dark Syntax (0 JASPAR>=400,
     0 ChIP), Sub-Threshold Dark Syntax (0 JASPAR>=500, 0 ChIP), and Motifless ChIP Dark Syntax.

Checkpointed per locus in scratch so runs are 100% resumable.
Outputs (under dna_grammar_manuscript/data/):
  - evo2_genomewide_memorization.csv
  - genomewide_grammar_words.csv
  - genomewide_all_windows.csv.gz
  - class3_evo2_blind_windows.csv
"""

from __future__ import annotations

import base64
import io
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
from scipy import stats

socket.setdefaulttimeout(120)

OUT_DATA = Path("/home/sandbox/workspace/dna_grammar_manuscript/data")
SCRATCH_ROOT = Path("/home/sandbox/workspace/scratch/9437526f-218b-4037-904a-85cad0e78aca")
CACHE_EVO2 = SCRATCH_ROOT / "phase2_evo2_cache"
CACHE_EVO2.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, "/home/sandbox/workspace/dna_to_hebrew_decipherment/src")
from dna2heb.dna_io import reverse_complement
from dna2heb.null_models import ushuffle_k2

EVO2_BASE = "http://evo2.tools.internal/biology/arc/evo2"
DNA_ASCII = np.array([65, 67, 71, 84], dtype=np.int64)
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
COMP_MAP = str.maketrans("ACGT", "TGCA")

SESS = requests.Session()


def evo2_forward(sequence: str, retries: int = 12) -> np.ndarray:
    global SESS
    payload = {"sequence": sequence, "output_layers": ["output_layer"]}
    for attempt in range(retries):
        try:
            r = SESS.post(f"{EVO2_BASE}/forward", json=payload, timeout=120)
            if r.status_code == 200:
                raw = base64.b64decode(r.json()["data"])
                npz = np.load(io.BytesIO(raw))
                key = npz.files[0]
                return npz[key]
            print(f"  [WARN] evo2/forward HTTP {r.status_code} len={len(sequence)} (try {attempt+1}/{retries})", flush=True)
            if r.status_code in (502, 503, 504):
                SESS = requests.Session()
            time.sleep(min(10.0, 2.0 * (attempt + 1)))
        except Exception as exc:
            print(f"  [WARN] evo2/forward exc attempt {attempt+1}: {exc}", flush=True)
            SESS = requests.Session()
            time.sleep(min(10.0, 2.0 * (attempt + 1)))
    raise RuntimeError(f"evo2/forward failed after {retries} retries")


def evo2_score_batch(sequences: List[str], batch_size: int = 16, retries: int = 12) -> np.ndarray:
    global SESS
    out: List[float] = []
    for i in range(0, len(sequences), batch_size):
        chunk = sequences[i : i + batch_size]
        ok = False
        for attempt in range(retries):
            try:
                r = SESS.post(f"{EVO2_BASE}/score", json={"sequences": chunk}, timeout=120)
                if r.status_code == 200:
                    out.extend(float(x) for x in r.json()["scores"])
                    ok = True
                    break
                print(f"  [WARN] evo2/score HTTP {r.status_code} batch {i} (try {attempt+1}/{retries})", flush=True)
                if r.status_code in (502, 503, 504):
                    SESS = requests.Session()
                time.sleep(min(10.0, 2.0 * (attempt + 1)))
            except Exception as exc:
                print(f"  [WARN] evo2/score exc batch {i} attempt {attempt+1}: {exc}", flush=True)
                SESS = requests.Session()
                time.sleep(min(10.0, 2.0 * (attempt + 1)))
        if not ok:
            raise RuntimeError(f"evo2/score failed at batch {i}")
    return np.array(out, dtype=np.float64)


def extract_base_metrics(logits_3d: np.ndarray, seq: str, core_start: int, core_len: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = logits_3d[0] if logits_3d.ndim == 3 else logits_3d
    sub = arr[core_start - 1 : core_start + core_len - 1, DNA_ASCII].astype(np.float64)
    m = sub.max(axis=1, keepdims=True)
    log_z = m + np.log(np.exp(sub - m).sum(axis=1, keepdims=True))
    log_p = sub - log_z
    p = np.exp(log_p)
    core_seq = seq[core_start : core_start + core_len]
    true_idx = np.fromiter((BASE_TO_IDX.get(ch, 0) for ch in core_seq), dtype=np.int64, count=core_len)
    rows = np.arange(core_len)
    true_lp = log_p[rows, true_idx]
    surprisal_bits = (-true_lp / np.log(2.0)).astype(np.float32)
    entropy_bits = (-(p * log_p).sum(axis=1) / np.log(2.0)).astype(np.float32)
    # Preference margin: true base log_p minus mean of 3 alternate bases
    alt_mean_lp = (log_p.sum(axis=1) - true_lp) / 3.0
    pref_margin = (true_lp - alt_mean_lp).astype(np.float32)
    return surprisal_bits, entropy_bits, pref_margin


def perturb_window_deterministic(window_seq: str, seed: int) -> str:
    rng = np.random.default_rng(np.random.PCG64(seed))
    best = window_seq
    best_hd = -1
    for _ in range(25):
        cand = "".join(ushuffle_k2(window_seq, rng))
        hd = sum(a != b for a, b in zip(window_seq, cand))
        if hd > best_hd:
            best_hd = hd
            best = cand
            if hd >= len(window_seq) - 2:
                break
    if best_hd < max(5, len(window_seq) // 2):
        best = window_seq.translate(COMP_MAP)
    return best


def rolling_min(x: np.ndarray, w: int = 20) -> float:
    if len(x) < w:
        return float(np.mean(x))
    cs = np.cumsum(np.insert(x.astype(np.float64), 0, 0.0))
    means = (cs[w:] - cs[:-w]) / float(w)
    return float(np.min(means))


def has_palindrome_6bp(seq: str) -> bool:
    for i in range(len(seq) - 5):
        sub = seq[i : i + 6]
        if sub == reverse_complement(sub):
            return True
    return False


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = q
    return out


def process_locus(rec: dict, idx: int) -> dict:
    lid = rec["locus_id"]
    cfile = CACHE_EVO2 / f"{lid}.npz"
    mfile = CACHE_EVO2 / f"{lid}.json"
    if cfile.exists() and mfile.exists():
        return json.loads(mfile.read_text(encoding="utf-8"))

    flanked = rec["flanked_seq"].upper()
    s1 = int(rec["start_1based"])
    e1 = int(rec["end_1based"])
    fs = int(rec["flank_start"])
    core_start = s1 - fs
    core_len = e1 - s1 + 1
    core_seq = flanked[core_start : core_start + core_len]
    assert core_seq == rec["core_seq"].upper(), f"Core mismatch on {lid}"

    # 1. Bidirectional forward pass (+/-1,000 bp flanks)
    logits_fwd = evo2_forward(flanked)
    surp_fwd, ent_fwd, pm_fwd = extract_base_metrics(logits_fwd, flanked, core_start, core_len)

    rc_flanked = reverse_complement(flanked)
    rc_core_start = len(flanked) - (core_start + core_len)
    logits_rev = evo2_forward(rc_flanked)
    surp_rev_rc, ent_rev_rc, pm_rev_rc = extract_base_metrics(logits_rev, rc_flanked, rc_core_start, core_len)
    surp_rev = surp_rev_rc[::-1].copy()
    ent_rev = ent_rev_rc[::-1].copy()
    pm_rev = pm_rev_rc[::-1].copy()

    surp_bidir = 0.5 * (surp_fwd + surp_rev)
    ent_bidir = 0.5 * (ent_fwd + ent_rev)
    info_bidir = 2.0 - ent_bidir
    pm_bidir = 0.5 * (pm_fwd + pm_rev)
    min_strand_surp = np.minimum(surp_fwd, surp_rev)

    # 2. Bidirectional sliding 10 bp knockout mutagenesis (+/-500 bp flanks)
    flank_ko = 500
    ko_left = max(0, core_start - flank_ko)
    ko_right = min(len(flanked), core_start + core_len + flank_ko)
    wt_ko = flanked[ko_left:ko_right]
    rel_core_start = core_start - ko_left
    seq_len_ko = len(wt_ko)

    # Step 5 bp on Study 2 anchors (high-res), step 10 bp on full 447-locus expansion
    step = 5 if rec["category"] == "UCE_study2_anchor" else 10
    win_size = 10
    offsets = list(range(0, core_len - win_size + 1, step))

    fwd_seqs = [wt_ko]
    rev_seqs = [reverse_complement(wt_ko)]
    mut_seqs_10bp = []
    for w_i, off in enumerate(offsets):
        w_wt = core_seq[off : off + win_size]
        seed = (abs(hash(lid)) + off * 131 + 17) & 0xFFFFFFFF
        w_mut = perturb_window_deterministic(w_wt, seed)
        mut_seqs_10bp.append(w_mut)
        p0 = rel_core_start + off
        mut_full = wt_ko[:p0] + w_mut + wt_ko[p0 + win_size :]
        fwd_seqs.append(mut_full)
        rev_seqs.append(reverse_complement(mut_full))

    scores_fwd = evo2_score_batch(fwd_seqs, batch_size=16)
    scores_rev = evo2_score_batch(rev_seqs, batch_size=16)
    # Total log-likelihood lost (nats) = (WT_mean - MUT_mean) * L_seq, averaged across strands
    wt_f, mut_f = scores_fwd[0], scores_fwd[1:]
    wt_r, mut_r = scores_rev[0], scores_rev[1:]
    ko_dll_fwd = ((wt_f - mut_f) * seq_len_ko).astype(np.float32)
    ko_dll_rev = ((wt_r - mut_r) * seq_len_ko).astype(np.float32)
    ko_dll_bidir = (0.5 * (ko_dll_fwd + ko_dll_rev)).astype(np.float32)

    np.savez_compressed(
        cfile,
        surp_fwd=surp_fwd,
        surp_rev=surp_rev,
        ent_bidir=ent_bidir,
        info_bidir=info_bidir,
        pm_bidir=pm_bidir,
        win_offsets=np.array(offsets, dtype=np.int32),
        ko_dll_fwd=ko_dll_fwd,
        ko_dll_rev=ko_dll_rev,
        ko_dll_bidir=ko_dll_bidir,
    )

    min20_fwd = rolling_min(surp_fwd, 20)
    min20_rev = rolling_min(surp_rev, 20)
    frac_lt_0p5 = float((min_strand_surp < 0.5).mean())
    frac_fwd_lt_0p5 = float((surp_fwd < 0.5).mean())
    frac_rev_lt_0p5 = float((surp_rev < 0.5).mean())

    summary = {
        "locus_id": lid,
        "category": rec["category"],
        "subcategory": rec["subcategory"],
        "chrom": rec["chrom"],
        "start_1based": s1,
        "end_1based": e1,
        "length_bp": core_len,
        "step_bp": step,
        "n_windows": len(offsets),
        "fwd_surp_mean": round(float(surp_fwd.mean()), 4),
        "rev_surp_mean": round(float(surp_rev.mean()), 4),
        "bidir_surp_mean": round(float(surp_bidir.mean()), 4),
        "strand_asym_bits": round(float(abs(surp_fwd.mean() - surp_rev.mean())), 4),
        "info_bits_mean": round(float(info_bidir.mean()), 4),
        "pref_margin_mean": round(float(pm_bidir.mean()), 4),
        "min20_fwd_bits": round(min20_fwd, 4),
        "min20_rev_bits": round(min20_rev, 4),
        "min20_any_bits": round(min(min20_fwd, min20_rev), 4),
        "frac_lt_0p5_bits": round(frac_lt_0p5, 4),
        "frac_fwd_lt_0p5": round(frac_fwd_lt_0p5, 4),
        "frac_rev_lt_0p5": round(frac_rev_lt_0p5, 4),
        "is_memorized": bool((frac_lt_0p5 >= 0.05) or (min(min20_fwd, min20_rev) < 0.50)),
        "is_strand_asym_mem": bool((abs(frac_fwd_lt_0p5 - frac_rev_lt_0p5) >= 0.05) or (abs(min20_fwd - min20_rev) >= 0.80)),
        "ko_dll_mean_nats": round(float(ko_dll_bidir.mean()), 4),
        "ko_dll_median_nats": round(float(np.median(ko_dll_bidir)), 4),
        "ko_dll_p95_nats": round(float(np.percentile(ko_dll_bidir, 95)), 4),
        "ko_dll_max_nats": round(float(ko_dll_bidir.max()), 4),
        "mut_seqs": mut_seqs_10bp,
    }
    mfile.write_text(json.dumps(summary), encoding="utf-8")
    return summary


def main() -> None:
    t0 = time.perf_counter()
    # Health check Evo 2
    r = SESS.get("http://evo2.tools.internal/v1/health/ready", timeout=30)
    print(f"[Phase 2] Evo 2 health check: HTTP {r.status_code}", flush=True)

    loci = json.loads((OUT_DATA / "cohort_loci_with_flanks.json").read_text(encoding="utf-8"))
    df_ann = pd.read_csv(OUT_DATA / "uce_cohort_annotations.csv")
    p1b_npz = np.load(SCRATCH_ROOT / "phase1b_per_base.npz")

    print(f"[Phase 2] Scoring all {len(loci)} loci via bidirectional Evo 2-7B /forward + /score...", flush=True)
    summaries: List[dict] = []
    for i, rec in enumerate(loci):
        s = process_locus(rec, i)
        summaries.append({k: v for k, v in s.items() if k != "mut_seqs"})
        if (i + 1) % 25 == 0 or (i + 1) == len(loci):
            elapsed = time.perf_counter() - t0
            rate = (i + 1) / max(1e-6, elapsed)
            rem = (len(loci) - (i + 1)) / max(1e-6, rate)
            print(f"  Scored {i+1}/{len(loci)} loci ({elapsed:.1f}s elapsed, est {rem/60:.1f} min remaining)...", flush=True)

    df_mem = pd.DataFrame(summaries)
    df_merged = df_ann.merge(
        df_mem.drop(columns=["category", "subcategory", "chrom", "start_1based", "end_1based", "length_bp"]),
        on="locus_id",
        how="left",
    )

    # Assemble window-level table across ALL 459 loci joined with Phase 1B base-resolution tracks
    print("[Phase 2] Assembling window-level dataset and clean neutral null calibration...", flush=True)
    win_rows: List[dict] = []
    locus_map = {r["locus_id"]: r for r in loci}
    for s in summaries:
        lid = s["locus_id"]
        rec = locus_map[lid]
        core_seq = rec["core_seq"].upper()
        s1 = int(rec["start_1based"])
        npz = np.load(CACHE_EVO2 / f"{lid}.npz")
        mfull = json.loads((CACHE_EVO2 / f"{lid}.json").read_text(encoding="utf-8"))
        mut_seqs = mfull["mut_seqs"]

        offsets = npz["win_offsets"]
        ko_bidir = npz["ko_dll_bidir"]
        ko_fwd = npz["ko_dll_fwd"]
        ko_rev = npz["ko_dll_rev"]
        info_arr = npz["info_bidir"]
        pm_arr = npz["pm_bidir"]
        surp_f = npz["surp_fwd"]
        surp_r = npz["surp_rev"]

        pp100 = p1b_npz[f"{lid}__phylop100"]
        pp470 = p1b_npz[f"{lid}__phylop470"]
        rmsk = p1b_npz[f"{lid}__rmsk"]
        j_max = p1b_npz[f"{lid}__jaspar_max"]
        j400 = p1b_npz[f"{lid}__jaspar400"]
        j500 = p1b_npz[f"{lid}__jaspar500"]
        j600 = p1b_npz[f"{lid}__jaspar600"]
        enc = p1b_npz[f"{lid}__encode_chip"]
        rmp = p1b_npz[f"{lid}__remap_chip"]

        for wi, off in enumerate(offsets):
            off = int(off)
            o2 = off + 10
            wseq = core_seq[off:o2]
            pp100_sl = pp100[off:o2]
            pp470_sl = pp470[off:o2]
            win_rows.append({
                "word_id": f"{lid}_w{off}",
                "locus_id": lid,
                "category": rec["category"],
                "subcategory": rec["subcategory"],
                "chrom": rec["chrom"],
                "genomic_start": s1 + off,
                "genomic_end": s1 + o2 - 1,
                "local_offset": off,
                "word_seq_10bp": wseq,
                "mut_seq_10bp": mut_seqs[wi],
                "gc_frac": round((wseq.count("G") + wseq.count("C")) / 10.0, 2),
                "has_cpg": "CG" in wseq,
                "has_palindrome_6bp": has_palindrome_6bp(wseq),
                "is_repeatmasker": bool(rmsk[off:o2].any()),
                "rmsk_bp": int(rmsk[off:o2].sum()),
                "evo2_ko_dll_nats": round(float(ko_bidir[wi]), 4),
                "evo2_ko_fwd_nats": round(float(ko_fwd[wi]), 4),
                "evo2_ko_rev_nats": round(float(ko_rev[wi]), 4),
                "evo2_info_bits": round(float(info_arr[off:o2].mean()), 4),
                "evo2_pref_margin": round(float(pm_arr[off:o2].mean()), 4),
                "evo2_min_surp_bits": round(float(np.minimum(surp_f[off:o2], surp_r[off:o2]).mean()), 4),
                "locus_is_memorized": bool(s["is_memorized"]),
                "phylop100_mean": round(float(np.nanmean(pp100_sl)) if np.isfinite(pp100_sl).any() else np.nan, 4),
                "phylop100_max": round(float(np.nanmax(pp100_sl)) if np.isfinite(pp100_sl).any() else np.nan, 4),
                "phylop470_mean": round(float(np.nanmean(pp470_sl)) if np.isfinite(pp470_sl).any() else np.nan, 4),
                "jaspar_max_score": round(float(j_max[off:o2].max()), 1),
                "jaspar400_bp": int((j400[off:o2] > 0).sum()),
                "jaspar500_bp": int((j500[off:o2] > 0).sum()),
                "jaspar600_bp": int((j600[off:o2] > 0).sum()),
                "encode_chip_max": int(enc[off:o2].max()),
                "remap_chip_max": int(rmp[off:o2].max()),
                "any_chip": bool((enc[off:o2].max() > 0) or (rmp[off:o2].max() > 0)),
            })

    df_win = pd.DataFrame(win_rows)

    # Clean genome-wide null calibration from ALL RepeatMasker-free windows in the 60 neutral_clean_control loci
    null_mask = (df_win["category"] == "neutral_clean_control") & (~df_win["is_repeatmasker"])
    null_vals = df_win.loc[null_mask, "evo2_ko_dll_nats"].to_numpy(dtype=np.float64)
    null_sorted = np.sort(null_vals)
    n_null = len(null_vals)
    null_mean = float(null_vals.mean())
    null_sd = float(null_vals.std(ddof=1))
    null_med = float(np.median(null_vals))
    null_mad = float(np.median(np.abs(null_vals - null_med)))
    null_p95 = float(np.percentile(null_vals, 95))
    null_p99 = float(np.percentile(null_vals, 99))
    z25_cutoff = null_mean + 2.5 * null_sd

    print(
        f"  Clean Neutral Calibration (N={n_null} windows across 60 neutral loci): "
        f"mean={null_mean:.4f}, sd={null_sd:.4f}, med={null_med:.4f}, MAD={null_mad:.4f}, "
        f"p95={null_p95:.4f}, p99={null_p99:.4f}, z>=2.5 cutoff={z25_cutoff:.4f} nats",
        flush=True,
    )

    # Compute z-scores and exact empirical upper-tail p-values for every window
    dll_all = df_win["evo2_ko_dll_nats"].to_numpy(dtype=np.float64)
    df_win["clean_z"] = np.round((dll_all - null_mean) / max(1e-9, null_sd), 3)
    df_win["robust_z"] = np.round((dll_all - null_med) / max(1e-9, 1.4826 * null_mad), 3)
    # Count null_vals >= x via searchsorted
    ge_counts = n_null - np.searchsorted(null_sorted, dll_all, side="left")
    df_win["p_empirical"] = (1.0 + ge_counts) / (1.0 + n_null)

    # Compute BH-FDR separately across all non-exonic Bejerano UCE windows (and across all UCE windows)
    uce_mask = df_win["category"].isin(["UCE_bejerano_nonexonic", "UCE_study2_anchor"])
    df_win["q_fdr"] = np.nan
    df_win.loc[uce_mask, "q_fdr"] = bh_fdr(df_win.loc[uce_mask, "p_empirical"].to_numpy())

    # Assign 5-tier reviewer-proof taxonomy to every window
    def classify_window(row) -> str:
        if row["is_repeatmasker"]:
            return "Repeat_Element"
        pp = row["phylop100_mean"]
        if pd.isna(pp) or pp < 2.0:
            return "Class_IV_Unconserved"
        if row["jaspar500_bp"] > 0:
            return "Class_I_Known_Motif"
        if not row["any_chip"]:
            if row["jaspar400_bp"] == 0:
                return "Class_IIa_Strict_Dark_ZeroJ400"
            return "Class_IIa_SubThresh_Dark_J400_499"
        if row["jaspar400_bp"] == 0:
            return "Class_IIb_ChIP_Dark_ZeroJ400"
        return "Class_IIb_ChIP_Dark_SubJ500"

    df_win["taxonomy_5tier"] = df_win.apply(classify_window, axis=1)

    # Extract FDR-significant non-overlapping grammar words in UCEs (q_fdr < 0.05 AND clean_z >= 2.5)
    sig_uce = df_win[uce_mask & (df_win["q_fdr"] < 0.05) & (df_win["clean_z"] >= 2.5)].copy()
    # Non-overlapping peak picking per locus (greedy by descending evo2_ko_dll_nats, >=10 bp apart)
    kept_words: List[dict] = []
    for lid, grp in sig_uce.groupby("locus_id", sort=False):
        grp_s = grp.sort_values("evo2_ko_dll_nats", ascending=False)
        chosen_offs: List[int] = []
        for _, r in grp_s.iterrows():
            off = int(r["local_offset"])
            if all(abs(off - c) >= 10 for c in chosen_offs):
                chosen_offs.append(off)
                kept_words.append(r.to_dict())
    df_words = pd.DataFrame(kept_words)
    if len(df_words) > 0:
        df_words = df_words.sort_values("evo2_ko_dll_nats", ascending=False).reset_index(drop=True)

    # Extract Class III Evo 2-Blind Ultraconserved windows (rmsk=0, phyloP100 >= 6.0, q_fdr >= 0.25, dll <= 0.5)
    df_c3 = df_win[
        uce_mask
        & (~df_win["is_repeatmasker"])
        & (df_win["phylop100_mean"] >= 6.0)
        & (df_win["q_fdr"] >= 0.25)
        & (df_win["evo2_ko_dll_nats"] <= 0.5)
    ].sort_values("phylop100_mean", ascending=False)

    # Also summarize per-locus non-repeat KO stats and significant word count
    loc_word_counts = df_words.groupby("locus_id").size().rename("n_fdr_grammar_words") if len(df_words) > 0 else pd.Series(dtype=int)
    loc_dark_counts = (
        df_words[df_words["taxonomy_5tier"].str.startswith("Class_II")].groupby("locus_id").size().rename("n_fdr_dark_words")
        if len(df_words) > 0
        else pd.Series(dtype=int)
    )
    df_merged = df_merged.merge(loc_word_counts, on="locus_id", how="left").merge(loc_dark_counts, on="locus_id", how="left")
    df_merged["n_fdr_grammar_words"] = df_merged["n_fdr_grammar_words"].fillna(0).astype(int)
    df_merged["n_fdr_dark_words"] = df_merged["n_fdr_dark_words"].fillna(0).astype(int)

    # Save deliverables
    df_merged.to_csv(OUT_DATA / "evo2_genomewide_memorization.csv", index=False)
    df_words.to_csv(OUT_DATA / "genomewide_grammar_words.csv", index=False)
    df_c3.head(500).to_csv(OUT_DATA / "class3_evo2_blind_windows.csv", index=False)
    df_win.to_csv(OUT_DATA / "genomewide_all_windows.csv.gz", index=False, compression="gzip")

    # Print rich publication-grade summaries
    print("\n=== Phase 2 Genome-Wide Evo 2 Paradox Summary ===", flush=True)
    grp_mem = df_merged.groupby(["category", "subcategory"]).agg(
        n=("locus_id", "count"),
        mem_n=("is_memorized", "sum"),
        mem_pct=("is_memorized", lambda s: 100.0 * s.mean()),
        asym_pct=("is_strand_asym_mem", lambda s: 100.0 * s.mean()),
        surp_mean=("bidir_surp_mean", "mean"),
        ko_mean=("ko_dll_mean_nats", "mean"),
        ko_max_med=("ko_dll_max_nats", "median"),
        fdr_words=("n_fdr_grammar_words", "sum"),
    )
    print(grp_mem.round(3).to_string(), flush=True)

    # Non-exonic Bejerano UCEs only (clean non-overlapping genome-wide stats)
    bej_words = df_words[df_words["category"] == "UCE_bejerano_nonexonic"] if len(df_words) > 0 else pd.DataFrame()
    print(f"\n=== FDR-Significant Grammar Words (q < 0.05 & clean_z >= 2.5; N_total={len(df_words)}, Bejerano_only={len(bej_words)}) ===", flush=True)
    if len(df_words) > 0:
        print("All UCEs (Bejerano + Study 2 anchors):")
        print(df_words["taxonomy_5tier"].value_counts().to_string(), flush=True)
        print("\nBejerano 325 non-exonic UCEs only:")
        print(bej_words["taxonomy_5tier"].value_counts().to_string(), flush=True)
        non_rep = bej_words[bej_words["taxonomy_5tier"] != "Repeat_Element"]
        n_dark_any = int(non_rep["taxonomy_5tier"].str.startswith("Class_II").sum())
        n_dark_zero400 = int(non_rep["taxonomy_5tier"].str.endswith("ZeroJ400").sum())
        print(
            f"Bejerano non-repeat FDR words={len(non_rep)}: Dark Syntax (0 JASPAR>=500)={n_dark_any} "
            f"({100.0*n_dark_any/max(1,len(non_rep)):.1f}%), Ultra-Strict Zero JASPAR>=400={n_dark_zero400} "
            f"({100.0*n_dark_zero400/max(1,len(non_rep)):.1f}%)",
            flush=True,
        )

    # Also test memorized vs non-memorized Bejerano UCEs and VISTA positive vs negative
    bej_m = df_merged[df_merged["category"] == "UCE_bejerano_nonexonic"]
    v_test = bej_m[bej_m["vista_tested"] == True]
    if len(v_test) > 0:
        vp = v_test[v_test["vista_positive"] == True]
        vn = v_test[v_test["vista_positive"] == False]
        u_ko, p_ko = stats.mannwhitneyu(vp["ko_dll_mean_nats"], vn["ko_dll_mean_nats"], alternative="two-sided")
        u_pp, p_pp = stats.mannwhitneyu(vp["phylop100_mean"], vn["phylop100_mean"], alternative="two-sided")
        print(
            f"\nVISTA In Vivo Benchmark (N={len(v_test)}: pos={len(vp)}, neg={len(vn)}): "
            f"Evo2 KO mean pos={vp['ko_dll_mean_nats'].mean():.3f} vs neg={vn['ko_dll_mean_nats'].mean():.3f} (MWU p={p_ko:.3e}); "
            f"phyloP100 pos={vp['phylop100_mean'].mean():.3f} vs neg={vn['phylop100_mean'].mean():.3f} (MWU p={p_pp:.3e})",
            flush=True,
        )

    print(f"\nPhase 2 complete in {(time.perf_counter()-t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
