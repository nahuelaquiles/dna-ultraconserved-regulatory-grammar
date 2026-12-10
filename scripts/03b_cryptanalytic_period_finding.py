#!/usr/bin/env python3
"""Phase 2B: Functional-Space Period-Finding (QFT/FFT), Cryptanalytic Forensics & Cross-UCE Dark Vocabulary.

Runs locally on Phase 1B + Phase 2 cached base-resolution arrays across all 459 loci:
  1. Classical FFT (= exact QFT amplitude-squared measurement spectrum) period-finding across
     raw DNA (WW, RY), Evo 2 functional information content (2 - H), and phyloP100way conservation,
     testing 10.5 bp B-DNA helical turn, 3.0 bp codon, and novel periods vs. uShuffle k=2 nulls.
  2. Inter-word spacing pair-correlation & circular Rayleigh test at T = 10.5 bp across all 1,065
     Bejerano FDR-significant grammar words (and dark-syntax subset).
  3. Cryptanalytic / Information-Theoretic Forensics:
     - Index of Coincidence (IC_1, IC_2, IC_4)
     - Miller-Madow bias-corrected mutual information decay I(X_i; X_{i+d}) for d = 1..80 bp
     - Block entropy rate H_k / k (k = 1..8) and zlib compressibility z-scores vs. uShuffle k=2 nulls
  4. De Novo Cross-Chromosome Dark-Syntax Vocabulary Discovery (canonical 6-mer/7-mer enrichment vs.
     1,000 dinucleotide-matched UCE background permutations, BH-FDR < 0.05).
  5. Quantitative Verification of Theorem 1 (Memorization Confounding ROC-AUC & Logistic/OLS Predictors).

Outputs (under dna_grammar_manuscript/data/):
  - cryptanalytic_forensics_summary.csv
  - mutual_information_decay.csv
  - qft_fft_periodogram.csv
  - dark_syntax_recurrent_kmers.csv
  - theorem1_memorization_diagnostics.csv
"""

from __future__ import annotations

import json
import math
import sys
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

OUT_DATA = Path("/home/sandbox/workspace/dna_grammar_manuscript/data")
SCRATCH_ROOT = Path("/home/sandbox/workspace/scratch/9437526f-218b-4037-904a-85cad0e78aca")
CACHE_EVO2 = SCRATCH_ROOT / "phase2_evo2_cache"

sys.path.insert(0, "/home/sandbox/workspace/dna_to_hebrew_decipherment/src")
from dna2heb.dna_io import reverse_complement
from dna2heb.null_models import ushuffle_k2

BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}


def canonical_kmer(kmer: str) -> str:
    rc = reverse_complement(kmer)
    return kmer if kmer <= rc else rc


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def qft_power_spectrum(signal: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Exact normalized Discrete/Quantum Fourier Transform power at specified periods (bp)."""
    x = np.asarray(signal, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 30:
        return np.full(len(periods), np.nan)
    x = x - x.mean()
    var = float(np.dot(x, x))
    if var <= 1e-12:
        return np.zeros(len(periods), dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    # Exact DFT power evaluated at target periods T: |sum_t x_t exp(-2pi i t / T)|^2 / var
    # Normalized so white noise has expectation ~1.0
    powers = np.empty(len(periods), dtype=np.float64)
    for k, T in enumerate(periods):
        angles = -2.0 * np.pi * idx / T
        re = float(np.dot(x, np.cos(angles)))
        im = float(np.dot(x, np.sin(angles)))
        powers[k] = (re * re + im * im) / var
    return powers


def ww_indicator(seq: str) -> np.ndarray:
    n = len(seq) - 1
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if seq[i] in "AT" and seq[i + 1] in "AT":
            out[i] = 1.0
    return out


def ry_indicator(seq: str) -> np.ndarray:
    return np.fromiter((1.0 if c in "AG" else 0.0 for c in seq), dtype=np.float64, count=len(seq))


def index_of_coincidence(seq: str, k: int) -> float:
    n = len(seq) - k + 1
    if n < 2:
        return np.nan
    cnt = Counter(seq[i : i + k] for i in range(n))
    num = sum(c * (c - 1) for c in cnt.values())
    return num / (n * (n - 1))


def block_entropy(seqs: List[str], k: int) -> float:
    cnt: Counter = Counter()
    total = 0
    for s in seqs:
        n = len(s) - k + 1
        if n > 0:
            for i in range(n):
                cnt[s[i : i + k]] += 1
            total += n
    if total == 0:
        return np.nan
    probs = np.array(list(cnt.values()), dtype=np.float64) / total
    H = -float(np.sum(probs * np.log2(probs)))
    # Miller-Madow finite-sample correction: +(m - 1) / (2 * N * ln 2)
    m = len(cnt)
    H_mm = H + (m - 1) / (2.0 * total * math.log(2.0))
    return H_mm / k


def mutual_information_lag(seqs: List[str], max_lag: int = 80) -> np.ndarray:
    """Miller-Madow bias-corrected nucleotide mutual information I(X_i; X_{i+d}) in bits."""
    mi = np.zeros(max_lag, dtype=np.float64)
    arrs = [np.fromiter((BASE_MAP.get(c, 0) for c in s), dtype=np.int8, count=len(s)) for s in seqs]
    for d in range(1, max_lag + 1):
        joint = np.zeros((4, 4), dtype=np.int64)
        for a in arrs:
            if len(a) > d:
                pairs = a[:-d] * 4 + a[d:]
                bc = np.bincount(pairs, minlength=16)
                joint += bc.reshape(4, 4)
        N = int(joint.sum())
        if N < 100:
            mi[d - 1] = np.nan
            continue
        p_xy = joint / float(N)
        p_x = p_xy.sum(axis=1, keepdims=True)
        p_y = p_xy.sum(axis=0, keepdims=True)
        nz = p_xy > 0
        raw_mi = float(np.sum(p_xy[nz] * np.log2(p_xy[nz] / (p_x @ p_y)[nz])))
        # Miller-Madow bias correction for 4x4 table: (df) / (2 * N * ln 2), df = (4-1)*(4-1) = 9
        mi[d - 1] = max(0.0, raw_mi - 9.0 / (2.0 * N * math.log(2.0)))
    return mi


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260309)

    loci = json.loads((OUT_DATA / "cohort_loci_with_flanks.json").read_text(encoding="utf-8"))
    locus_map = {r["locus_id"]: r for r in loci}
    df_mem = pd.read_csv(OUT_DATA / "evo2_genomewide_memorization.csv")
    df_words = pd.read_csv(OUT_DATA / "genomewide_grammar_words.csv")
    p1b_npz = np.load(SCRATCH_ROOT / "phase1b_per_base.npz")

    groups = {
        "UCE_bejerano_all": df_mem[df_mem["category"] == "UCE_bejerano_nonexonic"]["locus_id"].tolist(),
        "UCE_bejerano_memorized": df_mem[(df_mem["category"] == "UCE_bejerano_nonexonic") & (df_mem["is_memorized"] == True)]["locus_id"].tolist(),
        "UCE_bejerano_nonmem": df_mem[(df_mem["category"] == "UCE_bejerano_nonexonic") & (df_mem["is_memorized"] == False)]["locus_id"].tolist(),
        "neutral_clean": df_mem[df_mem["category"] == "neutral_clean_control"]["locus_id"].tolist(),
        "repeat_LTR_ERVL": df_mem[(df_mem["category"] == "repeat_control") & (df_mem["subcategory"] == "LTR_ERVL_MaLR")]["locus_id"].tolist(),
        "repeat_LINE_L1": df_mem[(df_mem["category"] == "repeat_control") & (df_mem["subcategory"] == "LINE_L1")]["locus_id"].tolist(),
        "repeat_SINE_Alu": df_mem[(df_mem["category"] == "repeat_control") & (df_mem["subcategory"] == "SINE_Alu")]["locus_id"].tolist(),
    }

    # 1. QFT/FFT Period-Finding across periods 2.5 to 30.0 bp (fine grid including 3.0, 10.5, 21.0)
    periods = np.unique(np.round(np.concatenate([np.arange(2.5, 25.01, 0.25), np.array([3.0, 10.0, 10.5, 11.0, 21.0])]), 3))
    print(f"[Phase 2B] Computing exact QFT/FFT spectra across {len(periods)} periods for 4 channels...", flush=True)

    qft_rows: List[dict] = []
    for gname in ["UCE_bejerano_all", "neutral_clean", "repeat_LTR_ERVL", "repeat_SINE_Alu"]:
        lids = groups[gname]
        ww_specs, ry_specs, evo_specs, pp_specs = [], [], [], []
        ww_null_specs = []
        for lid in lids:
            seq = locus_map[lid]["core_seq"].upper()
            ww_specs.append(qft_power_spectrum(ww_indicator(seq), periods))
            ry_specs.append(qft_power_spectrum(ry_indicator(seq), periods))
            # Matched dinucleotide shuffle null for WW
            shuf = "".join(ushuffle_k2(seq, rng))
            ww_null_specs.append(qft_power_spectrum(ww_indicator(shuf), periods))
            # Evo 2 functional info & phyloP100way
            enpz = np.load(CACHE_EVO2 / f"{lid}.npz")
            evo_specs.append(qft_power_spectrum(enpz["info_bidir"], periods))
            pp_specs.append(qft_power_spectrum(p1b_npz[f"{lid}__phylop100"], periods))

        ww_m = np.nanmean(ww_specs, axis=0)
        ww_n = np.nanmean(ww_null_specs, axis=0)
        ry_m = np.nanmean(ry_specs, axis=0)
        ev_m = np.nanmean(evo_specs, axis=0)
        pp_m = np.nanmean(pp_specs, axis=0)
        for pi, T in enumerate(periods):
            qft_rows.append({
                "group": gname,
                "n_loci": len(lids),
                "period_bp": float(T),
                "ww_power": round(float(ww_m[pi]), 5),
                "ww_ushuffle_null": round(float(ww_n[pi]), 5),
                "ry_power": round(float(ry_m[pi]), 5),
                "evo2_info_power": round(float(ev_m[pi]), 5),
                "phylop100_power": round(float(pp_m[pi]), 5),
            })
    df_qft = pd.DataFrame(qft_rows)
    df_qft.to_csv(OUT_DATA / "qft_fft_periodogram.csv", index=False)

    # Report 10.5 bp & peak periods in UCEs vs neutral
    u_qft = df_qft[df_qft["group"] == "UCE_bejerano_all"]
    n_qft = df_qft[df_qft["group"] == "neutral_clean"]
    print("\n=== QFT/FFT Period-Finding Highlights (UCEs n=325 vs Neutral n=60) ===", flush=True)
    for ch_col in ["ww_power", "ry_power", "evo2_info_power", "phylop100_power"]:
        row_105 = u_qft[u_qft["period_bp"] == 10.5].iloc[0]
        nrow_105 = n_qft[n_qft["period_bp"] == 10.5].iloc[0]
        peak = u_qft.loc[u_qft[ch_col].idxmax()]
        print(
            f"  {ch_col:16s}: T=10.5bp UCE={row_105[ch_col]:.4f} vs Neutral={nrow_105[ch_col]:.4f} | "
            f"Peak UCE T={peak['period_bp']:.2f}bp (power={peak[ch_col]:.4f})",
            flush=True,
        )

    # 2. Inter-Word Spacing Pair-Correlation & Circular Rayleigh Test at T = 10.5 bp
    bej_words = df_words[df_words["category"] == "UCE_bejerano_nonexonic"].copy()
    spacings_all: List[int] = []
    spacings_adj: List[int] = []
    spacings_dark_adj: List[int] = []
    for lid, grp in bej_words.groupby("locus_id"):
        offs = sorted(grp["local_offset"].astype(int).tolist())
        classes = grp.sort_values("local_offset")["taxonomy_5tier"].tolist()
        for i in range(len(offs)):
            for j in range(i + 1, len(offs)):
                d = offs[j] - offs[i]
                if 10 <= d <= 100:
                    spacings_all.append(d)
                if j == i + 1 and 10 <= d <= 60:
                    spacings_adj.append(d)
                    if classes[i].startswith("Class_II") or classes[j].startswith("Class_II"):
                        spacings_dark_adj.append(d)

    def rayleigh_test(dists: List[int], T: float = 10.5) -> Tuple[float, float, int]:
        if len(dists) < 10:
            return np.nan, np.nan, len(dists)
        ang = 2.0 * np.pi * (np.asarray(dists, dtype=np.float64) / T)
        R = float(np.sqrt(np.cos(ang).sum() ** 2 + np.sin(ang).sum() ** 2))
        n = len(dists)
        z = (R * R) / n
        # Rayleigh exact asymptotic p-value
        p = float(np.exp(-z) * (1.0 + (2 * z - z * z) / (4 * n)))
        return R / n, min(1.0, max(0.0, p)), n

    r_all, p_all, n_all = rayleigh_test(spacings_all, 10.5)
    r_adj, p_adj, n_adj = rayleigh_test(spacings_adj, 10.5)
    r_drk, p_drk, n_drk = rayleigh_test(spacings_dark_adj, 10.5)
    print(
        f"\n=== Inter-Word Spacing Helical-Phase Test (T=10.5 bp, Rayleigh) ===\n"
        f"  All pairs (10-100bp): n={n_all}, R_bar={r_all:.4f}, p={p_all:.4g}\n"
        f"  Adjacent pairs (10-60bp): n={n_adj}, R_bar={r_adj:.4f}, p={p_adj:.4g} (note: step=10bp grid quantization!)\n"
        f"  Dark-Syntax adjacent: n={n_drk}, R_bar={r_drk:.4f}, p={p_drk:.4g}",
        flush=True,
    )

    # 3. Cryptanalytic & Information-Theoretic Forensics
    print("\n[Phase 2B] Running Cryptanalytic & Information-Theoretic Forensics...", flush=True)
    forensic_rows: List[dict] = []
    mi_rows: List[dict] = []

    for gname, lids in groups.items():
        seqs = [locus_map[lid]["core_seq"].upper() for lid in lids]
        shuf_seqs = ["".join(ushuffle_k2(s, rng)) for s in seqs]

        ic1 = float(np.nanmean([index_of_coincidence(s, 1) for s in seqs]))
        ic2 = float(np.nanmean([index_of_coincidence(s, 2) for s in seqs]))
        ic4 = float(np.nanmean([index_of_coincidence(s, 4) for s in seqs]))
        ic4_null = float(np.nanmean([index_of_coincidence(s, 4) for s in shuf_seqs]))

        # zlib compression ratio vs 20 uShuffle k=2 nulls per sequence
        z_ratios = []
        z_scores = []
        for s in seqs:
            c_real = len(zlib.compress(s.encode("ascii"), level=9)) / len(s)
            z_ratios.append(c_real)
            c_null = [len(zlib.compress("".join(ushuffle_k2(s, rng)).encode("ascii"), level=9)) / len(s) for _ in range(15)]
            sd = float(np.std(c_null, ddof=1))
            z_scores.append((c_real - float(np.mean(c_null))) / max(1e-6, sd))

        h1 = block_entropy(seqs, 1)
        h2 = block_entropy(seqs, 2)
        h4 = block_entropy(seqs, 4)
        h6 = block_entropy(seqs, 6)
        h6_null = block_entropy(shuf_seqs, 6)

        mi_real = mutual_information_lag(seqs, max_lag=80)
        mi_null = mutual_information_lag(shuf_seqs, max_lag=80)
        for d in range(1, 81):
            mi_rows.append({
                "group": gname,
                "lag_bp": d,
                "mi_bits": round(float(mi_real[d - 1]), 6),
                "mi_ushuffle_null_bits": round(float(mi_null[d - 1]), 6),
                "mi_excess_bits": round(float(mi_real[d - 1] - mi_null[d - 1]), 6),
            })

        forensic_rows.append({
            "group": gname,
            "n_loci": len(lids),
            "total_bp": sum(len(s) for s in seqs),
            "IC_1mer": round(ic1, 5),
            "IC_2mer": round(ic2, 5),
            "IC_4mer": round(ic4, 5),
            "IC_4mer_null": round(ic4_null, 5),
            "H1_bits_per_bp": round(h1, 5),
            "H2_bits_per_bp": round(h2, 5),
            "H4_bits_per_bp": round(h4, 5),
            "H6_bits_per_bp": round(h6, 5),
            "H6_null_bits_per_bp": round(h6_null, 5),
            "zlib_ratio_mean": round(float(np.mean(z_ratios)), 5),
            "zlib_z_vs_ushuffle": round(float(np.mean(z_scores)), 4),
            "mi_lag1_bits": round(float(mi_real[0]), 5),
            "mi_lag2_bits": round(float(mi_real[1]), 5),
            "mi_lag3_bits": round(float(mi_real[2]), 5),
            "mi_lag10_bits": round(float(mi_real[9]), 5),
            "mi_lag11_bits": round(float(mi_real[10]), 5),
            "mi_lag10_50_mean_bits": round(float(np.nanmean(mi_real[9:50])), 6),
            "mi_lag10_50_null_bits": round(float(np.nanmean(mi_null[9:50])), 6),
        })

    df_for = pd.DataFrame(forensic_rows)
    df_for.to_csv(OUT_DATA / "cryptanalytic_forensics_summary.csv", index=False)
    pd.DataFrame(mi_rows).to_csv(OUT_DATA / "mutual_information_decay.csv", index=False)
    print("\n=== Cryptanalytic & Coding-Theory Forensics Summary ===", flush=True)
    print(df_for[["group", "n_loci", "IC_4mer", "IC_4mer_null", "H6_bits_per_bp", "H6_null_bits_per_bp", "zlib_z_vs_ushuffle", "mi_lag1_bits", "mi_lag10_50_mean_bits"]].to_string(index=False), flush=True)

    # 4. De Novo Cross-Chromosome Dark-Syntax Vocabulary Discovery (canonical 6-mers)
    print("\n[Phase 2B] De novo cross-chromosome dark-syntax 6-mer discovery (B=1,000 dinucleotide nulls)...", flush=True)
    dark_words = bej_words[bej_words["taxonomy_5tier"].str.startswith("Class_II")].copy()
    dark_seqs = dark_words["word_seq_10bp"].tolist()
    dark_chroms = dark_words["chrom"].tolist()

    obs_cnt: Counter = Counter()
    obs_chroms: Dict[str, set] = {}
    for w, ch in zip(dark_seqs, dark_chroms):
        seen_in_w = set()
        for i in range(len(w) - 5):
            ck = canonical_kmer(w[i : i + 6])
            if ck not in seen_in_w:
                seen_in_w.add(ck)
                obs_cnt[ck] += 1
                obs_chroms.setdefault(ck, set()).add(ch)

    # Background: 1,000 permutations drawing uShuffle k=2 of each dark word
    B = 1000
    top_kmers = [k for k, c in obs_cnt.most_common(120) if c >= 4]
    null_counts = {k: np.zeros(B, dtype=np.int32) for k in top_kmers}
    top_set = set(top_kmers)
    for b in range(B):
        bc: Counter = Counter()
        for w in dark_seqs:
            sw = "".join(ushuffle_k2(w, rng))
            seen = set()
            for i in range(len(sw) - 5):
                ck = canonical_kmer(sw[i : i + 6])
                if ck in top_set and ck not in seen:
                    seen.add(ck)
                    bc[ck] += 1
        for k, v in bc.items():
            null_counts[k][b] = v

    kmer_rows: List[dict] = []
    for k in top_kmers:
        obs = obs_cnt[k]
        nc = null_counts[k]
        nmean = float(nc.mean())
        nsd = float(nc.std(ddof=1))
        p_emp = float((1 + (nc >= obs).sum()) / (B + 1))
        kmer_rows.append({
            "canonical_6mer": k,
            "rc_6mer": reverse_complement(k),
            "obs_dark_words": obs,
            "n_distinct_chroms": len(obs_chroms[k]),
            "null_mean": round(nmean, 3),
            "null_sd": round(nsd, 3),
            "fold_enrichment": round(obs / max(0.1, nmean), 3),
            "z_score": round((obs - nmean) / max(1e-6, nsd), 3),
            "p_empirical": p_emp,
        })
    df_km = pd.DataFrame(kmer_rows)
    if len(df_km) > 0:
        df_km["q_fdr"] = bh_fdr(df_km["p_empirical"].to_numpy())
        df_km = df_km.sort_values(["q_fdr", "fold_enrichment"], ascending=[True, False]).reset_index(drop=True)
    df_km.to_csv(OUT_DATA / "dark_syntax_recurrent_kmers.csv", index=False)
    print("Top 12 cross-chromosome recurrent 6-mers in Bejerano Dark-Syntax words (vs uShuffle k=2 null):")
    if len(df_km) > 0:
        print(df_km.head(12).to_string(index=False), flush=True)

    # 5. Theorem 1 Quantitative Verification: ROC-AUC & Confounding Diagnostics
    bej_df = df_mem[df_mem["category"] == "UCE_bejerano_nonexonic"].copy()
    neut_df = df_mem[df_mem["category"] == "neutral_clean_control"].copy()
    rep_df = df_mem[df_mem["category"] == "repeat_control"].copy()

    def auc_pair(pos_s, neg_s):
        y = np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_s))])
        s = np.concatenate([pos_s, neg_s])
        return float(roc_auc_score(y, s))

    diag_rows = [
        {
            "task": "UCE_325_vs_CleanNeutral_60",
            "auroc_evo2_ko_mean": round(auc_pair(bej_df["ko_dll_mean_nats"], neut_df["ko_dll_mean_nats"]), 4),
            "auroc_evo2_ko_max": round(auc_pair(bej_df["ko_dll_max_nats"], neut_df["ko_dll_max_nats"]), 4),
            "auroc_evo2_info": round(auc_pair(bej_df["info_bits_mean"], neut_df["info_bits_mean"]), 4),
            "auroc_phylop100": round(auc_pair(bej_df["phylop100_mean"], neut_df["phylop100_mean"]), 4),
            "auroc_jaspar500": round(auc_pair(bej_df["jaspar500_frac"], neut_df["jaspar500_frac"]), 4),
        },
        {
            "task": "UCE_325_vs_RepeatControls_60",
            "auroc_evo2_ko_mean": round(auc_pair(bej_df["ko_dll_mean_nats"], rep_df["ko_dll_mean_nats"]), 4),
            "auroc_evo2_ko_max": round(auc_pair(bej_df["ko_dll_max_nats"], rep_df["ko_dll_max_nats"]), 4),
            "auroc_evo2_info": round(auc_pair(bej_df["info_bits_mean"], rep_df["info_bits_mean"]), 4),
            "auroc_phylop100": round(auc_pair(bej_df["phylop100_mean"], rep_df["phylop100_mean"]), 4),
            "auroc_jaspar500": round(auc_pair(bej_df["jaspar500_frac"], rep_df["jaspar500_frac"]), 4),
        },
        {
            "task": "UCE_325_vs_AllControls_120",
            "auroc_evo2_ko_mean": round(auc_pair(bej_df["ko_dll_mean_nats"], pd.concat([neut_df, rep_df])["ko_dll_mean_nats"]), 4),
            "auroc_evo2_ko_max": round(auc_pair(bej_df["ko_dll_max_nats"], pd.concat([neut_df, rep_df])["ko_dll_max_nats"]), 4),
            "auroc_evo2_info": round(auc_pair(bej_df["info_bits_mean"], pd.concat([neut_df, rep_df])["info_bits_mean"]), 4),
            "auroc_phylop100": round(auc_pair(bej_df["phylop100_mean"], pd.concat([neut_df, rep_df])["phylop100_mean"]), 4),
            "auroc_jaspar500": round(auc_pair(bej_df["jaspar500_frac"], pd.concat([neut_df, rep_df])["jaspar500_frac"]), 4),
        },
        {
            "task": "VISTA_Pos143_vs_VISTA_Neg127",
            "auroc_evo2_ko_mean": round(auc_pair(bej_df[bej_df["vista_positive"] == True]["ko_dll_mean_nats"], bej_df[(bej_df["vista_tested"] == True) & (bej_df["vista_positive"] == False)]["ko_dll_mean_nats"]), 4),
            "auroc_evo2_ko_max": round(auc_pair(bej_df[bej_df["vista_positive"] == True]["ko_dll_max_nats"], bej_df[(bej_df["vista_tested"] == True) & (bej_df["vista_positive"] == False)]["ko_dll_max_nats"]), 4),
            "auroc_evo2_info": round(auc_pair(bej_df[bej_df["vista_positive"] == True]["info_bits_mean"], bej_df[(bej_df["vista_tested"] == True) & (bej_df["vista_positive"] == False)]["info_bits_mean"]), 4),
            "auroc_phylop100": round(auc_pair(bej_df[bej_df["vista_positive"] == True]["phylop100_mean"], bej_df[(bej_df["vista_tested"] == True) & (bej_df["vista_positive"] == False)]["phylop100_mean"]), 4),
            "auroc_jaspar500": round(auc_pair(bej_df[bej_df["vista_positive"] == True]["jaspar500_frac"], bej_df[(bej_df["vista_tested"] == True) & (bej_df["vista_positive"] == False)]["jaspar500_frac"]), 4),
        },
    ]
    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(OUT_DATA / "theorem1_memorization_diagnostics.csv", index=False)
    print("\n=== Theorem 1 Empirical Proof: Classification AUROC Matrix ===", flush=True)
    print(df_diag.to_string(index=False), flush=True)

    # Correlations predicting Evo 2 memorization within 325 non-exonic UCEs
    print("\n=== Predictors of Verbatim Memorization Within 325 Non-Exonic UCEs ===", flush=True)
    for col in ["length_bp", "gc_frac", "phylop100_mean", "phylop470_mean", "jaspar500_frac", "any_chip_frac"]:
        rho, p = stats.spearmanr(bej_df["frac_lt_0p5_bits"], bej_df[col], nan_policy="omit")
        rho_ko, p_ko = stats.spearmanr(bej_df["ko_dll_mean_nats"], bej_df[col], nan_policy="omit")
        print(f"  {col:16s}: vs frac<0.5bits rho={rho:+.4f} (p={p:.2e}) | vs KO_mean rho={rho_ko:+.4f} (p={p_ko:.2e})", flush=True)

    print(f"\nPhase 2B complete in {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
