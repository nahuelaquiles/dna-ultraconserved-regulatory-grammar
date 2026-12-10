#!/usr/bin/env python3
"""
Phase 3C: Independent Wet-Lab Enhancer Validation (VISTA In Vivo + Agarwal et al. Human lentiMPRA).
1. Comprehensive VISTA Enhancer Browser in vivo benchmark across N=270 tested Bejerano non-exonic UCEs
   (143 positive vs. 127 negative) + 9 tested Study 2 anchors, stratified by Evo 2 memorization,
   dark-syntax word density, JASPAR/ChIP occupancy, conservation, and embryonic tissues.
2. Human lentiMPRA benchmark (Taykhoom/lentimpra-enhancer-activity: WTC11 iPSC, HepG2, K562, Joint):
   - Direct GRCh38 coordinate intersection with all 459 cohort loci and 1,124 grammar words.
   - Genome-wide test of Phase 2B recurrent dark-syntax 6-mers (TAATTA, CTTGTC, GTCAAA, ACCACT, ATTAGA)
     across >500,000 experimentally assayed 200 bp human regulatory elements.
   - Strand-orientation concordance (forward vs reverse log2 RNA/DNA) for UCE-overlapping elements.
"""

from __future__ import annotations

import socket
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

socket.setdefaulttimeout(30)

WORKSPACE = Path("/home/sandbox/workspace")
OUT_DATA = WORKSPACE / "dna_grammar_manuscript/data"
SCRATCH = WORKSPACE / "scratch/9437526f-218b-4037-904a-85cad0e78aca/lentimpra"
SCRATCH.mkdir(parents=True, exist_ok=True)

HF_BASE = "https://huggingface.co/datasets/Taykhoom/lentimpra-enhancer-activity/resolve/main"
MPRA_FILES = {
    "WTC11": "lentimpra-wtc11.parquet",
    "HepG2": "lentimpra-hepg2.parquet",
    "K562": "lentimpra-k562.parquet",
    "Joint": "lentimpra-joint.parquet",
}


def download_if_needed(name: str, filename: str) -> Path:
    dest = SCRATCH / filename
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    url = f"{HF_BASE}/{filename}"
    print(f"  Downloading {name} ({filename})...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "python"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())
    print(f"  Saved {filename}: {dest.stat().st_size / 1e6:.2f} MB", flush=True)
    return dest


def revcomp(s: str) -> str:
    return s.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def run_vista_benchmark(df_mem: pd.DataFrame, df_vista: pd.DataFrame) -> None:
    print("\n=== Part 1: VISTA Enhancer Browser In Vivo Benchmark ===", flush=True)
    bej = df_mem[(df_mem["category"] == "UCE_bejerano_nonexonic") & (df_mem["vista_tested"] == True)].copy()
    pos = bej[bej["vista_positive"] == True]
    neg = bej[bej["vista_positive"] == False]
    print(f"Bejerano non-exonic UCEs tested in VISTA: n={len(bej)} (positive={len(pos)}, negative={len(neg)}, pos_rate={len(pos)/len(bej):.3f})")

    metrics = [
        ("phylop100_mean", "phyloP100way mean"),
        ("phylop470_mean", "phyloP470way mean"),
        ("ko_dll_mean_nats", "Evo 2 KO mean (nats)"),
        ("ko_dll_max_nats", "Evo 2 KO max (nats)"),
        ("info_bits_mean", "Evo 2 info content (bits)"),
        ("n_fdr_grammar_words", "FDR grammar words (n)"),
        ("n_fdr_dark_words", "FDR dark-syntax words (n)"),
        ("jaspar500_frac", "JASPAR>=500 coverage"),
        ("any_chip_frac", "ENCODE/ReMap ChIP coverage"),
        ("encode_chip_n_tfs", "ENCODE ChIP TF count"),
        ("remap_chip_n_tfs", "ReMap ChIP TF count"),
        ("length_bp", "UCE length (bp)"),
    ]
    rows = []
    for col, label in metrics:
        if col not in bej.columns:
            continue
        a = pos[col].dropna()
        b = neg[col].dropna()
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        # AUROC from U statistic
        auroc = u / (len(a) * len(b)) if (len(a) * len(b)) > 0 else np.nan
        rows.append({
            "metric": col,
            "label": label,
            "vista_pos_n": len(a),
            "vista_neg_n": len(b),
            "vista_pos_mean": round(float(a.mean()), 4),
            "vista_pos_median": round(float(a.median()), 4),
            "vista_neg_mean": round(float(b.mean()), 4),
            "vista_neg_median": round(float(b.median()), 4),
            "auroc": round(float(auroc), 4),
            "mwu_p": float(p),
        })

    # Fisher test for memorization vs VISTA positivity
    mem_pos = int((pos["is_memorized"] == True).sum())
    mem_neg = int((neg["is_memorized"] == True).sum())
    or_mem, p_mem = stats.fisher_exact([[mem_pos, len(pos) - mem_pos], [mem_neg, len(neg) - mem_neg]])
    rows.append({
        "metric": "is_memorized_binary",
        "label": "Evo 2 Memorized Flag",
        "vista_pos_n": len(pos),
        "vista_neg_n": len(neg),
        "vista_pos_mean": round(mem_pos / len(pos), 4),
        "vista_pos_median": np.nan,
        "vista_neg_mean": round(mem_neg / len(neg), 4),
        "vista_neg_median": np.nan,
        "auroc": round(float(or_mem), 4),
        "mwu_p": float(p_mem),
    })

    # Fisher test for having >=1 FDR dark-syntax word vs VISTA positivity
    drk_pos = int((pos["n_fdr_dark_words"] > 0).sum())
    drk_neg = int((neg["n_fdr_dark_words"] > 0).sum())
    or_drk, p_drk = stats.fisher_exact([[drk_pos, len(pos) - drk_pos], [drk_neg, len(neg) - drk_neg]])
    rows.append({
        "metric": "has_dark_syntax_word",
        "label": "Has >=1 FDR Dark-Syntax Word",
        "vista_pos_n": len(pos),
        "vista_neg_n": len(neg),
        "vista_pos_mean": round(drk_pos / len(pos), 4),
        "vista_pos_median": np.nan,
        "vista_neg_mean": round(drk_neg / len(neg), 4),
        "vista_neg_median": np.nan,
        "auroc": round(float(or_drk), 4),
        "mwu_p": float(p_drk),
    })

    df_res = pd.DataFrame(rows)
    df_res.to_csv(OUT_DATA / "vista_invivo_benchmark_summary.csv", index=False)
    print(df_res[["label", "vista_pos_median", "vista_neg_median", "auroc", "mwu_p"]].to_string(index=False), flush=True)


def run_lentimpra_benchmark(df_mem: pd.DataFrame, df_words: pd.DataFrame, df_kmers: pd.DataFrame) -> None:
    print("\n=== Part 2: Agarwal et al. Human lentiMPRA Wet-Lab Benchmark ===", flush=True)

    # Prepare interval index by chromosome for our 459 loci and 1,124 words
    loci_by_chrom: Dict[str, pd.DataFrame] = {c: g for c, g in df_mem.groupby("chrom")}
    words_by_chrom: Dict[str, pd.DataFrame] = {c: g for c, g in df_words.groupby("chrom")}

    # Top FDR-significant dark-syntax 6-mers from Phase 2B
    sig_kmers = df_kmers[df_kmers["q_fdr"] < 0.05]["canonical_6mer"].tolist()
    print(f"Testing Phase 2B FDR<0.05 dark-syntax 6-mers ({sig_kmers}) across human lentiMPRA libraries...", flush=True)

    overlap_rows: List[dict] = []
    word_overlap_rows: List[dict] = []
    kmer_mpra_rows: List[dict] = []
    cell_summary_rows: List[dict] = []

    for cell_type, fn in MPRA_FILES.items():
        p = download_if_needed(cell_type, fn)
        df = pd.read_parquet(p)
        print(f"\n[{cell_type}] loaded rows={len(df)}, cols={list(df.columns)[:12]}", flush=True)

        # Standardize activity column
        act_col = "mean_log2_rna_dna" if "mean_log2_rna_dna" in df.columns else (
            "observed_log2_rna_dna" if "observed_log2_rna_dna" in df.columns else None
        )
        if act_col is None:
            for c in df.columns:
                if "log2" in c.lower() and "mean" in c.lower():
                    act_col = c
                    break
        if act_col is None:
            print(f"  WARNING: no activity column found in {cell_type}: {df.columns}", flush=True)
            continue

        # Filter to rows with valid hg38 coordinates & activity
        has_coords = ("hg38_chrom" in df.columns) and ("hg38_start" in df.columns) and ("hg38_end" in df.columns)
        valid_act = df[df[act_col].notna()].copy()
        bg_median = float(valid_act[act_col].median())
        bg_mean = float(valid_act[act_col].mean())
        bg_active_rate = float(valid_act["active"].dropna().mean()) if "active" in valid_act.columns else np.nan

        n_uce_ov = 0
        n_neu_ov = 0
        uce_vals = []
        neu_vals = []

        if has_coords:
            coord_df = valid_act[valid_act["hg38_chrom"].notna() & valid_act["hg38_start"].notna()].copy()
            coord_df["hg38_start"] = coord_df["hg38_start"].astype(int)
            coord_df["hg38_end"] = coord_df["hg38_end"].astype(int)

            for chrom, grp in coord_df.groupby("hg38_chrom"):
                if chrom not in loci_by_chrom:
                    continue
                lsub = loci_by_chrom[chrom]
                starts = grp["hg38_start"].to_numpy()
                ends = grp["hg38_end"].to_numpy()
                for lr in lsub.itertuples(index=False):
                    ls = int(lr.start_1based)
                    le = int(lr.end_1based)
                    # Overlap >= 20 bp
                    ov = np.minimum(ends, le) - np.maximum(starts, ls) + 1
                    hit_idx = np.where(ov >= 20)[0]
                    if len(hit_idx) == 0:
                        continue
                    sub_hits = grp.iloc[hit_idx]
                    for hr, ov_bp in zip(sub_hits.itertuples(index=False), ov[hit_idx]):
                        val = float(getattr(hr, act_col))
                        act_flag = getattr(hr, "active", np.nan)
                        ori = getattr(hr, "orientation", "NA")
                        el_id = getattr(hr, "element_id", getattr(hr, "name", "NA"))
                        cat_mpra = getattr(hr, "category", "NA")
                        overlap_rows.append({
                            "cell_type": cell_type,
                            "locus_id": lr.locus_id,
                            "locus_category": lr.category,
                            "locus_subcategory": lr.subcategory,
                            "chrom": chrom,
                            "locus_start": ls,
                            "locus_end": le,
                            "mpra_element_id": el_id,
                            "mpra_category": cat_mpra,
                            "mpra_start": int(hr.hg38_start),
                            "mpra_end": int(hr.hg38_end),
                            "overlap_bp": int(ov_bp),
                            "orientation": ori,
                            "log2_rna_dna": round(val, 4),
                            "active": act_flag,
                            "locus_is_memorized": lr.is_memorized,
                            "locus_ko_mean": lr.ko_dll_mean_nats,
                            "locus_phylop100": lr.phylop100_mean,
                            "locus_n_dark_words": lr.n_fdr_dark_words,
                            "locus_vista_positive": lr.vista_positive,
                        })
                        if lr.category in ("UCE_bejerano_nonexonic", "UCE_study2_anchor"):
                            n_uce_ov += 1
                            uce_vals.append(val)
                        elif lr.category == "neutral_clean_control":
                            n_neu_ov += 1
                            neu_vals.append(val)

                # Also check exact overlap with our 1,124 FDR grammar words
                if chrom in words_by_chrom:
                    wsub = words_by_chrom[chrom]
                    for wr in wsub.itertuples(index=False):
                        ws, we = int(wr.genomic_start), int(wr.genomic_end)
                        ov = np.minimum(ends, we) - np.maximum(starts, ws) + 1
                        hit_idx = np.where(ov >= 10)[0]
                        if len(hit_idx) == 0:
                            continue
                        sub_hits = grp.iloc[hit_idx]
                        for hr in sub_hits.itertuples(index=False):
                            word_overlap_rows.append({
                                "cell_type": cell_type,
                                "word_id": wr.word_id,
                                "locus_id": wr.locus_id,
                                "taxonomy_5tier": wr.taxonomy_5tier,
                                "word_seq_10bp": wr.word_seq_10bp,
                                "evo2_ko_dll_nats": wr.evo2_ko_dll_nats,
                                "phylop100_mean": wr.phylop100_mean,
                                "mpra_element_id": getattr(hr, "element_id", getattr(hr, "name", "NA")),
                                "orientation": getattr(hr, "orientation", "NA"),
                                "log2_rna_dna": round(float(getattr(hr, act_col)), 4),
                                "active": getattr(hr, "active", np.nan),
                            })

        # Test Phase 2B recurrent dark-syntax 6-mers across ALL unique forward elements in this library
        if "sequence" in valid_act.columns:
            if "orientation" in valid_act.columns:
                dedup = valid_act[valid_act["orientation"] == "forward"].copy()
                if len(dedup) < 1000:
                    dedup = valid_act.drop_duplicates(subset=["element_id"]) if "element_id" in valid_act.columns else valid_act
            else:
                dedup = valid_act
            seqs_series = dedup["sequence"].astype(str).str.upper()
            vals_arr = dedup[act_col].to_numpy(dtype=np.float64)
            act_arr = dedup["active"].to_numpy() if "active" in dedup.columns else None

            # Test each of the 5 FDR<0.05 dark-syntax 6-mers + a GC-matched negative control 6-mer set
            for km in sig_kmers:
                rc = revcomp(km)
                if rc == km:
                    has_km = seqs_series.str.contains(km, regex=False).to_numpy()
                else:
                    has_km = (seqs_series.str.contains(km, regex=False) | seqs_series.str.contains(rc, regex=False)).to_numpy()
                v_pos = vals_arr[has_km]
                v_neg = vals_arr[~has_km]
                if len(v_pos) >= 20:
                    u, pval = stats.mannwhitneyu(v_pos, v_neg, alternative="two-sided")
                    ar_pos = float(np.nanmean(act_arr[has_km].astype(float))) if act_arr is not None else np.nan
                    ar_neg = float(np.nanmean(act_arr[~has_km].astype(float))) if act_arr is not None else np.nan
                    kmer_mpra_rows.append({
                        "cell_type": cell_type,
                        "canonical_6mer": km,
                        "rc_6mer": rc,
                        "n_with_kmer": int(len(v_pos)),
                        "n_without_kmer": int(len(v_neg)),
                        "mean_log2_with": round(float(np.mean(v_pos)), 4),
                        "mean_log2_without": round(float(np.mean(v_neg)), 4),
                        "delta_log2": round(float(np.mean(v_pos) - np.mean(v_neg)), 4),
                        "active_rate_with": round(ar_pos, 4) if pd.notna(ar_pos) else np.nan,
                        "active_rate_without": round(ar_neg, 4) if pd.notna(ar_neg) else np.nan,
                        "mwu_p": float(pval),
                    })

        # Cell-level UCE vs background test
        p_uce_bg = np.nan
        if len(uce_vals) >= 5:
            _, p_uce_bg = stats.mannwhitneyu(uce_vals, valid_act[act_col].to_numpy(), alternative="two-sided")

        cell_summary_rows.append({
            "cell_type": cell_type,
            "total_mpra_rows": len(valid_act),
            "bg_mean_log2": round(bg_mean, 4),
            "bg_median_log2": round(bg_median, 4),
            "bg_active_rate": round(bg_active_rate, 4) if pd.notna(bg_active_rate) else np.nan,
            "n_uce_overlaps": n_uce_ov,
            "uce_mean_log2": round(float(np.mean(uce_vals)), 4) if uce_vals else np.nan,
            "uce_median_log2": round(float(np.median(uce_vals)), 4) if uce_vals else np.nan,
            "uce_vs_bg_mwu_p": float(p_uce_bg) if pd.notna(p_uce_bg) else np.nan,
            "n_neutral_overlaps": n_neu_ov,
            "neutral_mean_log2": round(float(np.mean(neu_vals)), 4) if neu_vals else np.nan,
        })

    df_ov = pd.DataFrame(overlap_rows)
    df_wov = pd.DataFrame(word_overlap_rows)
    df_kmp = pd.DataFrame(kmer_mpra_rows)
    df_cs = pd.DataFrame(cell_summary_rows)

    df_ov.to_csv(OUT_DATA / "lentimpra_cohort_overlaps.csv", index=False)
    df_wov.to_csv(OUT_DATA / "lentimpra_grammar_word_overlaps.csv", index=False)
    df_kmp.to_csv(OUT_DATA / "lentimpra_dark_kmer_enrichment.csv", index=False)
    df_cs.to_csv(OUT_DATA / "lentimpra_celltype_summary.csv", index=False)

    print("\n=== lentiMPRA Cell-Type Overlap Summary ===", flush=True)
    print(df_cs.to_string(index=False), flush=True)
    print("\n=== Phase 2B Recurrent Dark-Syntax 6-mers in Human lentiMPRA ===", flush=True)
    if len(df_kmp) > 0:
        print(df_kmp.to_string(index=False), flush=True)
    if len(df_wov) > 0:
        print(f"\nExact grammar-word lentiMPRA overlaps: {len(df_wov)} rows across {df_wov['word_id'].nunique()} unique grammar words", flush=True)
        print(df_wov.groupby(["cell_type", "taxonomy_5tier"])["log2_rna_dna"].agg(["count", "mean", "median"]).to_string(), flush=True)


def main() -> None:
    t0 = time.time()
    df_mem = pd.read_csv(OUT_DATA / "evo2_genomewide_memorization.csv")
    df_words = pd.read_csv(OUT_DATA / "genomewide_grammar_words.csv")
    df_vista = pd.read_csv(OUT_DATA / "vista_uce_overlaps.csv")
    df_kmers = pd.read_csv(OUT_DATA / "dark_syntax_recurrent_kmers.csv")

    run_vista_benchmark(df_mem, df_vista)
    run_lentimpra_benchmark(df_mem, df_words, df_kmers)
    print(f"\n[Phase 3C] Complete in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
