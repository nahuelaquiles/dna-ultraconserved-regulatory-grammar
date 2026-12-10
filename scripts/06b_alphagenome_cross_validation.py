#!/usr/bin/env python3
"""
Phase 4-AG: Google DeepMind AlphaGenome 1 Mb Single-Base-Pair Multimodal Cross-Validation.
Scores our key regulatory grammar perturbations across ATAC, DNASE, CHIP_TF, CHIP_HISTONE,
RNA_SEQ, and 3D CONTACT_MAPS at 1 Mb context using the AlphaGenome API.
Run via:
  SKILL_DIR=/home/sandbox/skills/alphagenome-single-variant-analysis
  uv run --project $SKILL_DIR /home/sandbox/workspace/dna_grammar_manuscript/scripts/06b_alphagenome_cross_validation.py --mode probe
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from alphagenome.data import genome
from alphagenome.models.v1 import dna_client, variant_scorers

WORKSPACE = Path("/home/sandbox/workspace")
OUT_DATA = WORKSPACE / "dna_grammar_manuscript/data"
SCRATCH = WORKSPACE / "scratch/9437526f-218b-4037-904a-85cad0e78aca/alphagenome_cache"
SCRATCH.mkdir(parents=True, exist_ok=True)


def get_scorers() -> List:
    wanted = ["ATAC", "DNASE", "CHIP_TF", "CHIP_HISTONE", "RNA_SEQ", "CONTACT_MAPS"]
    return [
        variant_scorers.RECOMMENDED_VARIANT_SCORERS[k]
        for k in wanted
        if k in variant_scorers.RECOMMENDED_VARIANT_SCORERS
    ]


def score_one_variant(
    dna_model,
    scorers: List,
    vid: str,
    chrom: str,
    pos_1based: int,
    ref: str,
    alt: str,
) -> dict:
    cache_p = SCRATCH / f"{vid}.json"
    if cache_p.exists() and cache_p.stat().st_size > 20:
        return json.loads(cache_p.read_text())

    t0 = time.time()
    variant = genome.Variant(
        chromosome=chrom,
        position=int(pos_1based),
        reference_bases=ref.upper(),
        alternate_bases=alt.upper(),
    )
    interval = variant.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
    scores_list = dna_model.score_variant(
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
        "top_hits": [],
    }

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        # Summarize per output_type
        if "output_type" in df_all.columns:
            for otype, grp in df_all.groupby("output_type"):
                abs_raw = grp["raw_score"].abs()
                idx_max = abs_raw.idxmax()
                top_row = grp.loc[idx_max]
                q_max = float(grp["quantile_score"].abs().max()) if "quantile_score" in grp.columns else np.nan
                summary["modalities"][str(otype)] = {
                    "n_tracks": int(len(grp)),
                    "max_abs_raw": round(float(abs_raw.max()), 5),
                    "signed_top_raw": round(float(top_row["raw_score"]), 5),
                    "mean_abs_raw": round(float(abs_raw.mean()), 5),
                    "max_abs_quantile": round(q_max, 5) if pd.notna(q_max) else None,
                    "top_biosample": str(top_row.get("biosample_name", "")),
                    "top_gene": str(top_row.get("gene_name", "")),
                }
            # Store top 15 hits overall by |quantile_score| then |raw_score|
            df_sort = df_all.assign(
                _aq=df_all["quantile_score"].abs() if "quantile_score" in df_all.columns else 0.0,
                _ar=df_all["raw_score"].abs(),
            ).sort_values(["_aq", "_ar"], ascending=[False, False])
            for r in df_sort.head(15).itertuples(index=False):
                summary["top_hits"].append({
                    "output_type": str(getattr(r, "output_type", "")),
                    "biosample_name": str(getattr(r, "biosample_name", "")),
                    "gene_name": str(getattr(r, "gene_name", "")),
                    "raw_score": round(float(getattr(r, "raw_score", 0.0)), 5),
                    "quantile_score": round(float(getattr(r, "quantile_score", 0.0)), 5),
                })

    cache_p.write_text(json.dumps(summary, indent=2))
    return summary


def load_study_variants() -> List[dict]:
    """Assemble probe and full cross-validation variant sets from our verified Phase 2 & Study 2 tables."""
    df_words = pd.read_csv(OUT_DATA / "genomewide_grammar_words.csv")
    df_all = pd.read_csv(OUT_DATA / "genomewide_all_windows.csv.gz")

    variants: List[dict] = []

    # 1. Flagship PAX6 strict dark-syntax word w350 (and w330)
    pax6_350 = df_words[
        (df_words["locus_id"] == "UCE_hg38_chr11_31796451_31797151")
        & (df_words["local_offset"] == 350)
    ]
    if len(pax6_350) == 0:
        pax6_350 = df_all[
            (df_all["locus_id"] == "UCE_hg38_chr11_31796451_31797151")
            & (df_all["local_offset"] == 350)
        ]
    if len(pax6_350) > 0:
        r = pax6_350.iloc[0]
        variants.append({
            "variant_id": "PAX6_w350_DarkSyntax_KO",
            "group": "Dark_Syntax_Study2",
            "chrom": r["chrom"],
            "pos_1based": int(r["genomic_start"]),
            "ref": str(r["word_seq_10bp"]),
            "alt": str(r["mut_seq_10bp"]),
        })

    # Additional representative words from Phase 2 genome-wide catalog
    # Top non-repeat Class_IIa_Strict_Dark_ZeroJ400 & Class_IIb_ChIP_Dark_ZeroJ400
    z400 = df_words[
        df_words["taxonomy_5tier"].isin(["Class_IIa_Strict_Dark_ZeroJ400", "Class_IIb_ChIP_Dark_ZeroJ400"])
        & (~df_words["is_repeatmasker"])
    ].sort_values("evo2_ko_dll_nats", ascending=False).drop_duplicates(subset=["locus_id"]).head(6)
    for i, r in enumerate(z400.itertuples(index=False), 1):
        variants.append({
            "variant_id": f"ZeroJ400_Dark_{i}_{r.locus_id[:16]}",
            "group": "Dark_Syntax_ZeroJ400",
            "chrom": r.chrom,
            "pos_1based": int(r.genomic_start),
            "ref": str(r.word_seq_10bp),
            "alt": str(r.mut_seq_10bp),
        })

    # Top Class_I_Known_Motif positive controls
    c1 = df_words[
        (df_words["taxonomy_5tier"] == "Class_I_Known_Motif")
        & (~df_words["is_repeatmasker"])
    ].sort_values("evo2_ko_dll_nats", ascending=False).drop_duplicates(subset=["locus_id"]).head(4)
    for i, r in enumerate(c1.itertuples(index=False), 1):
        variants.append({
            "variant_id": f"KnownMotif_{i}_{r.locus_id[:16]}",
            "group": "Class_I_Known_Motif",
            "chrom": r.chrom,
            "pos_1based": int(r.genomic_start),
            "ref": str(r.word_seq_10bp),
            "alt": str(r.mut_seq_10bp),
        })

    # RepeatMasker controls (CRY1 ERVL-MaLR + SINE_Alu)
    rep = df_all[
        (df_all["category"] == "repeat_control")
    ].sort_values("evo2_ko_dll_nats", ascending=False).drop_duplicates(subset=["locus_id"]).head(3)
    for i, r in enumerate(rep.itertuples(index=False), 1):
        variants.append({
            "variant_id": f"RepeatCtrl_{i}_{r.subcategory}",
            "group": "Repeat_Control",
            "chrom": r.chrom,
            "pos_1based": int(r.genomic_start),
            "ref": str(r.word_seq_10bp),
            "alt": str(r.mut_seq_10bp),
        })

    # Clean Neutral controls
    neu = df_all[
        (df_all["category"] == "neutral_clean_control")
    ].drop_duplicates(subset=["locus_id"]).head(4)
    for i, r in enumerate(neu.itertuples(index=False), 1):
        variants.append({
            "variant_id": f"NeutralCtrl_{i}_{r.locus_id[:16]}",
            "group": "Neutral_Clean_Control",
            "chrom": r.chrom,
            "pos_1based": int(r.genomic_start),
            "ref": str(r.word_seq_10bp),
            "alt": str(r.mut_seq_10bp),
        })

    return variants


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["probe", "panel"], default="probe")
    args = parser.parse_args()

    dna_model = dna_client.create(
        api_key=os.environ.get("ALPHAGENOME_API_KEY"),
        address="dns:///gdmscience.googleapis.com:443",
    )
    scorers = get_scorers()
    variants = load_study_variants()
    if args.mode == "probe":
        variants = variants[:1]

    print(f"[AlphaGenome] Running mode={args.mode} across {len(variants)} variants...", flush=True)
    rows = []
    for v in variants:
        res = score_one_variant(
            dna_model, scorers, v["variant_id"], v["chrom"], v["pos_1based"], v["ref"], v["alt"]
        )
        m = res["modalities"]
        row = {
            "variant_id": v["variant_id"],
            "group": v["group"],
            "chrom": v["chrom"],
            "pos_1based": v["pos_1based"],
            "ref": v["ref"],
            "alt": v["alt"],
            "elapsed_s": res["elapsed_s"],
        }
        for otype in ["ATAC", "DNASE", "CHIP_TF", "CHIP_HISTONE", "RNA_SEQ", "CONTACT_MAPS"]:
            od = m.get(otype, {})
            row[f"{otype}_max_abs_raw"] = od.get("max_abs_raw")
            row[f"{otype}_signed_top"] = od.get("signed_top_raw")
            row[f"{otype}_max_abs_q"] = od.get("max_abs_quantile")
            row[f"{otype}_top_biosample"] = od.get("top_biosample", "")
            if otype == "RNA_SEQ":
                row["RNA_SEQ_top_gene"] = od.get("top_gene", "")
        rows.append(row)
        print(
            f"  {v['variant_id']} ({res['elapsed_s']}s): "
            f"ATAC={row['ATAC_signed_top']} (q={row['ATAC_max_abs_q']}), "
            f"DNASE={row['DNASE_signed_top']} (q={row['DNASE_max_abs_q']}), "
            f"CHIP_TF={row['CHIP_TF_signed_top']} (q={row['CHIP_TF_max_abs_q']}), "
            f"RNA={row['RNA_SEQ_signed_top']} ({row.get('RNA_SEQ_top_gene','')}), "
            f"3D_CONTACT={row['CONTACT_MAPS_max_abs_raw']} (q={row['CONTACT_MAPS_max_abs_q']})",
            flush=True,
        )

    df_out = pd.DataFrame(rows)
    out_csv = OUT_DATA / ("alphagenome_probe.csv" if args.mode == "probe" else "alphagenome_cross_validation_panel.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"[AlphaGenome] Saved {out_csv} ({len(df_out)} rows).", flush=True)


if __name__ == "__main__":
    main()
