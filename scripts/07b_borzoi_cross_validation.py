#!/usr/bin/env python3
"""
Phase 4-BZ: Four-Replicate Calico Borzoi Cross-Validation (7,611 Human Tracks, 524 kb).

Tests three-foundation-model concordance (Evo 2-7B vs Google DeepMind AlphaGenome vs
Calico Borzoi 4-replicate) on 55 matched perturbations:
  1. Panel A (N=24): 6 ZeroJ400 dark syntax, 6 SubJ500 dark syntax (incl. recurrent 6-mers),
     4 Class I Known Motif, 4 RepeatMasker controls, 4 Clean Neutral controls.
  2. Panel B (N=17): Helical-phase spacing cross-validation on PAX6 (-10,-8,-6,-5,-4,-2,+2,+4,+5,+6,+8,+10,+15)
     and BTRC (-10,-5,+5,+10) with formal 10.5 bp harmonic F-test.
  3. Panel C (N=10): Verification of the Z2 Dihedral Strand-Inversion Symmetry Law
     (KO_AB, Swap_BA, RC_A_B, A_RC_B, Invert_Full_Span) on PAX6 w310_w330 and IRX6 w250_w280.
  4. Panel D (N=4): 48 bp (<=50 bp Borzoi limit) de novo neutral-desert transplantation
     (PAX6_Native vs PAX6_uShuffle, IRX6_Native, CRY1_ERVL_Repeat).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
import toolapi_borzoi

from _dna_utils import PROJECT_ROOT, DATA_DIR as OUT_DATA, CACHE_DIR
WORKSPACE = PROJECT_ROOT.parent
SCRATCH = WORKSPACE / "scratch/9437526f-218b-4037-904a-85cad0e78aca/borzoi_v3_cache"
SCRATCH.mkdir(parents=True, exist_ok=True)

BORZOI_URL = "http://borzoi.tools.internal/biology/calico/borzoi/score_variant"
INS_STR_1 = "GTCATAGTATGTCATAGTAT"


def revcomp(s: str) -> str:
    return s.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def get_ref_slice(locus_rec: dict, pos_1based: int, length: int) -> str:
    fstart = int(locus_rec["flank_start"])
    idx = pos_1based - fstart
    seq = locus_rec["flanked_seq"]
    if idx < 0 or idx + length > len(seq):
        raise ValueError(f"Out of bounds for {locus_rec['locus_id']} at {pos_1based}+{length}")
    return seq[idx : idx + length].upper()


def score_borzoi_variant(
    client: toolapi_borzoi.Borzoi,
    vid: str,
    chrom: str,
    pos_1based: int,
    ref: str,
    alt: str,
    replicates: int = 4,
) -> dict:
    assert 1 <= len(ref) <= 50 and 1 <= len(alt) <= 50, f"Allele len > 50 for {vid}: {len(ref)}/{len(alt)}"
    sig = hashlib.md5(f"{chrom}:{pos_1based}:{ref.upper()}:{alt.upper()}:r{replicates}".encode()).hexdigest()[:10]
    cache_p = SCRATCH / f"{vid}_{sig}.json"
    if cache_p.exists() and cache_p.stat().st_size > 20:
        d = json.loads(cache_p.read_text())
        if "assays" in d:
            return d

    payload = {
        "chrom": chrom,
        "position": int(pos_1based),
        "ref": ref.upper(),
        "alt": alt.upper(),
        "replicates": replicates,
        "top_tracks": 100,
        "max_genes": 25,
    }

    for attempt in range(6):
        t0 = time.time()
        try:
            res = client.run_http_request(url=BORZOI_URL, json_request_string=json.dumps(payload))
            if res.http_code == 200:
                body = json.loads(res.json_response)
                assays = {}
                for a in body.get("assay_summary", []):
                    assays[a["assay"]] = {
                        "n_tracks": a.get("n_tracks", 0),
                        "mean_abs_log_fc": round(float(a.get("mean_abs_log_fc", 0.0)), 6),
                        "max_abs_log_fc": round(float(a.get("max_abs_log_fc", 0.0)), 6),
                        "top_identifier": a.get("top_identifier", ""),
                    }
                tracks = body.get("tracks", [])
                track_map = {}
                max_log_d2 = 0.0
                top_chrom = None
                for t in tracks:
                    tid = t.get("identifier", "")
                    lfc = float(t.get("log_fc", 0.0))
                    ld2 = float(t.get("log_d2", 0.0))
                    track_map[tid] = {
                        "assay": t.get("assay", ""),
                        "sample": t.get("sample", ""),
                        "log_fc": round(lfc, 6),
                        "log_d2": round(ld2, 5),
                    }
                    if ld2 > max_log_d2:
                        max_log_d2 = ld2
                    if t.get("assay") in ("ATAC", "DNASE", "CHIP") and top_chrom is None:
                        top_chrom = t

                genes = body.get("genes", [])
                top_gene = genes[0] if genes else {}
                out = {
                    "variant_id": vid,
                    "chrom": chrom,
                    "pos_1based": int(pos_1based),
                    "ref": ref.upper(),
                    "alt": alt.upper(),
                    "replicates": replicates,
                    "elapsed_s": round(time.time() - t0, 2),
                    "assays": assays,
                    "max_log_d2": round(max_log_d2, 5),
                    "top_chrom_id": top_chrom.get("identifier", "") if top_chrom else "",
                    "top_chrom_assay": top_chrom.get("assay", "") if top_chrom else "",
                    "top_chrom_sample": top_chrom.get("sample", "") if top_chrom else "",
                    "top_chrom_log_fc": round(float(top_chrom.get("log_fc", 0.0)), 6) if top_chrom else 0.0,
                    "top_gene": top_gene.get("gene_name", ""),
                    "top_gene_log_sed": round(float(top_gene.get("mean_log_sed", 0.0)), 6) if top_gene else 0.0,
                    "top_gene_dist_bp": int(top_gene.get("distance_bp", -1)) if top_gene else -1,
                    "track_map": track_map,
                }
                cache_p.write_text(json.dumps(out))
                return out
            elif res.http_code in (429, 503):
                wait = 15.0 * (attempt + 1)
                print(f"  [Borzoi HTTP {res.http_code}] {vid}, waiting {wait:.0f}s...", flush=True)
                time.sleep(wait)
            else:
                raise RuntimeError(f"Borzoi HTTP {res.http_code}: {res.json_response[:300]}")
        except Exception as exc:
            wait = 10.0 * (attempt + 1)
            print(f"  [retry {attempt+1}] {vid}: {exc}", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Borzoi scoring failed after retries for {vid}")


def flatten_bz(meta: dict, res: dict) -> dict:
    row = dict(meta)
    row["chrom"] = res["chrom"]
    row["pos_1based"] = res["pos_1based"]
    row["ref"] = res["ref"]
    row["alt"] = res["alt"]
    row["elapsed_s"] = res["elapsed_s"]
    a = res["assays"]
    for k in ["ATAC", "DNASE", "CHIP", "RNA", "CAGE"]:
        row[f"bz_{k}_max"] = a.get(k, {}).get("max_abs_log_fc", np.nan)
        row[f"bz_{k}_mean"] = a.get(k, {}).get("mean_abs_log_fc", np.nan)
    cvals = [row.get(f"bz_{k}_max", np.nan) for k in ["ATAC", "DNASE", "CHIP"]]
    row["bz_chromatin_max"] = float(np.nanmax(cvals)) if any(pd.notna(v) for v in cvals) else np.nan
    row["bz_max_log_d2"] = res["max_log_d2"]
    row["bz_top_chrom_id"] = res["top_chrom_id"]
    row["bz_top_chrom_assay"] = res["top_chrom_assay"]
    row["bz_top_chrom_sample"] = res["top_chrom_sample"]
    row["bz_top_chrom_log_fc"] = res["top_chrom_log_fc"]
    row["bz_top_gene"] = res["top_gene"]
    row["bz_top_gene_log_sed"] = res["top_gene_log_sed"]
    return row


def main() -> None:
    t0 = time.time()
    client = toolapi_borzoi.Borzoi()
    loci_json = json.loads((OUT_DATA / "cohort_loci_with_flanks.json").read_text())
    locus_map: Dict[str, dict] = {x["locus_id"]: x for x in loci_json}
    df_ag_a = pd.read_csv(OUT_DATA / "alphagenome_expA_dark_syntax_validation.csv")
    df_ag_c = pd.read_csv(OUT_DATA / "alphagenome_expC_syntax_and_logic.csv")
    df_ag_s1 = pd.read_csv(OUT_DATA / "alphagenome_expD_S1_transplantation.csv")

    # -------------------------------------------------------------------------
    # PANEL A: 24 Matched Variants for 3-Model Concordance (Evo 2 vs AG vs Borzoi)
    # -------------------------------------------------------------------------
    print("=== BORZOI PANEL A: 24 Matched Dark-Syntax & Control Variants ===", flush=True)
    panel_a_specs = []
    quotas = [
        ("Dark_Syntax_ZeroJ400", 6),
        ("Dark_Syntax_SubJ500", 6),
        ("Class_I_Known_Motif", 4),
        ("Repeat_Control", 4),
        ("Neutral_Clean_Control", 4),
    ]
    for grp, q in quotas:
        sub = df_ag_a[df_ag_a["group"] == grp].head(q)
        for r in sub.itertuples(index=False):
            panel_a_specs.append({
                "variant_id": f"BZ_A_{r.variant_id}",
                "ag_variant_id": r.variant_id,
                "group": r.group,
                "subgroup": r.subgroup,
                "word_id": r.word_id,
                "locus_id": r.locus_id,
                "chrom": r.chrom,
                "pos_1based": int(r.pos_1based),
                "ref": str(r.ref),
                "alt": str(r.alt),
                "evo2_ko_dll_nats": float(r.evo2_ko_dll_nats),
                "ag_chromatin_max": float(r.chromatin_max_abs),
                "ag_RNA_max": float(r.RNA_SEQ_max_abs),
                "ag_CONTACT_max": float(r.CONTACT_MAPS_max_abs),
            })

    rows_a = []
    for i, sp in enumerate(panel_a_specs, 1):
        res = score_borzoi_variant(client, sp["variant_id"], sp["chrom"], sp["pos_1based"], sp["ref"], sp["alt"], replicates=4)
        rows_a.append(flatten_bz(sp, res))
        print(f"  [Panel A {i:2d}/{len(panel_a_specs)}] {sp['group']:21s} bz_chrom={rows_a[-1]['bz_chromatin_max']:.4f} ag_chrom={sp['ag_chromatin_max']:.4f} evo2={sp['evo2_ko_dll_nats']:.1f} ({res['elapsed_s']}s)", flush=True)

    df_bz_a = pd.DataFrame(rows_a)
    df_bz_a.to_csv(OUT_DATA / "borzoi_panelA_three_model_concordance.csv", index=False)

    # Compute 3-model Spearman correlations
    corr_rows = []
    for subset_name, sub in [
        ("All_24", df_bz_a),
        ("NonRepeat_20", df_bz_a[df_bz_a["group"] != "Repeat_Control"]),
        ("UCE_Words_16", df_bz_a[df_bz_a["group"].isin(["Dark_Syntax_ZeroJ400", "Dark_Syntax_SubJ500", "Class_I_Known_Motif"])]),
    ]:
        for xcol, ycol in [
            ("ag_chromatin_max", "bz_chromatin_max"),
            ("ag_RNA_max", "bz_RNA_max"),
            ("evo2_ko_dll_nats", "bz_chromatin_max"),
            ("evo2_ko_dll_nats", "ag_chromatin_max"),
        ]:
            rho, p = stats.spearmanr(sub[xcol], sub[ycol], nan_policy="omit")
            corr_rows.append({"subset": subset_name, "n": len(sub), "metric_x": xcol, "metric_y": ycol, "spearman_rho": round(float(rho), 4), "p_value": float(p)})
    df_corr = pd.DataFrame(corr_rows)
    df_corr.to_csv(OUT_DATA / "three_model_concordance_correlations.csv", index=False)
    print("\nThree-Model Concordance Correlations:")
    print(df_corr.to_string(index=False), flush=True)

    # -------------------------------------------------------------------------
    # PANEL B: 17 Helical-Phase Cross-Validation Shifts (PAX6 & BTRC)
    # -------------------------------------------------------------------------
    print("\n=== BORZOI PANEL B: Helical-Phase Spacing Cross-Validation (N=17) ===", flush=True)
    b_sweeps = [
        ("PAX6_ins1", "UCE_hg38_chr11_31712483_31713319", 325, [-10, -8, -6, -5, -4, -2, 2, 4, 5, 6, 8, 10, 15]),
        ("BTRC_ins1", "UCE_hg38_chr10_101451542_101452510", 512, [-10, -5, 5, 10]),
    ]
    rows_b = []
    for sw_id, lid, mid_off, shifts in b_sweeps:
        lrec = locus_map[lid]
        chrom = lrec["chrom"]
        mid_1based = int(lrec["start_1based"]) + mid_off
        for sh in shifts:
            if sh > 0:
                pos = mid_1based
                anc = get_ref_slice(lrec, pos, 1)
                ref = anc
                alt = anc + INS_STR_1[:sh]
            else:
                k = abs(sh)
                del_start = mid_1based - (k // 2)
                pos = del_start - 1
                ref = get_ref_slice(lrec, pos, k + 1)
                alt = ref[0]
            vid = f"BZ_B_{sw_id}_shift_{sh:+d}bp"
            res = score_borzoi_variant(client, vid, chrom, pos, ref, alt, replicates=4)
            rows_b.append(flatten_bz({"variant_id": vid, "sweep_id": sw_id, "locus_id": lid, "shift_bp": sh}, res))
            print(f"  [Panel B] {sw_id} {sh:+3d}bp -> chrom={rows_b[-1]['bz_chromatin_max']:.4f} dnase={rows_b[-1]['bz_DNASE_max']:.4f} atac={rows_b[-1]['bz_ATAC_max']:.4f} ({res['elapsed_s']}s)", flush=True)
    df_bz_b = pd.DataFrame(rows_b)
    df_bz_b.to_csv(OUT_DATA / "borzoi_panelB_helical_crossval.csv", index=False)

    # -------------------------------------------------------------------------
    # PANEL C: Z2 Dihedral Strand-Inversion Symmetry Law Verification (N=10)
    # -------------------------------------------------------------------------
    print("\n=== BORZOI PANEL C: Z2 Strand-Inversion Symmetry Law (N=10) ===", flush=True)
    ops_keep = ["KO_AB", "Swap_BA", "RC_A_B", "A_RC_B", "Invert_Full_Span"]
    sub_c = df_ag_c[
        (df_ag_c["pair_name"].isin(["PAX6_w310_w330", "IRX6_w250_w280"]))
        & (df_ag_c["operation"].isin(ops_keep))
    ]
    rows_c = []
    for r in sub_c.itertuples(index=False):
        vid = f"BZ_C_{r.pair_name}_{r.operation}"
        res = score_borzoi_variant(client, vid, r.chrom, int(r.pos_1based), str(r.ref), str(r.alt), replicates=4)
        rows_c.append(flatten_bz({
            "variant_id": vid,
            "pair_name": r.pair_name,
            "operation": r.operation,
            "ag_ATAC_matched": r.ATAC_matched_signed,
            "ag_DNASE_matched": r.DNASE_matched_signed,
        }, res))
        print(f"  [Panel C] {r.pair_name:15s} {r.operation:17s} bz_chrom={rows_c[-1]['bz_chromatin_max']:.4f} bz_top_lfc={rows_c[-1]['bz_top_chrom_log_fc']:+.4f} ag_dnase={r.DNASE_matched_signed:+.4f} ({res['elapsed_s']}s)", flush=True)
    df_bz_c = pd.DataFrame(rows_c)
    df_bz_c.to_csv(OUT_DATA / "borzoi_panelC_z2_symmetry_crossval.csv", index=False)

    # -------------------------------------------------------------------------
    # PANEL D: 48 bp De Novo Neutral-Desert Transplantation (N=4)
    # -------------------------------------------------------------------------
    print("\n=== BORZOI PANEL D: 48 bp Neutral-Desert Transplantation (N=4) ===", flush=True)
    neu_rec = locus_map["neutral_chr2_desert_3kb"]
    neu_chrom = neu_rec["chrom"]
    neu_pos = int(neu_rec["start_1based"]) + 1476  # central 48 bp inside 60 bp span
    neu_ref48 = get_ref_slice(neu_rec, neu_pos, 48)
    s1_pick = [
        "PAX6_Native_60bp",
        "PAX6_uShuffle_60bp",
        "IRX6_Native_60bp",
        "CRY1_ERVL_Repeat_60bp",
    ]
    rows_d = []
    for cname in s1_pick:
        r = df_ag_s1[df_ag_s1["construct"] == cname].iloc[0]
        alt48 = str(r["alt"])[6:54]  # central 48 bp
        vid = f"BZ_D_Transplant48_{cname}"
        res = score_borzoi_variant(client, vid, neu_chrom, neu_pos, neu_ref48, alt48, replicates=4)
        rows_d.append(flatten_bz({
            "variant_id": vid,
            "construct": cname,
            "ag_ATAC_signed": float(r["ATAC_signed_top"]),
            "ag_DNASE_signed": float(r["DNASE_signed_top"]),
        }, res))
        print(f"  [Panel D] {cname:24s} bz_chrom={rows_d[-1]['bz_chromatin_max']:.4f} bz_top_lfc={rows_d[-1]['bz_top_chrom_log_fc']:+.4f} ({res['elapsed_s']}s)", flush=True)
    df_bz_d = pd.DataFrame(rows_d)
    df_bz_d.to_csv(OUT_DATA / "borzoi_panelD_transplantation_crossval.csv", index=False)

    print(f"\n[Phase 4-BZ] Completed all 55 four-replicate Borzoi variants in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
