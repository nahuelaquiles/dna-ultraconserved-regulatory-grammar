#!/usr/bin/env python3
"""Phase 1B: Base-Resolution Multi-Track Evolutionary, Motif, ChIP, RepeatMasker, cCRE & VISTA Atlas.

Annotates all 459 GRCh38 loci (325 strictly non-exonic Bejerano UCEs, 12 Study 2 long anchors,
60 clean neutral controls, 60 RepeatMasker-stratified retrotransposon controls, + 2 Study 2 controls) with:
  - UCSC `phyloP100way`, `phastCons100way`, `phyloP470wayBW` (vertebrate & mammalian constraint)
  - UCSC `rmsk` (RepeatMasker base mask & repeat families)
  - UCSC 300 bp-tiled `jaspar2026` (non-truncated, >=400 / >=500 / >=600 + max score + top TFs)
  - UCSC `encRegTfbsClustered` & `ReMapTFs` (experimental ChIP-seq occupancy)
  - ENCODE SCREEN v4 cCREs (`dELS`, `pELS`, `PLS`, `CA-CTCF`, `CA`, etc.)
  - Corrected VISTA Enhancer Browser (`vistaEnhancersBb`) in vivo positive/negative labels & tissues

Outputs:
  - dna_grammar_manuscript/data/uce_cohort_annotations.csv
  - dna_grammar_manuscript/data/vista_uce_overlaps.csv
  - scratch/.../phase1b_per_base.npz  (base-resolution arrays for fast Phase 2-4 indexing)
"""

from __future__ import annotations

import json
import socket
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

socket.setdefaulttimeout(30)

OUT_DATA = Path("/home/sandbox/workspace/dna_grammar_manuscript/data")
SCRATCH_ROOT = Path("/home/sandbox/workspace/scratch/9437526f-218b-4037-904a-85cad0e78aca")
CACHE_P1 = SCRATCH_ROOT / "phase1_cache"
CACHE_P1B = SCRATCH_ROOT / "phase1b_cache"
CACHE_P1B.mkdir(parents=True, exist_ok=True)

UCSC_API = "https://api.genome.ucsc.edu/getData/track"
SCREEN_GQL = "https://screen.api.wenglab.org/graphql"

CCRE_QUERY = """
query cCREQuery($assembly: String!, $chromosome: String!, $start: Int!, $end: Int!) {
  cCREQuery(assembly: $assembly, coordinates: {chromosome: $chromosome, start: $start, end: $end}, limit: 100) {
    accession
    group
    coordinates { chromosome start end }
  }
}
"""


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "CoScientist-DNAGrammarStudy3/1.0"})
    return s


def ucsc_track(track: str, chrom: str, s0: int, e0: int, retries: int = 4) -> dict:
    sess = make_session()
    params = {"genome": "hg38", "track": track, "chrom": chrom, "start": s0, "end": e0}
    for attempt in range(retries):
        try:
            r = sess.get(UCSC_API, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.2 * (attempt + 1))
                continue
            return {}
        except Exception:
            time.sleep(1.2 * (attempt + 1))
    return {}


def parse_wig_array(payload: dict, track: str, s0: int, e0: int) -> np.ndarray:
    L = e0 - s0
    arr = np.full(L, np.nan, dtype=np.float32)
    raw = payload.get(track)
    items = []
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        for v in raw.values():
            if isinstance(v, list):
                items.extend(v)
    for it in items:
        st = max(s0, int(it.get("start", 0)))
        en = min(e0, int(it.get("end", 0)))
        val = it.get("value")
        if val is not None and st < en:
            arr[st - s0 : en - s0] = float(val)
    return arr


def extract_items(payload: dict, track: str) -> List[dict]:
    raw = payload.get(track)
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        out = []
        for v in raw.values():
            if isinstance(v, list):
                out.extend(v)
        return out
    return []


def query_screen_ccres(chrom: str, s0: int, e0: int, retries: int = 3) -> List[dict]:
    sess = make_session()
    payload = {
        "query": CCRE_QUERY,
        "variables": {"assembly": "grch38", "chromosome": chrom, "start": int(s0), "end": int(e0)},
    }
    for attempt in range(retries):
        try:
            r = sess.post(SCREEN_GQL, json=payload, timeout=25)
            if r.status_code == 200:
                j = r.json()
                return (j.get("data") or {}).get("cCREQuery") or []
            time.sleep(1.0 * (attempt + 1))
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return []


def annotate_locus(rec: dict) -> Tuple[dict, Dict[str, np.ndarray]]:
    lid = rec["locus_id"]
    chrom = rec["chrom"]
    s1 = int(rec["start_1based"])
    e1 = int(rec["end_1based"])
    s0 = s1 - 1
    e0 = e1
    L = e0 - s0

    cfile = CACHE_P1B / f"{lid}.npz"
    mfile = CACHE_P1B / f"{lid}.meta.json"
    if cfile.exists() and mfile.exists():
        meta = json.loads(mfile.read_text(encoding="utf-8"))
        npz = np.load(cfile)
        arrs = {k: npz[k] for k in npz.files}
        return meta, arrs

    # 1. Conservation tracks
    pp100 = parse_wig_array(ucsc_track("phyloP100way", chrom, s0, e0), "phyloP100way", s0, e0)
    pc100 = parse_wig_array(ucsc_track("phastCons100way", chrom, s0, e0), "phastCons100way", s0, e0)
    pp470 = parse_wig_array(ucsc_track("phyloP470wayBW", chrom, s0, e0), "phyloP470wayBW", s0, e0)

    # 2. RepeatMasker
    rm_items = extract_items(ucsc_track("rmsk", chrom, s0, e0), "rmsk")
    rm_mask = np.zeros(L, dtype=np.uint8)
    rm_families = {}
    for it in rm_items:
        rs = max(s0, int(it.get("genoStart", it.get("chromStart", 0))))
        re_ = min(e0, int(it.get("genoEnd", it.get("chromEnd", 0))))
        if rs < re_:
            rm_mask[rs - s0 : re_ - s0] = 1
            fam = f"{it.get('repClass','')}/{it.get('repFamily','')}:{it.get('repName','')}"
            rm_families[fam] = rm_families.get(fam, 0) + (re_ - rs)
    top_repeats = ";".join(f"{k}({v}bp)" for k, v in sorted(rm_families.items(), key=lambda x: -x[1])[:3]) or "None"

    # 3. Tiled JASPAR 2026 (300 bp chunks so zero truncation)
    j_max = np.zeros(L, dtype=np.float32)
    j400 = np.zeros(L, dtype=np.uint16)
    j500 = np.zeros(L, dtype=np.uint16)
    j600 = np.zeros(L, dtype=np.uint16)
    seen_j = set()
    j500_tfs: Dict[str, int] = {}
    for t0 in range(s0, e0, 300):
        t1 = min(e0, t0 + 300)
        j_items = extract_items(ucsc_track("jaspar2026", chrom, t0, t1), "jaspar2026")
        for it in j_items:
            js = int(it.get("chromStart", 0))
            je = int(it.get("chromEnd", 0))
            tf = str(it.get("TFName", it.get("name", "")))
            sc = float(it.get("score", 0.0))
            key = (js, je, tf, sc)
            if key in seen_j:
                continue
            seen_j.add(key)
            os_ = max(s0, js) - s0
            oe_ = min(e0, je) - s0
            if os_ < oe_:
                j_max[os_:oe_] = np.maximum(j_max[os_:oe_], sc)
                if sc >= 400:
                    j400[os_:oe_] += 1
                if sc >= 500:
                    j500[os_:oe_] += 1
                    j500_tfs[tf] = j500_tfs.get(tf, 0) + 1
                if sc >= 600:
                    j600[os_:oe_] += 1

    # 4. ENCODE TF ChIP-seq clusters & ReMapTFs
    enc_items = extract_items(ucsc_track("encRegTfbsClustered", chrom, s0, e0), "encRegTfbsClustered")
    enc_cnt = np.zeros(L, dtype=np.uint16)
    enc_tfs = set()
    for it in enc_items:
        os_ = max(s0, int(it.get("chromStart", 0))) - s0
        oe_ = min(e0, int(it.get("chromEnd", 0))) - s0
        if os_ < oe_:
            enc_cnt[os_:oe_] += 1
            enc_tfs.add(str(it.get("name", "")))

    rmp_items = extract_items(ucsc_track("ReMapTFs", chrom, s0, e0), "ReMapTFs")
    rmp_cnt = np.zeros(L, dtype=np.uint16)
    rmp_tfs = set()
    for it in rmp_items:
        os_ = max(s0, int(it.get("chromStart", 0))) - s0
        oe_ = min(e0, int(it.get("chromEnd", 0))) - s0
        if os_ < oe_:
            rmp_cnt[os_:oe_] += 1
            nm = str(it.get("name", ""))
            parts = nm.split(".")
            rmp_tfs.add(parts[1] if len(parts) >= 2 else nm)

    # 5. ENCODE SCREEN v4 cCREs
    ccres = query_screen_ccres(chrom, s0, e0)
    ccre_groups = sorted({str(c.get("group", "")) for c in ccres if c.get("group")})
    ccre_accs = [str(c.get("accession", "")) for c in ccres if c.get("accession")]

    # Compute local sequence biophysical summaries
    core = rec["core_seq"]
    cpg_count = sum(1 for i in range(len(core) - 1) if core[i : i + 2] == "CG")
    at_frac = (core.count("A") + core.count("T")) / len(core)

    meta = {
        "locus_id": lid,
        "phylop100_mean": round(float(np.nanmean(pp100)) if np.isfinite(pp100).any() else np.nan, 4),
        "phylop100_frac_ge2": round(float(np.nanmean(pp100 >= 2.0)) if np.isfinite(pp100).any() else 0.0, 4),
        "phastcons100_mean": round(float(np.nanmean(pc100)) if np.isfinite(pc100).any() else np.nan, 4),
        "phylop470_mean": round(float(np.nanmean(pp470)) if np.isfinite(pp470).any() else np.nan, 4),
        "rmsk_frac": round(float(rm_mask.mean()), 4),
        "top_repeats": top_repeats,
        "jaspar400_frac": round(float((j400 > 0).mean()), 4),
        "jaspar500_frac": round(float((j500 > 0).mean()), 4),
        "jaspar600_frac": round(float((j600 > 0).mean()), 4),
        "jaspar_max_score": round(float(j_max.max()) if L > 0 else 0.0, 1),
        "encode_chip_frac": round(float((enc_cnt > 0).mean()), 4),
        "encode_chip_n_tfs": len(enc_tfs),
        "remap_chip_frac": round(float((rmp_cnt > 0).mean()), 4),
        "remap_chip_n_tfs": len(rmp_tfs),
        "any_chip_frac": round(float(((enc_cnt > 0) | (rmp_cnt > 0)).mean()), 4),
        "ccre_count": len(ccres),
        "ccre_groups": ",".join(ccre_groups) if ccre_groups else "None",
        "ccre_accessions": ",".join(ccre_accs[:5]) if ccre_accs else "None",
        "cpg_density": round(cpg_count / max(1, L - 1), 4),
        "at_frac": round(at_frac, 4),
        "top_jaspar500_tfs": ",".join(k for k, _ in sorted(j500_tfs.items(), key=lambda x: -x[1])[:6]),
    }
    arrs = {
        "phylop100": pp100,
        "phastcons100": pc100,
        "phylop470": pp470,
        "rmsk": rm_mask,
        "jaspar_max": j_max,
        "jaspar400": j400,
        "jaspar500": j500,
        "jaspar600": j600,
        "encode_chip": enc_cnt,
        "remap_chip": rmp_cnt,
    }
    np.savez_compressed(cfile, **arrs)
    mfile.write_text(json.dumps(meta), encoding="utf-8")
    return meta, arrs


def main() -> None:
    t0 = time.perf_counter()
    loci = json.loads((OUT_DATA / "cohort_loci_with_flanks.json").read_text(encoding="utf-8"))
    print(f"[Phase 1B] Loaded {len(loci)} loci. Re-parsing VISTA in vivo positive/negative labels...", flush=True)

    # Fix VISTA parsing cleanly from cached hg38_vista_all.json
    vd = json.loads((CACHE_P1 / "hg38_vista_all.json").read_text(encoding="utf-8"))
    raw_v = vd.get("vistaEnhancersBb", [])
    vista_items = raw_v if isinstance(raw_v, list) else [x for v in raw_v.values() if isinstance(v, list) for x in v]
    vista_by_chr: Dict[str, List[dict]] = {}
    for v in vista_items:
        vista_by_chr.setdefault(v["chrom"], []).append(v)

    vista_map: Dict[str, dict] = {}
    vista_rows: List[dict] = []
    for rec in loci:
        lid = rec["locus_id"]
        ch = rec["chrom"]
        s0 = int(rec["start_1based"]) - 1
        e0 = int(rec["end_1based"])
        hits = []
        pos_ids = []
        neg_ids = []
        tissues = set()
        for v in vista_by_chr.get(ch, []):
            vs = int(v.get("chromStart", 0))
            ve = int(v.get("chromEnd", 0))
            if max(s0, vs) < min(e0, ve):
                vname = str(v.get("name", ""))
                rgb = str(v.get("itemRgb", ""))
                pe = str(v.get("patternExpression", "")).strip()
                is_pos = (rgb == "34,96,242") or (bool(pe) and pe.lower() not in ("negative", "none", "no expression"))
                hits.append(vname)
                if is_pos:
                    pos_ids.append(vname)
                    for tok in pe.split(","):
                        tok = tok.strip()
                        if tok and tok.lower() != "negative":
                            tissues.add(tok)
                else:
                    neg_ids.append(vname)
        vinfo = {
            "vista_tested": len(hits) > 0,
            "vista_positive": len(pos_ids) > 0,
            "vista_negative_only": (len(hits) > 0) and (len(pos_ids) == 0),
            "vista_n_tested": len(hits),
            "vista_n_pos": len(pos_ids),
            "vista_n_neg": len(neg_ids),
            "vista_ids": ";".join(hits),
            "vista_n_tissues": len(tissues),
            "vista_tissues": "; ".join(sorted(tissues))[:250],
        }
        vista_map[lid] = vinfo
        if hits:
            vista_rows.append({
                "locus_id": lid,
                "category": rec["category"],
                "subcategory": rec["subcategory"],
                "chrom": ch,
                "start_1based": rec["start_1based"],
                "end_1based": rec["end_1based"],
                **vinfo,
            })

    pd.DataFrame(vista_rows).to_csv(OUT_DATA / "vista_uce_overlaps.csv", index=False)

    print(f"[Phase 1B] Annotating all {len(loci)} loci across 7 regulatory/conservation tracks (8 workers)...", flush=True)
    meta_rows: Dict[str, dict] = {}
    all_npz: Dict[str, np.ndarray] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(annotate_locus, rec): rec["locus_id"] for rec in loci}
        for f in as_completed(futs):
            lid = futs[f]
            m, arrs = f.result()
            meta_rows[lid] = m
            for k, v in arrs.items():
                all_npz[f"{lid}__{k}"] = v
            done += 1
            if done % 50 == 0 or done == len(loci):
                print(f"  Annotated {done}/{len(loci)} loci ({time.perf_counter()-t0:.1f}s)...", flush=True)

    # Save consolidated base-resolution NPZ in scratch
    np.savez_compressed(SCRATCH_ROOT / "phase1b_per_base.npz", **all_npz)

    # Merge coordinate table + corrected VISTA + Phase 1B annotations
    df_coord = pd.read_csv(OUT_DATA / "uce_cohort_coordinates.csv")
    # Drop old VISTA columns from coord before merging corrected VISTA
    drop_v = [c for c in df_coord.columns if c.startswith("vista_")]
    df_coord = df_coord.drop(columns=drop_v)
    df_vista = pd.DataFrame([{"locus_id": k, **v} for k, v in vista_map.items()])
    df_ann = pd.DataFrame(list(meta_rows.values()))
    df_master = df_coord.merge(df_vista, on="locus_id", how="left").merge(df_ann, on="locus_id", how="left")
    df_master.to_csv(OUT_DATA / "uce_cohort_annotations.csv", index=False)

    print("\n=== Phase 1B Annotation Summary by Category ===", flush=True)
    grp = df_master.groupby(["category", "subcategory"]).agg(
        n=("locus_id", "count"),
        phyloP100=("phylop100_mean", "mean"),
        phyloP470=("phylop470_mean", "mean"),
        rmsk_frac=("rmsk_frac", "mean"),
        jaspar500=("jaspar500_frac", "mean"),
        jaspar400=("jaspar400_frac", "mean"),
        any_chip=("any_chip_frac", "mean"),
        ccre_pct=("ccre_count", lambda s: (s > 0).mean() * 100.0),
        vista_tested=("vista_tested", "sum"),
        vista_pos=("vista_positive", "sum"),
    )
    print(grp.round(3).to_string(), flush=True)
    print(f"\nPhase 1B complete in {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
