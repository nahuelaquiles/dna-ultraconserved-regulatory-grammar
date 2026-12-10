#!/usr/bin/env python3
"""Phase 1A: Build Genome-Wide Strictly Non-Exonic Human UCE Cohort & Matched Controls (GRCh38).

Assembles:
  1. All 481 canonical Bejerano et al. (2004) ultraconserved elements on GRCh38 (UCSC `ultras`),
     strictly filtered to 0 bp overlap with any GENCODE V50 (`knownGene`) exon (coding or non-coding),
     unioned with Study 2's 12 pinned long phastCons UCEs (tracking exact overlap).
  2. 60 RepeatMasker-free, exon-free, phastCons-free neutral intergenic controls matched in
     length and GC distribution to the non-exonic UCE cohort (for genome-wide clean null calibration).
  3. 60 RepeatMasker-stratified unconserved retrotransposon controls (20 LTR/ERVL-MaLR,
     20 LINE/L1, 20 SINE/Alu) + Study 2's CRY1 Intron 1 and chr2 desert benchmark anchors.
  4. Direct overlap with UCSC `vistaEnhancersBb` (VISTA Enhancer Browser in vivo transgenic assays).
  5. Exact GRCh38 core + +/-1,000 bp flanking DNA sequences fetched from UCSC hg38.

Outputs (under dna_grammar_manuscript/data/):
  - uce_cohort_coordinates.csv
  - cohort_loci_with_flanks.json
  - vista_uce_overlaps.csv
  - bejerano_481_exon_audit.csv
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
SCRATCH = Path("/home/sandbox/workspace/scratch/9437526f-218b-4037-904a-85cad0e78aca/phase1_cache")
OUT_DATA.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)

STUDY2_FLANKS = Path("/home/sandbox/workspace/dna_native_grammar_logic/data/loci_with_flanks.json")
UCSC_API = "https://api.genome.ucsc.edu"


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "CoScientist-DNAGrammarStudy3/1.0"})
    return s


def ucsc_get(path: str, params: dict, cache_key: Optional[str] = None, retries: int = 4) -> dict:
    if cache_key:
        cf = SCRATCH / f"{cache_key}.json"
        if cf.exists() and cf.stat().st_size > 5:
            return json.loads(cf.read_text(encoding="utf-8"))
    sess = make_session()
    url = f"{UCSC_API}/{path}"
    for attempt in range(retries):
        try:
            r = sess.get(url, params=params, timeout=30)
            if r.status_code == 200:
                data = r.json()
                if cache_key:
                    (SCRATCH / f"{cache_key}.json").write_text(json.dumps(data), encoding="utf-8")
                return data
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"UCSC HTTP {r.status_code} on {url} {params}: {r.text[:200]}")
        except Exception as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"UCSC request failed ({url}, {params}): {exc}") from exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"UCSC exhausted retries ({url}, {params})")


def extract_track_items(payload: dict, track: str) -> List[dict]:
    val = payload.get(track)
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, dict):
        items: List[dict] = []
        for ch, sub in val.items():
            if isinstance(sub, list):
                items.extend(sub)
        return items
    return []


def parse_exon_intervals(rec: dict) -> List[Tuple[int, int]]:
    """Extract 0-based half-open [start, end) exon intervals from a UCSC knownGene/bigGenePred record."""
    exons: List[Tuple[int, int]] = []
    if "exonStarts" in rec and "exonEnds" in rec:
        es = [int(x) for x in str(rec["exonStarts"]).strip(",").split(",") if x]
        ee = [int(x) for x in str(rec["exonEnds"]).strip(",").split(",") if x]
        for s, e in zip(es, ee):
            exons.append((s, e))
    elif "blockSizes" in rec and "chromStarts" in rec:
        cs = int(rec.get("chromStart", 0))
        bs = [int(x) for x in str(rec["blockSizes"]).strip(",").split(",") if x]
        st = [int(x) for x in str(rec["chromStarts"]).strip(",").split(",") if x]
        for off, sz in zip(st, bs):
            exons.append((cs + off, cs + off + sz))
    elif "chromStart" in rec and "chromEnd" in rec:
        exons.append((int(rec["chromStart"]), int(rec["chromEnd"])))
    return exons


def audit_single_uce_exons(uce: dict) -> dict:
    """Check GENCODE V50 (knownGene) exon and gene-body overlap for a 0-based [chromStart, chromEnd) UCE."""
    chrom = uce["chrom"]
    s0 = int(uce["chromStart"])
    e0 = int(uce["chromEnd"])
    name = str(uce.get("name", f"{chrom}_{s0}_{e0}"))
    ck = f"kg_{name}_{chrom}_{s0}_{e0}"
    data = ucsc_get(
        "getData/track",
        {"genome": "hg38", "track": "knownGene", "chrom": chrom, "start": max(0, s0 - 10), "end": e0 + 10},
        cache_key=ck,
    )
    items = extract_track_items(data, "knownGene")
    exon_bp = 0
    overlapping_genes = set()
    overlapping_exon_genes = set()
    intronic_genes = set()
    is_coding_exon = False

    covered = np.zeros(e0 - s0, dtype=bool)
    for rec in items:
        gname = str(rec.get("geneName2") or rec.get("geneName") or rec.get("name2") or rec.get("name") or "")
        tx_s = int(rec.get("chromStart", rec.get("txStart", 0)))
        tx_e = int(rec.get("chromEnd", rec.get("txEnd", 0)))
        if max(s0, tx_s) < min(e0, tx_e):
            if gname:
                overlapping_genes.add(gname)
            cds_s = int(rec.get("thickStart", rec.get("cdsStart", 0)))
            cds_e = int(rec.get("thickEnd", rec.get("cdsEnd", 0)))
            hit_exon = False
            for ex_s, ex_e in parse_exon_intervals(rec):
                ov_s = max(s0, ex_s)
                ov_e = min(e0, ex_e)
                if ov_s < ov_e:
                    hit_exon = True
                    covered[ov_s - s0 : ov_e - s0] = True
                    if gname:
                        overlapping_exon_genes.add(gname)
                    if max(ov_s, cds_s) < min(ov_e, cds_e):
                        is_coding_exon = True
            if not hit_exon and gname:
                intronic_genes.add(gname)

    exon_bp = int(covered.sum())
    if exon_bp > 0:
        genomic_context = "exonic_coding" if is_coding_exon else "exonic_noncoding_or_utr"
    elif overlapping_genes:
        genomic_context = "intronic"
    else:
        genomic_context = "intergenic"

    return {
        "bejerano_id": name,
        "chrom": chrom,
        "start_1based": s0 + 1,
        "end_1based": e0,
        "length_bp": e0 - s0,
        "exon_overlap_bp": exon_bp,
        "genomic_context": genomic_context,
        "is_strictly_nonexonic": exon_bp == 0,
        "overlapping_genes": ";".join(sorted(overlapping_genes))[:200],
        "intronic_genes": ";".join(sorted(intronic_genes))[:200],
        "exon_genes": ";".join(sorted(overlapping_exon_genes))[:200],
    }


def fetch_ucsc_seq(chrom: str, start_1based: int, end_1based: int, flank: int = 1000, tag: str = "") -> Tuple[str, int, int]:
    """Fetch exact GRCh38 DNA sequence for [start_1based-flank, end_1based+flank] (1-based inclusive)."""
    f_start = max(1, start_1based - flank)
    f_end = end_1based + flank
    ck = f"seq_{chrom}_{f_start}_{f_end}"
    data = ucsc_get(
        "getData/sequence",
        {"genome": "hg38", "chrom": chrom, "start": f_start - 1, "end": f_end},
        cache_key=ck,
    )
    seq = str(data["dna"]).upper()
    return seq, f_start, f_end


def build_matched_controls(target_lengths: np.ndarray, target_gc_range: Tuple[float, float]) -> List[dict]:
    """Build 60 RepeatMasker-free neutral intergenic controls and 60 RepeatMasker-stratified retrotransposon controls."""
    # Candidate 120 kb intergenic/low-gene regions across diverse autosomes (GRCh38)
    candidate_windows = [
        ("chr1", 60500000, 60650000), ("chr1", 104500000, 104650000), ("chr1", 188500000, 188650000),
        ("chr2", 145400000, 145600000), ("chr2", 163500000, 163650000), ("chr2", 52500000, 52650000),
        ("chr3", 82500000, 82650000), ("chr3", 116500000, 116650000), ("chr3", 162500000, 162650000),
        ("chr4", 63500000, 63650000), ("chr4", 131500000, 131650000), ("chr4", 179500000, 179650000),
        ("chr5", 47500000, 47650000), ("chr5", 100500000, 100650000), ("chr5", 164500000, 164650000),
        ("chr6", 66500000, 66650000), ("chr6", 94500000, 94650000), ("chr6", 123500000, 123650000),
        ("chr7", 34500000, 34650000), ("chr7", 85500000, 85650000), ("chr7", 118500000, 118650000),
        ("chr8", 51500000, 51650000), ("chr8", 83500000, 83650000), ("chr8", 111500000, 111650000),
        ("chr9", 24500000, 24650000), ("chr9", 81500000, 81650000), ("chr9", 105500000, 105650000),
        ("chr10", 39500000, 39650000), ("chr10", 66500000, 66650000), ("chr10", 117500000, 117650000),
        ("chr11", 23500000, 23650000), ("chr11", 80500000, 80650000), ("chr11", 98500000, 98650000),
        ("chr12", 36500000, 36650000), ("chr12", 73500000, 73650000), ("chr12", 84500000, 84650000),
        ("chr13", 54500000, 54650000), ("chr13", 64500000, 64650000), ("chr13", 86500000, 86650000),
        ("chr14", 43500000, 43650000), ("chr14", 48500000, 48650000), ("chr14", 82500000, 82650000),
        ("chr15", 36500000, 36650000), ("chr15", 54500000, 54650000), ("chr16", 59500000, 59650000),
        ("chr16", 63500000, 63650000), ("chr18", 27500000, 27650000), ("chr18", 38500000, 38650000),
        ("chr18", 65500000, 65650000), ("chr20", 12500000, 12650000), ("chr21", 21500000, 21650000),
    ]

    rng = np.random.default_rng(20260301)
    sampled_lens_neutral = rng.choice(target_lengths, size=80, replace=True)
    sampled_lens_repeat = rng.choice(target_lengths, size=100, replace=True)

    neutral_pool: List[dict] = []
    ervl_pool: List[dict] = []
    line_pool: List[dict] = []
    sine_pool: List[dict] = []

    def scan_chunk(chunk_idx: int, chrom: str, c0: int, c1: int):
        # Fetch knownGene, rmsk, phastConsElements100way, and DNA sequence for chunk
        kg = extract_track_items(
            ucsc_get("getData/track", {"genome": "hg38", "track": "knownGene", "chrom": chrom, "start": c0, "end": c1}, cache_key=f"ctrl_kg_{chrom}_{c0}_{c1}"),
            "knownGene",
        )
        rm = extract_track_items(
            ucsc_get("getData/track", {"genome": "hg38", "track": "rmsk", "chrom": chrom, "start": c0, "end": c1}, cache_key=f"ctrl_rm_{chrom}_{c0}_{c1}"),
            "rmsk",
        )
        pc = extract_track_items(
            ucsc_get("getData/track", {"genome": "hg38", "track": "phastConsElements100way", "chrom": chrom, "start": c0, "end": c1}, cache_key=f"ctrl_pc_{chrom}_{c0}_{c1}"),
            "phastConsElements100way",
        )
        L = c1 - c0
        gene_mask = np.zeros(L, dtype=bool)
        exon_mask = np.zeros(L, dtype=bool)
        for rec in kg:
            ts = max(0, int(rec.get("chromStart", rec.get("txStart", 0))) - c0)
            te = min(L, int(rec.get("chromEnd", rec.get("txEnd", 0))) - c0)
            if ts < te:
                gene_mask[ts:te] = True
            for ex_s, ex_e in parse_exon_intervals(rec):
                xs = max(0, ex_s - c0)
                xe = min(L, ex_e - c0)
                if xs < xe:
                    exon_mask[xs:xe] = True

        pc_mask = np.zeros(L, dtype=bool)
        for rec in pc:
            ps = max(0, int(rec["chromStart"]) - c0)
            pe = min(L, int(rec["chromEnd"]) - c0)
            if ps < pe:
                pc_mask[ps:pe] = True

        rm_mask = np.zeros(L, dtype=bool)
        ervl_hits = []
        line_hits = []
        sine_hits = []
        for rec in rm:
            rs = max(0, int(rec["genoStart"]) - c0)
            re_ = min(L, int(rec["genoEnd"]) - c0)
            if rs < re_:
                rm_mask[rs:re_] = True
            rclass = str(rec.get("repClass", ""))
            rfam = str(rec.get("repFamily", ""))
            rname = str(rec.get("repName", ""))
            span = re_ - rs
            if span >= 220 and rs >= 1500 and re_ <= L - 1500:
                if not exon_mask[rs:re_].any() and not pc_mask[rs:re_].any():
                    if rclass == "LTR" and "ERVL-MaLR" in rfam:
                        ervl_hits.append((c0 + rs, c0 + re_, f"{rclass}/{rfam}:{rname}"))
                    elif rclass == "LINE" and rfam == "L1":
                        line_hits.append((c0 + rs, c0 + re_, f"{rclass}/{rfam}:{rname}"))
                    elif rclass == "SINE" and rfam == "Alu":
                        sine_hits.append((c0 + rs, c0 + re_, f"{rclass}/{rfam}:{rname}"))

        # Find contiguous clean neutral intervals >= 350 bp (avoiding edges for +/-1kb flanks)
        blocked = gene_mask | rm_mask | pc_mask
        neut_hits = []
        i = 2000
        while i < L - 2500:
            if not blocked[i]:
                j = i
                while j < L - 2000 and not blocked[j]:
                    j += 1
                if j - i >= 350:
                    neut_hits.append((c0 + i, c0 + j))
                i = j + 1500
            else:
                i += 1
        return chunk_idx, chrom, neut_hits, ervl_hits, line_hits, sine_hits

    print("[Phase 1] Scanning 51 autosomal regions for clean neutral & repeat-stratified controls...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(scan_chunk, idx, ch, c0, c1) for idx, (ch, c0, c1) in enumerate(candidate_windows)]
        chunk_results = [f.result() for f in as_completed(futs)]
    chunk_results.sort(key=lambda x: x[0])

    # Extract up to 2 neutral controls per chunk, 1-2 per repeat family per chunk
    n_idx = 0
    for chunk_idx, chrom, neut_hits, ervl_hits, line_hits, sine_hits in chunk_results:
        # Neutral
        taken = 0
        for s0, e0 in neut_hits:
            if len(neutral_pool) >= 60 or taken >= 2:
                break
            wlen = int(min(e0 - s0, sampled_lens_neutral[n_idx % len(sampled_lens_neutral)]))
            if wlen < 200:
                continue
            mid = (s0 + e0) // 2
            ws = mid - wlen // 2
            we = ws + wlen
            seq_fl, fs, fe = fetch_ucsc_seq(chrom, ws + 1, we, flank=1000)
            if "N" in seq_fl:
                continue
            core = seq_fl[(ws + 1 - fs) : (ws + 1 - fs) + wlen]
            gc = (core.count("G") + core.count("C")) / len(core)
            if target_gc_range[0] <= gc <= target_gc_range[1]:
                neutral_pool.append({
                    "locus_id": f"CTRL_NEUT_{len(neutral_pool)+1:03d}_{chrom}_{ws+1}_{we}",
                    "category": "neutral_clean_control",
                    "subcategory": "intergenic_rmsk0",
                    "chrom": chrom,
                    "start_1based": ws + 1,
                    "end_1based": we,
                    "length_bp": wlen,
                    "gc_frac": round(gc, 4),
                    "repeat_label": "None",
                    "flank_start": fs,
                    "flank_end": fe,
                    "flanked_seq": seq_fl,
                    "core_seq": core,
                })
                n_idx += 1
                taken += 1

        # Repeat controls (truncate/cap to 220-450 bp to match UCE median length cleanly)
        for pool, hits, cat, subcat in [
            (ervl_pool, ervl_hits, "repeat_control", "LTR_ERVL_MaLR"),
            (line_pool, line_hits, "repeat_control", "LINE_L1"),
            (sine_pool, sine_hits, "repeat_control", "SINE_Alu"),
        ]:
            rtaken = 0
            for s0, e0, rlab in hits:
                if len(pool) >= 20 or rtaken >= 1:
                    break
                target_l = int(min(e0 - s0, max(220, min(420, sampled_lens_repeat[(len(pool) + chunk_idx) % len(sampled_lens_repeat)]))))
                ws = s0 + (e0 - s0 - target_l) // 2
                we = ws + target_l
                seq_fl, fs, fe = fetch_ucsc_seq(chrom, ws + 1, we, flank=1000)
                if "N" in seq_fl:
                    continue
                core = seq_fl[(ws + 1 - fs) : (ws + 1 - fs) + target_l]
                gc = (core.count("G") + core.count("C")) / len(core)
                pool.append({
                    "locus_id": f"CTRL_{subcat}_{len(pool)+1:02d}_{chrom}_{ws+1}_{we}",
                    "category": cat,
                    "subcategory": subcat,
                    "chrom": chrom,
                    "start_1based": ws + 1,
                    "end_1based": we,
                    "length_bp": target_l,
                    "gc_frac": round(gc, 4),
                    "repeat_label": rlab,
                    "flank_start": fs,
                    "flank_end": fe,
                    "flanked_seq": seq_fl,
                    "core_seq": core,
                })
                rtaken += 1

    print(
        f"[Phase 1] Matched controls built: neutral={len(neutral_pool)}, "
        f"LTR/ERVL-MaLR={len(ervl_pool)}, LINE/L1={len(line_pool)}, SINE/Alu={len(sine_pool)}",
        flush=True,
    )
    return neutral_pool + ervl_pool + line_pool + sine_pool


def main() -> None:
    t0 = time.perf_counter()
    print("[Phase 1] Fetching canonical Bejerano 481 UCEs (`ultras`) and VISTA enhancers (`vistaEnhancersBb`) on GRCh38...", flush=True)
    ultras_raw = ucsc_get("getData/track", {"genome": "hg38", "track": "ultras"}, cache_key="hg38_ultras_all")
    ultras = extract_track_items(ultras_raw, "ultras")
    print(f"  Retrieved {len(ultras)} Bejerano UCEs from UCSC hg38.", flush=True)

    vista_raw = ucsc_get("getData/track", {"genome": "hg38", "track": "vistaEnhancersBb"}, cache_key="hg38_vista_all")
    vista = extract_track_items(vista_raw, "vistaEnhancersBb")
    print(f"  Retrieved {len(vista)} VISTA in vivo enhancer records from UCSC hg38.", flush=True)
    if vista:
        print(f"  VISTA sample record keys: {list(vista[0].keys())}", flush=True)

    # Index VISTA by chrom
    vista_by_chr: Dict[str, List[dict]] = {}
    for v in vista:
        vista_by_chr.setdefault(v["chrom"], []).append(v)

    # Audit every Bejerano UCE against GENCODE V50 (knownGene) exons
    print("[Phase 1] Auditing all 481 Bejerano UCEs against GENCODE V50 exons (strict 0 bp exon overlap gate)...", flush=True)
    audit_rows: List[dict] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(audit_single_uce_exons, u) for u in ultras]
        for f in as_completed(futs):
            audit_rows.append(f.result())

    df_audit = pd.DataFrame(audit_rows).sort_values(["chrom", "start_1based"]).reset_index(drop=True)
    df_audit.to_csv(OUT_DATA / "bejerano_481_exon_audit.csv", index=False)

    n_total = len(df_audit)
    n_nonex = int(df_audit["is_strictly_nonexonic"].sum())
    ctx_counts = df_audit["genomic_context"].value_counts().to_dict()
    print(f"  Scope Gate (Bejerano 481): screened={n_total}, strictly_nonexonic={n_nonex}, breakdown={ctx_counts}", flush=True)

    # Load Study 2's 14 pinned loci to cross-link and preserve complete nesting
    study2 = json.loads(STUDY2_FLANKS.read_text(encoding="utf-8"))
    study2_uces = [r for r in study2 if r["category"].startswith("UCE")]
    study2_ctrls = [r for r in study2 if not r["category"].startswith("UCE")]

    # Keep all strictly non-exonic Bejerano UCEs (standard chromosomes chr1..chr22, chrX)
    valid_chroms = {f"chr{i}" for i in range(1, 23)} | {"chrX"}
    df_nonex = df_audit[df_audit["is_strictly_nonexonic"] & df_audit["chrom"].isin(valid_chroms)].copy()
    print(f"  Strictly non-exonic Bejerano UCEs on chr1-22/X: {len(df_nonex)}", flush=True)

    # Fetch GRCh38 core + +/-1,000 bp flanks for all strictly non-exonic UCEs
    print("[Phase 1] Fetching GRCh38 DNA sequences (+/-1,000 bp flanks) for all strictly non-exonic UCEs...", flush=True)
    uce_records: List[dict] = []

    def fetch_uce_record(row_dict: dict) -> Optional[dict]:
        chrom = row_dict["chrom"]
        s1 = int(row_dict["start_1based"])
        e1 = int(row_dict["end_1based"])
        seq_fl, fs, fe = fetch_ucsc_seq(chrom, s1, e1, flank=1000)
        if "N" in seq_fl:
            return None
        core = seq_fl[(s1 - fs) : (s1 - fs) + (e1 - s1 + 1)]
        gc = (core.count("G") + core.count("C")) / len(core)
        # Check overlap with Study 2 UCEs
        s2_match = ""
        for s2 in study2_uces:
            if s2["chrom"] == chrom and max(s1, int(s2["start"])) <= min(e1, int(s2["end"])):
                s2_match = s2["locus_id"]
                break
        return {
            "locus_id": f"UCE_{row_dict['bejerano_id']}_{chrom}_{s1}_{e1}",
            "bejerano_id": row_dict["bejerano_id"],
            "category": "UCE_bejerano_nonexonic",
            "subcategory": row_dict["genomic_context"],
            "chrom": chrom,
            "start_1based": s1,
            "end_1based": e1,
            "length_bp": e1 - s1 + 1,
            "gc_frac": round(gc, 4),
            "repeat_label": "None",
            "intronic_genes": row_dict["intronic_genes"],
            "study2_overlap": s2_match,
            "flank_start": fs,
            "flank_end": fe,
            "flanked_seq": seq_fl,
            "core_seq": core,
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_uce_record, r._asdict() if hasattr(r, "_asdict") else r.to_dict()) for _, r in df_nonex.iterrows()]
        for f in as_completed(futs):
            rec = f.result()
            if rec is not None:
                uce_records.append(rec)

    uce_records.sort(key=lambda r: (r["chrom"], r["start_1based"]))

    # Also include all 12 Study 2 long phastCons UCEs (explicitly tagged) so Study 2 loci are 100% present at full Study 2 span!
    s2_matched_ids = {r["study2_overlap"] for r in uce_records if r["study2_overlap"]}
    print(f"  Bejerano non-exonic UCEs overlapping Study 2's 12 long UCEs: {len(s2_matched_ids)}/12", flush=True)
    for s2 in study2_uces:
        chrom = s2["chrom"]
        s1 = int(s2["start"])
        e1 = int(s2["end"])
        seq_fl, fs, fe = fetch_ucsc_seq(chrom, s1, e1, flank=1000)
        core = seq_fl[(s1 - fs) : (s1 - fs) + (e1 - s1 + 1)]
        gc = (core.count("G") + core.count("C")) / len(core)
        uce_records.append({
            "locus_id": s2["locus_id"],
            "bejerano_id": "study2_phastCons_block",
            "category": "UCE_study2_anchor",
            "subcategory": s2["category"],
            "chrom": chrom,
            "start_1based": s1,
            "end_1based": e1,
            "length_bp": e1 - s1 + 1,
            "gc_frac": round(gc, 4),
            "repeat_label": "None",
            "intronic_genes": "",
            "study2_overlap": s2["locus_id"],
            "flank_start": fs,
            "flank_end": fe,
            "flanked_seq": seq_fl,
            "core_seq": core,
        })

    # Compute UCE length & GC distributions to match controls
    bej_lens = np.array([r["length_bp"] for r in uce_records if r["category"] == "UCE_bejerano_nonexonic"])
    bej_gcs = np.array([r["gc_frac"] for r in uce_records if r["category"] == "UCE_bejerano_nonexonic"])
    gc_lo, gc_hi = float(np.percentile(bej_gcs, 5)), float(np.percentile(bej_gcs, 95))
    print(
        f"  Bejerano non-exonic UCEs fetched: n={len(bej_lens)}, length median={np.median(bej_lens):.0f} bp "
        f"(IQR {np.percentile(bej_lens,25):.0f}-{np.percentile(bej_lens,75):.0f}), GC 5-95%={gc_lo:.3f}-{gc_hi:.3f}",
        flush=True,
    )

    # Build 120 matched controls
    ctrl_records = build_matched_controls(bej_lens, (max(0.28, gc_lo), min(0.55, gc_hi)))

    # Add Study 2's 2 named control anchors (CRY1_intron1_3kb & neutral_chr2_desert_3kb)
    for sc in study2_ctrls:
        chrom = sc["chrom"]
        s1 = int(sc["start"])
        e1 = int(sc["end"])
        seq_fl, fs, fe = fetch_ucsc_seq(chrom, s1, e1, flank=1000)
        core = seq_fl[(s1 - fs) : (s1 - fs) + (e1 - s1 + 1)]
        gc = (core.count("G") + core.count("C")) / len(core)
        ctrl_records.append({
            "locus_id": sc["locus_id"],
            "bejerano_id": "study2_control",
            "category": "study2_benchmark_control",
            "subcategory": sc["category"],
            "chrom": chrom,
            "start_1based": s1,
            "end_1based": e1,
            "length_bp": e1 - s1 + 1,
            "gc_frac": round(gc, 4),
            "repeat_label": "ERVL-MaLR" if "CRY1" in sc["locus_id"] else "mixed_desert",
            "intronic_genes": "CRY1" if "CRY1" in sc["locus_id"] else "",
            "study2_overlap": sc["locus_id"],
            "flank_start": fs,
            "flank_end": fe,
            "flanked_seq": seq_fl,
            "core_seq": core,
        })

    all_records = uce_records + ctrl_records

    # Intersect all loci with VISTA Enhancer Browser in vivo transgenic records
    vista_rows: List[dict] = []
    for rec in all_records:
        ch = rec["chrom"]
        s0 = rec["start_1based"] - 1
        e0 = rec["end_1based"]
        v_hits = []
        v_pos = 0
        v_neg = 0
        v_tissues = set()
        for v in vista_by_chr.get(ch, []):
            vs = int(v.get("chromStart", 0))
            ve = int(v.get("chromEnd", 0))
            if max(s0, vs) < min(e0, ve):
                vname = str(v.get("name", ""))
                score = int(v.get("score", 0))
                tiss = str(v.get("tissues", v.get("tissue", v.get("expression", ""))))
                outcome = str(v.get("outcome", v.get("status", "")))
                v_hits.append(vname)
                # VISTA bigBed: score >= 900 or outcome positive indicates positive in vivo enhancer
                is_pos = (score >= 900) or ("pos" in outcome.lower()) or (bool(tiss) and tiss.lower() not in ("none", "negative", ""))
                if is_pos:
                    v_pos += 1
                    if tiss:
                        v_tissues.add(tiss)
                else:
                    v_neg += 1
        rec["vista_tested"] = len(v_hits) > 0
        rec["vista_positive"] = v_pos > 0
        rec["vista_n_hits"] = len(v_hits)
        rec["vista_ids"] = ";".join(v_hits)
        rec["vista_tissues"] = ";".join(sorted(v_tissues))[:200]
        if v_hits:
            vista_rows.append({
                "locus_id": rec["locus_id"],
                "category": rec["category"],
                "chrom": ch,
                "start_1based": rec["start_1based"],
                "end_1based": rec["end_1based"],
                "vista_ids": rec["vista_ids"],
                "vista_positive": rec["vista_positive"],
                "vista_n_pos": v_pos,
                "vista_n_neg": v_neg,
                "vista_tissues": rec["vista_tissues"],
            })

    # Save metadata table (without huge sequences) and full JSON with flanks
    meta_cols = [
        "locus_id", "bejerano_id", "category", "subcategory", "chrom",
        "start_1based", "end_1based", "length_bp", "gc_frac", "repeat_label",
        "intronic_genes", "study2_overlap", "flank_start", "flank_end",
        "vista_tested", "vista_positive", "vista_n_hits", "vista_ids", "vista_tissues",
    ]
    df_meta = pd.DataFrame([{k: r.get(k, "") for k in meta_cols} for r in all_records])
    df_meta.to_csv(OUT_DATA / "uce_cohort_coordinates.csv", index=False)
    pd.DataFrame(vista_rows).to_csv(OUT_DATA / "vista_uce_overlaps.csv", index=False)
    (OUT_DATA / "cohort_loci_with_flanks.json").write_text(json.dumps(all_records), encoding="utf-8")

    print("\n=== Phase 1A Cohort Summary ===", flush=True)
    print(df_meta.groupby(["category", "subcategory"]).size().to_string(), flush=True)
    bej_df = df_meta[df_meta["category"] == "UCE_bejerano_nonexonic"]
    print(
        f"VISTA overlap in Bejerano non-exonic UCEs: tested={int(bej_df['vista_tested'].sum())}/{len(bej_df)}, "
        f"in_vivo_positive={int(bej_df['vista_positive'].sum())}",
        flush=True,
    )
    print(f"Total loci saved: {len(all_records)} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
