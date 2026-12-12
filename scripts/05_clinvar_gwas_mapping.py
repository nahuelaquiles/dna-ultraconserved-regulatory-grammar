#!/usr/bin/env python3
"""
Phase 3B: Clinical & Complex-Trait Variant Mapping (ClinVar + NHGRI-EBI GWAS Catalog).
1. ClinVar (via bundled clinvar-database/scripts/clinvar_api.py):
   - Batched per-chromosome coordinate searches across all 325 strictly non-exonic Bejerano UCEs
     and 12 Study 2 UCE anchors (exact UCE core + +/-250 bp flanking regulatory region).
   - Filters to SNVs & small indels (excluding megabase CNVs that merely span a chromosome band).
   - Retrieves full evidence records (exact GRCh38 chrom:pos:ref>alt, clinical significance,
     review status, linked conditions) and maps onto our 5-tier grammar word taxonomy & spacers.
2. NHGRI-EBI GWAS Catalog (via bundled gwas-database/scripts/gwas_cli.py):
   - Queries mapped developmental host genes of our non-exonic UCEs + Study 2 anchors,
     extracting exact GRCh38 SNP coordinates and testing direct overlap with UCE cores
     and +/-5 kb regulatory windows.
"""

from __future__ import annotations

import json
import socket
import subprocess
import time
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

socket.setdefaulttimeout(30)

from _dna_utils import PROJECT_ROOT, DATA_DIR as OUT_DATA, CACHE_DIR
WORKSPACE = PROJECT_ROOT.parent
SCRATCH = WORKSPACE / "scratch/9437526f-218b-4037-904a-85cad0e78aca/clinvar_gwas"
SCRATCH.mkdir(parents=True, exist_ok=True)

CLINVAR_SCRIPT = os.environ.get("CLINVAR_SCRIPT", str(Path.home() / "skills/clinvar-database/scripts/clinvar_api.py"))
GWAS_SCRIPT = os.environ.get("GWAS_SCRIPT", str(Path.home() / "skills/gwas-database/scripts/gwas_cli.py"))

FLANK_CLINVAR = 250


def run_clinvar_cmd(args: List[str], out_path: Path, retries: int = 3) -> dict | list | None:
    for attempt in range(retries):
        try:
            r = subprocess.run(
                ["uv", "run", CLINVAR_SCRIPT] + args + ["--output", str(out_path)],
                capture_output=True,
                text=True,
                timeout=90,
            )
            if r.returncode == 0 and out_path.exists() and out_path.stat().st_size > 2:
                return json.loads(out_path.read_text())
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            print(f"  [ClinVar retry {attempt+1}] {e}", flush=True)
            time.sleep(2.0 * (attempt + 1))
    return None


def map_position_to_grammar(
    chrom: str, pos: int, uce_row, words_df: pd.DataFrame
) -> Tuple[str, str, str]:
    """Return (compartment, matched_word_id, taxonomy_5tier)."""
    ls = int(uce_row.start_1based)
    le = int(uce_row.end_1based)
    if pos < ls or pos > le:
        return "UCE_Flank_250bp", "", ""

    wsub = words_df[words_df["locus_id"] == uce_row.locus_id]
    for wr in wsub.itertuples(index=False):
        if int(wr.genomic_start) <= pos <= int(wr.genomic_end):
            t5 = str(wr.taxonomy_5tier)
            if t5 == "Class_I_Known_Motif":
                return "UCE_ClassI_KnownMotif", wr.word_id, t5
            elif t5.startswith("Class_II"):
                return "UCE_ClassII_Dark_Syntax", wr.word_id, t5
            else:
                return "UCE_Other_Word", wr.word_id, t5

    # Check if inside an inter-word spacer (3-40 bp between adjacent words)
    if len(wsub) >= 2:
        ivs = sorted([(int(wr.genomic_start), int(wr.genomic_end)) for wr in wsub.itertuples(index=False)])
        for (s1, e1), (s2, e2) in zip(ivs[:-1], ivs[1:]):
            if 3 <= (s2 - e1 - 1) <= 40 and e1 < pos < s2:
                return "UCE_InterWord_Spacer", "", ""

    return "UCE_Core_NonWord", "", ""


def run_clinvar_mapping(df_uce: pd.DataFrame, df_words: pd.DataFrame) -> None:
    print("\n=== Part 1: ClinVar Small-Variant Mapping Across 337 Human Non-Exonic UCEs ===", flush=True)
    # Query ClinVar per chromosome (batched chunks of up to 15 UCEs per Entrez query to avoid URL length limits)
    # Restrict Entrez query to small variants (SNV / indel / deletion / insertion / duplication) & exclude large CNVs
    candidate_ids: Dict[str, List[str]] = {}
    all_vids = set()

    for chrom, grp in df_uce.groupby("chrom"):
        c_num = chrom.replace("chr", "")
        rows = list(grp.itertuples(index=False))
        chunk_size = 15
        for i in range(0, len(rows), chunk_size):
            chunk = rows[i : i + chunk_size]
            or_terms = [
                f"{max(1, int(r.start_1based) - FLANK_CLINVAR)}:{int(r.end_1based) + FLANK_CLINVAR}[chrpos]"
                for r in chunk
            ]
            # Filter to single nucleotide variant or small indel/microsatellite/deletion/insertion via Type OR fetch and filter
            q = f'{c_num}[chr] AND ({" OR ".join(or_terms)}) AND ("single nucleotide variant"[Type] OR "Indel"[Type] OR "Microsatellite"[Type])'
            out_p = SCRATCH / f"cv_search_{chrom}_{i}.json"
            if out_p.exists() and out_p.stat().st_size > 10:
                res = json.loads(out_p.read_text())
            else:
                res = run_clinvar_cmd(["search", "--query", q, "--retmax", "500"], out_p)
                time.sleep(0.4)
            if res and res.get("variant_ids"):
                for vid in res["variant_ids"]:
                    all_vids.add(str(vid))
                    candidate_ids.setdefault(chrom, []).append(str(vid))

    print(f"ClinVar SNV/Indel candidates across all 337 UCEs (+/-{FLANK_CLINVAR} bp): {len(all_vids)} unique IDs", flush=True)

    # Fetch summaries in batches of 50
    vids_sorted = sorted(all_vids)
    summaries: Dict[str, dict] = {}
    for i in range(0, len(vids_sorted), 50):
        batch = vids_sorted[i : i + 50]
        out_p = SCRATCH / f"cv_summary_{i}.json"
        if out_p.exists() and out_p.stat().st_size > 10:
            res = json.loads(out_p.read_text())
        else:
            res = run_clinvar_cmd(["summary", "--variant_ids"] + batch, out_p)
            time.sleep(0.4)
        if isinstance(res, list):
            for item in res:
                summaries[str(item.get("variant_id"))] = item

    # Fetch exact GRCh38 evidence records for all non-CNV variants (cap at 250 if huge, prioritizing Pathogenic/LP/VUS/Conflicting)
    prioritized_vids = []
    for vid in vids_sorted:
        s = summaries.get(vid, {})
        vtype = str(s.get("variation_type", "")).lower()
        if "copy number" in vtype:
            continue
        prioritized_vids.append(vid)

    print(f"Fetching exact GRCh38 coordinates via ClinVar evidence for {len(prioritized_vids)} non-CNV variants...", flush=True)

    uce_by_chrom = {c: list(g.itertuples(index=False)) for c, g in df_uce.groupby("chrom")}
    mapped_rows: List[dict] = []

    for idx, vid in enumerate(prioritized_vids, 1):
        out_p = SCRATCH / f"cv_ev_{vid}.json"
        if out_p.exists() and out_p.stat().st_size > 10:
            ev = json.loads(out_p.read_text())
        else:
            ev = run_clinvar_cmd(["evidence", "--variant_id", vid], out_p)
            time.sleep(0.35)
        if not ev or not isinstance(ev, dict):
            continue
        ai = ev.get("allele_info") or {}
        c_raw = str(ai.get("chromosome") or "")
        if not c_raw:
            continue
        chrom = c_raw if c_raw.startswith("chr") else f"chr{c_raw}"
        pos = ai.get("position_vcf") or ai.get("position_start")
        pstop = ai.get("position_stop") or pos
        if pos is None:
            continue
        pos = int(pos)
        pstop = int(pstop)
        # Exclude large SVs > 50 bp
        if abs(pstop - pos) > 50:
            continue
        ref = str(ai.get("reference_allele") or "")
        alt = str(ai.get("alternate_allele") or "")
        if len(ref) > 50 or len(alt) > 50:
            continue

        # Check exact overlap with any of our 337 UCEs (+/- FLANK_CLINVAR)
        summ = summaries.get(vid, {})
        conds = "; ".join(
            sorted({c.get("name", "") for c in (ev.get("conditions") or []) if c.get("name") and c.get("name") != "not provided"})
        )
        for ur in uce_by_chrom.get(chrom, []):
            ls = int(ur.start_1based)
            le = int(ur.end_1based)
            if (ls - FLANK_CLINVAR) <= pos <= (le + FLANK_CLINVAR):
                comp, wid, t5 = map_position_to_grammar(chrom, pos, ur, df_words)
                mapped_rows.append({
                    "clinvar_id": vid,
                    "chrom": chrom,
                    "pos_grch38": pos,
                    "ref": ref,
                    "alt": alt,
                    "coord_str": f"{chrom}:{pos}:{ref}>{alt}",
                    "rsid": ai.get("dbsnp_rsid") or "",
                    "variation_type": summ.get("variation_type") or "",
                    "clinical_significance": summ.get("clinical_significance") or "",
                    "review_status": summ.get("review_status") or "",
                    "conditions": conds,
                    "title": summ.get("title") or "",
                    "locus_id": ur.locus_id,
                    "locus_category": ur.category,
                    "in_uce_core": bool(ls <= pos <= le),
                    "grammar_compartment": comp,
                    "matched_word_id": wid,
                    "matched_taxonomy_5tier": t5,
                })
        if idx % 30 == 0 or idx == len(prioritized_vids):
            print(f"  ClinVar evidence progress: {idx}/{len(prioritized_vids)} (mapped={len(mapped_rows)})", flush=True)

    df_cv = pd.DataFrame(mapped_rows)
    df_cv.to_csv(OUT_DATA / "clinvar_uce_mapped_variants.csv", index=False)
    print(f"\n[ClinVar] Total mapped small variants within +/-{FLANK_CLINVAR} bp of 337 UCEs: {len(df_cv)}", flush=True)
    if len(df_cv) > 0:
        core_cv = df_cv[df_cv["in_uce_core"] == True]
        print(f"  Strictly inside UCE core: {len(core_cv)}", flush=True)
        print("  By clinical significance (core):")
        print(core_cv["clinical_significance"].value_counts().to_string(), flush=True)
        print("  By grammar compartment (core):")
        print(core_cv["grammar_compartment"].value_counts().to_string(), flush=True)


def run_gwas_mapping(df_uce: pd.DataFrame, df_words: pd.DataFrame) -> None:
    print("\n=== Part 2: NHGRI-EBI GWAS Catalog Mapping Across UCE Host Developmental Genes ===", flush=True)
    # Extract clean HUGO host gene symbols from Study 2 anchors + top Bejerano intronic genes
    # Filter out UniProt accessions (6-char alphanumeric starting with A0A/P/Q/O) by keeping standard HGNC-like symbols
    anchor_genes = [
        "PAX6", "ELP4", "BCL11A", "SOX2", "SOX6", "FOXP2", "ARX", "IRX3", "IRX5", "IRX6",
        "HOXD13", "MEIS1", "MEIS2", "ZEB2", "DACH1", "PBX3", "POU3F2", "AUTS2", "ZFHX3",
        "BTRC", "POLL", "POLA1", "NFIB", "SOX5", "BCL11B", "SATB2", "FOXP1", "NR2F1",
        "NR2F2", "SALL1", "SALL3", "ZIC1", "ZIC4", "OTX2", "EMX2", "SP8", "ISL1", "LHX2",
        "EBF1", "EBF3", "TSHZ1", "TSHZ2", "TSHZ3", "KIF26B", "CNTNAP2", "RBFOX1", "PTPRD",
        "NPAS3", "SNTG1", "DLG2", "LSAMP", "OPCML", "NRXN1", "NRXN3", "TENM2", "TENM4",
        "EPHA5", "EPHA6", "ROBO1", "ROBO2", "SLIT2", "DCC", "UNC5C", "LMO4", "MYT1L",
    ]
    print(f"Querying GWAS Catalog via gwas_cli.py for {len(anchor_genes)} developmental UCE host genes...", flush=True)

    uce_by_chrom = {c: list(g.itertuples(index=False)) for c, g in df_uce.groupby("chrom")}
    gwas_hits: List[dict] = []
    total_assocs = 0

    for idx, gene in enumerate(anchor_genes, 1):
        out_p = SCRATCH / f"gwas_gene_{gene}.json"
        if out_p.exists() and out_p.stat().st_size > 20:
            data = json.loads(out_p.read_text())
        else:
            try:
                r = subprocess.run(
                    ["uv", "run", GWAS_SCRIPT, "gene", gene, "--page-size", "100", "--max-results", "100", "--output", str(out_p)],
                    capture_output=True,
                    text=True,
                    timeout=35,
                )
                time.sleep(0.2)
                if r.returncode != 0 or not out_p.exists():
                    continue
                data = json.loads(out_p.read_text())
            except subprocess.TimeoutExpired:
                print(f"  [GWAS timeout skipped] {gene}", flush=True)
                continue
            except Exception as exc:
                print(f"  [GWAS error skipped] {gene}: {exc}", flush=True)
                continue

        raw_assocs = data.get("associations")
        if isinstance(raw_assocs, dict):
            assocs = raw_assocs.get("results") or []
        elif isinstance(raw_assocs, list):
            assocs = raw_assocs
        else:
            assocs = data.get("results") or []
        total_assocs += len(assocs)
        for a in assocs:
            if not isinstance(a, dict):
                continue
            locs = a.get("locations") or []
            rsid = ""
            sa = a.get("snp_allele") or []
            if sa and isinstance(sa, list) and isinstance(sa[0], dict):
                rsid = sa[0].get("rs_id") or ""
            elif a.get("snp_effect_allele"):
                sea = a.get("snp_effect_allele")
                rsid = str(sea[0] if isinstance(sea, list) else sea).split("-")[0]
            pval = a.get("p_value")
            traits = "; ".join([t.get("efo_trait", "") for t in (a.get("efo_traits") or []) if isinstance(t, dict) and t.get("efo_trait")])
            rt = a.get("reported_trait") or ""
            rep_trait = "; ".join(rt) if isinstance(rt, list) else str(rt)
            pmid = a.get("pubmed_id") or ""
            gcst = a.get("accession_id") or ""

            for loc in locs:
                if not isinstance(loc, str) or ":" not in loc:
                    continue
                parts = loc.split(":")
                c_raw = parts[0].strip()
                try:
                    pos = int(parts[1].strip())
                except Exception:
                    continue
                chrom = c_raw if c_raw.startswith("chr") else f"chr{c_raw}"
                for ur in uce_by_chrom.get(chrom, []):
                    ls = int(ur.start_1based)
                    le = int(ur.end_1based)
                    dist = 0 if (ls <= pos <= le) else min(abs(pos - ls), abs(pos - le))
                    if dist <= 50000:
                        comp, wid, t5 = (
                            map_position_to_grammar(chrom, pos, ur, df_words)
                            if dist == 0
                            else (f"Cis_50kb_Flank" if dist > 5000 else "Cis_5kb_Flank", "", "")
                        )
                        gwas_hits.append({
                            "rsid": rsid,
                            "chrom": chrom,
                            "pos_grch38": pos,
                            "queried_gene": gene,
                            "p_value": pval,
                            "efo_traits": traits,
                            "reported_trait": rep_trait,
                            "pubmed_id": pmid,
                            "gcst_id": gcst,
                            "locus_id": ur.locus_id,
                            "locus_category": ur.category,
                            "distance_to_uce_bp": dist,
                            "in_uce_core": dist == 0,
                            "in_uce_5kb": dist <= 5000,
                            "grammar_compartment": comp,
                            "matched_word_id": wid,
                            "matched_taxonomy_5tier": t5,
                        })

        if idx % 20 == 0 or idx == len(anchor_genes):
            print(f"  GWAS progress: {idx}/{len(anchor_genes)} genes, total_assocs={total_assocs}, UCE-proximal (<=50kb) hits={len(gwas_hits)}", flush=True)

    df_gw = pd.DataFrame(gwas_hits)
    if len(df_gw) > 0:
        df_gw = df_gw.drop_duplicates(subset=["rsid", "locus_id", "reported_trait", "gcst_id"]).sort_values(["distance_to_uce_bp", "p_value"])
    df_gw.to_csv(OUT_DATA / "gwas_uce_mapped_variants.csv", index=False)
    print(f"\n[GWAS] Unique SNP-trait-UCE pairs within 50 kb: {len(df_gw)}", flush=True)
    if len(df_gw) > 0:
        core_gw = df_gw[df_gw["in_uce_core"] == True]
        kb5_gw = df_gw[df_gw["in_uce_5kb"] == True]
        print(f"  Strictly inside UCE core: {len(core_gw)} ({core_gw['rsid'].nunique()} unique rsIDs)", flush=True)
        print(f"  Within +/-5 kb of UCE: {len(kb5_gw)} ({kb5_gw['rsid'].nunique()} unique rsIDs across {kb5_gw['locus_id'].nunique()} UCEs)", flush=True)
        print(df_gw[["rsid", "chrom", "pos_grch38", "distance_to_uce_bp", "locus_id", "grammar_compartment", "p_value", "reported_trait"]].head(15).to_string(index=False), flush=True)


def run_opentargets_ukb_mapping(df_uce: pd.DataFrame, df_words: pd.DataFrame) -> None:
    print("\n=== Part 3: Open Targets Fine-Mapped Variant & UK Biobank (UKB) Cohort Mapping ===", flush=True)
    try:
        import toolapi_open_targets
        ot = toolapi_open_targets.OpenTargets()
    except Exception as e:
        print(f"  Open Targets API unavailable: {e}", flush=True)
        return

    anchor_genes = [
        "PAX6", "ELP4", "BCL11A", "SOX2", "SOX6", "FOXP2", "ARX", "IRX3", "IRX5", "IRX6",
        "HOXD13", "MEIS1", "MEIS2", "ZEB2", "DACH1", "PBX3", "POU3F2", "AUTS2", "ZFHX3",
        "BTRC", "NFIB", "SOX5", "BCL11B", "SATB2", "FOXP1", "NR2F1", "NR2F2", "SALL1",
        "ZIC1", "OTX2", "EMX2", "EBF1", "TSHZ3", "CNTNAP2", "RBFOX1", "PTPRD", "NPAS3",
    ]
    uce_by_chrom = {c: list(g.itertuples(index=False)) for c, g in df_uce.groupby("chrom")}
    ot_rows: List[dict] = []
    n_ukb_total = 0

    for gene in anchor_genes:
        try:
            diseases = ot.get_top_diseases_for_gene_symbol(
                gene, datasource_ids=["gwas_credible_sets"], max_results=12
            )
        except Exception:
            continue
        for dis in diseases[:8]:
            try:
                vevs = ot.get_variant_evidences_for_gene_and_disease(
                    gene, dis.disease_id, datasource_ids=["gwas_credible_sets"], max_results=30
                )
            except Exception:
                continue
            for v in vevs:
                vid = v.variant_id or ""
                parts = vid.split("_")
                if len(parts) < 4:
                    continue
                c_raw = parts[0]
                try:
                    pos = int(parts[1])
                except Exception:
                    continue
                chrom = c_raw if c_raw.startswith("chr") else f"chr{c_raw}"
                cohort = v.cohort_short_name or ""
                is_ukb = ("ukb" in cohort.lower()) or ("uk biobank" in cohort.lower()) or ("neale" in str(v.study_id or "").lower())
                if is_ukb:
                    n_ukb_total += 1
                for ur in uce_by_chrom.get(chrom, []):
                    ls = int(ur.start_1based)
                    le = int(ur.end_1based)
                    dist = 0 if (ls <= pos <= le) else min(abs(pos - ls), abs(pos - le))
                    if dist <= 50000:
                        comp, wid, t5 = (
                            map_position_to_grammar(chrom, pos, ur, df_words)
                            if dist == 0
                            else ("Cis_5kb_Flank" if dist <= 5000 else "Cis_50kb_Flank", "", "")
                        )
                        pval_str = f"{v.p_value_mantissa}e{v.p_value_exponent}" if v.p_value_mantissa is not None else ""
                        ot_rows.append({
                            "gene": gene,
                            "disease_id": dis.disease_id,
                            "disease_name": dis.disease_name,
                            "variant_id": vid,
                            "rsid": v.variant_rs_id or "",
                            "chrom": chrom,
                            "pos_grch38": pos,
                            "cohort_short_name": cohort,
                            "is_ukb_cohort": is_ukb,
                            "study_id": v.study_id or "",
                            "study_sample_size": v.study_sample_size,
                            "beta": v.beta,
                            "odds_ratio": v.odds_ratio,
                            "p_value_str": pval_str,
                            "score": v.score,
                            "locus_id": ur.locus_id,
                            "distance_to_uce_bp": dist,
                            "in_uce_core": dist == 0,
                            "in_uce_5kb": dist <= 5000,
                            "grammar_compartment": comp,
                            "matched_word_id": wid,
                        })

    df_ot = pd.DataFrame(ot_rows)
    if len(df_ot) > 0:
        df_ot = df_ot.drop_duplicates(subset=["variant_id", "study_id", "disease_id", "locus_id"]).sort_values(["distance_to_uce_bp", "score"], ascending=[True, False])
    df_ot.to_csv(OUT_DATA / "opentargets_ukb_uce_variants.csv", index=False)
    print(f"[Open Targets / UKB] Fine-mapped credible-set hits within 50 kb of UCEs: {len(df_ot)} (UKB-tagged total scanned={n_ukb_total})", flush=True)
    if len(df_ot) > 0:
        ukb_sub = df_ot[df_ot["is_ukb_cohort"] == True]
        core_sub = df_ot[df_ot["in_uce_core"] == True]
        print(f"  UKB-tagged UCE-proximal hits: {len(ukb_sub)} ({ukb_sub['variant_id'].nunique()} unique variants)", flush=True)
        print(f"  Strictly inside UCE core: {len(core_sub)} ({core_sub['variant_id'].nunique()} unique variants)", flush=True)
        print(df_ot[["gene", "variant_id", "rsid", "cohort_short_name", "study_sample_size", "distance_to_uce_bp", "locus_id", "disease_name"]].head(15).to_string(index=False), flush=True)


def main() -> None:
    t0 = time.time()
    df_mem = pd.read_csv(OUT_DATA / "evo2_genomewide_memorization.csv")
    df_words = pd.read_csv(OUT_DATA / "genomewide_grammar_words.csv")
    df_uce = df_mem[df_mem["category"].isin(["UCE_bejerano_nonexonic", "UCE_study2_anchor"])].copy()

    run_clinvar_mapping(df_uce, df_words)
    run_gwas_mapping(df_uce, df_words)
    run_opentargets_ukb_mapping(df_uce, df_words)
    print(f"\n[Phase 3B] Complete in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
