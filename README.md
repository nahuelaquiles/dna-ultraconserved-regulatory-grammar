# Quantitative Principles, Cryptanalytic Structure, and Multimodal Architecture of Human Ultraconserved Regulatory Grammar Across DNA Foundation Models

**Author:** Nahuel Aquiles Garcia$^{1,2,*}$  
$^{1}$ Independent Researcher, GECORP, Av. Juan Manuel de Rosas 899, San Miguel del Monte, Buenos Aires, Argentina  
$^{2}$ Department of Clinical Biochemistry, Aalborg University Hospital, Aalborg, Denmark  
$^{*}$ For correspondence: `gecorpinfo@gmail.com` | Corresponding author: Nahuel Aquiles Garcia  
**Target Journal:** *Genome Biology* (Research Article & Community lentiMPRA Design Resource)  
**License:** MIT

This repository contains the complete curated data (`58` artifacts, including six independent sensitivity audit tables), a portable self-contained Python pipeline (`17` scripts, zero hardcoded paths), six publication-grade figures (`.png` 300 DPI + `.svg`), a fixed-backbone synthesis-ready pooled lentiMPRA validation library (`6,405` barcoded 230 nt oligos across `427` constructs / `422` unique 170 bp inserts), the *Genome Biology* LaTeX manuscript (`manuscript.tex` / `manuscript.pdf`), the standalone Supplementary Information monograph (`supplementary_information.tex` / `supplementary_information.pdf`), and the pre-submission peer-review & independent reproducibility audit response record.

---

## Overview & Four Falsifiable Quantitative Hypotheses (H1–H4)

I audit an exon-filtered genome-wide cohort of **`N = 459` GRCh38 loci** comprising all **`325` strictly non-exonic Bejerano ultraconserved elements (UCEs)** (`266` intronic, `59` intergenic; `85,956` bp), `12` developmental anchor UCEs and `2` benchmark controls from my prior unpublished 14-locus pilot study (analyzed separately to avoid double-counting, as `4` anchor intervals overlap `6` Bejerano UCEs), `60` RepeatMasker-free neutral controls, and `60` RepeatMasker-stratified retrotransposon controls (`20` LINE-1, `20` LTR/ERVL-MaLR, `20` SINE/Alu). Across this cohort, I triangulate three DNA foundation models—unsupervised bidirectional **Evo 2-7B**, **Google DeepMind AlphaGenome** (`339` primary 1 Mb evaluations across `336` unique alleles, plus `21` multi-shuffle replicates = `360` total scored variants), and four-replicate **Calico Borzoi** (`62` matched perturbations)—against four independent non-AI human and *in vivo* benchmarks (**gnomAD v4** whole genomes [`76,215` genomes], **ClinVar**, **NHGRI-EBI GWAS Catalog** including UK Biobank traits, **VISTA Enhancer Browser**, and `214,064` unique human **lentiMPRA** elements):

1. **Hypothesis 1 (H1) — Autoregressive Memorization & Repeat-Dominance Confounding in Evo 2-7B:**
   - Raw Evo 2-7B knockout penalties are dominated by unconserved high-copy transposable elements (`100%` memorized across LINE-1, LTR/ERVL-MaLR, and SINE/Alu; $\mathrm{AUROC} = 0.1214$ against repeats, and `0.1240` when restricted strictly to genuine dinucleotide-preserving shuffles excluding the deterministic complement fallback, versus `1.0000` for `phyloP100way`) and are statistically decoupled from AlphaGenome ($\rho = -0.038$) and Borzoi ($\rho = +0.176$). Across all `n = 24` matched perturbations, AlphaGenome and Borzoi correlate strongly on chromatin ($\rho = +0.5800, p = 0.0030$) and RNA ($\rho = +0.452, p = 0.0265$), while within UCE words alone (`n = 16`) concordance is modest and non-significant ($\rho = +0.3853, p = 0.141$).
   - Although Evo 2-memorized UCEs (`86/325 = 26.5%`) exhibit higher raw gnomAD v4 SNV density (`184.22` vs.\ `168.18`/kb, $p = 1.95 \times 10^{-3}$), multivariate Poisson-HC3 regression reveals this is fully explained by `2.09×` higher CpG density (`3.77%` vs.\ `1.81%`, $p = 4.48 \times 10^{-8}$) and flanking mutability ($p = 3.55 \times 10^{-7}$; adjusted Poisson-HC3 $p = 0.670$, OLS-HC3 $p = 0.626$), demonstrating that Evo 2 memorization is uncoupled from human purifying selection.

2. **Cryptanalytic Structure, Genome-Wide "Dark Syntax," and Independent Validation:**
   - Calibrated knockouts yield `1,065` non-repeat Bejerano FDR grammar words concentrated in `78/325` UCEs (`76/78` memorized, $\mathrm{OR} = 900.6, p = 3.21 \times 10^{-60}$), of which `67.9%` (`723/1,065`) fall below JASPAR $\ge 500$ (`653` sub-threshold low-affinity `400–499` motifs, `61.3%`; `70` strictly motifless `ZeroJ400` words, `6.6%`).
   - Under full `2,080`-canonical-6-mer BH-FDR (exact binomial tail against 2,000 dinucleotide-preserving shuffles), `TAATTA` is uniquely enriched ($4.83\times$, `11` chroms, $q_{2080} = 0.00447$; valid-dinucleotide subset $q_{2080} = 0.0113$), while `CTTGTC`, `GTCAAA`, `ACCACT`, and `ATTAGA` represent top recurrent nominal candidates ($p_{\mathrm{emp}} \le 0.0025$) prioritized for functional testing. Across `214,064` unique forward human lentiMPRA elements (`WTC11`, `HepG2`, `K562`, 15-test BH-FDR), `CTTGTC` ($q_{15} \le 5.66 \times 10^{-5}$) and `ACCACT` ($q_{15} \le 1.44 \times 10^{-7}$) are negatively associated with reporter activity (surviving stricter enhancer-only quadratic-GC sensitivity across all 3 cell types, $q_{15} \le 0.0258$), `ATTAGA` is negatively associated in HepG2 (enhancer-only $q_{15} = 2.50 \times 10^{-8}$), and `GTCAAA` is positively associated in HepG2/K562 ($q_{15} \le 3.66 \times 10^{-3}$; K562 enhancer-only $q_{15} = 5.55 \times 10^{-3}$; WTC11 baseline nominal $p = 0.045, q_{15} = 0.068$).
   - Locus-clustered gnomAD audits confirm human indel purging inside dark-syntax words (paired within-UCE Wilcoxon $n = 71$: `7.14` vs.\ `13.51` indels/kb, $p = 0.0107$; 10,000-resample cluster bootstrap vs.\ neutral cores $\mathrm{RR} = 0.7547, p = 0.0346$, and common-variant depletion $\mathrm{RR} = 0.4709, p = 2.0 \times 10^{-4}$). Equal-bp null-subtracted mutual information confirms SINE/Alu template excess, whereas detrended 300-permutation FFT testing on adjacent WW dinucleotides shows sequence-level 10.5 bp periodicity is a non-significant trend ($p_{\mathrm{perm}} = 0.0864$) and `0` GWAS core hits match the exact merged union-span Poisson null ($\mu = 1.242, P = 0.289$).

3. **Hypothesis 2 (H2) — $\mathbb{Z}_2$ Duplex Inversion Symmetry, Non-Commutative Order, and 1 bp Helical Phasing:**
   - In 1 bp spacing sweeps (Experiment B, 50-test UCE BH-FDR), *BTRC* `CHIP_HISTONE_max_abs` survives FDR under both the 4-term $[1, \Delta, |\Delta|, \Delta^2]$ null ($F = 13.50, q_{50} = 0.0270, q_{60} = 0.0324$) and 3-term smooth quadratic $[1, \Delta, \Delta^2]$ null ($F = 14.39, q_{50} = 0.0162$), whereas *HOXD13* `DNASE_matched_abs` is specification-sensitive ($q_{50} = 0.0458$ 4-term vs.\ $0.0729$ 3-term) and the 9-point `chr2` neutral sweep is null across all 10 modalities under both nulls ($p_F \ge 0.0877$ 3-term; $p_F \ge 0.1065$ 4-term); *PAX6*, *IRX6*, and sparse Borzoi Panel B ($n = 17$) are non-significant.
   - Across `40` AlphaGenome and `15` matched Borzoi length-preserving ($\Delta L = 0$) perturbations (Experiment C), *PAX6* w310–w330 achieves full two-model $\mathbb{Z}_2$ preservation (`91%` AlphaGenome / `+7%` Borzoi preserved under `Invert_Full_Span` despite `-124%`/`-103%` `Swap_BA` collapse). By contrast, *IRX6* w250–w280 is preserved in AlphaGenome (`+18%/+34%`) but **violated in Borzoi** (`-74%` top ChIP logFC loss), and *HOXD13* w630–w660 behaves as a commutative billboard in AlphaGenome (`-8%/-19%` `Swap_BA`, `-38%/-68%` `Invert_Full`) yet undergoes `+78%` remodeling on `Swap_BA` and `-48%` loss on `Invert_Full` in Borzoi (noting Borzoi Panel C uses per-variant max-magnitude chromatin tracks).

4. **Hypotheses 3 & 4 (H3–H4) — Exploratory SNV Buffering, Multi-Shuffle Desert Ignition, and Context-Dependent Distal Syntax:**
   - In Experiment A (`N = 72` unique loci), all three active UCE classes (`Class I`, `SubJ500`, `ZeroJ400`) show significant 1 Mb `RNA_SEQ` disruption both on the full panel ($q_{15} \le 0.0148$) and under strict sensitivity filtering to genuine dinucleotide-preserving shuffles and `<1 Mb` spatial deduplication ($q_{12} \le 0.0225$), while `ZeroJ400` sits significantly below Class I in local `Max_Chromatin` ($p = 1.61 \times 10^{-3}$) and 3D `CONTACT_MAPS` ($p = 5.28 \times 10^{-5}$).
   - Against 5-replicate dinucleotide-preserving uShuffle ensembles in Simulation S1 (signed net differential gain) and matched 48 bp uShuffle controls in Borzoi Panel D (`n = 6`, squared-logFC energy `max_log_d2`), native *PAX6* ($\Delta_{\mathrm{net,ATAC}} = +2.7545$; Borzoi `912×` `max_log_d2`) and *IRX6* ($\Delta_{\mathrm{net,DNase}} = +1.6155$; Borzoi `198.3×` `max_log_d2`) autonomously ignite desert chromatin, whereas strictly motifless *uc.108* (`ZeroJ400`, $-0.1557/-0.1167$) and *CRY1* repeat (`+0.0612/-0.0062`; Borzoi `1.03×` `max_log_d2`) match nulls.
   - Complete 90-SNV saturation mutagenesis (Simulation S2: `30/30` SNVs across positions 1–10) partially falsifies uniform full-word repeat avalanche—*CRY1* repeat is sharply polarized between pos 1–5 (`1.0326`) and pos 6–10 (`0.1310`, $p = 6.84 \times 10^{-5}$; full 30-SNV median `0.4695` vs.\ *PAX6* `0.3821`, $p = 0.464$)—while showing allele-level extreme-tail buffering in *PAX6* w350 (`2/30 = 6.7%` vs.\ `12/30 = 40.0%` $\ge 0.80\times$ KO, Fisher $p = 4.77 \times 10^{-3}$) that attenuates when clustered by nucleotide position (`2/10` vs.\ `5/10` positions, Fisher $p = 0.350$, ns), framing H3 as a bounded exploratory *in silico* observation across $N = 3$ words.

---

## Repository Structure

```text
dna-ultraconserved-regulatory-grammar/
├── manuscript.tex                              # Genome Biology LaTeX source (solo author; build PDF via `make manuscript`)
├── supplementary_information.tex               # Standalone Supplementary Information LaTeX source
├── supplementary_information.pdf               # Compiled monograph (derivations + Tables S1–S10)
├── references.bib                              # 22 PubMed-verified BibTeX references
├── cover_letter.tex / cover_letter.md / .pdf   # Genome Biology submission cover letter
├── peer_review_and_revision_response.md        # Point-by-point pre-submission & independent audit revision record
├── Makefile                                    # Deterministic offline (`make offline`) & live (`make live`) DAG
├── requirements.txt                            # Python scientific environment dependencies
├── LICENSE                                     # MIT License (Nahuel Aquiles Garcia, 2026)
├── assets/                                     # 6 publication figures (.png 300 DPI + .svg; 12 files)
├── data/                                       # 58 curated CSV/JSON/TSV/FASTA artifacts (4 largest losslessly .gz/.xz)
│   ├── audit_*_sensitivity.csv                 # 6 independent methodological sensitivity audit tables
│   ├── mpra_validation_oligo_library.tsv.gz    # Fixed-backbone 6,405 barcoded 230 nt oligos (lossless gzip)
│   ├── mpra_validation_oligo_library.fasta.gz  # FASTA format for Twist/Agilent synthesis (lossless gzip)
│   └── ...
└── scripts/                                    # 17 portable, self-contained Python pipeline scripts
    ├── _dna_utils.py                           # Relative path resolver, canonical k-mers, pure-Python ushuffle_k2
    ├── 01_build_uce_cohort.py
    ├── 02_annotate_regulatory_atlas.py
    ├── 03_evo2_memorization_and_ko.py
    ├── 03b_cryptanalytic_period_finding.py
    ├── 04_gnomad_selection_validation.py
    ├── 05_clinvar_gwas_mapping.py
    ├── 06_wetlab_mpra_benchmark.py
    ├── 06b_alphagenome_cross_validation.py
    ├── 07_alphagenome_grammar_suite.py
    ├── 07b_borzoi_cross_validation.py
    ├── 08_design_mpra_library.py
    ├── 09_generate_publication_figures.py
    ├── 10a_alphagenome_revision_completions.py
    ├── 10b_borzoi_revision_completions.py
    ├── 10c_compile_peer_review_audits.py
    └── 11_independent_sensitivity_audits.py
```

---

## Reproducing Figures, Audits, and Manuscripts Offline

All 58 curated data artifacts (`data/*`) are archived in this repository (with the four largest text tables stored losslessly as `.gz`/`.xz` archives), and all 17 scripts resolve paths dynamically relative to the repository root (`scripts/_dna_utils.py`). Every offline audit, sensitivity test, fixed-backbone oligo library, figure, and PDF can be rebuilt cleanly without external API keys:

```bash
pip install -r requirements.txt
make offline
```

To re-execute upstream live foundation-model and genomic API stages (`01` through `07b`, `10a`, `10b`), configure credentials for Evo 2 (`EVO2_API_URL`), Google DeepMind AlphaGenome (`ALPHAGENOME_API_KEY`), and Calico Borzoi endpoints, then invoke individual Makefile targets (e.g., `make gnomad`, `make alphagenome`, `make borzoi`, `make revision_audits`, or `make live`).

---

## Data, Scope, and Community Resource Notes

- **gnomAD v4 and UK Biobank Provenance:** Non-coding human population variation is drawn from **gnomAD v4 whole genomes** (`76,215` genomes; note that while gnomAD v4 *exomes* incorporate UK Biobank exomes, the gnomAD v4 non-coding *genome* callset contains no UK Biobank samples). UK Biobank evidence enters strictly through **NHGRI-EBI GWAS Catalog** UK Biobank traits (e.g., `rs71149745` UKB field 30770 IGF-1); individual-level UK Biobank RAP genotypes require controlled-access approval and were not queried directly.
- **AlphaGenome Scope:** AlphaGenome scores serve strictly as mechanistic molecular readouts (ATAC, DNase, ChIP, RNA-seq, 3D contact maps) and never as clinical pathogenicity classifiers.
- **Fixed-Backbone Synthesis-Ready lentiMPRA Library:** `data/mpra_validation_oligo_library.tsv` and `.fasta` contain `6,405` synthesis-ready 230 nt oligos (`427` constructs, `422` unique 170 bp inserts $\times$ `15` Hamming $\ge 3$ 15 bp barcodes, 15 bp flanking adapters; `100.0%` [`427/427`] *SbfI*-free and Gibson-compatible; `91.80%` [`392/427`] 6-enzyme-free; `75.88%` [`324/427`] free of $\ge 7$ bp homopolymers; mean GC `0.3800`). All 90 Module 5 SNVs sit on fixed 170 bp word-centered backbones paired with matched `WT_FixedBackbone` controls (`93` Module 5 constructs; verified exact Hamming distance = 1 across `90/90` SNVs), scoped for pooled cloning into the standard lentiMPRA backbone (`Gordon et al., Nat Protoc 2020`).
