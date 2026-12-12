# Cover Letter — *Genome Biology* Submission

**Date:** December 12, 2026  
**To:** The Editors, *Genome Biology*  
**From:** **Nahuel Aquiles Garcia**$^{1,2,*}$  
$^{1}$ Independent Researcher, GECORP, Av. Juan Manuel de Rosas 899, San Miguel del Monte, Buenos Aires, Argentina  
$^{2}$ Department of Clinical Biochemistry, Aalborg University Hospital, Aalborg, Denmark  
$^{*}$ For correspondence: `gecorpinfo@gmail.com` | Corresponding author: Nahuel Aquiles Garcia  
**Article Type:** Research Article (with Community Experimental Design Resource)  
**Title:** *Quantitative Principles, Cryptanalytic Structure, and Multimodal Architecture of Human Ultraconserved Regulatory Grammar Across DNA Foundation Models*

---

Dear Editors of *Genome Biology*,

I am pleased to submit my solo-author Research Article, *"Quantitative Principles, Cryptanalytic Structure, and Multimodal Architecture of Human Ultraconserved Regulatory Grammar Across DNA Foundation Models,"* for consideration in *Genome Biology*.

### Scientific Rationale and Fit for *Genome Biology*

Billion-parameter DNA foundation models—spanning unsupervised autoregressive sequence models (Evo 2) and long-context supervised sequence-to-function architectures (Google DeepMind AlphaGenome and Calico Borzoi)—are rapidly transforming how researchers interpret non-coding regulatory DNA. Yet a fundamental benchmark question remains unresolved: **when an unaligned autoregressive DNA language model flags a non-coding locus as "important," is it reading true human regulatory grammar, or is it recalling high-copy genomic repeats and multi-species training templates?**

Human ultraconserved elements (UCEs)—segments $\ge 200$ bp that remain 100% identical across human, mouse, and rat—provide an ideal natural stress test for this question. In this study, I construct an exon-audited genome-wide cohort of **459 GRCh38 loci**—comprising all **325 strictly non-exonic Bejerano UCEs** (85,956 bp), 12 developmental anchor UCEs and 2 benchmark controls from my prior unpublished 14-locus pilot study (analyzed separately to avoid double-counting), 60 RepeatMasker-free neutral controls, and 60 RepeatMasker-stratified retrotransposon controls—and triangulate three DNA foundation models (**Evo 2-7B**, **AlphaGenome** across 360 scored 1 Mb variants, and four-replicate **Borzoi** across 62 matched variants) against four independent non-AI human and *in vivo* benchmarks (**gnomAD v4** whole genomes, **ClinVar**, **NHGRI-EBI GWAS Catalog** including UK Biobank traits, **VISTA Enhancer Browser**, and 214,064 unique human **lentiMPRA** elements).

This study aligns directly with *Genome Biology*'s mission at the intersection of computational genomics, non-coding regulatory biology, foundation-model benchmarking, and open community resources:

1. **Quantitative Audit and Resolution of Autoregressive Memorization Confounding (H1):** Raw Evo 2-7B knockout penalties are strongly inverted below chance by unconserved transposable elements (`100%` memorized across LINE-1, LTR/ERVL-MaLR, and SINE/Alu; AUROC = `0.1214` against repeats, and `0.1240` on genuine dinucleotide-preserving shuffles alone, versus `1.0000` for `phyloP100way`) and statistically decoupled from AlphaGenome ($\rho = -0.038$) and Borzoi ($\rho = +0.176$). Crucially, while Evo 2-memorized UCEs (`86/325`) harbor higher raw gnomAD SNV density (`184.22` vs. `168.18`/kb, $p = 1.95 \times 10^{-3}$), multivariate Poisson-HC3 regression reveals this is entirely explained by `2.09×` higher CpG density and local flanking mutability ($p = 0.670$), demonstrating that autoregressive memorization is uncoupled from human purifying selection.
2. **Stratified Catalog and Multi-Modal Validation of Ultraconserved "Dark Syntax":** Calibrated knockouts identify `1,065` non-repeat Bejerano grammar words concentrated in `78/325` UCEs (`76/78` memorized, $\mathrm{OR} = 900.6$), of which `67.9%` (`723/1,065`) lack standard JASPAR $\ge 500$ hits (`61.3%` sub-threshold low-affinity motifs; `6.6%` strictly motifless `ZeroJ400`). Under full 2,080-canonical-6-mer BH-FDR, `TAATTA` is uniquely enriched ($q_{2080} = 0.00447$; valid-dinucleotide subset $q_{2080} = 0.0113$); among five prioritized candidate dark 6-mers tested across `214,064` human lentiMPRA elements (15-test BH-FDR), `CTTGTC` ($q_{15} \le 5.66 \times 10^{-5}$) and `ACCACT` ($q_{15} \le 1.44 \times 10^{-7}$) show robust negative reporter-activity associations (surviving enhancer-only quadratic-GC sensitivity across all three cell types, $q_{15} \le 0.0258$), while `GTCAAA` shows positive activity association in HepG2 and K562 ($q_{15} \le 3.66 \times 10^{-3}$; K562 enhancer-only $q_{15} = 5.55 \times 10^{-3}$). Locus-clustered gnomAD audits confirm human indel purging inside dark-syntax words (paired within-UCE Wilcoxon $p = 0.0107$; cluster-bootstrap $\mathrm{RR} = 0.755, p = 0.0346$ vs. neutral cores), and 1 Mb AlphaGenome knockouts confirm long-range `RNA_SEQ` disruption across all three active UCE classes even after filtering to genuine dinucleotide shuffles and spatially deduplicating within 1 Mb ($q_{12} \le 0.0225$).
3. **Cross-Model Mapping of Enhancer Syntax, Mutational Buffering, and Honest Falsifications (H2–H4):** Rather than asserting universal laws from small *in silico* panels, I explicitly document both agreements and falsifications across AlphaGenome and Borzoi—including full two-model $\mathbb{Z}_2$ duplex-inversion preservation with non-commutative `Swap_BA` collapse at *PAX6* w310–w330 alongside Borzoi's `-74%` inversion violation at *IRX6* and `+78%` remodeling at *HOXD13*; 5-replicate multi-shuffle desert transplantation confirming autonomous ignition in *PAX6* and *IRX6* but non-autonomy in strictly motifless *uc.108* (`ZeroJ400`) and *CRY1* repeat; and exploratory 90-SNV saturation mutagenesis showing allele-level extreme-tail buffering in *PAX6* w350 vs. polarized *CRY1* repeat ($\ge 0.80\times$ KO: `6.7%` vs. `40.0%`, Fisher $p = 4.77 \times 10^{-3}$) alongside non-significant full-word median ($p = 0.464$) and position-clustered (`2/10` vs. `5/10`, Fisher $p = 0.350$) comparisons.
4. **Open Community Resource (6,405-Oligo Fixed-Backbone lentiMPRA Library & Complete Reproducibility):** To enable direct wet-lab adjudication of every local cis-regulatory hypothesis and inter-model disagreement, I provide a synthesis-ready fixed-backbone 230 nt pooled lentiMPRA library (`427` constructs, `422` unique 170 bp inserts $\times$ `15` Hamming $\ge 3$ barcodes = `6,405` oligos; `100.0%` *SbfI*-free and Gibson-compatible; exact Hamming distance = 1 across all 90 Module 5 SNVs against matched fixed-backbone WT tiles), together with a standalone Supplementary Information monograph (Tables S1–S10) and a portable, MIT-licensed GitHub repository containing all `17` scripts, `58` curated data artifacts, and GNU `Makefile` offline/live rebuild targets.

### Declarations & Pre-Submission Audit

This manuscript has not been published elsewhere and is not under consideration by any other journal. Prior to submission, I subjected the complete manuscript, mathematical derivations, codebase, and statistical tests to two rounds of pre-submission peer-review and independent computational reproducibility auditing (detailed in the accompanying point-by-point revision record and Supplementary Table S10). All code, curated data tables, vector/raster figures, and synthesis-ready oligo files are openly archived at:  
`https://github.com/nahuelaquiles/dna-ultraconserved-regulatory-grammar`

### Article Processing Charge (APC) Waiver Request

I am an independent researcher based in Argentina. I have no research budget for this work and do not have the means to cover the article processing charge (APC). If the manuscript is accepted, I respectfully ask the journal’s business office to consider a full waiver so that the article can be published without an APC. I would be grateful for your consideration.

Thank you very much for your time and consideration of this manuscript.

Sincerely,

**Nahuel Aquiles Garcia**$^{1,2,*}$  
$^{1}$ Independent Researcher, GECORP, Av. Juan Manuel de Rosas 899, San Miguel del Monte, Buenos Aires, Argentina  
$^{2}$ Department of Clinical Biochemistry, Aalborg University Hospital, Aalborg, Denmark  
$^{*}$ For correspondence: `gecorpinfo@gmail.com` | Corresponding author: Nahuel Aquiles Garcia
