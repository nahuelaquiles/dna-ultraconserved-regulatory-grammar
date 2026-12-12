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

Human ultraconserved elements (UCEs)—segments $\ge 200$ bp that remain 100% identical across human, mouse, and rat—provide an ideal natural stress test for this question. In this study, I construct an exon-audited genome-wide cohort of **459 GRCh38 loci**—comprising all **325 strictly non-exonic Bejerano UCEs** (85,956 bp), 12 developmental anchor UCEs and 2 benchmark controls from my prior unpublished 14-locus pilot study (analyzed separately to avoid double-counting), 60 RepeatMasker-free neutral controls, and 60 RepeatMasker-stratified retrotransposon controls—and triangulate three DNA foundation models (**Evo 2-7B**, **AlphaGenome** across 360 scored 1 Mb variants, and four-replicate **Borzoi** across 62 matched variants) against four independent non-AI human and *in vivo* benchmarks (UK Biobank-integrated **gnomAD v4**, **ClinVar**, **NHGRI-EBI GWAS Catalog**, **VISTA Enhancer Browser**, and 214,064 unique human **lentiMPRA** elements).

This study aligns directly with *Genome Biology*'s mission at the intersection of computational genomics, non-coding regulatory biology, foundation-model benchmarking, and open community resources:

1. **Quantitative Audit and Resolution of Autoregressive Memorization Confounding (H1):** Raw Evo 2-7B knockout penalties are strongly inverted below chance by unconserved transposable elements (`100%` memorized across LINE-1, LTR/ERVL-MaLR, and SINE/Alu; AUROC = `0.1214` against repeats versus `1.0000` for `phyloP100way`) and statistically decoupled from AlphaGenome ($\rho = -0.038$) and Borzoi ($\rho = +0.176$). Crucially, while Evo 2-memorized UCEs (`86/325`) harbor higher raw gnomAD SNV density (`184.22` vs. `168.18`/kb, $p = 1.95 \times 10^{-3}$), multivariate Poisson-HC3 regression reveals this is entirely explained by `2.09×` higher CpG density and local flanking mutability ($p = 0.670$), demonstrating that autoregressive memorization is uncoupled from human purifying selection.
2. **Stratified Catalog and Multi-Modal Validation of Ultraconserved "Dark Syntax":** Dinucleotide-preserving uShuffle calibration identifies `1,065` non-repeat Bejerano grammar words concentrated in `78/325` UCEs (`76/78` memorized, $\mathrm{OR} = 900.6$), of which `67.9%` (`723/1,065`) lack standard JASPAR $\ge 500$ hits (`61.3%` sub-threshold low-affinity motifs; `6.6%` strictly motifless `ZeroJ400`). Five cross-chromosome dark 6-mers survive empirical BH-FDR $< 0.05$; GC-controlled human lentiMPRA regression with 15-test BH-FDR validates `CTTGTC` as a pan-cell-type silencer ($q_{15} \le 5.66 \times 10^{-5}$), `ACCACT` as a WTC11/HepG2 silencer ($q_{15} \le 1.44 \times 10^{-7}$), and `GTCAAA` as a HepG2/K562 activator ($q_{15} \le 6.66 \times 10^{-5}$). Locus-clustered gnomAD audits confirm human indel purging inside dark-syntax words (paired within-UCE Wilcoxon $p = 0.0107$; cluster-bootstrap $\mathrm{RR} = 0.755, p = 0.0346$ vs. neutral cores), and 1 Mb AlphaGenome knockouts under two-sided 15-test BH-FDR show `ZeroJ400` matches canonical Class I words in long-range `RNA_SEQ` impact (`2.65×`, $q_{15} = 0.0055$; head-to-head $p = 0.363$) while exhibiting significantly weaker local chromatin (`Max_Chromatin` $p = 1.61 \times 10^{-3}$) and 3D contact disruption ($p = 5.28 \times 10^{-5}$).
3. **Cross-Model Mapping of Enhancer Syntax, Mutational Buffering, and Honest Falsifications (H2–H4):** Rather than asserting universal laws from small *in silico* panels, I explicitly document both agreements and falsifications across AlphaGenome and Borzoi—including full two-model $\mathbb{Z}_2$ duplex-inversion preservation with non-commutative `Swap_BA` collapse at *PAX6* w310–w330 alongside Borzoi's `-74%` inversion violation at *IRX6* and `+78%` remodeling at *HOXD13*; 5-replicate multi-shuffle desert transplantation confirming autonomous ignition in *PAX6* and *IRX6* but non-autonomy in strictly motifless *uc.108* (`ZeroJ400`) and *CRY1* repeat; and complete 90-SNV saturation mutagenesis proving that while *CRY1* repeat is sharply polarized rather than uniformly avalanche-prone (median $p = 0.464$), *PAX6* w350 retains `6.0×` fewer extreme-tail single-base failures ($\ge 0.80\times$ KO: `6.7%` vs. `40.0%`, Fisher $p = 4.77 \times 10^{-3}$).
4. **Open Community Resource (6,360-Oligo lentiMPRA Library & Complete Reproducibility):** To enable direct wet-lab adjudication of every local cis-regulatory hypothesis and inter-model disagreement, I provide an upgraded synthesis-ready 230 nt pooled lentiMPRA library (`424` constructs $\times$ `15` Hamming $\ge 3$ barcodes = `6,360` oligos; `100.0%` *SbfI*-free and Gibson-compatible), together with a standalone Supplementary Information monograph containing step-by-step accessible mathematical derivations and a public, MIT-licensed GitHub repository containing all 15 scripts, 52 curated data artifacts, and GNU `Makefile` rebuild targets.

### Declarations & Pre-Submission Audit

This manuscript has not been published elsewhere and is not under consideration by any other journal. Prior to submission, I subjected the complete manuscript, mathematical framework, statistical tests, and *in silico* perturbation panels to an intensive automated multi-agent peer review and executed every recommended statistical audit and *in silico* completion (detailed in the accompanying point-by-point revision record). All code, curated data tables, vector/raster figures, and synthesis-ready oligo files are openly archived at:  
`https://github.com/nahuelaquiles/dna-ultraconserved-regulatory-grammar`

### Article Processing Charge (APC) Waiver Request

I am an independent researcher based in Argentina. I have no research budget for this work and do not have the means to cover the article processing charge (APC). If the manuscript is accepted, I respectfully ask the journal’s business office to consider a full waiver so that the article can be published without an APC. I would be grateful for your consideration.

Thank you very much for your time and consideration of this manuscript.

Sincerely,

**Nahuel Aquiles Garcia**$^{1,2,*}$  
$^{1}$ Independent Researcher, GECORP, Av. Juan Manuel de Rosas 899, San Miguel del Monte, Buenos Aires, Argentina  
$^{2}$ Department of Clinical Biochemistry, Aalborg University Hospital, Aalborg, Denmark  
$^{*}$ For correspondence: `gecorpinfo@gmail.com` | Corresponding author: Nahuel Aquiles Garcia
