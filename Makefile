# Reproducible Pipeline Makefile
# Quantitative Principles, Cryptanalytic Structure, and Multimodal Architecture of
# Human Ultraconserved Regulatory Grammar Across DNA Foundation Models
# Author: Nahuel Aquiles Garcia (Independent Researcher)
# Run from: dna_grammar_manuscript/

PYTHON ?= python3
LATEX  ?= pdflatex
BIBTEX ?= bibtex

DATA_DIR   := data
SCRIPT_DIR := scripts
ASSET_DIR  := assets

FIGURES := \
	$(ASSET_DIR)/fig1_theorem1_memorization_and_concordance.png \
	$(ASSET_DIR)/fig2_cryptanalysis_dark_syntax_mpra.png \
	$(ASSET_DIR)/fig3_human_population_clinical_vista.png \
	$(ASSET_DIR)/fig4_alphagenome_multimodal_dark_syntax.png \
	$(ASSET_DIR)/fig5_helical_phase_and_z2_symmetry.png \
	$(ASSET_DIR)/fig6_simulations_and_mpra_library.png

.PHONY: all offline live unpack_data cohort atlas evo2 cryptanalysis gnomad clinical mpra_bench \
        alphagenome borzoi revision_audits sensitivity_audits mpra_design figures \
        manuscript supplementary cover_letter clean

all: offline

offline: unpack_data revision_audits_offline sensitivity_audits mpra_design figures manuscript supplementary cover_letter

live: cohort atlas evo2 cryptanalysis gnomad clinical mpra_bench alphagenome borzoi revision_audits sensitivity_audits mpra_design figures manuscript supplementary cover_letter

unpack_data:
	@for f in $(DATA_DIR)/cohort_loci_with_flanks.json $(DATA_DIR)/mpra_validation_oligo_library.tsv $(DATA_DIR)/mpra_validation_oligo_library.fasta; do \
		if [ ! -f "$$f" ] && [ -f "$$f.gz" ]; then gunzip -kf "$$f.gz"; fi; \
	done
	@if [ ! -f "$(DATA_DIR)/genomewide_all_windows.csv.gz" ] && [ -f "$(DATA_DIR)/genomewide_all_windows.csv.xz" ]; then \
		xz -dc "$(DATA_DIR)/genomewide_all_windows.csv.xz" | gzip -c > "$(DATA_DIR)/genomewide_all_windows.csv.gz"; \
	fi

cohort: $(DATA_DIR)/cohort_459_loci.csv
$(DATA_DIR)/cohort_459_loci.csv: $(SCRIPT_DIR)/01_build_uce_cohort.py
	$(PYTHON) -u $<

atlas: $(DATA_DIR)/regulatory_atlas_459_loci.csv
$(DATA_DIR)/regulatory_atlas_459_loci.csv: $(SCRIPT_DIR)/02_annotate_regulatory_atlas.py $(DATA_DIR)/cohort_459_loci.csv
	$(PYTHON) -u $<

evo2: $(DATA_DIR)/evo2_genomewide_memorization.csv $(DATA_DIR)/genomewide_grammar_words.csv
$(DATA_DIR)/evo2_genomewide_memorization.csv $(DATA_DIR)/genomewide_grammar_words.csv: $(SCRIPT_DIR)/03_evo2_memorization_and_ko.py $(DATA_DIR)/regulatory_atlas_459_loci.csv
	$(PYTHON) -u $<

cryptanalysis: $(DATA_DIR)/cryptanalytic_forensics_summary.csv $(DATA_DIR)/dark_syntax_recurrent_kmers.csv
$(DATA_DIR)/cryptanalytic_forensics_summary.csv $(DATA_DIR)/dark_syntax_recurrent_kmers.csv: $(SCRIPT_DIR)/03b_cryptanalytic_period_finding.py $(DATA_DIR)/genomewide_grammar_words.csv
	$(PYTHON) -u $<

gnomad: $(DATA_DIR)/gnomad_selection_statistical_tests.csv
$(DATA_DIR)/gnomad_selection_statistical_tests.csv: $(SCRIPT_DIR)/04_gnomad_selection_validation.py $(DATA_DIR)/genomewide_grammar_words.csv
	$(PYTHON) -u $<

clinical: $(DATA_DIR)/clinvar_uce_mapped_variants.csv $(DATA_DIR)/gwas_uce_mapped_variants.csv
$(DATA_DIR)/clinvar_uce_mapped_variants.csv $(DATA_DIR)/gwas_uce_mapped_variants.csv: $(SCRIPT_DIR)/05_clinvar_gwas_mapping.py $(DATA_DIR)/genomewide_grammar_words.csv
	$(PYTHON) -u $<

mpra_bench: $(DATA_DIR)/vista_invivo_benchmark_summary.csv $(DATA_DIR)/lentimpra_dark_kmer_gc_controlled.csv
$(DATA_DIR)/vista_invivo_benchmark_summary.csv $(DATA_DIR)/lentimpra_dark_kmer_gc_controlled.csv: $(SCRIPT_DIR)/06_wetlab_mpra_benchmark.py $(DATA_DIR)/dark_syntax_recurrent_kmers.csv
	$(PYTHON) -u $<

alphagenome: $(DATA_DIR)/alphagenome_expA_dark_syntax_validation.csv $(DATA_DIR)/alphagenome_expB_harmonic_f_tests.csv $(DATA_DIR)/alphagenome_expC_epistasis_summary.csv $(DATA_DIR)/alphagenome_expD_S1_transplantation.csv $(DATA_DIR)/alphagenome_expD_S2_ecc_summary.csv
$(DATA_DIR)/alphagenome_expA_dark_syntax_validation.csv $(DATA_DIR)/alphagenome_expB_harmonic_f_tests.csv $(DATA_DIR)/alphagenome_expC_epistasis_summary.csv $(DATA_DIR)/alphagenome_expD_S1_transplantation.csv $(DATA_DIR)/alphagenome_expD_S2_ecc_summary.csv: $(SCRIPT_DIR)/07_alphagenome_grammar_suite.py $(DATA_DIR)/genomewide_grammar_words.csv
	$(PYTHON) -u $<

borzoi: $(DATA_DIR)/borzoi_panelA_three_model_concordance.csv $(DATA_DIR)/borzoi_panelB_helical_crossval.csv $(DATA_DIR)/borzoi_panelC_z2_symmetry_crossval.csv $(DATA_DIR)/borzoi_panelD_transplantation_crossval.csv
$(DATA_DIR)/borzoi_panelA_three_model_concordance.csv $(DATA_DIR)/borzoi_panelB_helical_crossval.csv $(DATA_DIR)/borzoi_panelC_z2_symmetry_crossval.csv $(DATA_DIR)/borzoi_panelD_transplantation_crossval.csv: $(SCRIPT_DIR)/07b_borzoi_cross_validation.py $(DATA_DIR)/alphagenome_expA_dark_syntax_validation.csv
	$(PYTHON) -u $<

revision_audits: $(DATA_DIR)/alphagenome_expD_S1_multishuffle_summary.csv $(DATA_DIR)/peer_review_expA_fdr_audit.csv $(DATA_DIR)/peer_review_expB_fdr_audit.csv
$(DATA_DIR)/alphagenome_expD_S1_multishuffle_summary.csv: $(SCRIPT_DIR)/10a_alphagenome_revision_completions.py $(DATA_DIR)/alphagenome_expD_S2_ecc_summary.csv
	$(PYTHON) -u $<

$(DATA_DIR)/borzoi_panelC_z2_symmetry_crossval.csv $(DATA_DIR)/borzoi_panelD_transplantation_crossval.csv: $(SCRIPT_DIR)/10b_borzoi_revision_completions.py
	$(PYTHON) -u $<

revision_audits_offline: $(DATA_DIR)/peer_review_expA_fdr_audit.csv $(DATA_DIR)/peer_review_expB_fdr_audit.csv
$(DATA_DIR)/peer_review_expA_fdr_audit.csv $(DATA_DIR)/peer_review_expB_fdr_audit.csv: $(SCRIPT_DIR)/10c_compile_peer_review_audits.py $(DATA_DIR)/alphagenome_expD_S1_multishuffle_summary.csv
	$(PYTHON) -u $<

sensitivity_audits: $(DATA_DIR)/audit_dinucleotide_sensitivity.csv $(DATA_DIR)/audit_expA_sensitivity.csv $(DATA_DIR)/audit_6mer_full2080_fdr.csv $(DATA_DIR)/audit_lentimpra_sensitivity.csv $(DATA_DIR)/audit_expB_harmonic_specification.csv $(DATA_DIR)/audit_h3_position_clustered.csv
$(DATA_DIR)/audit_dinucleotide_sensitivity.csv $(DATA_DIR)/audit_expA_sensitivity.csv $(DATA_DIR)/audit_6mer_full2080_fdr.csv $(DATA_DIR)/audit_lentimpra_sensitivity.csv $(DATA_DIR)/audit_expB_harmonic_specification.csv $(DATA_DIR)/audit_h3_position_clustered.csv: $(SCRIPT_DIR)/11_independent_sensitivity_audits.py $(DATA_DIR)/genomewide_grammar_words.csv
	$(PYTHON) -u $<

mpra_design: $(DATA_DIR)/mpra_library_summary.csv $(DATA_DIR)/mpra_validation_oligo_library.tsv $(DATA_DIR)/mpra_validation_oligo_library.fasta
$(DATA_DIR)/mpra_library_summary.csv $(DATA_DIR)/mpra_validation_oligo_library.tsv $(DATA_DIR)/mpra_validation_oligo_library.fasta: $(SCRIPT_DIR)/08_design_mpra_library.py $(DATA_DIR)/alphagenome_expD_S2_ecc_summary.csv
	$(PYTHON) -u $<

figures: $(FIGURES)
$(FIGURES): $(SCRIPT_DIR)/09_generate_publication_figures.py $(DATA_DIR)/mpra_library_summary.csv $(DATA_DIR)/peer_review_expA_fdr_audit.csv $(DATA_DIR)/peer_review_expB_fdr_audit.csv
	$(PYTHON) -u $<

manuscript: manuscript.pdf
manuscript.pdf: manuscript.tex references.bib $(FIGURES)
	$(LATEX) -interaction=nonstopmode manuscript.tex
	$(BIBTEX) manuscript
	$(LATEX) -interaction=nonstopmode manuscript.tex
	$(LATEX) -interaction=nonstopmode manuscript.tex

supplementary: supplementary_information.pdf
supplementary_information.pdf: supplementary_information.tex
	$(LATEX) -interaction=nonstopmode supplementary_information.tex
	$(LATEX) -interaction=nonstopmode supplementary_information.tex

cover_letter: cover_letter.pdf
cover_letter.pdf: cover_letter.tex
	$(LATEX) -interaction=nonstopmode cover_letter.tex
	$(LATEX) -interaction=nonstopmode cover_letter.tex

clean:
	rm -f manuscript.aux manuscript.bbl manuscript.blg manuscript.log manuscript.out manuscript.toc manuscript.fls manuscript.fdb_latexmk \
	      supplementary_information.aux supplementary_information.log supplementary_information.out supplementary_information.toc supplementary_information.fls supplementary_information.fdb_latexmk \
	      cover_letter.aux cover_letter.log cover_letter.out cover_letter.fls cover_letter.fdb_latexmk
