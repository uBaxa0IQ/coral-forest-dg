PDFLATEX ?= pdflatex
SOFFICE ?= soffice

REPORT_DIR := nir/report
RELEASE_DIR := nir/release
REPORT_PDF := $(RELEASE_DIR)/report.pdf
SLIDES_PDF := $(RELEASE_DIR)/slides.pdf
SLIDES_SOURCE := $(firstword $(wildcard nir/slides/slides.pptx nir/slides/review-v3.pptx))
REPORT_SOURCES := $(REPORT_DIR)/report.tex $(REPORT_DIR)/preambula.tex $(REPORT_DIR)/metadata.tex \
	$(REPORT_DIR)/title-page.pdf $(wildcard $(REPORT_DIR)/manuscript/*.tex) \
	$(wildcard $(REPORT_DIR)/generated/*.tex) $(wildcard $(REPORT_DIR)/images/*.pdf)

.PHONY: all report slides
all: report slides

report: $(REPORT_PDF)
slides: $(SLIDES_PDF)

$(REPORT_PDF): $(REPORT_SOURCES)
	mkdir -p $(RELEASE_DIR) $(REPORT_DIR)/build/manuscript
	cd $(REPORT_DIR) && for pass in 1 2 3; do \
		$(PDFLATEX) -no-shell-escape -halt-on-error -interaction=nonstopmode \
			-output-directory=build report.tex > build/make-pass-$$pass.log \
			|| { tail -n 40 build/make-pass-$$pass.log; exit 1; }; \
	done
	cp $(REPORT_DIR)/build/report.pdf $@

# The submitted PDF is the verified PowerPoint export. Regenerate it only if absent.
$(SLIDES_PDF):
	test -n "$(SLIDES_SOURCE)"
	mkdir -p $(RELEASE_DIR) nir/slides/build
	$(SOFFICE) --headless --convert-to pdf --outdir nir/slides/build "$(SLIDES_SOURCE)"
	cp "nir/slides/build/$(notdir $(SLIDES_SOURCE:.pptx=.pdf))" $@
