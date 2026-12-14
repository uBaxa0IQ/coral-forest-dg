PDFLATEX ?= pdflatex
SOFFICE ?= soffice

REPORT_INPUTS := report/report.tex report/preambula.tex report/metadata.tex \
    report/title-page.pdf $(wildcard report/manuscript/*.tex) \
    $(wildcard report/generated/*.tex) $(wildcard report/images/*.pdf)
SLIDES_INPUT := $(firstword $(wildcard slides/slides.pptx slides/review-v3.pptx))

.PHONY: all
all: release/report.pdf release/slides.pdf

release/report.pdf: $(REPORT_INPUTS)
	mkdir -p release report/build/manuscript
	cd report && for pass in 1 2 3; do \
		$(PDFLATEX) -no-shell-escape -halt-on-error -interaction=nonstopmode \
			-output-directory=build report.tex > build/pass-$$pass.log \
			|| { tail -n 40 build/pass-$$pass.log; exit 1; }; \
	done
	gs -q -dBATCH -dNOPAUSE -sDEVICE=pdfwrite -dCompatibilityLevel=1.4 \
		-dEmbedAllFonts=true -dSubsetFonts=true -dDetectDuplicateImages=true \
		-dAutoFilterColorImages=false -dColorImageFilter=/FlateEncode \
		-dAutoFilterGrayImages=false -dGrayImageFilter=/FlateEncode \
		-sOutputFile=report/build/optimized.pdf report/build/report.pdf
	cp report/build/optimized.pdf $@

release/slides.pdf: $(SLIDES_INPUT)
	test -n "$(SLIDES_INPUT)"
	mkdir -p release
	$(SOFFICE) -env:UserInstallation="file://$(CURDIR)/slides/build/profile" \
		--headless --convert-to pdf --outdir release "$(SLIDES_INPUT)"
	if [ "$(basename $(notdir $(SLIDES_INPUT)))" != slides ]; then \
		mv "release/$(notdir $(SLIDES_INPUT:.pptx=.pdf))" "$@"; \
	fi
	test -s "$@"
