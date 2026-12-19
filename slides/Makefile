.PHONY: all
all: slides.pdf

slides.pdf: slides.tex talk.tex figures/srr_sign_pairs.pdf figures/sum_difference.pdf \
	figures/asrr_rotation.pdf figures/rotation_choices.pdf
	tectonic slides.tex

ifneq ($(wildcard notes.tex),)
all: notes.pdf

notes.pdf: notes.tex slides.pdf
	tectonic notes.tex
endif

figures/%.pdf: figures/%.svg
	inkscape "$<" --export-filename="$@"
