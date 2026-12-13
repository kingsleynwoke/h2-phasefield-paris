# Elsevier `elsarticle` Manuscript (*Engineering Fracture Mechanics*)

## Contents
- `main.tex` / `main.pdf` — Published-style single-column *Engineering Fracture Mechanics* layout (`\documentclass[final,3p,times]{elsarticle}`, 22 pages, 0 errors, 0 Overfull `\hbox`), featuring ScienceDirect-style running headers, categorized Nomenclature, vector TikZ chemo-mechanical & C(T) BVP schematic (Fig. 1), formal ruled `Algorithm 1` + pastel TikZ workflow flowchart (Fig. 2), graded ASTM E647 C(T) mesh visualization (Fig. 3), all validated result figures (Figs. 4–9), Tables 1–3, and Appendix A derivations.
- `main_preprint.tex` / `main_preprint.pdf` — Single-column 12pt Elsevier Editorial Manager review preprint (`\documentclass[preprint,12pt,times]{elsarticle}`, 28 pages) including Page-1 Research Highlights.
- `references.bib` — 55 verified BibTeX references covering NIST experimental campaigns (Slifka et al., 2012, 2018; Drexler et al., 2014, 2017), ASME B31.12 / Code Case 2938, ASTM E647, and foundational phase-field / hydrogen-embrittlement literature.
- `figures/` — 8 locked 600 DPI vector PDFs (`fig_ct_mesh.pdf`, `fig1_convergence.pdf`, `fig2_multifield_regimes.pdf`, `fig3_X52_validation.pdf`, `fig3_X70_validation.pdf`, `fig4_regime_map.pdf`, `fig5_hede_help.pdf`, `fig6_modified_paris.pdf`).
- `h2_phasefield_paris_overleaf.zip` — Self-contained Overleaf upload bundle (`main.tex`, `main_preprint.tex`, `references.bib`, and `figures/*.pdf`).

## How to Compile (Overleaf or Local TeX Live)
Upload `h2_phasefield_paris_overleaf.zip` directly to Overleaf (compiler: `pdfLaTeX`), or compile locally:
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
