# Elsevier `elsarticle` Manuscript (`Engineering Fracture Mechanics`)

## Contents
- `main.tex` — Complete submission-ready Elsevier `elsarticle` LaTeX manuscript containing all locked equations, material parameters (Table 1), HEDE/HELP ablation results (Table 2), 36-inch API 5L X52 RUL vs. ASME Code Case 2938 comparison (Table 3), and figure captions (Figs. 1–6).
- `references.bib` — Verified BibTeX bibliography covering NIST experimental studies (Slifka et al., 2012, 2018; Drexler et al., 2014, 2017), ASME B31.12 / Code Case 2938 (San Marchi et al., 2019), ASTM E647, and foundational phase-field / hydrogen-embrittlement literature.

## How to Compile (Overleaf or Local TeX Live)
1. Copy the 7 locked vector PDFs from Google Drive (`/content/drive/MyDrive/h2_phasefield_paris_outputs/figures/`) into `manuscript/figures/`:
   - `fig1_convergence.pdf`
   - `fig2_multifield_regimes.pdf`
   - `fig3_X52_validation.pdf`
   - `fig3_X70_validation.pdf`
   - `fig4_regime_map.pdf`
   - `fig5_hede_help.pdf`
   - `fig6_modified_paris.pdf`
2. Update your author name, affiliation, and email in `main.tex`.
3. Upload the `manuscript/` folder to Overleaf (compiler: `pdfLaTeX`), or run locally:
   ```bash
   pdflatex main.tex
   bibtex main
   pdflatex main.tex
   pdflatex main.tex
   ```
