> **Paper under revision.** The paper is being rewritten. The results of the earlier 22-page draft are not valid: hydrogen was given the diffusion time of one cycle while the crack grew by several hundred cycles. The text below describes the earlier version. The earlier paper is kept in the [archive-old-version](https://github.com/kingsleynwoke/h2-phasefield-paris/tree/archive-old-version) branch.

# Coupled Chemo-Elastoplastic Phase-Field Solver for Hydrogen-Assisted Fatigue (FEniCSx)

A staggered operator-split FEniCSx (`dolfinx`) finite element solver for hydrogen-assisted fatigue crack growth in **API 5L pipeline steels** (`X52`, `X65`, `X70`). The framework computes cyclic crack growth rates ($da/dN$ vs. $\Delta K$), decomposes **HEDE** vs. **HELP** embrittlement contributions, and maps frequency/diffusivity sweeps onto the dimensionless Damköhler number $\Pi = D_L / (f r_p^2)$ to calibrate a Modified Paris' Law alongside the ASME B31.12 reference curve.

## Model Overview

All equations are formulated in a consistent **mm–N–MPa–s** unit system under 2D plane-strain conditions:

- **Elastoplastic Mechanics (`constitutive.py`, `solver.py`)**: Miehe (2010) spectral tension–compression strain energy split coupled with a vectorized exact plane-strain $J_2$ radial return mapping on `DG0` cells, power-law isotropic hardening, and **HELP** yield softening ($\sigma_y = \sigma_{y0}(1 - \xi_{\text{HELP}}\theta_b)(1 + E\varepsilon_{\text{eq}}^p/\sigma_{y0})^N$).
- **Stress-Assisted Hydrogen Transport**: Transient lattice diffusion driven by hydrostatic stress gradients ($\nabla \sigma_h$), real-gas Abel–Noble $\text{H}_2$ fugacity with Sieverts' law environmental boundary concentration, **Oriani** dislocation trapping (Kumnick–Johnson trap density $N_T(\varepsilon_{\text{eq}}^p)$), and a penalty-enforced moving crack-face hydrogen boundary condition ($d \ge 0.9$).
- **Phase-Field Fatigue Fracture**: AT2 phase-field evolution with **Langmuir–McLean HEDE** toughness degradation $G_c(\theta_b) = G_{c0}(1 - \chi_{\text{HEDE}}\theta_b)$ and **Carrara (2020)** cyclic fatigue degradation $f(\bar{\alpha})$.
- **Exact Fracture Mechanics Post-Processing**: Nodal internal reaction force $P(t)/B$ is assembled directly on the loading boundary DOFs to evaluate ASTM E647 $\Delta K$ for Compact Tension `C(T)` specimens and Tada–Paris–Irwin $\Delta K$ for `SENT` specimens.
- **Ablation Modes**: Toggle between `elastic_hede`, `ep_hede` (plasticity + trapping, $\xi_{\text{HELP}} = 0$), and `ep_hede_help` (full coupled model) via `get_steel_preset(grade, mode)`.

## Repository Structure

```text
h2-phasefield-paris/
├── config.py                  # API 5L X52/X65/X70 presets, Abel-Noble fugacity & Sieverts' law
├── constitutive.py            # Miehe spectral split, plane-strain J2 radial return, HEDE/Oriani/Carrara laws
├── mesh_ct_sent.py            # Gmsh + dolfinx C(T) (ASTM E647) & SENT mesh builders and Delta K formulas
├── solver.py                  # Staggered FEniCSx solver, exact reaction force P/B, CSV & XDMF/HDF5 export
├── postprocess_paris.py       # Paris (C, m) extraction, Pi-collapse sigmoid fit, HEDE/HELP decomposition, ASME B31.12
├── plot_figures.py            # 300 DPI publication-ready PDF/PNG figure generators (Elsevier column widths)
├── run_studies.py             # Master driver for mesh convergence, NIST validation, Pi sweeps, and ablation studies
├── tests/
│   └── test_physics.py        # Pure NumPy/SciPy unit tests (no FEniCSx required)
└── notebooks/
    └── colab_runner.ipynb     # End-to-end Google Colab runner with fem-on-colab & Google Drive export
```

## Running the Physics Unit Tests

`tests/test_physics.py` verifies Sieverts' law monotonicity, isochoric $J_2$ plastic return mapping, Modified Paris sigmoid fitting, and HEDE/HELP acceleration decomposition using only `numpy`, `scipy`, and `pandas` (no local FEniCSx installation required):

```bash
python tests/test_physics.py
```

Or with `pytest`:

```bash
pytest tests/test_physics.py
```

## Running in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingsleynwoke/h2-phasefield-paris/blob/main/notebooks/colab_runner.ipynb)

1. Open `notebooks/colab_runner.ipynb` in Google Colab using the badge above (or upload the notebook directly).
2. **Cell 1**: Installs `dolfinx`, `gmsh`, PETSc, and HDF5 via [`fem-on-colab`](https://fem-on-colab.github.io/).
3. **Cell 2**: Mounts Google Drive and creates `/content/drive/MyDrive/h2_phasefield_paris_outputs` for persistent `.csv`, `.xdmf`, and `.h5` outputs.
4. **Cell 3**: Clones (or pulls) this repository and runs `python tests/test_physics.py`.
5. **Cell 4**: Runs a 3-cycle API 5L X52 SENT sanity check at $p_{\text{H}_2} = 5.5\text{ MPa}$, $f = 1\text{ Hz}$ and saves ParaView-ready outputs to Google Drive.
6. **Cell 5**: Uncomment any study driver from `run_studies.py` (`run_fig1_verification`, `run_fig3_nist_validation`, `run_fig4_pi_sweep`, `run_fig5_hede_help_ablation`) to run full parametric campaigns.

## Viewing `.xdmf` / `.h5` Outputs in ParaView

Every simulation with `xdmf_out` set writes a paired `.xdmf` metadata file and `.h5` HDF5 data file at the configured cycle interval (`save_every_cycles`).

1. **Keep both files together**: Download or copy both `<run_name>.xdmf` and `<run_name>.h5` into the same local directory (do not rename the `.h5` file independently).
2. **Open in ParaView**: Launch ParaView, select **File → Open**, choose `<run_name>.xdmf`, select **XDMF Reader** (or **Xdmf3ReaderS**) if prompted, and click **Apply**.
3. **Inspect exported P1 fields**: Use the toolbar field selector to visualize:
   - `d_phase_field` — crack phase field ($0 =$ intact, $1 =$ fully fractured)
   - `c_L_normalized` — normalized lattice hydrogen concentration ($c_L / c_{\text{env}}$)
   - `sigma_h_MPa` — hydrostatic stress $\sigma_h$ [MPa]
   - `eq_plastic_strain` — projected equivalent plastic strain $\varepsilon_{\text{eq}}^p$
   - `u_displacement` — 2D displacement vector $\mathbf{u}$ [mm] (apply **Filters → Alphabetical → Warp By Vector** to visualize deformed crack opening)
4. **Animate cycles**: Use ParaView's VCR time controls to step through saved loading cycles.
