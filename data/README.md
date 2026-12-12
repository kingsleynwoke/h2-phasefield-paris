# Experimental Benchmark Data Templates

Place digitized NIST fatigue crack growth scatter data (Slifka et al., 2018, *ASME J. Press. Vessel Technol.*, 5.5 MPa gaseous H2, R = 0.5) into:

- `nist_x52_5.5MPa_R05.csv` (auto-detected by `run_fig3_nist_validation(grade="X52")`)
- `nist_x70_5.5MPa_R05.csv` (auto-detected by `run_fig3_nist_validation(grade="X70")`)

Format (`condition,dK,da_dN` with `dK` in `MPa*sqrt(m)` and `da_dN` in `mm/cycle`):
```csv
condition,dK,da_dN
Air,15.0,4.2e-5
1.0 Hz,15.0,1.8e-4
0.1 Hz,15.0,3.6e-4
0.01 Hz,15.0,5.2e-4
```

When these files contain only header rows, `plot_fig3_nist_validation` skips the scatter overlay cleanly and plots the FEM curves against the API 5L Air and ASME B31.12 / Code Case 2938 reference curves.
