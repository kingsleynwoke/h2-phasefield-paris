# V2D | Elastic probes

Use the extracted Paper01_V2D.zip and the six field archives listed in the V2C instructions. Work from the extraction root. Set the V2B solver environment and single-thread settings. No additional fatigue solves are required. Run the four probe groups once, with a new empty directory each time the whole test is repeated.

    mkdir probe_replay
    for j in 8 16; do
      for side in up down; do
        micromamba run -p "$PWD/env" python pathwork/v2d/probe.py . probe_replay "$j" "$side"
      done
    done
    python pathwork/v2d/check.py probe_replay

The complete results are also in d2run. For S and R the index is the imposed extension in micrometres. For frozen probes it is the cycle at which the state was saved and the reference is the elastic-equivalent change from the original unloading slope. Blank pass fields identify reference configurations. Check the original raw CSV rows for rounding. A partial-run check made while the final row was still being solved correctly rejected the incomplete grid. All final checks used 56 solves.

A useful follow-up would localise the change in compliance to damage near and away from the initial tip, then test convergence of those separate contributions. Neither a known full-cell release nor a small probe can establish a physical fatigue rate. The hydrogen comparisons and published-data calibration remain open.
