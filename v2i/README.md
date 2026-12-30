# Instantaneous loading of a finite volume at contact

All 16 evolving air-field replays fail the requirement that the initial inventory stay below 10 percent of final inventory. Even at 0.1 Hz it exceeds 42 percent. At 1 Hz with the original slit, 83.94 percent is imposed at the start. The grid comparisons at the tip leave the coarse boundary discretisation away from the crack tip largely unchanged. Chemical reaction balance does not detect this error. Keep these cases as controls. V2J repeats the problem with flux on a zero-volume face.

From the extracted archive and the six V2A–C field archives, set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1. In a clean output folder run the following. Replace i2run by a different path for a fresh replay. Requires NumPy and SciPy.

    mkdir i2run
    for j in 8 16; do
      for side in up down; do python pathwork/v2i/activity.py . i2run "$j" "$side"; done
    done
    mkdir check_i
    python pathwork/v2i/check.py i2run check_i

For arithmetic checks use the archived i2run directly. Results use normalized concentration, dimensionless coverage, time in seconds and normalized inventory in square millimetres per upper half. Compare with results/summary.csv. In checks.csv sensitivity booleans indicate only whether a difference is under 5 percent. Some comparisons deliberately perturb the boundary or elapsed time.
