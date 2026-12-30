# Coupled CT verification and frozen-field checks (V2L–N)

The one-cycle verification exercise contains 13 paths, of which 12 update all fields in both directions. The null reference retains transport and switches off feedback. The numerical choices come from V2A, V2H and V2I. These are deliberately transferred inputs. None is inferred from this cycle. The actual solver uses DOLFINx 0.10.0 for mechanical assembly, the V2A quadrature update extended with site-dependent flow and fatigue factors, a constrained P1 damage solve and V2J cell-centred transport. It is serial. No full-life jump has been attempted. No plan to infer life from this short exercise is supported.

## Check archived solutions

Extract the primary archive and V2L field archive, plus the V2A meshes and histories from the earlier field archives, at the same root. Use the V2B postprocessing environment. Keep the original m2run and n2run CSV files for fast checks or move them aside in a working copy and create empty folders to recalculate the interventions. Run these commands.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    mkdir check_l
    python pathwork/v2l/reaction.py . check_l
    python pathwork/v2m/frozen.py . m2run
    python pathwork/v2n/patch.py . n2run
    python pathwork/v2l/report.py . check_l

Use results/summary.csv for the 13 cases and checks.csv for signed changes. The law comparison is directional for D only. The down diagonal is the reference when varying orientation. The value at the first free node is measured relative to the second valley in reaction.csv. Its boolean tests exact equality. The sign reversal in frozen.csv uses the V2M tolerance instead. The last occupancy used inside the return may differ from the final transported one by under 1e-8. Reassembly and the counterfactual use the saved final value. The phase field equation is integrated per unit thickness. Results of the finite area check are in patch.csv and patch_checks.csv. The additional radius ell/4 missed nine of 26 comparisons. The initial arithmetic check was attempted before all cases finished and correctly stopped on missing rows. Run reports only against the completed batch.

## Repeat the solver in an independent directory

Retain the V2A–C folders and sources. Use a fresh l2run. For the map use the V2B analysis environment with matplotlib. For the solver use the V1K locked micromamba environment with the serial settings in pathwork/v2b/README.md. Regeneration of the coarse and fine sensitivity cases should be done only after the null test. Each execution requires a fresh output subdirectory. Results may differ on other systems near active-set changes.

    mkdir l2run
    for case in h8_up_R4 h8_up_R8 h8_down_R8 h16_up_R4 h16_up_R8 h16_down_R8; do
      python pathwork/v2l/map.py . l2run "$case" 16
    done
    for case in h8_up_R4 h16_up_R4; do
      python pathwork/v2l/map.py . l2run "$case" 32
    done
    run_specimen_case() {
      micromamba run -p "$PWD/env" python pathwork/v2l/coupled.py . l2run "$@"
    }
    run_specimen_case h8_up_R4 16 null
    run_specimen_case h8_up_R4 16 common
    run_specimen_case h8_up_R4 16 cohesion
    for case in h8_up_R8 h8_down_R8 h16_up_R4 h16_up_R8 h16_down_R8; do
      run_specimen_case "$case" 16 common
    done
    for case in h8_up_R4 h16_up_R4; do run_specimen_case "$case" 32 common; done
    for case in h16_up_R4 h16_up_R8 h16_down_R8; do run_specimen_case "$case" 16 cohesion; done

The name cohesion means chi_f=0 with flow softening still on. The h and d labels denote divisors of ell on the mechanical and transport grids. R4 and R8 denote the seeded representation and subdivisions per leg. Reaction, frozen and patch files use phase integers. The first is peak and the second is valley. A completed case has a COMPLETE history and both archived states. Console logs retain the container UCX network warning. All jobs use one MPI rank and no network communication.
