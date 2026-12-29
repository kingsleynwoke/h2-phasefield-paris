# Paper 01 | Reproducing the V2A and V2B results

These are numerical checks in air. The 22-page working paper includes planned hydrogen comparisons. Eight places remain open. No result here determines an inspection interval. Read Paper01_V2A_V2B.pdf alongside it. The [earlier V1P archive](https://drive.google.com/drive/folders/1cxFGWL8QgrI-uy42-1_YerZvFNUJ7EFb) holds the earlier diagnostics. The v1q directory explains the subsequent published air-curve check.

## Check the archived run

Download Paper01_V2B.zip and Paper01_V2_fields_1.zip through Paper01_V2_fields_5.zip from [the V2 directory](https://drive.google.com/drive/folders/1fLuIxioUCC9DGf2iZgSSlv4OYLLzk4WQ). Extract all six into the same empty directory. From its root run the following. The postprocessing used NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. Other builds can produce floating-point differences.

    export OPENBLAS_NUM_THREADS=1
    mkdir new_check
    python pathwork/v2a/check.py . new_check
    python pathwork/v2b/reference.py new_check
    python pathwork/v2b/mesh.py new_check
    python pathwork/v2b/resolved.py . new_check
    for f in new_check/*.csv; do cmp "$f" "b2test/$(basename "$f")"; done
    python work/supp_v2/plots.py

The JSON checks work without the field archives. The last field analysis needs all of them. Use resolved.py for the trajectories including recovery. The plotting code reads b2test. Compile main.tex twice with pdfLaTeX in work/supp_v2 or work/paper_v2b. Paper01_V2B_Overleaf.zip contains the manuscript alone.

In b2test, trials.csv preserves failed trials, paths.csv and tests.csv give the air comparisons, reference.csv and mesh.csv check the relaxed seed, and extrema.csv and changes.csv give the balance. D in the length columns means M in the supplement in mm. D2 and Dlast denote local fatigue energy increment per cycle in MPa. Zero front for S denotes absence of a connected contour. Check the stage and last cycle before comparing changes. The h4 rows end at cycle two. Extension is measured from that cycle. The files retain computational precision.

## Fresh solver run

Start separately with only pathwork in a clean directory on Linux x86-64-v3 with a C compiler and micromamba. The archive uses DOLFINx 0.10.0, single process, with extended precision displacement accumulation on the indicated retries. Use the locked environment for the solver and the analysis environment above for the checks. The commands below include deliberate failures. Inspect status and reasons in the output, including failed parents. Never replace a failed solution with zero growth.

    micromamba create -y -p "$PWD/env" --file pathwork/v1k/linux-64.txt
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 UCX_TLS=self HWLOC_COMPONENTS=-linux
    run_air_case() { micromamba run -p "$PWD/env" python "pathwork/v2a/$1.py" "${@:2}"; }
    mkdir a2test a2ext a2rel a2fine a2more a2retry
    run_air_case air grid
    for spec in '4 4 up' '8 4 up' '8 8 up' '8 8 down'; do
      for kind in S R; do run_air_case cycle a2test $spec "$kind"; done
      run_air_case extended a2ext $spec R
    done
    run_air_case stable a2rel 8 4 up R
    for spec in '16 4 up' '16 8 up' '16 8 down'; do
      for kind in S R; do run_air_case extended a2fine $spec "$kind"; done
    done
    for d in a2test/h8_*_S* a2ext/h8_*_R* a2fine/h16_*; do run_air_case continue_air "$d" a2more; done
    for f in a2more/*/history.json; do
      if grep -q 'damage limit' "$f"; then run_air_case recover "$(dirname "$f")" a2retry; fi
    done

Use Bash for the commands. The two early metadata and JSON output errors are archived separately. The source includes their corrections. Serial interconnect warnings do not indicate multi-process calculations. Read the primary protocol, exploratory extensions and recovery notes separately. No cycle jumps were used. This is a different X52 parameter set from modern NIST X52. The fatigue constants are numerical choices transferred from a different material class.
