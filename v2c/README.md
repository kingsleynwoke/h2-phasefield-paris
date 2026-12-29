# Paper 01 | V2C

Read Hydrogen_Fatigue_V2C.pdf with Paper01_V2A_V2B.pdf and Paper01_V2C.pdf. The manuscript is a working version with eight open results. Use the Overleaf zip for the manuscript alone. This archive includes the V2B calculations and the new sources, logs and CSVs. The main draft has moved to work/paper_v2c. The V2B instructions are in pathwork/v2b/README.md. Earlier numerical evidence and the original review remain separate.

## Reproduction

Unpack Paper01_V2C.zip, Paper01_V2_fields_1.zip through Paper01_V2_fields_5.zip and Paper01_V2C_fields.zip in one clean directory. All are in [Drive](https://drive.google.com/drive/folders/1fLuIxioUCC9DGf2iZgSSlv4OYLLzk4WQ). Field archives hold numerical states. Do not mix in outputs from another run. Use the V2B analysis environment. Run the V2B postprocessing in pathwork/v2b/README.md and then the following from the root.

    bash c2check
    python work/supp_v2c/plot.py

The check rebuilds thirteen CSVs in independent and compares bytewise against c2test. All thirteen agreed in the source analysis environment. Floating-point libraries can affect last digits. To rebuild the documents, compile main.tex twice with pdfLaTeX in work/supp_v2c and work/paper_v2c. For a fresh solver run, complete the V2B instructions first in a separate clean folder with the same environment variables. Continue the six accepted seeded paths with the following commands in Bash.

    mkdir c2run
    for d in a2more/h8_*_R* a2more/h16_down_R8 a2retry/h16_up_R*; do
      test -d "$d" || continue
      micromamba run -p "$PWD/env" python pathwork/v2c/advance.py "$d" c2run
    done

Check the six statuses before interpreting the tables. The first launcher also matched five log filenames in addition to the six valid paths. Those extra invocations exited before solving. The *.log.log files preserve the messages. The directory filter above removes those matches. The phase_first.log file preserves the failed manufactured control prior to fixing coordinates.

## Evidence and limits

The columns L2 and G2 denote twice the local and gradient contributions, respectively, called L and B in the supplement. In integrals.csv all four measures are differences from valley two in micrometres. The entries in segment.csv and graded.csv are divided by ell. In compliance.csv a_mm denotes a stiffness-equivalent length in mm. Differences are in micrometres. No damage contour or stiffness length was assumed to give true extension. Threshold, phase, integral and compliance tests following V2A are exploratory. Read each protocol for its sequence and scope.

The primary orientation test for the compliance change over cycles two to twelve missed its ten percent criterion. The span from two to six failed five of seven discretisation checks. All failed comparisons remain available. No threshold was relaxed. Six direct seeded trajectories reached twelve cycles. No gas was used and no fatigue parameter was calibrated with these runs.

## Work remaining

The immediate question is whether the unloading inversion recovers a known increment on the same compact-tension discretisation before introducing plasticity and damage. Compare a fixed elastic slit, known releases and the same release with a diffuse profile. Establish an interval long enough for convergence using all mesh and direction checks. Treat the size of the interval as part of the estimator. Do not extrapolate twelve-cycle sensitivity to an absolute rate. Check the effect of kinematics and precrack history and the match between published steel inputs and test conditions. The coupled model still requires a verified physical time and transport update on an evolving crack and the other comparisons listed in the paper. Do not use any of these results for a life or integrity decision.
