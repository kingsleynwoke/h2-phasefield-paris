# Paper 1 · V1C

This study continues from V1B REVIEW. Read STUDY.md before interpreting the first-rise results. All six V1C cases preserve the existing constitutive model. U1 and U2 are separate numerical diagnostics documented in UNLOADING.md and RELOAD.md. They do not contribute to any V1C pass.

## Colab

Use Paper01_V1C.ipynb in a single CPU runtime. The notebook verifies its source snapshot and package list. It looks in My Drive / Paper01_FEniCSx_Verification / V1C_notch_refinement for the archived case folders. Keep the supplied ZIP files there. With the seeds in place the notebook rechecks the completed coarse results and continues the medium and fine calculations. A missing seed causes that case to start at zero. A mismatched seed is an error.

If disconnected, end the old runtime and run the same notebook again. An accepted step has both its binary fields and its matching JSON commit. A trial interrupted before that commit repeats. An incomplete root search repeats from the committed path. Completed case files are checked on replay. The first run may take considerable time. Do not edit the run folder, change the name or run two copies simultaneously. Review summary.json and status.json. REVIEW and SCREEN_MET both represent finished studies. Neither releases V2.

## Local reproduction

From repository root, use the notebook's pinned DOLFINx 0.10.0 Linux environment and single-threaded BLAS. Do not disable assertions. Use a fresh directory, or a matching set of seed folders extracted into it. Run the following in separate processes.

```bash
python v1c/test_decision.py
python v1c/study.py output_directory
python v1c/study.py output_directory --audit-only
```

The audit-only command writes checkpoint.json and does not advance the solve. For the independent U1 and U2 diagnostics, use the matched folder of the V1B_analysis.zip archive. These are one-time calculations and require new output folders.

```bash
python v1c/unload.py matched u1
python v1c/reload.py matched u1 u2
```

Run the last command only after UNLOAD_COMPLETE. No gas exchange, crack-growth rate, extrapolation or stability selection is part of these runs.
