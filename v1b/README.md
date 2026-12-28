# Paper 1 · V1B

Read [the numerical design](STUDY.md). This is an exploratory continuation and refinement study of the first loading rise. A positive result cannot clear the original ten-cycle check. V2 stays on hold.

## Run

Use the Paper01_V1B notebook in a single CPU runtime. The notebook checks its embedded source against the pinned file digests and creates an isolated environment from the exact list of package builds. Keep the saved pilot archive in the V1B_continuation folder for reuse. The notebook verifies its digest and replays its accepted fields before using it. If the archive is unavailable it computes the coarse mesh from zero. The other four calculations use independent, fresh histories on their own grids.

After an interruption, stop the old runtime and run the same notebook again. Never run two copies simultaneously. Only the same source revision may resume. An interruption mid-step repeats that trial from the previous committed state. A partial inverse search is repeated from the same predecessor. Completed cases are replayed. A completed REVIEW is never retried automatically.

To run outside Colab, use the same environment as V1A. From the repository root with a single numerical thread run

```bash
python -u v1b/batch.py new_v1b_directory
```

The optional flag --coarse-only writes one case and an incomplete summary. For each case the result file records the sampled turning point, any direct residual checks for the two fixed-history candidates, and the directional response. A PAIR only concerns numerical equilibria. REVIEW retains failures or an insufficient bracket. summary.json compares all five cases. Incomplete results and program errors cannot pass. All trial files, nodal histories, terminal checks and the summary stay in the output directory. Loads on the descending section have no assigned rising time.

## Separate local checks on the archived V1A run

Set V1A to the directory containing the extracted V1A evidence. These separate diagnostics were executed in the project workspace. They do not run in the refinement notebook.

```bash
python v1b/direction.py "$V1A" directions.json
python v1b/branch.py "$V1A" new_branch
python v1b/clock.py "$V1A" new_time
python v1b/first_rise.py "$V1A" first_rise.json
```

The directional test measures a scaled directional change of the damage residual after mechanical equilibration. See LOCAL.md. It is not a full stability test. The first-rise check tests the algebra of the implemented history at each integration point. Neither is experimental evidence. All results belong to a synthetic X52 preset.
