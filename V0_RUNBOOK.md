# Paper 1 · V0 · Corrected plane-strain stiffness

Use this revision only. The V0 and V0b elastic numbers reported before the V1 check were withdrawn. See [the correction](ERRATUM.md).

1. Open [Paper01_V0.ipynb in Colab](https://colab.research.google.com/github/kingsleynwoke/h2-phasefield-paris/blob/paper01-verification-v1/notebooks/Paper01_V0.ipynb) or use Paper01_V0_corrected.ipynb. Keep V0_source_3fffbf2a.zip in My Drive → Paper01_FEniCSx_Verification.
2. Use the same Google account that owns **My Drive → Paper01_FEniCSx_Verification**. Choose **Runtime → Change runtime type → CPU**. Use a fresh hosted session.
3. Choose **Runtime → Run all** once. Allow Drive access when prompted. Keep the tab connected. Environment installation can be quiet. You do not need a GitHub token or a GPU.
4. Wait for the final **PASS**, **REVIEW** or **ERROR**. Report that word and V0 in the chat. Keep any lines marked FAIL. There is no need to download or send log files. If Drive never mounted or a run folder never appeared, copy the first error message into the chat.

## What to do with the outcome

| Final status | Meaning | Action |
|---|---|---|
| REVIEW | A numerical or physical criterion was missed. | Stop here. Preserve the run for diagnosis. |
| PASS | Both primary calculations passed the V0 checks and agreed within tolerance. | Stop here for review before the next stage. |
| ERROR | A setup or software error interrupted the notebook. | Report the error status. The folder should hold the traceback if Drive was available. |
| RUNNING after a lost runtime | The attempt may be incomplete. | Report the interruption. Do not delete the folder. |

Each execution creates a unique run folder with UTC time and a short identifier. The notebook starts from scratch. It cannot overwrite earlier solution files. The status file records the stage, source version, hashes and outcome. The console log records setup and simulation messages. The environment list records installed builds. Each calculation writes a JSON report and line-by-line JSONL diagnostics.

## Scope and reproducibility

This is verification, with no steel calibration or fatigue growth run. The two calculations share the mesh, constraints, sparse linear solver and postprocessing. Only the element assemblies are independent. Agreement cannot rule out a common boundary-condition error. The two alternative pin loads are diagnostic. Neither overrides a failure of the original model.

The notebook checks seven files against [the pinned source commit](https://github.com/kingsleynwoke/h2-phasefield-paris/tree/3fffbf2a867b60d643cad178b1e8f947598c0e0c/verification). It reads the matching ZIP from Drive first, then tries GitHub if needed. The numerical source is fixed. The isolated Python 3.12 environment selects compatible DOLFINx 0.10 packages at run time and saves the exact builds. The setup downloads [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) and uses [conda-forge](https://anaconda.org/conda-forge/fenics-dolfinx).

Leave the old notebook, manuscript and original simulation outputs unchanged. The full coupled solver and the remaining audit stages require separate work.
