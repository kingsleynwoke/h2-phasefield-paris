# Paper 1 · V0b r1 runbook

1. Open [Paper01_V0b.ipynb in Colab](https://colab.research.google.com/github/kingsleynwoke/h2-phasefield-paris/blob/paper01-verification-v0/notebooks/Paper01_V0b.ipynb) or use **Paper01_V0b_r1.ipynb** in My Drive → Paper01_FEniCSx_Verification. Keep the V0b ZIP in the same Drive folder.
2. Check that the notebook heading reads **V0b r1**. Select a fresh hosted CPU runtime. Choose **Runtime → Run all** once. Authorise the account with the project folder. No token, GPU, manual installation or changes to V0 are needed.
3. Keep the session connected. A line marked **CONTROL cosine 1.0 0.25 … FAIL** is expected. This is the earlier loading model repeated as a control. Wait for the final status.
4. Send **V0b PASS**, **V0b REVIEW** or **V0b ERROR** in the chat. If no folder was created, include the first error message. Preserve the output even after a failure.

## Reading the record

Each run writes a fresh run_V0b directory with status.json, console.log, packages.txt, reference.json, fenics.json and two JSONL files. The two K values labelled C1 and C2 come from the original compliance differences. J1 and J2 use separate domain integrals on the unperturbed mesh. All four outputs have units of MPa sqrt(m). The extra cases use the two J estimates only.

The decision applies to a synthetic elastic specimen. The old constraints and all failures remain in V0. No automatic fatigue run follows. Both assemblies share the mesh, constraints, sparse solver and postprocessing. Cross-assembly agreement does not independently verify those shared parts. The local SciPy run and the Colab reference run implement the same numerical method.

The code revision is [96cb1844](https://github.com/kingsleynwoke/h2-phasefield-paris/tree/96cb1844706952825f80212691fd97b95311f248/verification). The notebook checks ten source and protocol files, then creates the same type of isolated CPU environment used in V0. Exact package builds are recorded per run. See [the primary criteria](verification/V0B_PROTOCOL.md) and [the additional criteria](verification/V0B_EXTRA.md).

## Launcher correction

The first V0b notebook omitted run.py while unpacking the source archive. Revision r1 checks every staged file and imports the local modules before solving. It uses the unchanged 96cb1844 archive. The scientific criteria remain unchanged. Preserve any earlier failed folders.

For a packaging regression check from this branch, run `python tests/check_v0b_bundle.py` with NumPy and SciPy. Add `--full` for the entire reference calculation. This local test does not run the DOLFINx assembly.
