# Paper 1 · V1 · Corrected plane-strain stiffness

Use this revision only. The V0 and V0b elastic numbers reported before the V1 check were withdrawn. See [the correction](ERRATUM.md).

1. Open [Paper01_V1.ipynb in Colab](https://colab.research.google.com/github/kingsleynwoke/h2-phasefield-paris/blob/paper01-verification-v1/notebooks/Paper01_V1.ipynb) or use Paper01_V1_corrected.ipynb. Keep V1_source_3fffbf2a.zip in My Drive → Paper01_FEniCSx_Verification.
2. Select a fresh hosted CPU runtime and choose **Runtime → Run all** once. Authorise the account holding the folder. Leave the session connected. No token, GPU, manual installation or code edits are needed.
3. Look for **All 12 V1 files verified**, the local constitutive tests and DOLFINx checks, followed by preload and cycle updates. This is a longer run than V0b. It writes hundreds of files in a new run_V1 folder. Allow at least 1 GB of free Drive space as a working allowance. Many cutbacks can increase storage. A cutback reduces a step and retries both cases. Do not start a second copy.
4. Send the final status to the chat. The saved files are sufficient unless a failure occurs before Drive connects. If disconnected, report the interruption and leave the folder in place.

## Meaning

- **PASS** requires ten complete cycles and the prescribed equilibrium, irreversibility, activity and field agreement tests. The transformed discrepancy must remain below 1e-5 at every accepted endpoint.
- **REVIEW** indicates a failed comparison or an unresolved solver step. Keep all records.
- **INCONCLUSIVE** indicates insufficient activation of plasticity or fatigue.
- **ERROR** indicates a program or environment error. Look for console.log and status.json.

## Scope

The [V1 protocol](https://github.com/kingsleynwoke/h2-phasefield-paris/blob/3fffbf2a867b60d643cad178b1e8f947598c0e0c/v1/PROTOCOL.md) specifies the input values and the decision. The new 40° arc loading replaces the old fixed pin boundary. The two independent solves differ in mechanical loading, yield strength, endurance gate, fracture and fatigue scales. Both retain identical uniform hydrogen softening and prescribed coverage. This computational test cannot establish equivalence to a physical air specimen. The notebook does not fit steel data, run diffusion or start V2.

## Saved records

- status.json, packages.txt and console.log record execution and environment details.
- v1.json and trials.jsonl record the decision, actual time, checks, transformed errors, accepted steps and rejections.
- mesh.npz contains the geometry, connectivity, peak loading, boundary masks and quadrature.
- fields files hold double precision nodal displacement and damage for completed trial solves. The two suffixes 0 and 1 identify the hydrogen and companion solutions.
- Preload, peak and valley archives include full quadrature histories and names. The suffix p identifies companion arrays in these archives. The final accepted state is also saved for a controlled early stop. Interrupted sessions do not automatically resume.

The isolated local packaging test uses the same sources with the --smoke flag. It runs eight preload steps and two rising steps with direct element assembly. It bypasses the Colab DOLFINx assembly and can never return a V1 pass.
