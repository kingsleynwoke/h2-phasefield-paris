# V1D · Candidate unloading rule under a ten-cycle scaling test

The V1D protocol is a separate hypothesis test. It retains V1C and V1A outcomes and does not change the manuscript model. See PROTOCOL.md for inputs and decisions. Passing an identity cannot establish mesh independence or validate a constitutive choice.

Use the Paper01_V1D notebook in a single CPU runtime. Choose Run all and allow Drive access. The notebook verifies the embedded solver sources and the explicit Linux package builds. The installation displays elapsed time every 20 seconds even during a quiet package transaction. A setup interruption can be resumed. End any old runtime and run the same notebook again. An installation is reusable only in the same live machine and only after checking its builds. Never run two copies simultaneously.

Each committed pair is stored as a binary field file and a JSON record. On restart accepted records are checked and replayed from zero. A recorded cutback follows the same two subintervals. A trial interrupted before its JSON commit repeats. A terminal mismatch or exhausted subdivision is retained. The highest completed cycle count is in v1d.json. A replay first reconstructs that count from the saved fields.

Local use from the repository root with the pinned DOLFINx 0.10.0 environment, single-thread BLAS, a C compiler and Python assertions enabled

```bash
python -u v1d/pair.py output_directory
```

Use a new folder for any change of source or environment. For a restart test, add --pause 2 on the first invocation and omit it on the next. An interrupted or shortened test cannot report PAIR_COMPLETE. No result starts V2.
