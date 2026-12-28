# Paper 1 · V1A

This is the uniform companion test with an amended nonlinear solver. See [the amendment](AMENDMENT.md) first, then [the original protocol](PROTOCOL.md) for all inherited inputs. The V1 source and the original V1 decision are preserved separately. The earlier V1 notebook runs the earlier solver.

The working environment uses DOLFINx 0.10.0, Python 3.12, SciPy, NumPy, mpi4py, UFL, Basix and a C11 compiler on one CPU process. Run from the repository root in an environment with these packages. Set numerical libraries to one thread for reproducibility. Use a fresh destination every time. The executable never resumes a previous state.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c v1a/source.sha256
python -u v1a/experiment.py run_V1A
python v1a/replay.py run_V1A > replay_V1A.json
```

Check the state in run_V1A/v1.json. A zero exit code can also mean a controlled REVIEW. A PASS requires the full ten-cycle test and a successful replay. INCONCLUSIVE means the requested activation was absent. A shortened smoke test can never clear V1A. Retain all rejections and inspect any failure before proceeding. No V2 job or gas calculation is started.

The replay checks the clock, force and load-ratio measurements, displacement constraints, damage bounds, stored histories, field differences, and agreement with the last accepted checkpoint on early stop. It reconstructs histories with the same material kernel and uses NumPy element summation to check DOLFINx forces. The replay is a numerical consistency check. It cannot establish physical agreement with X52 or X70 tests.

The optional command `python v1a/regression.py path_to_prior_V1` uses the failed V1 checkpoint from cycle 1, interval 12 for a single-step diagnostic. It never writes to the original folder. It is separate from the ten-cycle calculation.
