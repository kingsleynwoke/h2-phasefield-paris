# V1F | Spatial sensitivity of the third rise under the unloading rule

V1E assessed the phase discretization of two complete cycles and part of the third on one fixed mesh. V1C found a failed orientation criterion on the first rise with a different fatigue law. V1F is a new test designed after V1E. A pass cannot reverse V1C, complete V1D or release V2.

## Inputs held fixed

Use v1a/PROTOCOL.md and AMENDMENT.md, then the alternative in v1d/PROTOCOL.md and the third-rise control of v1e/PROTOCOL.md. This is the synthetic X52 reference member at prescribed uniform occupancy. No transport, jumps, fit or parameter adjustment. Start all histories independently from zero. Keep the 40 degree pin arc, W = 25.4 mm, ell = 0.05 mm, Pmax/B = 841.42330 N/mm, R = 0.5, 1 Hz, 8 preload steps and 24/8 graded rising/uniform falling phases. This least expensive V1E schedule met the temporal screen on the original mesh. Its sufficiency on other meshes is unproved. Retain the same convergence, history, activation, reaction, replay and cutback checks. Stop prescribed forces at phase 5 of the third rise (500.751 N/mm). Continue in increments of 0.005 in d at (6.4,0) mm for at most 80 steps with the V1E five-point turn rule. No elapsed time or fatigue charge is assigned to the auxiliary descending samples. Do not switch control early to remedy a failed history.

## Only spatial changes

Use v1c/mesh_c.py and v1c/STUDY.md. Three band spacings ell/2, ell/4, ell/6, each with matching notch-wall sampling and both triangulations near the tip. Require identical nodes and exterior edges within each orientation pair, a control vertex at the specified coordinate, positive area, the V1C polygon checks, and DOLFINx operator checks. Report accepted and rejected steps, replayed count and maximum A outside the pin collar. Also record the connected d=0.9 front and the mean of d on [6.375,6.425] mm at y=0 by exact integration of the piecewise-linear trace. The mean is descriptive. No rate follows from the numerical continuation.

## Decision fixed before runs

Require all six resolved turns and full replay. Compare maximum nodal damage at the second valley, d at the control node at the turn and the sampled turning force. For each orientation separately require the middle-to-fine absolute change below 0.02 in each damage quantity and the relative force change below 1% (finer denominator). Each change must shrink or both must be strictly below the corresponding limit. On each of the middle and fine grids require orientation differences strictly below these same limits using the smaller force as denominator. Report coarse orientation differences without scoring them. These are numerical screens inherited from V1C and V1E. An unresolved history, missing turn or failed criterion gives REVIEW. Interrupted work is INCOMPLETE. SCREEN_MET is restricted to this test. Never infer physical branch stability, mesh independence in general, ten-cycle survival or transport qualification.
