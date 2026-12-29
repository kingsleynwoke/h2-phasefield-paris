# V1D · Ten-cycle companion diagnostic for the unloading candidate

This is a distinct constitutive test, chosen after the V1B control and U1/U2 diagnostics. It has no bearing on the original failed V1 or the V1C first-rise decision. The purpose is to test scaling and numerical survival over ten cycles, not to obtain a rate. The release criteria are fixed before executing the pair. Do not select or refit parameters to make the specimen survive.

## Inherited inputs

Keep the original V1A middle grid and load history to isolate the change in accumulation. See v1a/PROTOCOL.md, v1a/AMENDMENT.md, Audit.pdf pp. 11–13 and v1c/UNLOADING.md. The X52 preset is synthetic. Use the existing plane-strain compact-tension geometry, W = 25.4 mm, h = 0.0125 mm in the band, ell = 0.05 mm, arc pressure and uniform hydrogen from preload. No transport and no jumps. Use independent solutions starting from zero, eight preload steps, 1 Hz with 24 graded rising and eight uniform falling phases, peak force per thickness 841.42330 N/mm and load ratio 0.5 for the reference member. Scale the companion load and unsoftened yield stress by 1/k and set its two hydrogen fracture factors to unity. Preserve both existing yield softening multipliers. Keep the uncalibrated T0 = 0.30 MPa and fatigue exponent 1.25 in both cases.

## Only constitutive change

Use the U1 hypothesis. Let b = max(psi_plus - Y0²/(2 E 0.79),0). Only in phases of falling applied load increase A by max(b_old - b_new,0)/(q_f T0). Recompute from the committed state at every trial. The local energy driver for fracture and the stored original alpha diagnostic are unchanged. The fatigue increment is zero during the preload and the first rise. This hypothesis needs calibration and tests against measurements. The unloading principle has precedent in Seleš et al., Computational Mechanics 67 (2021), Eq. (34), DOI 10.1007/s00466-021-01996-5. The extra global force condition restricts this implementation to the prescribed scalar cycles.

## Decision and replay

Use the original V1A force, local return, damage, companion field, activation and ratio tests on every accepted pair. Require field differences strictly below 1e-5 using the inherited transformed scales. Check the additional b field with the same energy scale. Independently reconstruct A to absolute error below 1e-10 at every accepted step. Replay using separate element force sums and the V1A acceptance checks. Cut back failed steps for both members together at most ten levels. Stop on exhausted subdivision or on a transformed mismatch. Require ten full cycles, reaction ratios within 0.002, nonzero accumulated fatigue and positive equivalent plastic strain in both members outside the collar for PAIR_COMPLETE. Missing activation is INCONCLUSIVE. An unresolved interval or mismatch is REVIEW. An incomplete run cannot pass. All trial histories and accepted displacements and damage are stored. No continuation of a run with changed code. No V2 release.
