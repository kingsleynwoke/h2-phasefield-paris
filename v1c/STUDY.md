# V1C · Notch discretisation and element orientation

This exploratory study follows V1B REVIEW and keeps the failed V1B mesh check on record. Use v1a/PROTOCOL.md, v1a/AMENDMENT.md, v1b/STUDY.md, BRANCH.md and LOCAL.md for the original inputs and numerical tests. All added discretisation and reporting rules are numerical choices, fixed before running this study. No change to fatigue accumulation, material inputs, loading or history. This does not start V2.

## Design

Use six fresh first rises. Take the 24-phase V1B reference member with h = ell/2, ell/4 and ell/6. Keep ell = 0.05 mm, W = 25.4 mm, straight V flank, its end points, the hole, outer bands, pin law and quadrature fixed as in V1B. Replace the 49 segments along the inclined flank by ceil(0.024 W sqrt(1.25)/h) equal segments. This varies wall sampling without changing the notch angle or introducing a fictitious notch radius.

At each level use identical vertices and two opposite diagonal choices for every complete h by h square in the near-tip window from -0.15 to +0.15 mm relative to the tip, from y = 0 to 0.15 mm. Require two original triangles covering the square. Leave irregular transition elements untouched. Compare opposite diagonals only at the same h. Require identical boundary edges, positive cell areas, connected vertex use, polygon area and V1B assembly checks. The change from V1B combines wall sampling with connectivity. No causal wall-only inference is allowed.

## Outcomes

Check d at (6.375,0) mm after preload, at exactly 620 N/mm and at each first sampled turn. At each of the three checkpoints record maximum d, its location, maximum A and exact line mean of the piecewise linear d over the first 0.05 mm ahead of the notch. Report all mesh differences, orientation differences, rejections and step counts. The line mean, maximum, preload and A are descriptive only. Apply the same V1B turn search, same-predecessor pair, direction and replay tests. No elapsed time is assigned to the descending segment.

For each diagonal family require the same V1B peak-load and control-damage tests at the turn and the same absolute control-damage rule at 620 N/mm. For load divide the absolute difference by the finer value, with limit 0.01. For control damage use absolute change with limit 0.02. Require the second change strictly below its limit and smaller than the first or both strictly below the limit. Compare the two orientations at each level. Require all three orientation discrepancies below these limits on both middle and fine grids, using the smaller peak load as denominator. Require all six pairs and all replay checks for a combined numerical screen. Report the forward response sign separately. No inferred physical stability. A missing turn or unresolved pair remains REVIEW, an unfinished calculation is INCOMPLETE. Passing cannot qualify fatigue life or the ten-cycle companion test.
