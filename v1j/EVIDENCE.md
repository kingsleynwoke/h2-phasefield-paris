# Paper 01 | V1G through V1J

The V1 gate remains open. V2 has not started. No calibration or physical prediction is released.

## V1G local refinement
Run 1e5428e683. All 413 pasted trial lines match the Drive console. The separate audit matched 54 sources and two archived h4 baselines and checked 397 accepted histories, 16 rejected trials and 52 selected displacement and damage fields. Five of 12 comparisons met the original limits. At ell/16, the orientation gap was 0.358%, yet halving the local spacing changed the sampled load by 4.405% and 2.828%. All six refinement checks failed. The connected tip stayed at 6.35 mm.

## V1H through V1J
The synthetic extension was chosen as two length scales. It does not reconstruct the NIST precracking history. The same 130 explicit CPU builds as V1G were used locally. Mechanics used DOLFINx 0.10.0. No transport was run.

At the first peak, global load-conjugate openings agreed within 0.5%, but displacement differences across y = +/- 0.05 mm at x = 6.4 mm were 34.4% and 33.0% lower in the diffuse representation. This gauge includes bulk strain. With the unloading fatigue law, both slits reached the valley and both diffuse paths exhausted ten cutbacks. Without fatigue all four unloaded. Multiplying the fatigue increment by the committed degradation failed both diffuse direct steps. With doubled iteration caps only the down orientation accepted the weighted direct step. The original law exceeded the damage step limit in both orientations with doubled caps.

Uncharged direct steps accepted in all four cases. For the diffuse seeds, the three factor switches in v1j/PROTOCOL.md test numerical sensitivities only. Turning on just the fracture energy reduction or just the threshold reduction caused rejection on both meshes. Flow softening alone did not. The table in factors.csv distinguishes algorithmic failure from a trial outside the prescribed step size. Do not infer branch instability or material mechanism fractions.

Stop bare-notch refinement. The local opening difference calls for a traction-free initial slit reference and a crack-opening benchmark for any diffuse treatment. Actual specimen calibration requires separate heat-specific information.
