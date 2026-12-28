# V0b · Pin loading and extraction check

Written after the V0 failures, before calculating the new cases. Keep V0 and all its results unchanged. A passing alternative applies to this synthetic elastic specimen only. It cannot establish the boundary condition of a particular laboratory fixture.

## Specimen and motivation

Inherit the dimensions, plane strain, X52 elastic constants, 1 mm thickness, 841.42330 N/mm peak force per thickness, traction-free sharp slit and nominal Srawley comparison from V0. No pressure, fatigue, plasticity or fitted parameters. The original prescribed nonrotating pin can transmit a couple. Releasing rotation still constrains hole deformation. The V0 distributed cosine load covers an entire semicircle. This test substitutes a narrow radial pressure. No material or load rescaling.

Use uniform outward radial loading on the hole over a total angle of 40 degrees centred at the crown. Newman (1974), ASTM STP 560, pp. 105–121, DOI 10.1520/STP33136S, Fig. 10, considered partial radial arcs on the rectangular compact specimen. The 40 degree choice follows the related round specimen calculation (NASA record 19800007170, analysis section). It is a synthetic sensitivity case, not a measured contact arc. Srawley (NASA record 19760012381) supplies the nominal K formula. On the polygon use constant pressure on the included edges with equal end loads, normalized to the exact resultant. One horizontal gauge at the far back removes rigid translation. Do not prescribe rotation or radial displacements. At the original mesh also repeat the V0 cosine load with the additional extraction checks.

## Decision fixed before execution

1. Use a/W = 0.25, 0.375 and 0.48. Use both the V0 mesh and a mesh with spacing reduced by 1.5 in the tip band and far field, including the radial rings. Total hole divisions 144 and 216. Retain the same band width. Check every load case for both finite element assemblies. Compare the cosine control on the original mesh only.
2. Keep the two V0 centred compliance differences (+/-0.025 and +/-0.0125 mm) and original mesh perturbation. Estimate K also from the unperturbed field using two smooth domain integrals, inner/outer radii (0.50, 2.0) and (2.50, 4.50) mm, doubling for the upper half. Use J = integral of (sigma_ij u_i,1 - energy_density delta_1j) q_,j with a cubic cutoff q from one to zero. Use the same plane strain conversion as V0.
3. For each primary mesh and length require all four K values within 3% of nominal and maximum divided by minimum minus one at most 1%. The two compliance estimates must satisfy the V0 rule separately. Require under 1% change from original to refined for each corresponding estimate. Per solve require vertical reaction error below 0.2%, scaled free residual below 1e-7, and relative applied horizontal force, pin moment and work imbalance each below 1e-7. Require relative agreement in compliance below 1e-6 and in K below 1e-5 between the two assemblies. Reject nonfinite or nonpositive energy. Controls must agree between implementations, but their known nominal failures cannot promote or reject the alternative.
4. Save the raw data. A failure means review. Do not search over contact angles or compensate by changing nominal K. No coupled runs follow automatically. Any additional investigation is separately labelled. All new tolerances, radii, mesh levels and controls are numerical design choices.

Sources
- https://doi.org/10.1520/STP33136S
- https://ntrs.nasa.gov/citations/19800007170
- https://ntrs.nasa.gov/citations/19760012381
