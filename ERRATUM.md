# Elastic correction · rerun plan and results

The previous V0 and V0b elastic assemblies shared a wrong Lamé constant. The V1 C tangent was correct in the undamaged limit. Replace the shared lambda with E nu / ((1+nu)(1-2nu)). Withdraw the earlier elastic decisions. Preserve all fixtures, geometries, formulae, sampling rules, meshes and tolerances. Repeat V0, V0b and the V1 preliminary stiffness check. Retain the alternative 40° arc for V1 only if all V0b requirements still pass. Compare both elastic assemblies to the tangent at zero strain and an independent plane-strain constitutive matrix. No parameter tuning, change of threshold or reselection of arcs.

## Corrected observations

The old utility divided 2 μ ν by an extra (1+ν). The synthetic steel has E=207000 MPa and ν=0.30. The inherited thesis solver and the new local return already use the correct expression. The faulty utility gave λ=91863.9053 MPa instead of 119423.0769 MPa. Both verification assemblies imported it. Agreement between them was insufficient.

On the exact saved V1 mesh (9553 nodes, 18267 triangles), the undamaged matrix relative infinity-norm error changed from 0.113842232244 to 1.62734e-15 against 1e-8. No specimen step had completed when the initial Colab attempt stopped. Its zero maximum discrepancy was an initial value and carries no evidence of agreement. A fresh run now reports null until a comparison exists.

The corrected calculations used the conda-forge builds recorded by the failed V1 attempt, including DOLFINx 0.10.0. All original force and geometry inputs and acceptance criteria were retained.

| Load | a/W = 0.250 | 0.375 | 0.480 |
|---|---:|---:|---:|
| Fixed ring, V0 | 30.977% | 40.373% | 47.536% |
| Cosine, V0 | 2.307% | 0.090% | 0.566% |
| Rotating ring, V0 | 6.727% | 1.347% | 0.283% |
| 40° arc, V0b baseline mesh | 0.017% | 0.283% | 0.582% |
| 40° arc, V0b refined mesh | 0.088% | 0.209% | 0.496% |

Entries are the maximum absolute relative error in peak K over the two V0 or four V0b estimates for each mesh. The extra arc checks at 0.30 and 0.40, using two domain integrals, had errors of 0.031% and 0.296%. Largest arc mesh change was 0.0874%. The V0b cosine control now passes as well. The original fixed-ring criterion remains failed. The V0b numerical criteria pass for the 40° pressure arc, which remains a synthetic boundary assumption. There is no unique identification of contact pressure, steel response or life.

Before a new run, execute `python tests/check_elastic.py` in the same DOLFINx environment. An optional mesh.npz path tests a saved mesh directly. This checks uniaxial elasticity, inversion of the three-dimensional compliance, the zero-damage C tangent, two full stiffness matrices and a spatially nonuniform assembly. Keep earlier output for provenance only.
