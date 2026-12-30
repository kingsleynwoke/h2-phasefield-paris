# V2F | Where does the stiffness change originate?

With the nominal radius ell, the contribution assigned to the near field is 95.34–97.75% across the eight comparisons. The weight is unity to ell (0.4 mm) and tapers linearly to zero at twice that distance. This does not mean that all of this change occurred inside a hard 0.4 mm circle. At half the nominal radius the minimum is 88.09% and seven of eight comparisons exceed 90%. Doubling the nominal radius gives 98.85–99.28%. The maximum absolute interaction is 0.0335 micrometres in inferred length units.

At the finer resolution from valleys two to twelve, the up-minus-down change in probe length is 1.335 micrometres. The near contribution is +1.349 and the far contribution is −0.014 micrometres. Thus the loss of agreement survives after the far-field effect is removed. This calculation describes a counterfactual substitution of damage in the same model. It gives no independent measurement of the crack and no fraction attributable to a physical micromechanism.

## Reproduction

Unpack the V2D archive, the six field archives and this addendum together in one directory. For the arithmetic check alone only this addendum is needed.

    mkdir independent_f
    python pathwork/v2f/check.py . independent_f

To repeat in the V2D solver environment, copy the earlier files and pathwork to a clean root without the f2run and f2retry directories. Use the same single-thread settings.

    mkdir f2run f2retry
    for j in 8 16; do
      for side in up down; do
        micromamba run -p "$PWD/env" python pathwork/v2f/region.py . f2run "$j" "$side"
      done
    done
    micromamba run -p "$PWD/env" python pathwork/v2f/retry.py . f2retry

The first fine up solve was rejected during the fifth comparison. The retry repeated all six cases on that mesh. It first reproduced the original failure, then converged using the previous displacement as an initial guess without changing the material state or using any substeps. The checker compares the four original completed rows with the repeat. If the original run on another system completes without rejection, retain that run in a separate folder and use the checker without f2retry. Solver behaviour near nondifferentiable spectral transitions may vary.
