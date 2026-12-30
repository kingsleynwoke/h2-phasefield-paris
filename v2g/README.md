# Twelve more air cycles, with no cycle jump

All six calculations reached valley 24. Across the 960 accepted phases there were ten invocations of the existing damage-solver recovery. Of 129 specified comparisons, 85 passed. The two integral quantities M and the doubled local term L passed all seven discretisation comparisons individually. They measure different changes. The 0.90 contour and the load-line estimate each passed four. Contour sensitivity to the level failed all twelve comparisons. No length reading is promoted to a growth rate.

To regenerate in the V1K environment after V2C, with its field files present and a fresh g2run, use the same serial variables and commands as V2B.

    mkdir g2run
    for d in c2run/h*_R[48]; do
      micromamba run -p "$PWD/env" python pathwork/v2g/direct.py "$d" g2run
    done

To check without running the solver, extract both V2G field archives at the same root as the earlier V2 field archives and the primary archive. With the V2B analysis environment run the following.

    mkdir check_g
    OPENBLAS_NUM_THREADS=1 python pathwork/v2g/report.py . check_g

The opening outputs and all length changes in windows.csv are in micrometres. The field D is the cycle increment in MPa. Peak strain is dimensionless. Control is the damage at ell/2 on the symmetry plane. The 'attempts' column in status.csv counts accepted phase records. The additional recovery calls are listed separately. The same cases are used in V2O–P.
