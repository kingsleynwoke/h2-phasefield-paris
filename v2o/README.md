# Testing the translation assumption

Use the full field archives with the main package. The driver forward.py imports triangle integration from boxes.py. Run the following in a fresh output directory with NumPy.

    mkdir check_o
    OPENBLAS_NUM_THREADS=1 python pathwork/v2o/forward.py . check_o
    OPENBLAS_NUM_THREADS=1 python pathwork/v2p/sampling.py . check_o

The first uniform sampling implementation in boxes.py was interrupted during a workspace restart. It is included to explain the earlier arithmetic, with no conclusions taken from incomplete outputs. Use forward.py for all reported continuous-shift results. It bounds every candidate, including unsampled values, by interval subdivision. For each cell span it uses a quadratic Bernstein representation of the derivative of the translated box integrals. The largest sum of absolute coefficients at a common Bernstein index bounds the sum of absolute derivatives by convexity. Taking the relative error at the midpoint minus the bound times the interval half-width gives a lower bound. Stop a branch when its bound is within 0.0001 of or above the best sampled value. Values are computed in floating point without outward-rounded interval arithmetic. The shift reported at a sample minimises the sampled objective only.

The single rectangle can fit the total. The necessary spatial tests detect failure of that interpretation. The rigid test includes part of the seeded wake. The flat model uses a constant continuation of the tip section behind it. The witness test drops boxes where pointwise irreversibility might change a translated value. Its objective can bound the error from below but cannot certify agreement. A one-column witness cannot test shifts above a cell and was omitted. The hypotheses here are much stronger than propagation with process-zone evolution. Do not equate any recovered shift with a measured crack extension.
