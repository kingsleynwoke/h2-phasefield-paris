# Paper 01 | How much of a published analysis interval is covered?

The CRES report (2013) describes its procedure on printed pages 40–41, [Eqs. 5.1–5.6](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=914096). An optical precrack measurement anchors the compliance relation. The authors report using 0.28 mm increments for analysis, followed by a seven-point polynomial procedure. This is a specific campaign's analysis choice. It does not impose a universal minimum extension. The initial optical measurement cannot also serve as an independent later growth observation.

## What was calculated

Let p(C) denote the CRES polynomial for a/W evaluated at u = 1/(1+sqrt(C)). We obtained C_i by inverting the original estimates a_i/W, then used the ratio s = p^{-1}(0.5)/C_ref for that path. The reported difference is W times [p(s C_i) - 0.5]. The numerical reference is the prescribed slit or the second valley. We had neither optical measurements nor the reported settling and averaging history for the numerical specimens. This calculation only tests a one-point adjustment to the observation formula. The equivalent modulus in the CSV is s times the plane-strain modulus. Nothing is refitted inside the material model.

## What changed

Across the six cyclic paths the adjusted stiffness-equivalent advance over valleys two to twelve was 13.11–14.59 micrometres. The largest covers 5.21% of one 280 micrometre analysis interval. There are zero complete intervals on every path. The fine diagonal comparison still failed at 10.21%. The sharp-slit and relaxed-seed controls passed all 36 known increments, with maximum errors 0.0752% and 4.307% respectively. The eight changes under frozen damage were within 0.077% of the cyclic changes. These results concern numerical observation, not physical extension.

## Reproduction and status

Use the extracted Paper01_V2D.zip as the working directory. Copy this directory under pathwork/v2e. No field archive is required for this calculation. With the V2B postprocessing environment run the following.

    mkdir rescaled
    python pathwork/v2e/calibrate.py . rescaled
    cmp rescaled/calibrated.csv pathwork/v2e/results/calibrated.csv
    cmp rescaled/tests.csv pathwork/v2e/results/tests.csv

The length coverage is insufficient for a direct reproduction of the published rate calculation. No extrapolation of early cycle increments is warranted. Carry the interval and estimator forward in the design of the next direct-cycle study. Do not silently relax the 10% criterion. Before attributing the fine-grid difference to the measurement, identify how much of the stiffness change originates inside and outside the immediate tip area. The existing study still requires a converged propagation interval, heat-specific calibration, independent published comparisons and the evolving hydrogen runs.
