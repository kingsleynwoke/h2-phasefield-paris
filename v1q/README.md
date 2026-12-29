# Air reference check for Paper 01 | V1Q

Exploratory addendum after the V1P archive. This is a digitisation check only. No inputs were changed in V1P.

## Source and reading

Drexler, Slifka, Lauria, Connolly and Amaro (2016), PHMSA report DTPH5615X00004, [The Effect of Pressurized Hydrogen Gas on the Fatigue Properties of Welds in X52 and X70 Pipelines](https://primis-uat.phmsa.dot.gov/rd/FileGet/16387/Final_Report.pdf). See printed pp. 15–17, PDF pages 20–22. Figure 10B plots a light blue Air line in the modern X52 panel. Figure 10C shows the corresponding X70A comparison. Figure 12 distinguishes the X70A and X70B base-metal air fits from weld and heat-affected-zone measurements. Only the darker X70A BM air fit was read there. No weld symbols or hydrogen curves were used. Figure 10 shows 34 MPa hydrogen data with air comparisons. The pressure describes the hydrogen tests. The air lines cannot be used to assign a pressure to air or to establish identical test histories. The repeated X70A comparison counts once.

The report PDF was rendered at 1224 x 1584 pixels per page, origin at the upper left. Both axes are logarithmic. Mark left and right at 5 and 50 MPa sqrt(m), top and bottom at 1e-2 and 1e-6 mm/cycle. The source file gives the manually estimated axis positions and ordinate centres at the nearest integer columns. Inspect Figure 12 with care at 14 because weld symbols are close to the fitted line. For column x = left + log10(ΔK/5)(right - left) and ordinate y, use log10(r) = -6 + 4(bottom - y)/(bottom - top). The perturbation ranges combine ±2 pixels on the ordinate with ±1 pixel on each vertical axis limit. These analyst choices exclude horizontal registration, fit error, specimen scatter and the uncertainty of the source measurements. They are sensitivity checks only. The CSV keeps computational precision. Round to two significant digits for use.

## Result

| ΔK in MPa sqrt(m) | Modern X52, 10B | X70A, 10C | X70A, 12 | Retired reference |
| --- | ---: | ---: | ---: | ---: |
| 14 | 1.57 | 1.52 | 1.49 | 3.30 |
| 16 | 2.50 | 2.43 | 2.43 | 4.93 |
| 18 | 3.73 | 3.70 | 3.71 | 7.02 |
| 20 | 5.46 | 5.34 | 5.30 | 9.62 |

Each entry is a rate in units of 1e-5 mm/cycle. The last column is reconstructed solely for comparison from checks/reproduce.py in Paper01_V1P.zip. The untraced coefficient 1.03e-8 multiplied by 2.78/2.38 and ΔK cubed must stay excluded from calibration. At 18 its rate is about 1.9 times the plotted air lines. The two X70A readings agree within 2.1 percent over the four ranges. Agreement checks the transcription and cannot establish independence. The old reference exceeds even the upper ordinate perturbation at every point.

Run python read_air.py to rebuild air.csv. No external packages or downloaded PDFs are required to recompute the transformations from the saved coordinates. Reading the original figure is necessary to verify the coordinates.

## Consequence for the growing-crack study

Use these lines as reference trends only. Fitting the endpoints and scoring the middle of the same fitted line cannot demonstrate predictive performance. The source does not establish a matching air J-resistance curve. Keep material, crack orientation, test geometry and loading history explicit before inferring an intrinsic fracture energy. No growth simulation was run for V1Q.
