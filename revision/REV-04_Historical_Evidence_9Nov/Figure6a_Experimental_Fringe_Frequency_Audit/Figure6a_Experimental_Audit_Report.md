# Experimental fringe-frequency audit for Figure 6(a)

The approved Figure 6(a), the production transverse phase, and the plotted frequencies were not changed. This audit re-executed the experimental center procedure on the original TIFFs.

## Procedure that produced the final frequencies

The frequencies in `article figures/Figure6a_Final_Data.csv` come from `tools/figure6a_experimental_fringe_center_correction.py`, not from the earlier NaN-compressed detector in `tools/c_lab_figure6a_center_spacing.py`.

For each mechanical displacement relative to `x0 = 4.340 mm`:

1. TIFF files in `exp data/lens drift/witout object/T drift` are grouped by the stage position parsed from the filename.
2. Each file is hashed with SHA-256. Duplicate hashes inside a displacement group are excluded. The remaining frames are averaged with no dark subtraction and no per-frame normalization.
3. There is no rectangular crop. Each mean frame is 411 by 453 pixels. The analysis region is the illumination mask: pixels at least 12% of the minimum-subtracted peak. On these frames that mask reaches the image boundary.
4. The fringe normal is the dominant FFT peak of the masked, mean-subtracted image after a 3-pixel Gaussian smooth, inside an annular band that excludes the DC neighborhood. The fine diagonal seen at `Δx = 0` has normal `-25.35°` and is not subtracted. At the nonzero displacements the broad-fringe normal is `0°` or `180°`, about `25.3°` from that diagonal.
5. Masked samples are mean-subtracted, Gaussian-smoothed with sigma `min(6, max(1, period/8))` pixels, and averaged into 720 bins along the fringe normal. The period used for that sigma, and for the later separation gate, is estimated from the unsmoothed profile. Bins with fewer than two samples stay empty.
6. Empty bins are interpolated only so that `find_peaks` measures distance on the uniform grid. A center is retained only when its bin was measured. The prominence gate is the larger of 6% of the profile range and 2% of the profile standard deviation. The minimum separation is 0.45 of the estimated broad period.
7. Frequency is `1 / mean adjacent spacing` of the accepted centers, in cycles/mm, using the 13 µm pixel pitch. At `Δx = 0` only one center is accepted, so no period is defined. The plotted zero is the aligned-reference convention.

The compressed-distance detector, which is not the final procedure, drops the leftmost broad crest at `Δx = 40 µm` because 126 uniform bins become 80 compressed samples, one sample inside a gate of 81. On the uniform grid that crest is kept. Re-running the compressed detector was not used for the numbers below.

## Reconciliation

Recomputing from the accepted centers reproduced the full-precision values in `Figure6a_Final_Data.csv`. The difference is 0 at every displacement.

| Δx (µm) | Centers | Recomputed frequency (cycles/mm) | Published frequency | Difference |
|---:|---:|---:|---:|---:|
| 0 | 1 | not defined | not defined | 0 |
| 20 | 2 | 0.429938017269177 | 0.429938017269177 | 0 |
| 30 | 3 | 0.5494723539090378 | 0.5494723539090378 | 0 |
| 40 | 4 | 0.7854636853956116 | 0.7854636853956116 | 0 |
| 60 | 5 | 0.9686350586696871 | 0.9686350586696871 | 0 |
| 180 | 16 | 3.043021562625383 | 3.043021562625383 | 0 |

The six-decimal values quoted in the task are these frequencies rounded. No value was adjusted to force agreement.

## Robustness

The same profiles were reprocessed with three changes that stay close to the adopted rule: prominence fraction 0.04 and 0.08 instead of 0.06, minimum separation 0.35 and 0.55 of a period instead of 0.45, and the adopted gates with smoothing removed. Thresholds were not selected to improve agreement with the simulation.

Prominence fractions 0.06 and 0.08, and both neighboring separation fractions, leave every displacement unchanged. Lowering the prominence fraction to 0.04 changes only `Δx = 30 µm`: the left-edge candidate has prominence 1188 ADU, about 5.3% of the profile range, so it is below the adopted gate of 1334 ADU and above a 4% gate. Accepting it gives 4 centers and 0.635981 cycles/mm instead of 3 centers and 0.549472 cycles/mm.

Removing the Gaussian smooth also changes three displacements. At 30 µm the count becomes 4 and the frequency becomes 0.629447 cycles/mm. At 40 µm the count stays 4, but the centers move enough to change the frequency from 0.785464 to 0.806134 cycles/mm. At 180 µm the count becomes 17 and the frequency becomes 3.053765 cycles/mm. The 20 and 60 µm results are unchanged without smoothing.

Across this range the frequencies still increase from 20 µm to 180 µm. The 30 µm result is the sensitive one: it depends on rejecting a weak left-edge peak and on the adopted smooth. The 40, 60, and 180 µm counts do not move when the prominence or separation gate is varied by the amounts above.

## Proposed Table S3

**Table S3.** Experimental broad-fringe centers used for Figure 6(a). Each entry is the mean of the unique EMCCD frames at that idler-lens displacement. Centers are maxima of the masked, mean-subtracted profile taken along the estimated fringe normal. A maximum is accepted when its prominence is at least 6% of the profile range and it is separated from a taller maximum by at least 0.45 of the estimated broad period. Frequency is the reciprocal of the mean adjacent-center spacing. The zero-displacement entry is the aligned-reference convention because the frame does not contain two displacement-induced centers.

| Δx (µm) | Unique frames | Accepted centers | Mean spacing (mm) | Frequency (cycles/mm) |
|---:|---:|---:|---:|---:|
| 0 | 4 | 1 | — | 0 (reference) |
| 20 | 3 | 2 | 2.325917 | 0.429938 |
| 30 | 3 | 3 | 1.819928 | 0.549472 |
| 40 | 3 | 4 | 1.273133 | 0.785464 |
| 60 | 3 | 5 | 1.032381 | 0.968635 |
| 180 | 2 | 16 | 0.328621 | 3.043022 |

**Robustness note for the supplement.** Repeating the measurement with prominence fractions 0.04–0.08 and separation fractions 0.35–0.55 leaves the 20, 40, 60, and 180 µm frequencies unchanged. The only change inside that prominence range is at 30 µm, where a 4% gate admits one additional left-edge peak and raises the frequency from 0.549 to 0.636 cycles/mm. Omitting the profile smooth changes the 30, 40, and 180 µm estimates, by at most 0.080 cycles/mm at 30 µm. These checks describe sensitivity to the stated selection rules. They were not used to adjust the tabulated frequencies toward the simulation.

## Files

- `Figure6a_Experimental_Fringe_Frequency_Audit/Figure6a_Experimental_Fringe_Centers_Audit.csv` — every candidate, its acceptance, TIFF names and SHA-256 checksums, mask bounds, and the recomputed frequency.
- `Figure6a_Experimental_Fringe_Frequency_Audit/Figure6a_Experimental_Robustness.csv` — the threshold and smoothing variants.
- `Figure6a_Experimental_Fringe_Frequency_Audit/Figure6a_Experimental_Fringe_Profiles.png` — accepted centers as filled markers and rejected candidates as open markers.

## What was not missing

The final selector is present in `tools/figure6a_experimental_fringe_center_correction.py` and was run again on the TIFF means. No crop boundary, prominence value, or center coordinate was inferred from the published frequency alone.
