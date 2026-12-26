# Simulated fringe-frequency correction for Figure 6(a)

Generated: 2026-11-09T07:50:38.771143+00:00

The Joint-SPDC panels were recomputed with the manuscript settings (`I_minus`, φ = π, `delta_L_mm` = 0, Δz = 0) and were not edited. Display-image mean at Δx = 0 is **0.183905**.

## What was wrong at 40 µm

The unmodified 40 µm image has five bright vertical crests. Their column-mean prominences are 39%, 84%, 100%, 84%, and 39% of the brightest crest, and the four gaps are 0.780, 0.767, 0.780, and 0.780 mm.

The approved extractor kept three of those crests: the center and the two outer ones. The two intermediate crests, each at 84% of the central prominence, were removed by the minimum-separation gate. That gate was computed in uniform profile bins and then applied after empty bins had been deleted, so its physical width exceeded one fringe. The surviving spacing is about two fringe periods, 1.554 mm, which is 0.6435 cycles/mm. That is lower than the 30 µm result, 0.9700 cycles/mm, even though the 40 µm image is the denser pattern.

The same skip removes bright crests at 60 µm (3 kept out of 7) and at 180 µm (11 kept out of 21). At 20 and 30 µm the bright-crest set is the same as before. Two baseline ripples at 30 µm, at 11% of the main-fringe prominence, stay excluded.

## Corrected rule

For every displacement the fringes are vertical, so the profile is the mean of each detector column inside the illuminated mask (8% of peak for Δx ≤ 30 µm, 12% otherwise, as in the approved simulation mask). Samples on one flat crest are one center. A crest is kept when its prominence is at least 25% of the brightest crest in that frame. Frequency is 1 / mean adjacent spacing, using the 13 µm pixel pitch along the column axis. The FFT is not the frequency.

At Δx = 0 the single illumination maximum does not define a periodic frequency. The plotted value 0 cycles/mm is the aligned-reference convention.

## Frequencies

| Δx (µm) | Previous sim n | Corrected sim n | Previous sim k | Corrected sim k | Mean spacing (mm) |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 0.0000 | — | — |
| 20 | 3 | 3 | 0.6970 | 0.6961 | 1.4365 |
| 30 | 3 | 3 | 0.9700 | 0.9676 | 1.0335 |
| 40 | 3 | 5 | 0.6435 | 1.2874 | 0.7768 |
| 60 | 3 | 7 | 0.9534 | 1.9151 | 0.5222 |
| 180 | 11 | 21 | 2.7540 | 5.6770 | 0.1762 |

Corrected experimental frequencies are those from the fringe-center correction. At Δx = 40 µm that value is 0.7855 cycles/mm.

| Δx (µm) | Corrected sim k | Corrected exp k |
|---:|---:|---:|
| 0 | — | — |
| 20 | 0.6961 | 0.4299 |
| 30 | 0.9676 | 0.5495 |
| 40 | 1.2874 | 0.7855 |
| 60 | 1.9151 | 0.9686 |
| 180 | 5.6770 | 3.0430 |

Nonzero pairs (n = 5). Previous simulation against the corrected experiment: MAE = 0.2268, RMSE = 0.2654 cycles/mm.
Corrected simulation against the corrected experiment: MAE = 0.9533, RMSE = 1.2908 cycles/mm.

The errors are larger because the simulated frequencies at 40, 60, and 180 µm had been too low. The experimental frequencies were not adjusted. This comparison does not support a claim of quantitative experimental validation. It does remove the non-physical drop in the simulated curve between 30 and 40 µm.

Mechanical lens displacement Δx and the image-plane motion of a fringe center remain different quantities. This audit measures only the simulated fringe spacing.
