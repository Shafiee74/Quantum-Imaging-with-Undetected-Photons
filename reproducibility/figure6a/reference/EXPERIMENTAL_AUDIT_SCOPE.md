# Table S3 audit scope

The accepted-center and peak-selection records are public in `revision/REV-04_1_2_Transverse_Fringe_Scientific_Assessment/REV04_PEAK_SELECTION_MANIFEST.csv`. The folder `revision/REV-04_Historical_Evidence_9Nov/Figure6a_Experimental_Fringe_Center_Correction/` also includes individual centers and spacings. The original EMCCD frames remain restricted.

## What is public

`Experimental_Frequency_Comparison.csv` is the **derived** Supplementary Table S3
record used by the public Figure 6(a) pipeline:

| Δx (µm) | Accepted experimental centers | Frequency (cycles/mm) |
|---:|---:|---:|
| 0 | 1 | 0 (aligned-reference convention) |
| 20 | 2 | 0.429938017 |
| 30 | 3 | 0.549472354 |
| 40 | 4 | 0.785463685 |
| 60 | 5 | 0.968635059 |
| 180 | 16 | 3.043021563 |

These are **not** historical simulated counts (5/7/21).

## Fixed analysis settings (laboratory re-extraction)

When original EMCCD TIFFs are available locally, the documented algorithm is:

- Group TIFFs by stage position; remove duplicate SHA-256 hashes
- Average distinct 411×453 frames (no dark subtraction / crop / per-frame norm)
- 12% illumination mask; FFT fringe-normal; 720-bin directional profile
- Adaptive smoothing σ = min(6, max(1, P/8)) pixels
- Prominence ≥ max(0.06 × range, 0.02 × std); min separation 0.45 × broad period
- Empty bins interpolated only for spacing on the uniform grid; accepted centers
  must belong to measured bins
- Physical pixel pitch 13 µm
