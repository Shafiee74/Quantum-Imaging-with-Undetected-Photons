# REV-03.3 executive summary

## Submitted baseline (verified)
| | No object | Rabbit |
|---|-----------|--------|
| C_sim (full) | 1.0000 | 0.4083 |
| C_sim (mech. 4-pt) | 1.0000 | 0.4077 |
| C_exp (published) | 0.30855 | 0.18215 |
| C_exp (primary) | 0.30855 | 0.18215 |
| ΔC_residual (primary) | 0.691 | 0.226 |

## Author-approved duplicate handling
- Three `pi2` frames excluded from **without-object** analysis; hash-matched copies retained under `3pi2`.
- **Primary** counts: no-object 41 frames (primary); **38** conservative; with-object 37 frames (verified).
- **Contrast** at extrema (0 and π groups) is **unchanged** between manuscript and primary selection; **π/2 and 3π/2 means shift** (shape analysis updated).

## Mechanical vs ideal quadrature (simulation)
- Rabbit: C_ideal4−C_mech4 ≈ 0.000620 — **negligible** vs residual sim–exp gap.

## Phase-origin diagnostic
- Ranges: no object [0.701, 1.000]; rabbit [0.292, 0.408].
- Experimental contrasts lie **below** minimum simulated 4-pt contrasts (0.701 no-object, 0.292 rabbit); joint single-offset compatibility is **limited** (see phase-origin figure).

## Remaining discrepancy
- Not removed by sampling alignment, duplicate correction, or phase-origin sweep alone.
- Equivalent additive backgrounds (primary): see `REV03_3_EQUIVALENT_BACKGROUND_AND_MODULATION.csv`.
- **Not** measured detector offsets; reference images are **phase-dependent signal**, not background.

Package: `REV03_3_FIGURE5_FINAL_ASSESSMENT_RESULTS.zip`
