# Figure 6(a) double-pass phase audit

Diagnostic only. The production phase function, Joint-SPDC source, approved Figure 6(a) files, and the two earlier correction folders were left unchanged. Case A calls the production phase map. Case B rescales that map in memory so the effective multiplier is 1, then restores the production function. At Δz = 0 the quadratic term is identically zero, so the scale changes only the transverse term.

## Where the factor enters

Figure 6(a) reaches the phase through `run_theory_iminus` → `run_forward_case` → `optics._optical_intensity`. The live function is `idler_lens_misalignment_phase_map` in `optics.py`.

| Step | Location | What happens |
| --- | --- | --- |
| Single-pass prism | `optics.py` 1855–1858 | `φ_lin = 2π (Δx x + Δy y) / (λ_eq f_c)` is added to the Haidinger quadratic |
| One multiplication | `optics.py` 1845 and 1880 | Single-crystal Config C sets `pass_factor = 2`; two-crystal sets 1. Then `phi = pass_factor * phi` once |
| One application to the seed | `optics.py` 2971–2987 and 3190–3191 | The map is built when the lens is shifted or defocused, then `t_object_for_seed *= exp(i φ)` once |
| Coupling | `optics.py` 1002–1013 and 1143 | `t_seed = √(η_mode η_i) t_object` with a real scale. `C12 = a_s a_i √[n1(1+n1)n2(1+n2)]`, linear in that seed |
| Intensity | `optics.py` 1271–1285 | `I_minus = (N1+N2)/2 − Re[C12 exp(i(θ+Δφ))]` with θ = π |

`qiup_digital_twin_full.py` 12827 and 12862 repeat the same formula. Figure 6(a) does not call that copy.

The legacy addition at `optics.py` 3468–3472 sits in the non-physical branch. The physical branch builds `I_minus` at 3437–3447 and does not reach it.

## What is counted once

The expression before `pass_factor` is one thin-lens traversal. A lens of focal length `f`, decentered by `Δ`, has prism term `(2π /(λ f)) Δ·r`. The camera-plane form replaces `λ` by `λ_eq = λ_s²/λ_i` and `f` by `f_c = F2 = 150 mm`. That expression does not already contain a round trip.

Config C is single-crystal (`two_crystal = false`), far-field, phase law `P11_lambda_eq`. The measured slope of the production map is 2.000 times the single-pass formula at every nonzero Δx. After a linear fit the residual is at most `3.6×10⁻¹⁴` rad. `d(Δz=0) = 0`, so the quadratic term contributes nothing to this figure.

The complex object propagator does not add another lens pass. `architecture_object_transfer` (`optics.py` 2516–2713) builds the clear-object field `t_forward * t_backward`. Both Config C transforms are `identity` (`setup_config_c_lab_v1.yaml` 106–107), and the Figure 6(a) object is `T = 1`, `φ = 0`, so this product is 1. The lens shift is not an argument of that function. `idler_return_phase` and the operating phase φ = π are spatially uniform pistons (`optics.py` 3162–3189) and do not change the fringe period.

So the implementation applies two physical lens traversals as one numerical factor, on a formula that is one traversal. It does not multiply a round-trip phase by two a second time.

`verification/config_c/transverse_lens/derivation.py` 14–27 states the same model: `g_rt = 2` because the idler traverses the decentered lens outbound and back, and the linear term doubles. The code matches that statement. A different bookkeeping, in which the return samples the lens at the inverted coordinate, would cancel the odd prism term. The present propagator does not implement that cancellation.

## Dimensions

`λ_s = 810 nm`, `λ_i = 1550 nm`, so `λ_eq = 423.2903225806452 nm`. `f_c = 150 mm`. Camera coordinates are `x = (column − center) × 13 µm`, and `internal_camera_sampling_pixel_um` is the same 13 µm. Display `rot90` and the fixed crop do not resample.

`Δx · x` and `λ_eq · f_c` are both length². The phase is dimensionless. The spatial frequency carried into `I_minus` is

`κ = g |Δx| / (λ_eq f_c)`.

With `g = 2` this predicts 0.630, 0.945, 1.260, 1.890, and 5.670 cycles/mm at 20, 30, 40, 60, and 180 µm. The extracted Case A frequencies sit on that line (1.287 vs 1.260 at 40 µm; 5.677 vs 5.670 at 180 µm). The few-percent difference at the coarser fringes is the finite number of crest samples inside the illuminated window.

## Diagnostic images

Same Joint-SPDC model, `I_minus`, φ = π, `delta_L_mm = 0`, Δz = 0, and the same mechanical displacements. Crests use the corrected column-mean rule: merge flat tops, keep a crest only when its prominence is at least 25% of the brightest crest in that frame, `f = 1 / mean adjacent spacing`.

Case A reproduces the corrected simulation frequencies digit for digit, and the Δx = 0 display mean is 0.1839047. The two Δx = 0 images are identical, because a centered lens does not build the phase map. After the runs the production map again reports `pass_factor = 2`.

At `p_rt = 1`, Δx = 20 µm is one broad lobe (one accepted crest). At 30 µm the side bands reach 0.200 of the central crest and stay under the 25% gate, so they are recorded as rejected edge lobes. Those two frames have no adjacent-center frequency. The gate was not lowered.

## Comparison

Δx = 0 is the aligned-reference value 0 cycles/mm in every column. The experimental periodic frequency at Δx = 0 is undefined.

| Δx (µm) | Experiment | p_rt = 2 | p_rt = 1 | Analytical g = 2 | Analytical g = 1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 0 |
| 20 | 0.429938 | 0.696136 | — | 0.629985 | 0.314993 |
| 30 | 0.549472 | 0.967586 | — | 0.944978 | 0.472489 |
| 40 | 0.785464 | 1.287416 | 0.689893 | 1.259971 | 0.629985 |
| 60 | 0.968635 | 1.915097 | 0.979912 | 1.889956 | 0.944978 |
| 180 | 3.043022 | 5.676980 | 2.859594 | 5.669867 | 2.834934 |

Units are cycles/mm. Crest counts are 1, 3, 3, 5, 7, 21 for `p_rt = 2` and 1, 1, 1, 3, 3, 11 for `p_rt = 1`.

On all five displaced points, `p_rt = 2` has MAE 0.9533 cycles/mm and RMSE 1.2908 cycles/mm.

`p_rt = 1` has no periodic frequency at 20 and 30 µm, so it cannot be scored on those five points. On the three displacements where both cases have a measured period (40, 60, 180 µm):

| Case | MAE | RMSE |
| --- | ---: | ---: |
| p_rt = 2 | 1.3608 | 1.6417 |
| p_rt = 1 | 0.0968 | 0.1196 |

## Interpretation

`p_rt = 2` is the single numerical statement of two lens traversals. The audit did not find a second multiplication. Replacing it by 1 removes that intended factor. The fringe frequency then falls by about two, and the error against experiment on the three measurable points becomes smaller.

That smaller error does not identify an implementation defect. The experimental ratio to the `p_rt = 2` frequencies is 1.62–1.98 across the five displacements, and the `p_rt = 1` points that can be measured lie slightly below the experimental frequencies. The factor is not selected from that comparison. The manuscript figure and the phase formula stay as they are.
