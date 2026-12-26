# Experimental fringe-center correction for Figure 6(a)

Generated: 2026-11-09T07:29:00.138329+00:00

The Joint-SPDC model, `optics.py`, `setup_params.py`, the original TIFFs, and the approved `article figures/Figure6a_*` files were not modified. Simulated frequencies are the approved table values (`I_minus`, φ = π, `delta_L_mm` = 0, Δz = 0).

## Cause of the missed and false candidates

The approved experimental detector builds a 720-bin profile along the fringe normal and sets the minimum peak separation to 0.45 of the FFT period **in those bins**. `scipy.signal.find_peaks` is then called after non-finite bins have been removed. Distance is therefore counted in the compressed sample index, not in the bins the threshold was written for.

At Δx = 40 µm that compression puts the leftmost broad maximum 80 samples from the next crest. The gate is 81 samples, so the center is rejected. On the uniform grid the same crest is 126 bins, or 79 px, from its neighbour: 0.70 of the 113 px broad period, and outside a true 0.45-period exclusion zone. Its prominence (about 7200 ADU) is above the 6% range gate (about 1500 ADU). The miss is the distance unit, not a weak fringe and not a fine diagonal stripe.

The red × marks that remain rejected after the correction are narrow notches on an already accepted crest, or a low-prominence edge wiggle. They fall inside the 0.45-period separation. They are not additional broad fringes.

Re-running the compressed detector on these TIFFs reproduces the approved experimental counts (1, 2, 3, 3, 5, 16). The uniform-grid distance changes only Δx = 40 µm, from 3 centers to 4. No count was set in advance.

## Fine diagonal versus broad fringes

On the Δx = 0 µm reference, the fine diagonal carrier peaks at radius 21.0 cycles/frame, normal -25.3°, period 21.1 px. It is already present with no lens displacement. The reference was used only to measure that carrier. It was not subtracted.

For every nonzero displacement the broad-fringe normal returned by the low-frequency orientation estimate is 0° or 180° (the same vertical-fringe axis). That axis is about 25° away from the fine diagonal, so the profile is not taken along the fine stripes. Averaging across the illuminated mask along each fringe, followed by the existing Gaussian σ = clamp(period/8, 1, 6) px, suppresses the crossing diagonal before the peak pick. σ = 6 px leaves a broad fringe of period 80–200 px intact and does not merge the ~25 px fringes at 180 µm (the cap falls to σ ≈ 5 px there).

## Files

Directory: `H:\Quantum AI\Digital Twin\code\DT version 3.4.2 4 Nov\exp data\lens drift\witout object\T drift`
Reference stage x₀ = 4.340 mm. Pixel pitch = 13.0 µm.

| Δx (µm) | Stage (mm) | TIFF files | Unique SHA-256 | Duplicates excluded |
|---:|---:|---:|---:|---:|
| 0 | 4.340 | 4 | 4 | 0 |
| 20 | 4.360 | 3 | 3 | 0 |
| 30 | 4.370 | 3 | 3 | 0 |
| 40 | 4.380 | 3 | 3 | 0 |
| 60 | 4.400 | 3 | 3 | 0 |
| 180 | 4.520 | 2 | 2 | 0 |

No dark frame was subtracted and no per-condition intensity normalisation was applied. Display limits in the figures are a shared 99.5th-percentile grey scale.

## Detection settings

- Illuminated mask: pixels at least 12% of the image peak after the minimum is removed.
- Profile: 720 uniform bins along the fringe normal.
- Orientation and pre-smoothing: the existing manuscript functions (`estimate_normal_deg`, `adaptive_smooth_sigma_px`).
- Prominence gate: max(6% of the profile range, 2% of the profile standard deviation).
- Minimum separation: 0.45 × the profile-FFT period, in **uniform profile bins**.
- Reported frequency: 1 / mean adjacent-center spacing. The FFT period is only the separation gate.
- Δx = 0 µm plotted value 0 cycles/mm is the aligned-reference convention. The periodic frequency is not measurable (one center).

## Centers

### Δx = 0 µm

Normal -90.0°; separation from the fine diagonal 64.7°; σ = 6.00 px; FFT period gate = 360.4 bins (0.375 cycles/mm, diagnostic only); prominence gate = 1699.4; minimum distance = 162 uniform bins; mask fraction = 0.834.

| Index | Row (px) | Column (px) | u (mm) | Prominence | Width (px) | Width (mm) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 219.0 | 224.6 | 2.920 | 23096 | 234.7 | 3.052 |

No rejected candidates above the loose 2% prominence floor.

Periodic fringe frequency: not measurable.

### Δx = 20 µm

Normal 180.0°; separation from the fine diagonal 25.3°; σ = 6.00 px; FFT period gate = 360.3 bins (0.340 cycles/mm, diagnostic only); prominence gate = 1585.7; minimum distance = 162 uniform bins; mask fraction = 0.839.

| Index | Row (px) | Column (px) | u (mm) | Prominence | Width (px) | Width (mm) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 208.8 | 98.9 | 1.285 | 25041 | 57.0 | 0.740 |
| 2 | 208.8 | 277.8 | 3.611 | 23447 | 169.8 | 2.207 |

Rejected candidates:

- column 226.3 px, prominence 3118, width 0.5 px: closer than the minimum separation of 162 uniform bins (0.45 of the broad-period estimate) to a taller maximum
- column 225.1 px, prominence 1105, width 2.7 px: prominence 1105.2 is below the gate 1585.7 (6% of the profile range)
- column 113.3 px, prominence 16009, width 20.3 px: closer than the minimum separation of 162 uniform bins (0.45 of the broad-period estimate) to a taller maximum

Mean spacing 2.3259 mm (sd 0.0000 mm, cv 0.000). f_fringe = 0.4299 cycles/mm.

### Δx = 30 µm

Normal 0.0°; separation from the fine diagonal 25.3°; σ = 6.00 px; FFT period gate = 239.9 bins (0.511 cycles/mm, diagnostic only); prominence gate = 1334.4; minimum distance = 107 uniform bins; mask fraction = 0.853.

| Index | Row (px) | Column (px) | u (mm) | Prominence | Width (px) | Width (mm) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 210.3 | 105.8 | 1.375 | 21573 | 61.1 | 0.794 |
| 2 | 210.3 | 233.2 | 3.032 | 18054 | 75.2 | 0.978 |
| 3 | 210.3 | 385.8 | 5.015 | 10198 | 57.7 | 0.750 |

Rejected candidates:

- column 22.9 px, prominence 1188, width 20.5 px: prominence 1188.2 is below the gate 1334.4 (6% of the profile range)

Mean spacing 1.8199 mm (sd 0.1632 mm, cv 0.090). f_fringe = 0.5495 cycles/mm.

### Δx = 40 µm

Normal 180.0°; separation from the fine diagonal 25.3°; σ = 6.00 px; FFT period gate = 180.1 bins (0.680 cycles/mm, diagnostic only); prominence gate = 1487.1; minimum distance = 81 uniform bins; mask fraction = 0.861.

| Index | Row (px) | Column (px) | u (mm) | Prominence | Width (px) | Width (mm) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 207.7 | 34.2 | 0.445 | 7183 | 30.4 | 0.395 |
| 2 | 207.7 | 113.3 | 1.473 | 16818 | 21.0 | 0.272 |
| 3 | 207.7 | 225.7 | 2.934 | 23585 | 48.6 | 0.631 |
| 4 | 207.7 | 328.0 | 4.264 | 16326 | 70.5 | 0.917 |

Rejected candidates:

- column 226.9 px, prominence 11211, width 13.5 px: closer than the minimum separation of 81 uniform bins (0.45 of the broad-period estimate) to a taller maximum
- column 208.7 px, prominence 4076, width 21.9 px: closer than the minimum separation of 81 uniform bins (0.45 of the broad-period estimate) to a taller maximum
- column 112.1 px, prominence 20917, width 25.4 px: closer than the minimum separation of 81 uniform bins (0.45 of the broad-period estimate) to a taller maximum

Mean spacing 1.2731 mm (sd 0.1811 mm, cv 0.142). f_fringe = 0.7855 cycles/mm.

### Δx = 60 µm

Normal 180.0°; separation from the fine diagonal 25.3°; σ = 6.00 px; FFT period gate = 120.1 bins (1.020 cycles/mm, diagnostic only); prominence gate = 1558.8; minimum distance = 54 uniform bins; mask fraction = 0.843.

| Index | Row (px) | Column (px) | u (mm) | Prominence | Width (px) | Width (mm) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 209.7 | 63.1 | 0.820 | 18062 | 38.6 | 0.501 |
| 2 | 209.7 | 132.1 | 1.718 | 23568 | 39.6 | 0.515 |
| 3 | 209.7 | 208.1 | 2.705 | 16237 | 38.6 | 0.501 |
| 4 | 209.7 | 287.2 | 3.734 | 14758 | 42.9 | 0.558 |
| 5 | 209.7 | 380.7 | 4.950 | 18612 | 48.0 | 0.624 |

Rejected candidates:

- column 226.9 px, prominence 6444, width 6.4 px: closer than the minimum separation of 54 uniform bins (0.45 of the broad-period estimate) to a taller maximum
- column 225.7 px, prominence 3731, width 0.4 px: closer than the minimum separation of 54 uniform bins (0.45 of the broad-period estimate) to a taller maximum
- column 112.1 px, prominence 7801, width 5.9 px: closer than the minimum separation of 54 uniform bins (0.45 of the broad-period estimate) to a taller maximum

Mean spacing 1.0324 mm (sd 0.1161 mm, cv 0.112). f_fringe = 0.9686 cycles/mm.

### Δx = 180 µm

Normal 180.0°; separation from the fine diagonal 25.3°; σ = 5.00 px; FFT period gate = 40.0 bins (3.061 cycles/mm, diagnostic only); prominence gate = 1294.4; minimum distance = 18 uniform bins; mask fraction = 0.856.

| Index | Row (px) | Column (px) | u (mm) | Prominence | Width (px) | Width (mm) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 208.9 | 46.8 | 0.608 | 2929 | 9.7 | 0.126 |
| 2 | 208.9 | 70.0 | 0.910 | 5291 | 11.8 | 0.154 |
| 3 | 208.9 | 93.2 | 1.212 | 17979 | 74.3 | 0.966 |
| 4 | 208.9 | 117.1 | 1.522 | 7168 | 9.9 | 0.128 |
| 5 | 208.9 | 142.2 | 1.848 | 7342 | 12.0 | 0.156 |
| 6 | 208.9 | 164.8 | 2.142 | 7181 | 12.0 | 0.156 |
| 7 | 208.9 | 191.2 | 2.485 | 6650 | 12.1 | 0.157 |
| 8 | 208.9 | 215.0 | 2.795 | 20797 | 113.2 | 1.471 |
| 9 | 208.9 | 240.1 | 3.122 | 10887 | 16.6 | 0.216 |
| 10 | 208.9 | 267.1 | 3.473 | 7333 | 12.1 | 0.157 |
| 11 | 208.9 | 292.9 | 3.807 | 7173 | 12.4 | 0.162 |
| 12 | 208.9 | 319.9 | 4.158 | 7688 | 12.6 | 0.164 |
| 13 | 208.9 | 345.0 | 4.485 | 8665 | 12.9 | 0.168 |
| 14 | 208.9 | 372.0 | 4.835 | 8554 | 12.1 | 0.158 |
| 15 | 208.9 | 399.0 | 5.186 | 5821 | 11.8 | 0.153 |
| 16 | 208.9 | 425.9 | 5.537 | 2153 | 9.5 | 0.123 |

Rejected candidates:

- column 225.7 px, prominence 1096, width 0.4 px: prominence 1096.5 is below the gate 1294.4 (6% of the profile range)
- column 112.1 px, prominence 4589, width 2.7 px: closer than the minimum separation of 18 uniform bins (0.45 of the broad-period estimate) to a taller maximum
- column 24.8 px, prominence 691, width 7.1 px: prominence 690.6 is below the gate 1294.4 (6% of the profile range)

Mean spacing 0.3286 mm (sd 0.0201 mm, cv 0.061). f_fringe = 3.0430 cycles/mm.

## Fringe-center displacement

δu is the change in detector-column position of a matched bright-fringe center. It is not the mechanical lens displacement Δx. A center without a unique neighbour inside the gate is left unmatched.

| Step (µm) | From | To | u from (mm) | u to (mm) | δu (px) | δu (mm) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 → 20 | 1 |  | 2.920 |  |  |  | unmatched |
| 0 → 20 |  | 1 |  | 1.285 |  |  | unmatched |
| 0 → 20 |  | 2 |  | 3.611 |  |  | unmatched |
| 20 → 30 | 1 | 1 | 1.285 | 1.375 | 6.9 | 0.090 | matched |
| 20 → 30 | 2 | 2 | 3.611 | 3.032 | -44.6 | -0.579 | matched |
| 20 → 30 |  | 3 |  | 5.015 |  |  | unmatched |
| 30 → 40 | 1 | 2 | 1.375 | 1.473 | 7.5 | 0.098 | matched |
| 30 → 40 | 2 | 3 | 3.032 | 2.934 | -7.5 | -0.098 | matched |
| 30 → 40 | 3 | 4 | 5.015 | 4.264 | -57.8 | -0.751 | matched |
| 30 → 40 |  | 1 |  | 0.445 |  |  | unmatched |
| 40 → 60 | 1 | 1 | 0.445 | 0.820 | 28.9 | 0.375 | matched |
| 40 → 60 | 2 | 2 | 1.473 | 1.718 | 18.8 | 0.245 | matched |
| 40 → 60 | 3 | 3 | 2.934 | 2.705 | -17.6 | -0.229 | matched |
| 40 → 60 | 4 |  | 4.264 |  |  |  | unmatched |
| 40 → 60 |  | 4 |  | 3.734 |  |  | unmatched |
| 40 → 60 |  | 5 |  | 4.950 |  |  | unmatched |
| 60 → 180 | 1 |  | 0.820 |  |  |  | unmatched |
| 60 → 180 | 2 |  | 1.718 |  |  |  | unmatched |
| 60 → 180 | 3 |  | 2.705 |  |  |  | unmatched |
| 60 → 180 | 4 |  | 3.734 |  |  |  | unmatched |
| 60 → 180 | 5 |  | 4.950 |  |  |  | unmatched |
| 60 → 180 |  | 1 |  | 0.608 |  |  | unmatched |
| 60 → 180 |  | 2 |  | 0.910 |  |  | unmatched |
| 60 → 180 |  | 3 |  | 1.212 |  |  | unmatched |
| 60 → 180 |  | 4 |  | 1.522 |  |  | unmatched |
| 60 → 180 |  | 5 |  | 1.848 |  |  | unmatched |
| 60 → 180 |  | 6 |  | 2.142 |  |  | unmatched |
| 60 → 180 |  | 7 |  | 2.485 |  |  | unmatched |
| 60 → 180 |  | 8 |  | 2.795 |  |  | unmatched |
| 60 → 180 |  | 9 |  | 3.122 |  |  | unmatched |
| 60 → 180 |  | 10 |  | 3.473 |  |  | unmatched |
| 60 → 180 |  | 11 |  | 3.807 |  |  | unmatched |
| 60 → 180 |  | 12 |  | 4.158 |  |  | unmatched |
| 60 → 180 |  | 13 |  | 4.485 |  |  | unmatched |
| 60 → 180 |  | 14 |  | 4.835 |  |  | unmatched |
| 60 → 180 |  | 15 |  | 5.186 |  |  | unmatched |
| 60 → 180 |  | 16 |  | 5.537 |  |  | unmatched |

Notes on unmatched centers are in `Experimental_Fringe_Displacements.csv`. From 60 µm to 180 µm the median spacing shrinks by a factor of about three, so several new fringes sit between each earlier pair. Those centers are unmatched on purpose.

## Frequency comparison

| Δx (µm) | Previous k | Corrected k | Previous n | Corrected n | Mean spacing (mm) | Flag |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.0000 | 0.0000 | 1 | 1 |  | aligned_reference_convention; periodic frequency not measurable (fewer than two centers) |
| 20 | 0.4299 | 0.4299 | 2 | 2 | 2.3259 | single adjacent spacing; variability not estimable; broad normal is 25° from the fine diagonal |
| 30 | 0.5495 | 0.5495 | 3 | 3 | 1.8199 | spacings mutually consistent; broad normal is 25° from the fine diagonal |
| 40 | 0.7166 | 0.7855 | 3 | 4 | 1.2731 | count changed from 3 to 4 after evaluating min-distance on the uniform profile grid; spacings mutually consistent; broad normal is 25° from the fine diagonal |
| 60 | 0.9686 | 0.9686 | 5 | 5 | 1.0324 | spacings mutually consistent; broad normal is 25° from the fine diagonal |
| 180 | 3.0430 | 3.0430 | 16 | 16 | 0.3286 | spacings mutually consistent; one or more FWHM values exceed the period because a narrow notch distorts the width; broad normal is 25° from the fine diagonal |

Paired nonzero displacements (n = 5): previous MAE = 0.2130, RMSE = 0.2597 cycles/mm; corrected MAE = 0.2268, RMSE = 0.2654 cycles/mm.

The corrected Δx = 40 µm frequency is higher because the recovered outer fringe shortens the mean spacing. That point moves farther from the approved simulation value, which itself is not monotonic at 40 µm. The correction is not a fit to the simulation, and these errors do not support a claim of quantitative experimental validation. The comparison remains semi-quantitative: the experimental images show a real increase in the number of broad vertical fringes with lens displacement, and the center-spacing frequency follows that increase.

## What was checked against the images

- Δx = 0 µm: one broad illumination maximum. The fine diagonal remains in the high-pass residual and is not counted.
- Δx = 20 µm: two broad vertical bands. The notch on the right-hand band stays rejected.
- Δx = 30 µm: three broad bands. The left-edge wiggle stays below the prominence gate.
- Δx = 40 µm: four broad bands. The leftmost is the center the compressed distance gate had removed.
- Δx = 60 µm: five broad bands, unchanged.
- Δx = 180 µm: sixteen centers on the regular vertical comb, unchanged. Two FWHM values are inflated by the notch and are flagged; the center locations still follow the comb.

