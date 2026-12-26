# Figure 6(a) prominence-gate sensitivity

The saved candidate `I_minus` images were remeasured. The physical phase model and the intensity pixels were not regenerated. The 25% measurement on those same pixels reproduces the saved candidate centers exactly.

The detector is otherwise unchanged: the illumination mask is still 8% of the peak for Δx ≤ 30 µm and 12% above that, the column profile is unsmoothed, the peak distance is one sample, flat crests still merge when the valley stays above 98% of the lower sample, and the pitch is 13 µm. The only change is a uniform relative-prominence gate of 20% at every displacement.

## What the gate changes

Lowering the gate from 25% to 20% changes one frame. At Δx = 30 µm the two side crests, each at 23.1% of the central crest, become accepted. No other displacement gains or loses a center.

The weaker features the gate still rejects are the outer lobes at Δx = 60 µm (11.5%) and Δx = 180 µm (7.3%). At Δx = 30 µm there is no additional crest below the side bands. At Δx = 20 µm the column profile has one maximum and no rejected crest.

## Centers at the 20% gate

| Δx (µm) | Crests | Column (px) | u (mm) | Relative prominence |
| ---: | ---: | --- | --- | --- |
| 0 | 1 | 228 | 2.964 | 1.00 |
| 20 | 1 | 227 | 2.951 | 1.00 |
| 30 | 3 | 96, 228, 359 | 1.248, 2.964, 4.667 | 0.231, 1.00, 0.231 |
| 40 | 3 | 121, 227, 334 | 1.573, 2.951, 4.342 | 0.464, 1.00, 0.464 |
| 60 | 3 | 151, 227, 304 | 1.963, 2.951, 3.952 | 0.735, 1.00, 0.735 |
| 180 | 11 | 98 … 357, step about 26 px | 1.274 … 4.641 | 0.301 … 1.00 |

Adjacent spacings at 20%:

| Δx (µm) | Spacings (mm) | Mean (mm) | Frequency (cycles/mm) |
| ---: | --- | ---: | --- |
| 0 | — | — | aligned reference |
| 20 | — | — | unavailable |
| 30 | 1.716, 1.703 | 1.7095 | 0.584966 |
| 40 | 1.378, 1.391 | 1.3845 | 0.722282 |
| 60 | 0.988, 1.001 | 0.9945 | 1.005530 |
| 180 | 10 intervals, sd 0.0039 mm | 0.3367 | 2.970003 |

Δx = 0 remains the aligned-reference convention. Δx = 20 µm still has one center, so its image-derived frequency is unavailable rather than zero. Δx = 30 µm now has three centers. The two spacings differ by one pixel.

## Frequency comparison

Experimental frequencies are the corrected measurements and were not refit. Image-derived frequencies below are unavailable wherever fewer than two centers were accepted.

| Δx (µm) | Centers, 25% | κ, 25% | Centers, 20% | κ, 20% | Experiment |
| ---: | ---: | --- | ---: | --- | --- |
| 0 | 1 | reference | 1 | reference | reference |
| 20 | 1 | unavailable | 1 | unavailable | 0.429938 |
| 30 | 1 | unavailable | 3 | 0.584966 | 0.549472 |
| 40 | 3 | 0.722282 | 3 | 0.722282 | 0.785464 |
| 60 | 3 | 1.005530 | 3 | 1.005530 | 0.968635 |
| 180 | 11 | 2.970003 | 11 | 2.970003 | 3.043022 |

## Visual check

On the column profiles, every accepted marker sits on a local bright maximum that returns to the baseline before the next accepted maximum. At 30 µm the side bands are separated from the central band by dark gaps that reach the baseline; they are the next bright fringes, not shoulders of the central envelope. At 20 µm the profile is a single smooth lobe. The rejected marks at 60 and 180 µm sit on low baseline ripples outside that comb.

## Recommendation

The uniform 20% gate can be adopted as the documented detection criterion for these simulated Figure 6(a) images. On this set it adds only the two 30 µm side fringes, leaves Δx = 20 µm nonmeasurable, and still rejects the 11.5% and 7.3% baseline ripples. The 25% and 20% frequencies agree at 40, 60, and 180 µm. This recommendation follows from that separation. It is not a choice made to reduce the difference from the experimental frequencies.

The default detector constant remains 25% until that adoption is made in the documented measurement.
