# Figure 6(a) candidate transverse phase

Candidate only. `optics.py` and the approved Figure 6(a) files were not modified.

## Phase model

For the single-crystal far-field arm the transverse term is

`Phi_tr = 4*pi*(Δx x_c + Δy y_c)/(λ_s f_c)`.

The factor of two inside `4*pi` is the image translation `2Δx` derived for the
symmetric Michelson (crystal and mirror in the focal planes of the 150 mm idler lens).
It is not an extra multiplication by `pass_factor`. The axial quadratic term is
copied from the production map, so Figure 6(b) is unchanged.

The analytical fringe frequency is the phase gradient, `κ = 2|Δx|/(λ_s f_c)`. The image-derived frequency is `1 / mean adjacent bright-crest spacing` on `I_minus`, using the same 25% prominence rule as the corrected simulation measurement. Those two numbers are different quantities and are reported in separate columns.

## Invariance checks

| Profile | Δx (µm) | Δz (µm) | Transverse term replaced | Max |Δφ| (rad) |
| --- | ---: | ---: | --- | ---: |
| C_lab | 40 | 0 | True | 2.513e+01 |
| C_lab | 0 | 80 | True | 0.000e+00 |
| C_lab | 40 | 80 | True | 2.513e+01 |
| C | 40 | 0 | True | 3.093e+01 |
| A | 40 | 0 | False | 0.000e+00 |
| B | 40 | 0 | False | 0.000e+00 |

The replacement flag means the candidate formula is the active far-field single-crystal transverse term. With Δx = 0 that term is zero, so the pure axial map at Δz = 80 µm is numerically identical to production, including the quadratic residual of 1.554 rad on the central row. At Δx = 40 µm and Δz = 80 µm the map differs from production by the same 25.132 rad as the pure transverse case, which is the transverse replacement alone. The measured candidate slope is 0.00413708 rad/µm, equal to `4*pi*Δx/(λ_s f_c)`.

Config A and Config B are unchanged. Stock Config C is also single-crystal far field, so the candidate formula replaces its transverse term as well. Its camera phase does not depend on the idler focal length. The production function was restored after the runs and again reports pass_factor 2.

## Frequencies

Δx = 0 is the aligned reference. Its periodic frequency is not measurable.

| Δx (µm) | Sim crests | Sim spacing (mm) | Analytical κ | Image-derived κ | Exp crests | Exp spacing (mm) | Exp κ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | — | 0.000000 | — | 1 | — | 0.000000 |
| 20 | 1 | — | 0.329218 | — | 2 | 2.3259 | 0.429938 |
| 30 | 1 | — | 0.493827 | — | 3 | 1.8199 | 0.549472 |
| 40 | 3 | 1.3845 | 0.658436 | 0.722282 | 4 | 1.2731 | 0.785464 |
| 60 | 3 | 0.9945 | 0.987654 | 1.005530 | 5 | 1.0324 | 0.968635 |
| 180 | 11 | 0.3367 | 2.962963 | 2.970003 | 16 | 0.3286 | 3.043022 |

Valid paired measurements (both sides have at least two accepted crests): 40, 60, 180 µm.
MAE = 0.057698 cycles/mm.
RMSE = 0.059679 cycles/mm.
Omitted from the error: 20 µm (one broad lobe, one accepted crest) and 30 µm (side lobes at 23% of the brightest crest, below the unchanged 25% gate).

On the three paired displacements the image-derived frequencies lie close to the analytical gradient at 60 µm (1.0055 versus 0.9877) and 180 µm (2.9700 versus 2.9630). At 40 µm the image measurement is 0.7223 against an analytical 0.6584 because only two spacings are available inside the illuminated window. Crest counts remain lower than the experiment: 3 versus 4 at 40 µm, 3 versus 5 at 60 µm, and 11 versus 16 at 180 µm.

The aligned-frame mean of I_minus is 0.1839047, the same value as the approved aligned simulation.

## Protected files

SHA-256 values were identical at the start and end of this run.

- `optics.py`: `2ac8a2d7f85e9bb775460722b96859215d0f829436680f0cd3b2000111682925`
- `setup_params.py`: `391ecd1767b07495d8a13160b2e76e4e0c418865fc24c43e286f5a6717cfb93b`
- `article figures\Figure6a_Final.png`: `e4ef3525a5d64e06116c8db1317eb54247c45eaf908864e3826bf84d3199e5cf`
- `article figures\Figure6a_Final.pdf`: `f0f05ce4ed749bc98434e27b35a3dbf42436fec70edc54f495314b758a73875e`
- `article figures\Figure6a_Final_Data.csv`: `31a1799cae4f02bf691bb7f5006b2bd5ff563357f9c70e64a566436f2576468b`
- `article figures\Figure6a_Final_Report.md`: `883ac20758002d8c60bb27334d0d5e011ada0861c09828f808e624ef5ea42111`

This candidate is ready for review. It does not replace the approved Figure 6(a).
