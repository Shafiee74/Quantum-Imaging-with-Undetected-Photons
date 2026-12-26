# Figure 6(b) displacement convention (release package)

## Nominal forward-model inputs pending stage calibration

| Index | `delta_z_mm` | `delta_z_um` (forward model) |
|------:|-------------:|-----------------------------:|
| 0 | 0.000 | 0 |
| 1 | 4.800 | 4800 |
| 2 | 7.160 | 7160 |
| 3 | 11.620 | 11620 |

TIFF grouping keys: `0.0`, `4.8`, `7.16`, `11.62` mm (see `DELTA_MM` / `TIFF_KEYS` in REV-02.4b and REV-02.4d scripts).

## Optical model

- Enter simulations with **one** mechanical conversion: `dz_um = delta_z_mm × 1000`.
- **Do not** multiply or divide `dz_um` by 2 before `run_theory` / `idler_lens_misalignment_phase_map`.
- Round-trip phase scaling is **`pass_factor = 2`** in the production phase map only.
- Figure 6(b) reproduction forces **`delta_L_mm = 0`** and **`I_+`** at zero additional reference phase (`run_theory` override only; global lab default unchanged elsewhere).

## Reproduction entry points

1. `revision/REV-02_4d_Final_Publication_Package/rev02_4d_final_publication.py`
2. `revision/REV-02_4b_Targeted_Correction/rev02_4b_run_correction.py`
3. Baseline validation figures: `tools/c_lab_figure6_lens_displacement_validation.py` (`AXIAL_DZ_MM`)

## Acquisition check

The file labels 9.310, 10.490 and 12.722 minus 6.910 give 2.400, 3.580 and 5.812 mm. Those files reproduce the published radial data exactly. They do not have the nominal grouping keys above. At the third setting even twice the difference gives 11.624 rather than 11.620 mm. Verify the encoder, pitch and any mechanical conversion before interpreting the nominal inputs as travel. The optical double pass does not establish a mechanical conversion. Do not rename TIFFs or adjust the optical pass factor to force agreement.

Use `python tools/public_figure6b.py` for public simulation checks. The private legacy workflows above assume regrouped files and can regenerate embedded camera panels. Never run them in a publication checkout.
