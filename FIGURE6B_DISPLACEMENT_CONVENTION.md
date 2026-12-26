# Figure 6(b) displacement convention (release package)

## Active mechanical offsets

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

## Superseded material

The legacy half-mechanical list `(2.400, 3.580, 5.812) mm` and the removed generator `tools/c_lab_figure6b_corrected_effective_defocus.py` are **not** part of this release. Original audit copies are retained privately under `QIUP article/REV09_Final_Audit/_private_scientific_audit_backup/`.