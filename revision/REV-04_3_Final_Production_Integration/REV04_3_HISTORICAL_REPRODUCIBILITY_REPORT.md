# Figure 6(a) reproducibility

## Entry point

```text
python tools/reproduce_figure6a.py
```

Run this from the Digital Twin 3.4.2 root. The script imports production `optics.idler_lens_misalignment_phase_map` through `tools.generate_c_lab_figure6a_manuscript.run_theory_iminus`. It does not replace or wrap that function.

## Required inputs

- `optics.py` with the single-crystal far-field transverse term `4π (Δx x + Δy y) / (λ_s f_c)`.
- `configs/setup_config_c_lab_v1.yaml` through `resolve_setup_selection("C_lab")`.
- Experimental TIFFs under the `EXP_ROOT` path in `tools/generate_c_lab_figure6a_manuscript.py`, grouped by `tools/c_lab_figure6_lens_displacement_validation.py` with `X0_MM = 4.340`.
- `archive/figure6a_pre_transverse_integration/baseline_phase_and_dx0.npz` for the zero-displacement and architecture regression.
- `Figure6a_Experimental_Fringe_Center_Correction/Experimental_Frequency_Comparison.csv` for the corrected experimental frequencies. The script does not re-detect the experimental centers.

## Configuration used for the figure

| Quantity | Value |
|---|---|
| Architecture | `C_lab`, single-crystal far field |
| Wavelengths | `λ_s = 810 nm`, `λ_i = 1550 nm` |
| Camera focal length | `f_c = F2 = 150 mm` |
| Pixel pitch | `13 µm` |
| Port and phase | `I_minus`, `φ = π`, `delta_L_mm = 0`, `Δz = 0` |
| Displacements | `0, 20, 30, 40, 60, 180 µm` |
| Transverse phase | `4π (Δx x + Δy y) / (λ_s f_c)`; no extra `pass_factor` |
| Axial phase | existing quadratic Haidinger term, still multiplied by `pass_factor = 2` |
| Simulated crest gate | uniform relative prominence `0.20` |
| Illumination mask | `0.08` for `Δx ≤ 30 µm`, otherwise `0.12` |
| Spacing | `1 / mean adjacent accepted center spacing`, unsmoothed column means |

The plotted simulated frequency is computed from each fresh image. The locked six-decimal table is an assertion target, not a substituted data series. At `Δx = 0` the plotted zero is labeled `aligned_reference_convention`. At `Δx = 20 µm` the image has one accepted center, so the plotted value is `κ = 2|Δx| / (λ_s f_c)` and is labeled `analytical_phase_gradient`. At `30, 40, 60, 180 µm` the source label is `image_center_spacing_20_percent`.

## Outputs

- `article figures/Figure6a_Final.png` and `.pdf`
- identical-byte copies `article figures/Figure6a.png` and `.pdf`
- `article figures/Figure6a_Final_Data.csv`
- `article figures/Figure6a_Fringe_Centers.csv`
- `article figures/Figure6a_Experimental_File_Audit.csv`
- `article figures/Figure6a_Updated_Caption_and_Text.md`
- `article figures/Figure6a_Reproduction_Summary.json`

The manuscript file `picture/Fig 6a.pdf`, beside `QIUP.tex` in `Technologies v  9 Nov`, is the same PDF byte-for-byte.

## Software

Python 3.12.7 (Anaconda), NumPy 1.26.4, Matplotlib 3.9.2, and SciPy through `scipy.signal.find_peaks`. The figure was regenerated with this stack on 9 November 2026. `pytest` could not collect `tests/test_figure5_6_feedback.py` because `pymupdf` is not installed. The axial numerical assertion from that test was executed directly and is recorded in the integration report.

## Result of the production run

The run exited 0. The zero-displacement display differed from the pre-edit archive by a maximum absolute value of 0. Its mean intensity was `0.18390471477711387`. The plotted frequencies, rounded to six decimals, matched the locked table, and their source labels were the three labels above.


---

# REV-04.3b reproducibility addendum (current scripts)

- Entry point: `python tools/reproduce_figure6a.py` → `historical_reproduction/Figure6a_Reproduction_Run.csv`.
- Simulated detection: 20% prominence, plateau merge (98% valley rule), `distance=1`; Δx=0 → `aligned_reference_convention` (no image-derived κ).
- Δx=20 µm: analytical κ only when `<2` crests; never labeled image-derived.
- `delta_L_mm` is **not** overridden in the LEGACY path; effective OPD comes from resolved `C_lab`.
- Archived Nov-9 report in `REV04_3_HISTORICAL_REPRODUCIBILITY.md` is preserved unchanged as archival text.
- Approximate reproduction ≠ pixel-identical figure; similar four-pair MAE does not prove identical images.

Figure6a_Final_Integration_Report.md: **UNAVAILABLE** (recursive search under revision/).
