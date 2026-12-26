# REV-04.3b reproducibility addendum (current scripts)

- Entry point: `python tools/reproduce_figure6a.py` → `historical_reproduction/Figure6a_Reproduction_Run.csv`.
- Simulated detection: 20% prominence, plateau merge (98% valley rule), `distance=1`; Δx=0 → `aligned_reference_convention` (no image-derived κ).
- Δx=20 µm: analytical κ only when `<2` crests; never labeled image-derived.
- `delta_L_mm` is **not** overridden in the LEGACY path; effective OPD comes from resolved `C_lab`.
- Archived Nov-9 report in `REV04_3_HISTORICAL_REPRODUCIBILITY.md` is preserved unchanged as archival text.
- Approximate reproduction ≠ pixel-identical figure; similar four-pair MAE does not prove identical images.

Figure6a_Final_Integration_Report.md: **UNAVAILABLE** (recursive search under revision/).
