# REV-03.4 final corrections report

## Corrections to REV-03.3 documentation

1. **Phase-origin sensitivity:** Experimental contrasts **C ≈ 0.3086** (no object) and **0.1822** (rabbit) lie **below** the minimum four-point simulated contrasts **0.7006** and **0.2919** over diagnostic Δφ. Phase-origin uncertainty **alone cannot** explain the measured contrasts.

2. **Conservative no-object frame count:** **38** retained frames (12+8+9+9), not 41.

3. **Submitted simulation harmonic:** **I(φ) = A − D cos φ** (not A + D cos φ).

4. **Equivalent modulation reduction** uses **c_j = −cos(φ_j)** with verified targets:
   - no object: **q = 0.309101945**
   - rabbit: **q = 0.447027794**

5. **Dark frames:** Available dark frames do **not** establish a validated quantitative background subtraction baseline; prior wording implying extensive saturation from rounded fractions is withdrawn.

6. **Reference images:** Documented as **no-object phase-dependent signal** measurements (two sessions), not background or detector-offset maps.

## Figure 5(a) update

- Single experimental correction at **25 µm** (π/2): mean **22753.597679** ADU/pixel (was 25924.971854), SEM **654.678781**.
- **C_exp unchanged:** 0.308553661889 (matches manuscript 0.308553661887).

## Figure 5(b)

Figure 5(b) representative low-signal no-object panel uses pi2 frames only through `12.44.30`–`12.44.34` (per FIGURE5_FINAL_REPORT.json). The three author-reassigned duplicate files (`12.44.48`–`12.44.50`) are **not** listed in the submitted image panel TIFF lists.

**Figure 5(b) was not modified.**

## Scientific provenance and interpretation

Four result classes are distinguished for Figure 5 and the phase-sensitivity diagnostic:

1. **Historical submitted simulation results** — Manuscript-era forward-model outputs and submitted figure assets (reference baseline; not re-executed in REV-03.4).

2. **Publication-derived harmonic reconstruction** — Continuous **I(φ) = A − D cos φ** curves in Figure 5(a) are reconstructed from submitted harmonic extrema for plot continuity. This is **not** a newly executed full forward-model simulation.

3. **Corrected experimental frame selection** — Four-point mechanical-phase ROI means and SEMs per condition from audited TIFF selection (single published correction at 25 µm for no object; tabulated contrasts unchanged).

4. **Diagnostic common phase-offset sensitivity** — `S_Phase_Sensitivity` and `REV03_4_PHASE_SENSITIVITY_DATA.csv` test an unknown common phase offset Δφ under **fixed** harmonic modulation and **nominal** mechanical phase increments. This analysis does **not** establish the effects of random phase fluctuations or independently varying phase-step errors.

**Equivalent mirror displacement (Figure 5(a) top axis):** Δz maps interferometric phase within **one period** (Δz_eq = φ λ / 4π). It is **not** the cumulative mechanical stage position recorded during acquisition.

**Role of `S_Phase_Sensitivity`:** Supporting evidence for reviewer responses (Reviewers 3 and 4); not a mandatory supplementary manuscript figure.

## Outputs

- `Fig 5a.pdf` / `Fig 5a.png`
- `S_Phase_Sensitivity.pdf` / `S_Phase_Sensitivity.png`
- `REV03_4_PUBLICATION_DATA.csv`
- `REV03_4_PHASE_SENSITIVITY_DATA.csv`

Original manuscript `picture/Fig 5a.pdf` / `Fig 5b.pdf` under LaTeX source were **not** overwritten.

## REV-03.4b graphical refinement (plotting only)

- Replotted: 2026-12-21T11:44:49.281636+00:00
- Eight experimental markers; experimental `linestyle="none"`; legend upper right; no in-panel µm labels.
- Supplementary: four legend entries; no gray minimum lines; no internal title.
- CSV SHA-256 unchanged: `REV03_4_PUBLICATION_DATA.csv` = `16445474d06bff4d5674c93c7c24bd1ceac96fc8758dc63b223402b490cbf963`; `REV03_4_PHASE_SENSITIVITY_DATA.csv` = `409a3aaca51a132bd53b925aaba6842ef0cf255d60c05de4377eea33880b2f11`.
## REV-03.4c graphical refinement (plotting only)

- Replotted: 2026-12-21T12:15:22.318907+00:00
- Figure 5(a): 2×2 legend outside right (simulation | experimental groups); φ-axis margin at φ ≈ 0; eight markers and SEMs unchanged.
- `S_Phase_Sensitivity`: legend in central C band (≈0.45–0.65), two columns; curves and reference lines unchanged.
- CSV SHA-256 unchanged: `REV03_4_PUBLICATION_DATA.csv` = `16445474d06bff4d5674c93c7c24bd1ceac96fc8758dc63b223402b490cbf963`; `REV03_4_PHASE_SENSITIVITY_DATA.csv` = `409a3aaca51a132bd53b925aaba6842ef0cf255d60c05de4377eea33880b2f11`.
## REV-03.4d graphical refinement (plotting only)

- Replotted: 2026-12-21T12:51:26.555514+00:00
- Figure 5(a): inside upper-right legend, 4×1 order — Experimental no object, Experimental rabbit, Simulation no object, Simulation rabbit; φ padding at zero unchanged; eight markers.
- `S_Phase_Sensitivity`: C axis [auto lower, **1.18**]; ticks 0–1.0; top-centered `ncol=4` legend (simulation pair, then experiment pair); figure width 9.8 in.
- CSV SHA-256 unchanged: `REV03_4_PUBLICATION_DATA.csv` = `16445474d06bff4d5674c93c7c24bd1ceac96fc8758dc63b223402b490cbf963`; `REV03_4_PHASE_SENSITIVITY_DATA.csv` = `409a3aaca51a132bd53b925aaba6842ef0cf255d60c05de4377eea33880b2f11`.


## REV-03.4e graphical refinement (Figure 5(a) legend only)

- Replotted: 2026-12-21T12:59:34.386578+00:00
- Figure 5(a): outside legend (`fig.legend`), vertically centered, 4×1 experimental-then-simulation order; canvas **14.8 in** wide; data axes width unchanged.
- `S_Phase_Sensitivity`: not modified.
- CSV SHA-256 unchanged: `REV03_4_PUBLICATION_DATA.csv` = `16445474d06bff4d5674c93c7c24bd1ceac96fc8758dc63b223402b490cbf963`; `REV03_4_PHASE_SENSITIVITY_DATA.csv` = `409a3aaca51a132bd53b925aaba6842ef0cf255d60c05de4377eea33880b2f11`.


## REV-03.4f graphical refinement (Figure 5(a) legend only)

- Replotted: 2026-12-21T13:17:41.353089+00:00
- Figure 5(a): `ax_right.legend()` upper-right inside axes at (0.985, 0.98); 4×1 experimental-then-simulation; figure **12.0 in**, margins REV-03.4d.
- `S_Phase_Sensitivity`: not modified.
- CSV SHA-256 unchanged: `REV03_4_PUBLICATION_DATA.csv` = `16445474d06bff4d5674c93c7c24bd1ceac96fc8758dc63b223402b490cbf963`; `REV03_4_PHASE_SENSITIVITY_DATA.csv` = `409a3aaca51a132bd53b925aaba6842ef0cf255d60c05de4377eea33880b2f11`.

