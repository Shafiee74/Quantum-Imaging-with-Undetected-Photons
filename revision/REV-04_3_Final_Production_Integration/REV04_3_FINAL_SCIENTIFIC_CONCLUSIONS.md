# REV-04 final two-issue completion report

## 1. Config C / C_lab transverse phase selection

- Predicate now keys on registered profiles **`single_crystal_far_field`** and **`config_c_lab_v1`**.
- Config **C** selects Nov-9 law: **True**
- Config **C_lab**: **True**
- Measured gradient @ 40 µm — C: **0.658436** vs analytical **0.658436**; C_lab: **0.658436** vs **0.658436**
- A/B/D unchanged checks recorded in `REV04_3_REGRESSION_TEST_RESULTS.csv`
- `optics.py` backup: `backups/optics.py.pre_rev04_final_config_c_fix`
- Bundle `--check`: exit **0** (PASS)

## 2. Local contrast (archived intensities + historical centers)

- Simulation: **`Candidate_I_minus_display.npz`** + **20%** `Detected_Fringe_Centers.csv` (not recomputed forward images).
- Experiment: verified TIFF **means** + accepted **`Experimental_Fringe_Centers.csv`** (no redetection).
- Profile: masked column means on **raw** intensities (no mean-subtracted background removal).
- Metric: descriptive spatial intensity only — not calibrated visibility.

## 3. Manuscript / uncertainty / reproduction

- Figure 6(a) PDF and historical frequencies: **unchanged**
- REV-04.3b per-frame uncertainty: **excluded** from manuscript error-bar claims (incompatible estimator)
- Historical **15.74%** processing sensitivity: **retained** (not re-run)
- Reproduction remains **approximate**; resolved **`delta_L_mm` = 0.01** (documented zero in Nov-9 text is not forcibly overridden)
- Reference phase **π / I_minus**: **not claimed fully reproduced**
- `Figure6a_Final_Integration_Report.md`: **UNAVAILABLE**

## Contrast rollups

See `REV04_3_FRINGE_MORPHOLOGY_AND_CONTRAST.csv` summary rows (`rollup=SUMMARY`).
