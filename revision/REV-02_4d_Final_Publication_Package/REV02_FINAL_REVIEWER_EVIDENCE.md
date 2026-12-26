# REV02 final reviewer-response evidence (consolidated)

Local verbatim reviewer PDFs were **not** available; this file organizes **verified REV-01/REV-02 evidence** by scientific topic.

## A. Mechanical lens displacement and optical geometry

- Nominal model inputs for lens translation (physical stage scale unverified) at **δ = 0, 4.800, 7.160, 11.620 mm** (`delta_z_um = 1000×δ`).
- TIFF frame counts **6 / 7 / 5 / 4** (REV-02.1 manifest).
- Mirror and crystal fixed; **no** mirror-piston \(4πδ/λ_i\) term.
- Constant unfolded path length **does not** imply unchanged spatial phase (REV-02.4b analytical report).
- The filename differences are 2.400, 3.580 and 5.812 mm. Do not equate them with the nominal model inputs without independent stage calibration.

## B. Physical derivation of axial phase

- Round-trip ABCD \(M_{\mathrm{rt}}=P(a)L(f_i)P(2b)L(f_i)P(a)\), \(M_{\mathrm{rt}}(0)=-I\), factorization verified (REV-02.4b).
- Diagonal momentum form \(\phi_{\mathrm{ax}}(q_i)=-\delta q_i^2/k_i\); leading signal-plane scale \(\propto \delta\rho^2/(\lambda_{\mathrm{eq}} f_c^2)\).
- Production reduced law: \(d(\delta)=f_i^2\delta/(f_i^2+\delta^2)\), **`pass_factor=2`**, applied on idler seed — **motivated approximation**, not exact multimode identity.

## C. Independent propagation verification

- REV-02.4b band-limited ASM Gaussian vs ABCD-\(q\) reference: complex-field residuals **~0.01–0.02%** (512 grid); curvature agreement **~0.004–0.024%** at \(\delta>0\) (`REV02_4b_ASM_GAUSSIAN_VERIFICATION.csv`).
- **Scope:** ideal **scalar Gaussian** propagation — **not** full multimode QIUP or experimental validation.

## D. Ring formation and radial comparison

- Fringe density increases with **δ** (Fig 6(b), `REV02_4b_RADIAL_PROFILES.csv`, supplementary `S_Axial_*`).
- SUPERSEDED: see final_publication_figure6b/Figure6b_Final_Results.csv. No matched-field independent counts.
- Automatic counts at author **δ** (not re-run): exp/sim bright/dark as tabulated; **δ=0** sim bright=1 classified as **illumination envelope**, not interferometric ring.
- Quantitative ring-count and radius agreement **not** claimed uniformly.

## E. Global phase and central interference

- Unknown experimental global fringe origin prevents unique central bright/dark prediction (REV-02.4b phase diagnostics).
- Production display: **`I_plus`**; `I_±` are **π-separated states** (REV-01.2), not simultaneous ports.
- Supplementary text `I_minus` mismatch documented as **notation**, not a fitted branch swap.

## F. Experimental limitations

- Single historical acquisition set; non-circular fringes; weak outer annuli; no independent global-phase calibration; manual ring counts **not archived**.
- Residuals **not** attributed to a specific unmeasured mechanism.

## G. Scientific interpretation

| Layer | Status |
|-------|--------|
| Analytical consistency (ABCD / reduced law) | Supported within stated approximations |
| Scalar ASM Gaussian check | Supported (ideal reference) |
| Qualitative fringe evolution vs **δ** | Supported |
| Quantitative ring-by-ring agreement | **Limited** / partially discrepant |

Avoid terms *complete validation* or *experimental calibration* unless tied to the cited CSV evidence.
