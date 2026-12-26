# REV-07.4 final conclusions

Completed 2026-12-24T15:58:24.862387+00:00.

## Corrections vs REV-07.1–3
- Fixed unit documentation (A [µm⁻⁴], B [µm⁻²], α,β,γ [µm⁻²]).
- Documented σ_nf = σ_cond/|k| with production coordinate chain.
- Withdrawn erroneous σ≈9 µm / ESF≈23 µm statements.
- Distinguished ideal conditional ESF (~35.1 µm) from Fig. 4 modulation ESF (~38.1 µm).

## New evidence
- Independent separable quadrature (no `scipy.ndimage` blur/affine) vs production.
- Width convergence at N=65,129,257 fixed FOV.
- Total optical PSF FWHM + object |t_V| ESF under Δz and diagnostic blur.

Verified from REV07_PARAMETER_SENSITIVITY.csv:
- Pump waist −10%: Δσ_cond/σ = -0.0166%
- Pump waist +10%: Δσ_cond/σ = 0.0123%
- Crystal length −10%: Δσ_cond/σ = -5.1250%
- Crystal length +10%: Δσ_cond/σ = 4.8735%

Production unchanged. Figure 4 unchanged. STOP — await author review.
