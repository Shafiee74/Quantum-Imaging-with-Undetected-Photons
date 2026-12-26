# REV-06.3b scientific conclusions

## Corrected low-gain (two-crystal)
Leading-order: `N1=n1`, `N2=n2`, `C12=t_seed√(n1 n2)` + single application of path/coherence/spectral factors.

At T=0.25: `V_low_gain≈0.496374`; |V_prod−V_low_gain|≈1.85×10⁻³ for A/B (**PASS** operational 0.05).

Prior REV-06.2–3 A/B low-gain at T=0.25 (**FAIL**, |ΔV|≈0.296) is **superseded**.

## Visibility / moments
- |V_prod−V_ind| ≤ 1e−6: **PASS** all mandatory T, all profiles.
- Absolute spatial moments: **PASS** A/C; **INSUFFICIENT_EVIDENCE** B/D (κ≈⟨S_cam⟩ NF; visibility cancels).

## Convergence
Recomputed from stored arrays; matches REV-06 CSV; N=240 **PASS** vs 0.002.

## Magnification
Analytical M from YAML + `independent_equations` matches registered mapping; image ESF reuse unchanged.

Timestamp: 2026-12-24T14:51:39.384727+00:00
