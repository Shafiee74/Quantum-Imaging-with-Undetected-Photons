# Physical approximation scope (REV-07.4)

## Source of the joint Gaussian

Production documents **P10 Eq. (9)** as a **Gaussian approximation** of the near-field joint position distribution, with metadata `sinc_replaced_by_gaussian: true` (`setup_params.near_field_joint_gaussian_coefficients`, `optics.apply_near_field_joint_gaussian`).

The replaced quantity in manuscript/production commentary is the **joint spatial probability density** P(ρ_d, ρ_u) (biphoton position correlation), not a standalone sinc amplitude nor |sinc|² SPDC gain (the latter appears separately as `R_SPDC_sinc2` for phase-matching bandwidth).

## Sinc vs sinc² vs Fourier position correlation

- **Phase-matching gain:** |sinc(Δk L/2)|² — scalar energy factor (`r_spdc_sinc2`).
- **Joint position kernel:** documented as P10 Eq. 9 Gaussian form; full sincΦ biphoton wavefunction is **not** implemented (`biphoton_wavefunction: false`).

These must not be conflated.

## Compact physical comparison

No closed-form non-Gaussian P10 sinc joint expression is available in the repository as runnable reference code. Historical inventory classifies full sinc joint as **NOT_AVAILABLE**.

**Classification: INSUFFICIENT_EVIDENCE** for a numeric sinc-vs-Gaussian conditional-width error under identical assumptions.

Independent Gaussian quadrature (REV-07.4) validates the **adopted** model’s numerics only.
