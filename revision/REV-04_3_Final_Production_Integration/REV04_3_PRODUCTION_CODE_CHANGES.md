# REV04_3 production code changes

## optics.py (integrated)

- Added ``_single_crystal_far_field_lambda_s_transverse`` for Config C / C_lab.
- **REV-04 final:** predicate keys canonical registered names ``single_crystal_far_field`` and ``config_c_lab_v1`` (fixes Config **C** alias resolving to legacy λ_eq transverse).
- Split axial ``pass_factor * π d ρ² / (λ_eq f_c²)`` from transverse ``4π Δx / (λ_s f_c)``.
- Near field and two-crystal (A/B/D) paths unchanged.

## New historical tools

- ``tools/generate_c_lab_figure6a_manuscript.py`` (LEGACY reproduction)
- ``tools/reproduce_figure6a.py`` (numerics only; does not write manuscript PDF)

Pre-integration optics SHA-256 (REV-04.1-2 integrity): ``3f61d00f…``
