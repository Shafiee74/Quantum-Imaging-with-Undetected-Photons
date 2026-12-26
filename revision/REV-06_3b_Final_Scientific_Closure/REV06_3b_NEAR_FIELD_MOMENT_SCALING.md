# Near-field moment scaling (B/D)

## Observed production ratios (B, T>0)

For uniform object, archived REV-06.2–3 CSV gives a common factor across `N1`, `N2`, and `|C12|`:

`κ ≈ 0.829056174664` relative to the spatially uniform independent operator moments (A/C-matched scale).

## Independent derivation

Production multiplies detector moments by the peak-normalized single-photon spatial envelope `S_cam(ρ)` **once** (`optics.py`, `camera_generation_intensity` → apply to `N1,N2,C12` before spatial means).

For **near-field** generic B/D with `ARCHITECTURE_PROPAGATION_COMPLEX_V1`:

`S_cam = map_NF(I_p) / max(map_NF(I_p))` (see production equation string).

Spatial mean on the 24×24 uniform grid (read-only evaluation):

| Profile | ⟨S_cam⟩ | Equation label |
|---------|---------|----------------|
| A (far-field) | 1.000000 | S_cam=1 |
| B (near-field) | 0.828844785931 | NF mapped envelope |
| D (near-field) | 0.828844785931 | NF mapped envelope |

κ_independent = ⟨S_cam⟩_B / ⟨S_cam⟩_A_far = **0.828844785931**

Production κ (N1_prod/N1_ind) = **0.829056174664**

Difference ~2.11e-04 arises from spatial averaging of `S_cam(ρ)·moments(ρ)` vs uniform operator moments.

## Visibility cancellation

`V = 2|C12|/(N1+N2)`. If `N1,N2,C12` share a common positive spatial factor `κ` from `S_cam`, the ratio is unchanged.

Hence **VISIBILITY_AGREEMENT = PASS** while **ABSOLUTE_SPATIAL_MOMENT_AGREEMENT = INSUFFICIENT_EVIDENCE** for B/D without reproducing the NF envelope on the operator chain.

No fitted normalization applied to independent reference.
