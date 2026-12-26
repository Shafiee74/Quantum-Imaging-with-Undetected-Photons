# Magnification analytical reference (read-only)

Frozen image metrics: `evidence/figure4_final_layout_verified/frozen_source/FIGURE4_MAGNIFICATION_MEASUREMENT.csv`

## Independent calculations from registered YAML optics

- **A:** M_ff = −(M_s/M_i)(λ_s/λ_i)(f_s/f_i) → **M_ind = -1.045161290** (resolved_spatial_mapping signed_object_to_camera = -1.045161290)
- **B:** M_near = M_s/M_u → **M_ind = 2.000000000** (resolved_spatial_mapping signed_object_to_camera = 2.000000000)
- **C:** M_ff = −(M_s/M_i)(λ_s/λ_i)(f_s/f_i) → **M_ind = -1.045161290** (resolved_spatial_mapping signed_object_to_camera = -1.045161290)
- **D:** M_near = M_s/M_u → **M_ind = 2.000000000** (resolved_spatial_mapping signed_object_to_camera = 2.000000000)

Image-derived values trace to ESF 50% crossings in frozen CSV (`M_image`).

MAG-01 tolerance **1%** is historically informed (~0.6% archived), not a blind prospective criterion.

Lahiri et al., Phys. Rev. A **92**, 013832 (2015) motivates the far-field scaling law; relay/sign conventions are architecture-specific.