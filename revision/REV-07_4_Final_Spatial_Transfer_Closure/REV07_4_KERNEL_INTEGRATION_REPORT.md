# Kernel integration report (REV-07.4)

## Comparison classes

| Class | Method | Purpose |
|-------|--------|---------|
| A | REV-07.1–3 reimplementation (`gaussian_filter` + `affine_transform`) | Implementation parity |
| B | REV-07.4 separable quadrature + bilinear affine | Independent discrete Gaussian integral |
| C | Continuous Gaussian identities (unit/zero/phase ramp) | Analytical checks where defined |

Agreement B↔production verifies **discrete implementation** of the adopted Gaussian conditional model, not full SPDC physics.

Zero-object case: report absolute max error only (relative L2 not defined).

See `data/REV07_4_response_backing.npz` for complex `t_v` arrays.
