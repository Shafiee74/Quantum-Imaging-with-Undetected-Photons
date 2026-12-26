# Defocus model report (REV-07.4)

## Production chain (traced)

| Symbol | Implementation | Meaning |
|--------|----------------|---------|
| Δz | `resolve_delta_z_um` → used in forward (`resolve_forward` / simulate) | Axial focus error at **imaging** plane (µm); not crystal length |
| K | `resolve_K_defocus` | µm⁻¹ effective scale: σ_defocus [px] = K·|Δz| |
| σ_diff | `sigma_diffraction_from_setup` or legacy px | Diffraction term (px) |
| σ_ab | `resolve_sigma_aberration_px` | Aberration term (px) |
| σ_opt | √(σ_diff² + σ_defocus² + σ_ab²) | Total **intensity** PSF before detector (`optics.py` post-interference) |

Near-field **conditional kernel** (`apply_near_field_joint_gaussian`) has **no Δz** parameter. Defocus applies to **downstream** intensities, not the crystal joint Gaussian.

Nominal B/D forward path: joint NF kernel on complex t_eff; optical blur on I± **after** interference (`sigma_defocus` active when Δz≠0).

Crystal length L enters only coefficient B of the joint Gaussian — **not** optical propagation distance.

Figure 6(b) idler-lens axial law is **not** used as near-field defocus.

Classification: **REDUCED_OPTICAL_PSF_SENSITIVITY** (not independent NF propagation benchmark). REV-02 ASM cited only for coherent propagation scope, not re-run.

Configuration B nominal: K=0.003076 px/µm, σ_diff=0.673334 px, σ_ab=0 px, p_cam=16 µm.
