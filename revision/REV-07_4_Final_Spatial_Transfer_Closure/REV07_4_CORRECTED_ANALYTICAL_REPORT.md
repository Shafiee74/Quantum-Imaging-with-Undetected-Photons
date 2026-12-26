# REV-07.4 corrected analytical report

## Unit convention (coordinates in µm, wavelengths in µm)

Joint density (P10 Eq. 9 Gaussian form):

P(ρ_d, ρ_u) ∝ exp[−A |λ_i ρ_d + λ_s ρ_u|² − B |ρ_d − ρ_u|²]

| Coefficient | Units | Production key (unchanged) |
|-------------|-------|-----------------------------|
| A | µm⁻⁴ | `A_per_um2` (legacy column name) |
| B | µm⁻² | `B_per_um2` |
| α, β, γ | µm⁻² | `alpha_uu_per_um2`, etc. |

## Verified widths (configuration B, nominal)

| Symbol | Value (µm) | Definition |
|--------|------------|------------|
| σ_cond | 13.6944259279492 | Crystal-plane conditional idler std: 1/√(2α) |
| k | 0.995880536563747 | Conditional-center scale −γ/α (affine idler readout) |
| σ_nf | 13.7510729702594 | `sigma_near_field_um` = Δ_V/√2 (visibility Gaussian std) |

**Identity:** σ_nf = σ_cond / |k| (residual -5.329e-15 µm).

The factor 1/|k| arises because `sigma_near_field_um` parametrizes the **visibility** width Δ_V in the marginal signal coordinate, while `apply_near_field_joint_gaussian` convolves with σ_cond = 1/√(2α) at the **crystal** sampling pitch p_xtal = p_cam/|M_s| before the affine idler remap with scale k.

## Gaussian amplitude-response metrics (ideal)

For σ interpreted as the std of exp(−r²/(2σ²)) blur on a scalar amplitude:

- FWHM = 2.35482005 × σ
- ESF 10–90% = 2.563103 × σ

Ideal conditional ESF ≈ 35.100 µm (σ=σ_cond).  
Visibility-object σ_nf gives ideal ESF ≈ 35.245 µm.  
**Fig. 4 frozen production modulation ESF (B)** ≈ 38.103 µm — distinct observable (full forward object-sensitive response).

Previous REV-07.1–3 statements citing σ≈9 µm or ESF≈23 µm are **withdrawn** (incorrect mixing of planes / obsolete estimates).

## Production pipeline coordinates

1. Object-plane effective amplitude t_eff (architecture-specific).
2. Affine object→camera grid scaling (`object_to_camera_index_scale` = (M_s/M_u) p_obj/p_cam).
3. Crystal-plane Gaussian blur σ_cond at pitch p_xtal.
4. Affine idler sampling with scale k about pump center.
5. Marginal envelope exp(−(β−γ²/α) r²).
6. Complex normalization t_V = G/∫P.

## Positive definiteness / normalized conditional

Quadratic form matrix for (ρ_d, ρ_u):

[[α, γ], [γ, β]] with α,β>0 and αβ−γ²>0 (verified in CSV).

Marginal signal covariance ∝ 1/β; conditional idler variance 1/(2α) in each transverse axis at crystal plane.

## Figure 4 magnification

Image-derived M from 64 µm object shift (Stage 2.3) is independent of production `resolved_spatial_mapping`.  
Theoretical near-field reference M_near = M_s/M_u = 2.0/1.0 = 2.0.  
Edge displacement under conditional k should not be read as bench M without the Fig. 4 coordinate convention.
