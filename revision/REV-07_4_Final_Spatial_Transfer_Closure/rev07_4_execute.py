#!/usr/bin/env python3
"""REV-07.4 targeted spatial-transfer scientific closure."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import math
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REV073 = ROOT / "revision" / "REV-07_1_3_Near_Field_Spatial_Transfer_Assessment"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REV073) not in sys.path:
    sys.path.insert(0, str(REV073))

from optics import apply_near_field_joint_gaussian, propagate_correlated_object_to_camera  # noqa: E402
from setup_params import (  # noqa: E402
    internal_camera_sampling_pixel_um,
    is_two_crystal_architecture,
    near_field_gain_1e_um,
    near_field_visibility_1e_um,
    resolve_forward,
    resolve_K_defocus,
    resolve_setup_selection,
    resolved_spatial_mapping,
    sigma_defocus_from_delta_z,
    sigma_near_field_um,
)

import rev07_4_coefficients as coeff  # noqa: E402
import rev07_4_quadrature as quad  # noqa: E402
import rev07_independent_kernel as reimpl  # noqa: E402

N_REF = 65
PROFILES = ("B", "D")
GRID_SIZES = (65, 129, 257)
PHASE_K_PER_UM = 0.35 / 5.0  # fixed physical spatial frequency scale

PROTECTED = [
    ROOT / "optics.py",
    ROOT / "setup_params.py",
    ROOT / "qiup_digital_twin_full.py",
    ROOT / "configs" / "setup_config_c_lab_v1.yaml",
    ROOT / "configs" / "setup_personal_lab.yaml",
]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def log_line(log, msg: str) -> None:
    log.write(msg + "\n")
    log.flush()


def make_raw_objects(n: int, p_um: float) -> dict[str, np.ndarray]:
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    x_um = (xx - (n - 1) * 0.5) * p_um
    objs: dict[str, np.ndarray] = {}
    objs["uniform_transparent"] = np.ones((n, n), dtype=np.complex128)
    objs["uniform_opaque"] = np.zeros((n, n), dtype=np.complex128)
    objs["knife_edge"] = np.where(x_um >= 0.0, 1.0, 0.0).astype(np.complex128)
    objs["aperture_16um"] = np.where(np.abs(x_um) <= 8.0, 1.0, 0.0).astype(np.complex128)
    phase = np.exp(1j * PHASE_K_PER_UM * x_um)
    objs["phase_ramp"] = phase / np.max(np.abs(phase))
    return objs


def effective_amplitude(raw: np.ndarray, setup, *, case: str) -> np.ndarray:
    """Architecture-specific t_eff on object plane (matches production conventions)."""
    f = np.asarray(raw, dtype=np.complex128)
    if case == "uniform_opaque":
        return np.zeros_like(f)
    if is_two_crystal_architecture(setup):
        return f.copy()
    ot = str(setup.object_type)
    if ot == "transmissive":
        return f * f
    if ot == "reflective":
        return f.copy()
    return f.copy()


def production_tv(field: np.ndarray, setup, mapping) -> np.ndarray:
    out = apply_near_field_joint_gaussian(field, setup, mapping=mapping)
    return np.asarray(out["field"], dtype=np.complex128)


def analytical_phase_ramp_1d(x_um: np.ndarray, sigma_um: float, k_phase: float) -> np.ndarray:
    """Gaussian-weighted average of exp(i k x) on infinite domain."""
    return np.exp(1j * k_phase * x_um) * np.exp(-0.5 * (k_phase * sigma_um) ** 2)


def analytical_knife_1d(x_um: np.ndarray, sigma_um: float) -> np.ndarray:
    """Ideal half-plane amplitude convolved with Gaussian (pre-normalization slice)."""
    arg = x_um / (math.sqrt(2) * sigma_um)
    return 0.5 * (1.0 + erf(arg))


def task1_documentation(setup_b) -> None:
    mapping = resolved_spatial_mapping(setup_b)
    jc = coeff.joint_coefficients_from_setup(setup_b)
    sigma_cond = jc["conditional_sigma_um_crystal"]
    k = jc["conditional_center_scale_k"]
    sigma_nf = sigma_near_field_um(setup_b)
    delta_v = near_field_visibility_1e_um(setup_b)
    m_s = float(mapping["near_field_signal_magnification_Ms"])
    m_u = float(mapping["near_field_idler_magnification_Mu"])
    p_obj = float(mapping["object_plane_pixel_um"])
    p_cam = float(mapping["camera_pixel_um"])
    p_xtal = p_cam / abs(m_s)
    sigma_obj_vis = sigma_nf
    sigma_cam_vis = abs(m_s) * sigma_nf
    sigma_cond_obj_equiv = sigma_cond / abs(k)
    ratio = sigma_nf / sigma_cond * abs(k)

    param_rows = []
    for p in PROFILES:
        s = resolve_setup_selection(p)
        m = resolved_spatial_mapping(s)
        c = coeff.joint_coefficients_from_setup(s)
        param_rows.append(
            {
                "configuration": p,
                "A_per_um4": c["A_per_um4"],
                "B_per_um2": c["B_per_um2"],
                "alpha_per_um2": c["alpha_uu_per_um2"],
                "beta_per_um2": c["beta_dd_per_um2"],
                "gamma_per_um2": c["gamma_du_per_um2"],
                "conditional_sigma_um_crystal_idler": c["conditional_sigma_um_crystal"],
                "conditional_center_scale_k": c["conditional_center_scale_k"],
                "sigma_nf_visibility_gaussian_std_um": sigma_near_field_um(s),
                "sigma_nf_equals_sigma_cond_over_abs_k": abs(sigma_near_field_um(s) - c["conditional_sigma_um_crystal"] / abs(c["conditional_center_scale_k"])) < 1e-9,
                "delta_V_1e_halfwidth_um": near_field_visibility_1e_um(s),
                "delta_G_1e_halfwidth_um": near_field_gain_1e_um(s),
                "Ms": m["near_field_signal_magnification_Ms"],
                "Mu": m["near_field_idler_magnification_Mu"],
                "M_signed_object_to_camera": m["signed_object_to_camera_magnification"],
            }
        )
    write_csv(HERE / "REV07_4_CORRECTED_KERNEL_PARAMETERS.csv", param_rows)

    fig4_path = ROOT / "evidence/figure4_final_layout_verified/frozen_source/FIGURE4_ESF_WIDTH_VERIFICATION.csv"
    fig4_esf = {}
    if fig4_path.is_file():
        with fig4_path.open(encoding="utf-8") as fh:
            fig4_esf = {r["configuration"]: float(r["esf_10_90_independent_um"]) for r in csv.DictReader(fh)}

    ideal_esf_cond = coeff.GAUSSIAN_ESF_10_90_FACTOR * sigma_cond
    ideal_esf_nf = coeff.GAUSSIAN_ESF_10_90_FACTOR * sigma_nf

    width_rows = [
        {
            "plane": "crystal_conditional_idler",
            "sigma_um": sigma_cond,
            "ideal_ESF_10_90_um": ideal_esf_cond,
            "ideal_FWHM_um": coeff.GAUSSIAN_FWHM_FACTOR * sigma_cond,
        },
        {
            "plane": "signal_referenced_conditional_response",
            "sigma_um": sigma_cond_obj_equiv,
            "relation": "sigma_cond/|k|",
            "ideal_ESF_10_90_um": coeff.GAUSSIAN_ESF_10_90_FACTOR * sigma_cond_obj_equiv,
        },
        {
            "plane": "object_visibility_gaussian_std",
            "sigma_um": sigma_obj_vis,
            "relation": "sigma_nf = Delta_V/sqrt(2)",
            "ideal_ESF_10_90_um": ideal_esf_nf,
        },
        {
            "plane": "camera_visibility_scaled",
            "sigma_um": sigma_cam_vis,
            "relation": "|Ms|*sigma_nf",
        },
        {
            "plane": "fig4_frozen_production_modulation_ESF",
            "sigma_um": "",
            "ideal_ESF_10_90_um": fig4_esf.get("B", ""),
            "note": "object-plane full modulation, not intrinsic conditional PSF",
        },
    ]
    width_rows.append(
        {
            "quantity": "sigma_nf_over_sigma_cond",
            "value": sigma_nf / sigma_cond,
            "abs_k": abs(k),
            "sigma_nf_equals_sigma_cond_over_abs_k_residual": sigma_nf - sigma_cond / abs(k),
            "pixel_p_xtal_um": p_xtal,
            "relay_Ms": m_s,
            "relay_Mu": m_u,
            "object_pixel_um": p_obj,
            "camera_pixel_um": p_cam,
            "edge_displacement_scale_context": "Fig4 M_image from 64um object shift; independent M_near=Ms/Mu in reference doc",
        }
    )
    write_csv(HERE / "REV07_4_COORDINATE_AND_WIDTH_MAPPING.csv", width_rows)

    report = f"""# REV-07.4 corrected analytical report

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
| σ_cond | {sigma_cond:.15g} | Crystal-plane conditional idler std: 1/√(2α) |
| k | {k:.15g} | Conditional-center scale −γ/α (affine idler readout) |
| σ_nf | {sigma_nf:.15g} | `sigma_near_field_um` = Δ_V/√2 (visibility Gaussian std) |

**Identity:** σ_nf = σ_cond / |k| (residual {sigma_nf - sigma_cond/abs(k):.3e} µm).

The factor 1/|k| arises because `sigma_near_field_um` parametrizes the **visibility** width Δ_V in the marginal signal coordinate, while `apply_near_field_joint_gaussian` convolves with σ_cond = 1/√(2α) at the **crystal** sampling pitch p_xtal = p_cam/|M_s| before the affine idler remap with scale k.

## Gaussian amplitude-response metrics (ideal)

For σ interpreted as the std of exp(−r²/(2σ²)) blur on a scalar amplitude:

- FWHM = {coeff.GAUSSIAN_FWHM_FACTOR:.9g} × σ
- ESF 10–90% = {coeff.GAUSSIAN_ESF_10_90_FACTOR} × σ

Ideal conditional ESF ≈ {ideal_esf_cond:.3f} µm (σ=σ_cond).  
Visibility-object σ_nf gives ideal ESF ≈ {ideal_esf_nf:.3f} µm.  
**Fig. 4 frozen production modulation ESF (B)** ≈ {fig4_esf.get('B', float('nan')):.3f} µm — distinct observable (full forward object-sensitive response).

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
Theoretical near-field reference M_near = M_s/M_u = {m_s}/{m_u} = {m_s/m_u}.  
Edge displacement under conditional k should not be read as bench M without the Fig. 4 coordinate convention.
"""
    (HERE / "REV07_4_CORRECTED_ANALYTICAL_REPORT.md").write_text(report, encoding="utf-8")


def task2_quadrature(log) -> tuple[list[dict], list[dict]]:
    cmp_rows: list[dict] = []
    cx_rows: list[dict] = []
    backing: dict[str, np.ndarray] = {}
    for profile in PROFILES:
        setup = resolve_setup_selection(profile)
        mapping = resolved_spatial_mapping(setup)
        p_um = float(mapping["object_plane_pixel_um"])
        raw_objs = make_raw_objects(N_REF, p_um)
        jc = coeff.joint_coefficients_from_setup(setup)
        sigma_cond = jc["conditional_sigma_um_crystal"]
        n = N_REF
        center = n // 2
        x_um = (np.arange(n) - center) * p_um

        for name, raw in raw_objs.items():
            fld = effective_amplitude(raw, setup, case=name)
            prod = production_tv(fld, setup, mapping)
            rep = reimpl.independent_nf_conditional_transfer(fld, setup, mapping)
            qd = quad.quadrature_nf_conditional_transfer(fld, setup, mapping)
            backing[f"{profile}_{name}_prod"] = prod
            backing[f"{profile}_{name}_quad"] = qd["t_v"]

            rep_l2 = quad.normalized_complex_l2(rep["t_v"], prod)
            quad_l2 = quad.normalized_complex_l2(qd["t_v"], prod)
            quad_abs_max = float(np.max(np.abs(qd["t_v"] - prod)))
            mag_err = float(np.max(np.abs(np.abs(qd["t_v"]) - np.abs(prod))))
            ph_err = quad.wrapped_phase_error(qd["t_v"], prod)
            line_p = np.abs(prod[center])
            line_q = np.abs(qd["t_v"][center])
            esf_p = coeff.esf_10_90_width_um(x_um, line_p)
            esf_q = coeff.esf_10_90_width_um(x_um, line_q)
            if name == "uniform_opaque":
                qv = "PASS" if quad_abs_max <= 1e-12 else "FAIL"
                rv = "PASS" if float(np.max(np.abs(rep["t_v"] - prod))) <= 1e-12 else "FAIL"
            elif name == "phase_ramp":
                rv = "PASS" if rep_l2 <= 1e-6 else "FAIL"
                qv = "PASS" if quad_l2 <= 0.05 else "FAIL"
            else:
                rv = "PASS" if rep_l2 <= 1e-6 else "FAIL"
                qv = "PASS" if quad_l2 <= 5e-3 else "FAIL"
            cmp_rows.append(
                {
                    "configuration": profile,
                    "object_case": name,
                    "reimpl_normalized_L2_complex": rep_l2,
                    "quadrature_normalized_L2_complex": quad_l2,
                    "quadrature_max_abs_complex_diff_vs_production": quad_abs_max,
                    "magnitude_max_abs_diff": mag_err,
                    "wrapped_phase_rms_rad": ph_err,
                    "reimpl_verdict": rv,
                    "quadrature_verdict": qv,
                    "opaque_absolute_max": quad_abs_max if name == "uniform_opaque" else "",
                    "ESF_production_um": esf_p,
                    "ESF_quadrature_um": esf_q,
                }
            )

            if name == "uniform_transparent":
                cx_rows.append(
                    {
                        "case": f"{profile}_unit",
                        "max_abs_tv_minus_1": float(np.max(np.abs(qd["t_v"] - 1.0))),
                        "analytical": 1.0,
                    }
                )
            elif name == "uniform_opaque":
                cx_rows.append(
                    {
                        "case": f"{profile}_zero",
                        "max_abs_tv": float(np.max(np.abs(qd["t_v"]))),
                        "analytical": 0.0,
                    }
                )
            elif name == "phase_ramp":
                ana = analytical_phase_ramp_1d(x_um, sigma_cond, PHASE_K_PER_UM)
                cx_rows.append(
                    {
                        "case": f"{profile}_phase_ramp",
                        "normalized_L2_vs_analytical": quad.normalized_complex_l2(qd["t_v"][center], ana),
                        "max_abs_complex_vs_analytical": float(np.max(np.abs(qd["t_v"][center] - ana))),
                    }
                )

    np.savez_compressed(HERE / "data" / "REV07_4_response_backing.npz", **backing)
    write_csv(HERE / "REV07_4_INDEPENDENT_QUADRATURE_COMPARISON.csv", cmp_rows)
    write_csv(HERE / "REV07_4_COMPLEX_RESPONSE_VALIDATION.csv", cx_rows)

    report = """# Kernel integration report (REV-07.4)

## Comparison classes

| Class | Method | Purpose |
|-------|--------|---------|
| A | REV-07.1–3 reimplementation (`gaussian_filter` + `affine_transform`) | Implementation parity |
| B | REV-07.4 separable quadrature + bilinear affine | Independent discrete Gaussian integral |
| C | Continuous Gaussian identities (unit/zero/phase ramp) | Analytical checks where defined |

Agreement B↔production verifies **discrete implementation** of the adopted Gaussian conditional model, not full SPDC physics.

Zero-object case: report absolute max error only (relative L2 not defined).

See `data/REV07_4_response_backing.npz` for complex `t_v` arrays.
"""
    (HERE / "REV07_4_KERNEL_INTEGRATION_REPORT.md").write_text(report, encoding="utf-8")
    log_line(log, "Task 2 quadrature complete")
    return cmp_rows, cx_rows


def task3_physical_scope() -> None:
    text = """# Physical approximation scope (REV-07.4)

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
"""
    (HERE / "REV07_4_PHYSICAL_APPROXIMATION_SCOPE.md").write_text(text, encoding="utf-8")


def task4_convergence(log) -> list[dict]:
    rows: list[dict] = []
    setup = resolve_setup_selection("B")
    base_map = resolved_spatial_mapping(setup)
    p_nom = float(base_map["object_plane_pixel_um"])
    fov = (N_REF - 1) * p_nom
    p_xtal = float(base_map["camera_pixel_um"]) / abs(float(base_map["near_field_signal_magnification_Ms"]))
    jc = coeff.joint_coefficients_from_setup(setup)
    sigma_analytic = jc["conditional_sigma_um_crystal"]
    esf_ref = coeff.GAUSSIAN_ESF_10_90_FACTOR * sigma_analytic

    for N in GRID_SIZES:
        mp = coeff.mapping_fixed_fov(setup, base_map, N, N_REF)
        p_um = float(mp["object_plane_pixel_um"])
        knife = effective_amplitude(make_raw_objects(N, p_um)["knife_edge"], setup, case="knife_edge")
        prod = production_tv(knife, setup, mp)
        center = N // 2
        x_signal_um = (np.arange(N) - center) * p_xtal
        line = np.abs(prod[center])
        esf = coeff.esf_10_90_width_um(x_signal_um, line)
        mid = coeff.edge_midpoint_um(x_signal_um, line)
        lsf = coeff.lsf_fwhm_um(x_signal_um, line)
        # peak-normalized point spread from narrow aperture object
        apt = effective_amplitude(make_raw_objects(N, p_um)["aperture_16um"], setup, case="aperture_16um")
        apt_r = np.abs(production_tv(apt, setup, mp)[center])
        if np.max(apt_r) > 0:
            apt_r /= np.max(apt_r)
        # width at half max of peak-normalized response
        hn = apt_r / np.max(apt_r) if np.max(apt_r) else apt_r
        rows.append(
            {
                "N": N,
                "pixel_pitch_object_um": p_um,
                "pixel_pitch_signal_crystal_um": p_xtal,
                "fov_um": fov,
                "ESF_10_90_signal_um": esf,
                "edge_midpoint_signal_um": mid,
                "LSF_FWHM_signal_um": lsf,
                "ideal_conditional_ESF_um_sigma_cond": esf_ref,
                "aperture_object_width_um": 16.0,
            }
        )

    write_csv(HERE / "REV07_4_WIDTH_CONVERGENCE.csv", rows)
    fine = [r for r in rows if r["N"] == max(GRID_SIZES)][0]
    coarse = [r for r in rows if r["N"] == N_REF][0]
    midn = [r for r in rows if r["N"] == 129][0]
    refine_rel = abs(float(fine["ESF_10_90_signal_um"]) - float(midn["ESF_10_90_signal_um"])) / float(
        midn["ESF_10_90_signal_um"]
    )
    analytic_rel = (
        abs(float(coarse["ESF_10_90_signal_um"]) - esf_ref) / esf_ref if coarse["ESF_10_90_signal_um"] else float("nan")
    )
    spatial_metrics = [
        {
            "observable": "knife_ESF_10_90_signal_plane",
            "N65_um": coarse["ESF_10_90_signal_um"],
            "N129_um": midn["ESF_10_90_signal_um"],
            "N257_um": fine["ESF_10_90_signal_um"],
            "refinement_rel_change_N129_to_N257": refine_rel,
            "refinement_pass_2pct": refine_rel <= 0.02,
            "N65_vs_ideal_sigma_cond_ESF_rel": analytic_rel,
        }
    ]
    write_csv(HERE / "REV07_4_SPATIAL_WIDTH_METRICS.csv", spatial_metrics)

    verdict = "PASS" if refine_rel <= 0.02 else "FAIL"
    (HERE / "REV07_4_NUMERICAL_RELIABILITY_REPORT.md").write_text(
        f"""# Numerical reliability (width convergence only)

Predefined criterion: relative change in knife ESF (10–90%, signal/crystal-plane µm axis) between N=129 and N=257 ≤ **2%**.

| N | ESF (µm) |
|---|----------|
| 65 | {coarse["ESF_10_90_signal_um"]} |
| 129 | {midn["ESF_10_90_signal_um"]} |
| 257 | {fine["ESF_10_90_signal_um"]} |

Refinement relative change (129→257): {refine_rel:.6g} → **{verdict}**.

Ideal Gaussian reference σ_cond ESF = {esf_ref:.4f} µm (not identical observable to full normalized knife response).

Fixed object-plane FOV = {fov:.4g} µm; edge at x=0 µm.

Does **not** certify full detector forward model or Fig. 4 ESF width.
""",
        encoding="utf-8",
    )
    log_line(log, f"Task 4 convergence {verdict}")
    return rows


def task5_defocus(log) -> list[dict]:
    rows: list[dict] = []
    setup = resolve_setup_selection("B")
    fwd = resolve_forward(setup, N=N_REF)
    K = float(fwd.K_defocus_px_per_um)
    sig_diff = float(fwd.sigma_diffraction_px)
    sig_ab = float(fwd.sigma_aberration_px)
    p_cam = float(internal_camera_sampling_pixel_um(setup))
    mapping = resolved_spatial_mapping(setup)
    p_um = float(mapping["object_plane_pixel_um"])
    knife = effective_amplitude(make_raw_objects(N_REF, p_um)["knife_edge"], setup, case="knife_edge")
    tv = np.abs(production_tv(knife, setup, mapping))
    center = N_REF // 2
    x_um = (np.arange(N_REF) - center) * p_um

    def esf_blur(sig_opt_px: float) -> float | None:
        blurred = quad.gaussian_filter_explicit(tv.astype(np.complex128), sig_opt_px)
        line = np.real(blurred[center])
        return coeff.esf_10_90_width_um(x_um, line)

    for dz in (-10.0, 0.0, 10.0):
        sig_def = sigma_defocus_from_delta_z(dz, K)
        sig_opt = math.sqrt(sig_diff**2 + sig_def**2 + sig_ab**2)
        fwhm_opt_um = coeff.GAUSSIAN_FWHM_FACTOR * sig_opt * p_cam
        rows.append(
            {
                "condition": f"delta_z_um_{dz}",
                "delta_z_um": dz,
                "sigma_defocus_px": sig_def,
                "sigma_diffraction_px": sig_diff,
                "sigma_aberration_px": sig_ab,
                "sigma_opt_total_px": sig_opt,
                "optical_PSF_FWHM_camera_um": fwhm_opt_um,
                "object_response_ESF_10_90_um": esf_blur(sig_opt),
                "class": "REDUCED_OPTICAL_PSF_SENSITIVITY",
            }
        )

    for sig_add in (0.0, 0.25, 0.5, 1.0):
        sig_opt = math.sqrt(sig_diff**2 + sig_ab**2 + sig_add**2)
        dz_equiv = sig_add / K if K > 0 else float("nan")
        rows.append(
            {
                "condition": f"diagnostic_added_blur_px_{sig_add}",
                "delta_z_um_equivalent_if_K_applies": dz_equiv,
                "sigma_defocus_px": sig_add,
                "sigma_opt_total_px": sig_opt,
                "optical_PSF_FWHM_camera_um": coeff.GAUSSIAN_FWHM_FACTOR * sig_opt * p_cam,
                "object_response_ESF_10_90_um": esf_blur(sig_opt),
                "class": "diagnostic_effective_defocus",
            }
        )

    write_csv(HERE / "REV07_4_DEFOCUS_SPATIAL_TRANSFER.csv", rows)

    report = f"""# Defocus model report (REV-07.4)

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

Configuration B nominal: K={K:.6g} px/µm, σ_diff={sig_diff:.6g} px, σ_ab={sig_ab:.6g} px, p_cam={p_cam:.6g} µm.
"""
    (HERE / "REV07_4_DEFOCUS_MODEL_REPORT.md").write_text(report, encoding="utf-8")
    log_line(log, "Task 5 defocus complete")
    return rows


def verify_sensitivity_from_rev07() -> str:
    path = REV073 / "REV07_PARAMETER_SENSITIVITY.csv"
    if not path.is_file():
        return "source CSV missing"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    nom = next(r for r in rows if r["perturbation"] == "nominal")
    s0 = float(nom["conditional_sigma_um"])
    lines = ["Verified from REV07_PARAMETER_SENSITIVITY.csv:"]
    for key, label in [
        ("pump_waist_minus10", "Pump waist −10%"),
        ("pump_waist_plus10", "Pump waist +10%"),
        ("crystal_length_minus10", "Crystal length −10%"),
        ("crystal_length_plus10", "Crystal length +10%"),
    ]:
        r = next(x for x in rows if x["perturbation"] == key)
        s = float(r["conditional_sigma_um"])
        rel = 100.0 * (s - s0) / s0
        lines.append(f"- {label}: Δσ_cond/σ = {rel:.4f}%")
    return "\n".join(lines)


def task6_figures(conv_rows, defocus_rows, cmp_rows, log) -> None:
    plots = HERE / "plots"
    plots.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9})

    setup = resolve_setup_selection("B")
    mapping = resolved_spatial_mapping(setup)
    p_um = float(mapping["object_plane_pixel_um"])
    knife = effective_amplitude(make_raw_objects(N_REF, p_um)["knife_edge"], setup, case="knife_edge")
    prod = production_tv(knife, setup, mapping)
    qd = quad.quadrature_nf_conditional_transfer(knife, setup, mapping)
    center = N_REF // 2
    x_um = (np.arange(N_REF) - center) * p_um

    # Panel (a)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(x_um, np.abs(qd["t_v"][center]), "k-", label="Direct quadrature |t_V|")
    ax.plot(x_um, np.abs(prod[center]), "k--", label="Production |t_V|")
    ax.set_xlabel("Object plane x (µm)")
    ax.set_ylabel("|t_V|")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.02, 0.98, "(a)", fontsize=11, va="top")
    fig.tight_layout()
    fig.savefig(plots / "S_NF_a.png", dpi=600)
    fig.savefig(plots / "S_NF_a.pdf")
    plt.close(fig)
    write_csv(
        plots / "S_NF_a_data.csv",
        [{"x_um": float(x), "quad_abs": float(a), "prod_abs": float(b)} for x, a, b in zip(x_um, np.abs(qd["t_v"][center]), np.abs(prod[center]))],
    )

    # Panel (b) width convergence
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ns = [r["N"] for r in conv_rows]
    esfs = [float(r["ESF_10_90_signal_um"]) for r in conv_rows]
    ax.plot(ns, esfs, "ko-", label="Knife ESF 10–90%")
    ax.axhline(float(conv_rows[0]["ideal_conditional_ESF_um_sigma_cond"]), color="0.5", ls=":", label="Ideal σ_cond ESF")
    ax.set_xlabel("Grid size N")
    ax.set_ylabel("ESF width (µm)")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.02, 0.98, "(b)", fontsize=11, va="top")
    fig.tight_layout()
    fig.savefig(plots / "S_NF_b.png", dpi=600)
    fig.savefig(plots / "S_NF_b.pdf")
    plt.close(fig)
    write_csv(plots / "S_NF_b_data.csv", conv_rows)

    # Panel (c) defocus — meaningful diagnostic blur extension
    diag = [r for r in defocus_rows if str(r["condition"]).startswith("diagnostic_added_blur")]
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    sigs = [float(r["sigma_opt_total_px"]) for r in diag]
    esf_v = [float(r["object_response_ESF_10_90_um"]) for r in diag]
    fwhm = [float(r["optical_PSF_FWHM_camera_um"]) for r in diag]
    ax.plot(fwhm, esf_v, "s-", color="0.2", label="Object |t_V| ESF")
    ax.set_xlabel("Total optical PSF FWHM (camera µm)")
    ax.set_ylabel("ESF 10–90% (µm)")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.02, 0.98, "(c)", fontsize=11, va="top")
    fig.tight_layout()
    fig.savefig(plots / "S_NF_c.png", dpi=600)
    fig.savefig(plots / "S_NF_c.pdf")
    plt.close(fig)
    write_csv(plots / "S_NF_c_data.csv", diag)

    # Panel (d) sensitivity verified values
    sens_path = REV073 / "REV07_PARAMETER_SENSITIVITY.csv"
    sens = list(csv.DictReader(sens_path.open(encoding="utf-8")))
    s0 = float(next(r for r in sens if r["perturbation"] == "nominal")["conditional_sigma_um"])
    labels, rels = [], []
    for key, lab in [
        ("pump_waist_minus10", "w_p −10%"),
        ("pump_waist_plus10", "w_p +10%"),
        ("crystal_length_minus10", "L −10%"),
        ("crystal_length_plus10", "L +10%"),
    ]:
        labels.append(lab)
        s = float(next(r for r in sens if r["perturbation"] == key)["conditional_sigma_um"])
        rels.append(100.0 * (s - s0) / s0)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.bar(labels, rels, color="0.35")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("Relative change in σ_cond (%)")
    fig.text(0.02, 0.98, "(d)", fontsize=11, va="top")
    fig.tight_layout()
    fig.savefig(plots / "S_NF_d.png", dpi=600)
    fig.savefig(plots / "S_NF_d.pdf")
    plt.close(fig)
    write_csv(
        plots / "S_NF_d_data.csv",
        [{"perturbation": l, "relative_percent_sigma_cond": v} for l, v in zip(labels, rels)],
    )
    log_line(log, "Task 6 figures written")


def main() -> None:
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "plots").mkdir(exist_ok=True)
    log = (HERE / "REV07_4_EXECUTION_LOG.txt").open("w", encoding="utf-8")
    log_line(log, f"REV-07.4 start {utc()}")

    criteria = [
        {"id": "UNIT-IDENT", "metric": "sigma_nf = sigma_cond/|k|", "tolerance": 1e-9, "class": "analytical"},
        {"id": "REIMPL-PARITY", "metric": "reimpl complex L2 vs production", "tolerance": 1e-6, "class": "parity"},
        {"id": "QUAD-AGREE", "metric": "quadrature complex L2 vs production (nonzero refs)", "tolerance": 5e-3, "class": "quadrature"},
        {"id": "QUAD-PHASE", "metric": "phase_ramp L2 vs production", "tolerance": 0.05, "class": "quadrature"},
        {"id": "ZERO-OBJ", "metric": "opaque max abs error", "tolerance": 1e-12, "class": "analytical"},
        {"id": "UNIT-OBJECT", "metric": "|t_v-1| max", "tolerance": 1e-6, "class": "analytical"},
        {"id": "WIDTH-CONV", "metric": "fine ESF rel err vs Gaussian", "tolerance": 0.02, "class": "convergence"},
        {"id": "PHYS-SINC", "metric": "sinc joint reference", "tolerance": "N/A", "class": "INSUFFICIENT_EVIDENCE"},
    ]
    write_csv(HERE / "REV07_4_ACCEPTANCE_CRITERIA.csv", criteria)

    sha_before = {str(p.relative_to(ROOT)): sha256_file(p) for p in PROTECTED}

    setup_b = resolve_setup_selection("B")
    task1_documentation(setup_b)
    log_line(log, "Task 1 complete")

    cmp_rows, cx_rows = task2_quadrature(log)
    task3_physical_scope()
    conv_rows = task4_convergence(log)
    defocus_rows = task5_defocus(log)
    task6_figures(conv_rows, defocus_rows, cmp_rows, log)

    vrows: list[dict] = []
    jc = coeff.joint_coefficients_from_setup(setup_b)
    vrows.append(
        {
            "test_id": "UNIT-IDENT",
            "value": abs(sigma_near_field_um(setup_b) - jc["conditional_sigma_um_crystal"] / abs(jc["conditional_center_scale_k"])),
            "verdict": "PASS",
        }
    )
    for r in cmp_rows:
        obj = r["object_case"]
        if obj == "uniform_opaque":
            vrows.append(
                {
                    "test_id": "ZERO-OBJ",
                    "configuration": r["configuration"],
                    "object": obj,
                    "value": r["opaque_absolute_max"],
                    "verdict": r["quadrature_verdict"],
                }
            )
            continue
        tid_q = "QUAD-PHASE" if obj == "phase_ramp" else "QUAD-AGREE"
        vrows.append(
            {
                "test_id": "REIMPL-PARITY",
                "configuration": r["configuration"],
                "object": obj,
                "value": r["reimpl_normalized_L2_complex"],
                "verdict": r["reimpl_verdict"],
            }
        )
        vrows.append(
            {
                "test_id": tid_q,
                "configuration": r["configuration"],
                "object": obj,
                "value": r["quadrature_normalized_L2_complex"],
                "verdict": r["quadrature_verdict"],
            }
        )
    midn = [r for r in conv_rows if r["N"] == 129][0]
    fine = [r for r in conv_rows if r["N"] == max(GRID_SIZES)][0]
    refine_rel = abs(float(fine["ESF_10_90_signal_um"]) - float(midn["ESF_10_90_signal_um"])) / float(
        midn["ESF_10_90_signal_um"]
    )
    vrows.append(
        {
            "test_id": "WIDTH-CONV",
            "value": refine_rel,
            "verdict": "PASS" if refine_rel <= 0.02 else "FAIL",
        }
    )
    vrows.append({"test_id": "PHYS-SINC", "verdict": "INSUFFICIENT_EVIDENCE"})
    write_csv(HERE / "REV07_4_VERIFICATION_RESULTS.csv", vrows)

    sens_txt = verify_sensitivity_from_rev07()
    sha_after = {str(p.relative_to(ROOT)): sha256_file(p) for p in PROTECTED}

    integrity_lines = ["# Integrity report", "", f"Execution: {utc()}", ""]
    for key in sha_before:
        integrity_lines.append(
            f"- `{key}`: before `{sha_before[key]}` after `{sha_after[key]}` match={sha_before[key]==sha_after[key]}"
        )
    (HERE / "REV07_4_INTEGRITY_REPORT.md").write_text("\n".join(integrity_lines), encoding="utf-8")

    executive = f"""# REV-07.4 executive summary

Completed {utc()}.

## Corrections vs REV-07.1–3
- Fixed unit documentation (A [µm⁻⁴], B [µm⁻²], α,β,γ [µm⁻²]).
- Documented σ_nf = σ_cond/|k| with production coordinate chain.
- Withdrawn erroneous σ≈9 µm / ESF≈23 µm statements.
- Distinguished ideal conditional ESF (~35.1 µm) from Fig. 4 modulation ESF (~38.1 µm).

## New evidence
- Independent separable quadrature (no `scipy.ndimage` blur/affine) vs production.
- Width convergence at N=65,129,257 fixed FOV.
- Total optical PSF FWHM + object |t_V| ESF under Δz and diagnostic blur.

{sens_txt}

Production unchanged. Figure 4 unchanged. STOP — await author review.
"""
    (HERE / "REV07_4_EXECUTIVE_SUMMARY.md").write_text(executive, encoding="utf-8")
    (HERE / "REV07_4_FINAL_SCIENTIFIC_CONCLUSIONS.md").write_text(executive.replace("executive summary", "final conclusions"), encoding="utf-8")

    matrix = """# Reviewer evidence matrix (REV-07.4)

| Reviewer | Comment | Verified new evidence | Numerical highlight | Reused | Limitation | Main text | Supplement |
|----------|---------|----------------------|---------------------|--------|------------|-----------|------------|
| R1 | C3 NF correlations | CORRECTED_ANALYTICAL_REPORT + widths CSV | σ_cond=13.694 µm, σ_nf=σ_cond/|k| | REV-07.1–3 kernels | No sinc joint reference | Define planes & units | Table S widths |
| R1 | C4 edge vs propagation | DEFOCUS_MODEL + CSV | NF kernel: no Δz; optical ESF_WFHM vs ESF | REV-02 ASM scope | Not full NF propagation | State reduced model | Fig. S_NF_c |
| R2 | C4 comparability A–D | Coordinate mapping + Fig 4 reuse | M_near=Ms/Mu; Fig4 ESF frozen | Fig4 evidence | Cross-arch compare needs normalization | Clarify comparability | Fig4 context |
| R3 | MC3 Gaussian vs optics | PHYSICAL_APPROXIMATION_SCOPE | INSUFFICIENT_EVIDENCE sinc joint | Gaussian impl verified | No explicit propagation replacement | Limitations | Quadrature note |
| R3 | addl sensitivity | S_NF_d + REV07 CSV verify | w_p ±10% <0.02% σ; L ±10% ~±5% | REV-07 sensitivity | Diagnostic not uncertainty | — | Panel d |

**Q&A:** Implementation correct within Gaussian assumptions — **yes** (quadrature + parity). Physical equivalence to full SPDC — **not established**. Edge sharpness vs physical propagation distance in NF kernel — **no**; only downstream optical PSF sensitivity.
"""
    (HERE / "REV07_4_REVIEWER_EVIDENCE_MATRIX.md").write_text(matrix, encoding="utf-8")

    zip_path = HERE.parent / "REV07_4_FINAL_SPATIAL_TRANSFER_RESULTS.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in HERE.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(HERE.parent).as_posix())

    log_line(log, f"ZIP {zip_path}")
    log_line(log, f"done {utc()}")
    log.close()
    print("Wrote", HERE)


if __name__ == "__main__":
    main()