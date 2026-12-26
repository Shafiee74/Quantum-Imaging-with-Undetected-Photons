"""Coefficients and metrics shared by REV-07.4 (documentation units corrected)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def pump_waist_um(setup) -> float:
    w = setup.pump_waist_um
    if w is None:
        w = 100.0
    return float(w)


def joint_coefficients_from_setup(
    setup, *, crystal_length_mm: float | None = None, pump_waist_um_override: float | None = None
) -> dict[str, float]:
    L_um = float(crystal_length_mm if crystal_length_mm is not None else setup.crystal_length_mm) * 1.0e3
    lam_d = float(setup.lambda_s_nm) * 1.0e-3
    lam_u = float(setup.lambda_i_nm) * 1.0e-3
    w_um = float(pump_waist_um_override if pump_waist_um_override is not None else pump_waist_um(setup))
    lam_sum = lam_d + lam_u
    # P ∝ exp[−A |λ_i ρ_d + λ_s ρ_u|² − B |ρ_d − ρ_u|²], ρ in µm, λ in µm → A [µm⁻⁴], B [µm⁻²]
    A = 2.0 / (w_um * w_um * lam_sum * lam_sum)
    B = 4.0 * math.pi / (L_um * lam_sum)
    alpha = A * lam_d * lam_d + B
    beta = A * lam_u * lam_u + B
    gamma = A * lam_d * lam_u - B
    sigma_cond = 1.0 / math.sqrt(2.0 * alpha)
    k = -gamma / alpha
    return {
        "A_per_um4": A,
        "B_per_um2": B,
        "alpha_uu_per_um2": alpha,
        "beta_dd_per_um2": beta,
        "gamma_du_per_um2": gamma,
        "lambda_d_um": lam_d,
        "lambda_u_um": lam_u,
        "conditional_center_scale_k": k,
        "conditional_sigma_um_crystal": sigma_cond,
        "pump_waist_um": w_um,
        "crystal_length_um": L_um,
    }


def joint_positive_definite(c: dict[str, float]) -> tuple[bool, float, float]:
    alpha, beta, gamma = c["alpha_uu_per_um2"], c["beta_dd_per_um2"], c["gamma_du_per_um2"]
    tr = alpha + beta
    det = alpha * beta - gamma * gamma
    disc = max(tr * tr - 4 * det, 0.0)
    e1 = 0.5 * (tr + math.sqrt(disc))
    e2 = 0.5 * (tr - math.sqrt(disc))
    return det > 0 and alpha > 0 and beta > 0, float(e1), float(e2)


GAUSSIAN_FWHM_FACTOR = 2.0 * math.sqrt(2.0 * math.log(2.0))
GAUSSIAN_ESF_10_90_FACTOR = 2.563103


def esf_10_90_width_um(x_um: np.ndarray, line: np.ndarray) -> float | None:
    y = np.asarray(line, dtype=np.float64)
    x = np.asarray(x_um, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(x)
    if np.sum(m) < 4:
        return None
    y, x = y[m], x[m]
    y0, y1 = float(np.min(y)), float(np.max(y))
    if y1 - y0 < 1.0e-12:
        return None
    yn = (y - y0) / (y1 - y0)

    def cross(level: float) -> float | None:
        idx = np.where(np.diff(np.sign(yn - level)))[0]
        if idx.size == 0:
            return None
        i = int(idx[0])
        t = (level - yn[i]) / (yn[i + 1] - yn[i] + 1.0e-30)
        return float(x[i] + t * (x[i + 1] - x[i]))

    x10, x90 = cross(0.1), cross(0.9)
    if x10 is None or x90 is None:
        return None
    return abs(x90 - x10)


def edge_midpoint_um(x_um: np.ndarray, line: np.ndarray) -> float | None:
    y = np.asarray(line, dtype=np.float64)
    x = np.asarray(x_um, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(x)
    if np.sum(m) < 4:
        return None
    y, x = y[m], x[m]
    y0, y1 = float(np.min(y)), float(np.max(y))
    if y1 - y0 < 1.0e-12:
        return None
    yn = (y - y0) / (y1 - y0)
    idx = np.where(np.diff(np.sign(yn - 0.5)))[0]
    if idx.size == 0:
        return None
    i = int(idx[0])
    t = (0.5 - yn[i]) / (yn[i + 1] - yn[i] + 1.0e-30)
    return float(x[i] + t * (x[i + 1] - x[i]))


def lsf_fwhm_um(x_um: np.ndarray, line: np.ndarray) -> float | None:
    y = np.asarray(line, dtype=np.float64)
    x = np.asarray(x_um, dtype=np.float64)
    if len(x) < 5:
        return None
    dy = np.gradient(y, x)
    m = float(np.max(np.abs(dy)))
    if m <= 1.0e-30:
        return None
    yn = np.abs(dy) / m
    half = 0.5
    above = yn >= half
    if not np.any(above):
        return None
    idx = np.where(above)[0]
    return float(x[idx[-1]] - x[idx[0]])


def mapping_fixed_fov(setup, mapping: dict[str, Any], N: int, N_ref: int = 65) -> dict[str, Any]:
    p_nom = float(mapping["object_plane_pixel_um"])
    fov = (N_ref - 1) * p_nom
    p_obj = fov / float(N - 1)
    signed_m = float(mapping["signed_object_to_camera_magnification"])
    p_cam = float(mapping["camera_pixel_um"])
    out = dict(mapping)
    out["object_plane_pixel_um"] = p_obj
    out["object_to_camera_index_scale"] = signed_m * p_obj / p_cam
    out["diagnostic_fov_um"] = fov
    out["diagnostic_N"] = N
    return out