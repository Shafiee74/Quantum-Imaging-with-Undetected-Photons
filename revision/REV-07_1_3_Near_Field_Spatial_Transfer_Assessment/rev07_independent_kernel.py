"""Independent near-field Gaussian conditional-kernel reference (no production imports)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter


def pump_waist_um(setup) -> float:
    w = setup.pump_waist_um
    if w is None:
        w = 100.0
    return float(w)


def joint_coefficients_from_setup(
    setup, *, crystal_length_mm: float | None = None, pump_waist_um_override: float | None = None
) -> dict[str, float]:
    """Mirror setup_params.near_field_joint_gaussian_coefficients (documented P10 Eq. 9)."""
    L_um = float(crystal_length_mm if crystal_length_mm is not None else setup.crystal_length_mm) * 1.0e3
    lam_d = float(setup.lambda_s_nm) * 1.0e-3
    lam_u = float(setup.lambda_i_nm) * 1.0e-3
    w_um = float(pump_waist_um_override if pump_waist_um_override is not None else pump_waist_um(setup))
    lam_sum = lam_d + lam_u
    A = 2.0 / (w_um * w_um * lam_sum * lam_sum)
    B = 4.0 * math.pi / (L_um * lam_sum)
    alpha = A * lam_d * lam_d + B
    beta = A * lam_u * lam_u + B
    gamma = A * lam_d * lam_u - B
    return {
        "A_per_um2": A,
        "B_per_um2": B,
        "alpha_uu_per_um2": alpha,
        "beta_dd_per_um2": beta,
        "gamma_du_per_um2": gamma,
        "lambda_d_um": lam_d,
        "lambda_u_um": lam_u,
        "conditional_center_scale": -gamma / alpha,
        "conditional_sigma_um": 1.0 / math.sqrt(2.0 * alpha),
        "pump_waist_um": w_um,
        "crystal_length_um": L_um,
    }


def joint_positive_definite(c: dict[str, float]) -> tuple[bool, float, float]:
    alpha, beta, gamma = c["alpha_uu_per_um2"], c["beta_dd_per_um2"], c["gamma_du_per_um2"]
    tr = alpha + beta
    det = alpha * beta - gamma * gamma
    e1 = 0.5 * (tr + math.sqrt(max(tr * tr - 4 * det, 0.0)))
    e2 = 0.5 * (tr - math.sqrt(max(tr * tr - 4 * det, 0.0)))
    return det > 0 and alpha > 0 and beta > 0, float(e1), float(e2)


def gaussian_filter_complex(field: np.ndarray, sigma_px: float) -> np.ndarray:
    sig = float(sigma_px)
    if sig <= 0:
        return np.asarray(field, dtype=np.complex128, order="C")
    re = gaussian_filter(np.real(field), sigma=sig)
    im = gaussian_filter(np.imag(field), sigma=sig)
    return (re + 1j * im).astype(np.complex128)


def resample_affine_complex(value: np.ndarray, scale: float, center: np.ndarray) -> np.ndarray:
    field = np.asarray(value, dtype=np.complex128)
    k = float(scale)
    center = np.asarray(center, dtype=np.float64)
    matrix = np.diag([k, k])
    offset = center - matrix @ center

    def one(comp: np.ndarray) -> np.ndarray:
        return affine_transform(
            comp,
            matrix=matrix,
            offset=offset,
            output_shape=field.shape,
            order=1,
            mode="nearest",
            prefilter=False,
        )

    return one(field.real) + 1j * one(field.imag)


def map_object_to_camera_affine(
    field: np.ndarray, index_scale: float
) -> np.ndarray:
    value = np.asarray(field, dtype=np.complex128)
    k = 1.0 / float(index_scale)
    center = (np.asarray(value.shape, dtype=np.float64) - 1.0) / 2.0
    return resample_affine_complex(value, k, center)


def independent_nf_conditional_transfer(
    field: np.ndarray,
    setup,
    mapping: dict[str, Any],
) -> dict[str, Any]:
    """Reimplemented P10 joint Gaussian conditional response (complex averaging)."""
    mapped = map_object_to_camera_affine(field, float(mapping["object_to_camera_index_scale"]))
    coeff = joint_coefficients_from_setup(setup)
    A, B = coeff["A_per_um2"], coeff["B_per_um2"]
    lam_d, lam_u = coeff["lambda_d_um"], coeff["lambda_u_um"]
    alpha = A * lam_d * lam_d + B
    beta = A * lam_u * lam_u + B
    gamma = A * lam_d * lam_u - B
    k = -gamma / alpha
    env_coeff = beta - (gamma * gamma) / alpha
    p_cam = float(mapping["camera_pixel_um"])
    m_s = float(mapping["near_field_signal_magnification_Ms"])
    p_xtal = p_cam / abs(m_s)
    sigma_um = 1.0 / math.sqrt(2.0 * alpha)
    sigma_px = sigma_um / p_xtal
    h, w = mapped.shape
    x0 = float(getattr(setup, "pump_center_x_um", 0.0) or 0.0)
    y0 = float(getattr(setup, "pump_center_y_um", 0.0) or 0.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    yd = (yy - (h - 1) * 0.5) * p_xtal - y0
    xd = (xx - (w - 1) * 0.5) * p_xtal - x0
    r2 = xd * xd + yd * yd
    envelope = np.exp(-env_coeff * r2)
    center_px = np.array([(h - 1) * 0.5 + y0 / p_xtal, (w - 1) * 0.5 + x0 / p_xtal])

    def joint_unnorm(src: np.ndarray) -> np.ndarray:
        blurred = gaussian_filter_complex(src, sigma_px)
        sampled = resample_affine_complex(blurred, k, center_px)
        return sampled * envelope

    num = joint_unnorm(mapped)
    den = np.clip(np.real(joint_unnorm(np.ones_like(mapped))), 0.0, None)
    peak = float(np.max(den)) if den.size else 0.0
    t_v = np.zeros_like(num)
    if peak > 0:
        live = den > 1.0e-15 * peak
        t_v = np.divide(num, den, out=np.zeros_like(num), where=live)
    return {
        "t_v": t_v,
        "conditional_sigma_um": sigma_um,
        "conditional_center_scale": k,
        "sigma_px": sigma_px,
        "coefficients": coeff,
    }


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


def gaussian_fwhm_um(sigma_um: float) -> float:
    return 2.0 * math.sqrt(2.0 * math.log(2.0)) * float(sigma_um)


def gaussian_esf_10_90_um(sigma_um: float) -> float:
    return 2.563103 * float(sigma_um)


def normalized_l2(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    r = np.asarray(b, dtype=np.float64)
    dn = float(np.sqrt(np.mean(d * d)))
    rn = float(np.sqrt(np.mean(r * r)))
    if rn <= 0:
        return 0.0 if dn <= 0 else float("inf")
    return dn / rn