"""Independent near-field conditional transfer via explicit quadrature (no scipy.ndimage)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from rev07_4_coefficients import joint_coefficients_from_setup


def gaussian_kernel_1d(sigma_px: float, *, n_sigma: float = 4.0) -> np.ndarray:
    sig = float(sigma_px)
    if not np.isfinite(sig) or sig <= 0.0:
        return np.array([1.0], dtype=np.float64)
    radius = int(math.ceil(n_sigma * sig))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    w = np.exp(-0.5 * (x / sig) ** 2)
    w /= np.sum(w)
    return w


def convolve_axis(field: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    k = np.asarray(kernel, dtype=np.float64)
    comp = np.asarray(field, dtype=np.float64)
    out = np.empty_like(comp)
    if axis == 0:
        for j in range(comp.shape[1]):
            out[:, j] = np.convolve(comp[:, j], k, mode="same")
    else:
        for i in range(comp.shape[0]):
            out[i, :] = np.convolve(comp[i, :], k, mode="same")
    return out


def gaussian_filter_explicit(field: np.ndarray, sigma_px: float) -> np.ndarray:
    k = gaussian_kernel_1d(sigma_px)
    re = convolve_axis(convolve_axis(np.real(field), k, 0), k, 1)
    im = convolve_axis(convolve_axis(np.imag(field), k, 0), k, 1)
    return (re + 1j * im).astype(np.complex128)


def nearest_sample_complex(field: np.ndarray, row: float, col: float) -> complex:
    h, w = field.shape
    ri = int(np.clip(round(row), 0, h - 1))
    ci = int(np.clip(round(col), 0, w - 1))
    return complex(field[ri, ci])


def bilinear_sample_complex(field: np.ndarray, row: float, col: float) -> complex:
    h, w = field.shape
    r = float(row)
    c = float(col)
    if not np.isfinite(r) or not np.isfinite(c):
        return 0.0 + 0.0j
    if r <= 0.0 or c <= 0.0 or r >= h - 1 or c >= w - 1:
        ri = int(np.clip(round(r), 0, h - 1))
        ci = int(np.clip(round(c), 0, w - 1))
        return complex(field[ri, ci])
    r0 = int(math.floor(r))
    c0 = int(math.floor(c))
    dr, dc = r - r0, c - c0
    r1, c1 = r0 + 1, c0 + 1
    v00, v01 = field[r0, c0], field[r0, c1]
    v10, v11 = field[r1, c0], field[r1, c1]
    top = v00 * (1 - dc) + v01 * dc
    bot = v10 * (1 - dc) + v11 * dc
    return top * (1 - dr) + bot * dr


def affine_resample_complex(
    field: np.ndarray, *, scale: float, center: np.ndarray, interpolation: str = "nearest"
) -> np.ndarray:
    h, w = field.shape
    k = float(scale)
    cen = np.asarray(center, dtype=np.float64)
    out = np.zeros((h, w), dtype=np.complex128)
    sampler = nearest_sample_complex if interpolation == "nearest" else bilinear_sample_complex
    if not np.isfinite(k) or abs(k) <= 1.0e-30:
        iy = int(np.clip(round(cen[0]), 0, h - 1))
        ix = int(np.clip(round(cen[1]), 0, w - 1))
        out[:, :] = field[iy, ix]
        return out
    for iy in range(h):
        for ix in range(w):
            p = np.array([iy, ix], dtype=np.float64)
            src = cen + k * (p - cen)
            out[iy, ix] = sampler(field, src[0], src[1])
    return out


def map_object_to_camera_affine(field: np.ndarray, index_scale: float) -> np.ndarray:
    k = 1.0 / float(index_scale)
    center = (np.asarray(field.shape, dtype=np.float64) - 1.0) / 2.0
    return affine_resample_complex(field, scale=k, center=center, interpolation="nearest")


def quadrature_nf_conditional_transfer(
    field: np.ndarray,
    setup,
    mapping: dict[str, Any],
) -> dict[str, Any]:
    """Explicit Gaussian blur + affine + envelope + normalization (production-equivalent physics)."""
    mapped = map_object_to_camera_affine(field, float(mapping["object_to_camera_index_scale"]))
    coeff = joint_coefficients_from_setup(setup)
    A, B = coeff["A_per_um4"], coeff["B_per_um2"]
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
        blurred = gaussian_filter_explicit(src, sigma_px)
        sampled = affine_resample_complex(blurred, scale=k, center=center_px, interpolation="nearest")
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


def normalized_complex_l2(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=np.complex128) - np.asarray(b, dtype=np.complex128)
    r = np.asarray(b, dtype=np.complex128)
    dn = float(np.sqrt(np.mean(np.abs(d) ** 2)))
    rn = float(np.sqrt(np.mean(np.abs(r) ** 2)))
    if rn <= 1.0e-30:
        return float("nan")
    return dn / rn


def wrapped_phase_error(a: np.ndarray, b: np.ndarray, *, mag_floor: float = 0.05) -> float:
    ma = np.abs(a)
    mb = np.abs(b)
    live = (ma >= mag_floor) & (mb >= mag_floor)
    if not np.any(live):
        return float("nan")
    dp = np.angle(a[live]) - np.angle(b[live])
    dp = (dp + np.pi) % (2 * np.pi) - np.pi
    return float(np.sqrt(np.mean(dp * dp)))