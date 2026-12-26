"""Corrected band-limited ASM Gaussian round-trip reference (REV-02.4b)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "revision" / "REV-02_4_Targeted_Scientific_Closure"))
from rev02_4_abcd_field import M_rt  # noqa: E402

F_MM = 150.0
LAM_I = 1550e-9
W0 = 80e-6
FIT_R_M = 120e-6


def _grid(n: int, dx: float) -> tuple[np.ndarray, np.ndarray]:
    x = (np.arange(n) - n // 2) * dx
    xx, yy = np.meshgrid(x, x, indexing="xy")
    r2 = xx * xx + yy * yy
    return xx, yy, r2


def bandlimit_mask(fx: np.ndarray, fy: np.ndarray, wavelength_m: float, z_m: float, n: int, dx: float) -> np.ndarray:
    if abs(z_m) < 1e-15:
        return np.ones_like(fx, dtype=np.float64)
    lam = wavelength_m
    du = 1.0 / (n * dx)
    f_lim = 1.0 / (np.sqrt((2 * z_m * du) ** 2 + 1.0) * lam)
    fr = np.sqrt(fx * fx + fy * fy)
    return (fr <= f_lim).astype(np.float64)


def asm_bl(u: np.ndarray, dx: float, wavelength_m: float, z_m: float) -> np.ndarray:
    n = u.shape[0]
    fx = np.fft.fftfreq(n, dx)
    fy = np.fft.fftfreq(n, dx)
    fxx, fyy = np.meshgrid(fx, fy, indexing="xy")
    k = 2.0 * np.pi / wavelength_m
    arg = 1.0 - (wavelength_m * fxx) ** 2 - (wavelength_m * fyy) ** 2
    kz = k * np.sqrt(np.clip(arg, 0, None).astype(np.complex128))
    H = np.exp(1j * z_m * kz)
    H[np.real(arg) < 0] = 0
    H *= bandlimit_mask(fxx, fyy, wavelength_m, z_m, n, dx)
    return np.fft.ifft2(np.fft.fft2(u) * H)


def thin_lens(u: np.ndarray, dx: float, wavelength_m: float, f_m: float) -> np.ndarray:
    _, _, r2 = _grid(u.shape[0], dx)
    k = 2.0 * np.pi / wavelength_m
    return u * np.exp(-1j * k / (2.0 * f_m) * r2)


def pad2(u: np.ndarray) -> tuple[np.ndarray, int]:
    n = u.shape[0]
    m = 2 * n
    out = np.zeros((m, m), dtype=np.complex128)
    r0 = (m - n) // 2
    out[r0 : r0 + n, r0 : r0 + n] = u
    return out, r0


def crop_center(u: np.ndarray, n: int, r0: int) -> np.ndarray:
    return u[r0 : r0 + n, r0 : r0 + n].copy()


def round_trip_asm(n: int, dx: float, delta_mm: float) -> np.ndarray:
    a = (F_MM + delta_mm) * 1e-3
    b = (F_MM - delta_mm) * 1e-3
    f = F_MM * 1e-3
    _, _, r2 = _grid(n, dx)
    u = np.exp(-r2 / (W0 * W0)).astype(np.complex128)
    u, r0 = pad2(u)
    u = asm_bl(u, dx, LAM_I, a)
    u = thin_lens(u, dx, LAM_I, f)
    u = asm_bl(u, dx, LAM_I, b)
    u = asm_bl(u, dx, LAM_I, b)
    u = thin_lens(u, dx, LAM_I, f)
    u = asm_bl(u, dx, LAM_I, a)
    return crop_center(u, n, r0)


def m_rt_si(delta_mm: float) -> np.ndarray:
    M = M_rt(delta_mm)
    A, Bmm, Cmm, D = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
    return np.array([[A, Bmm * 1e-3], [Cmm * 1e3, D]], dtype=np.float64)


def abcd_gaussian_reference(n: int, dx: float, delta_mm: float) -> np.ndarray:
    """U ~ (w0/wout) exp(-r^2/wout^2 + i a_ref r^2), convention U exp(+i k r^2/(2q))."""
    A, B, C, D = m_rt_si(delta_mm).ravel()
    k = 2.0 * np.pi / LAM_I
    q_in = -1j * math.pi * W0 * W0 / LAM_I
    q_out = (A * q_in + B) / (C * q_in + D)
    inv_q = 1.0 / q_out
    a_ref = 0.5 * k * np.real(inv_q)
    im_inv = np.imag(inv_q)
    if im_inv <= 0:
        w_out = W0
    else:
        w_out = math.sqrt(2.0 / (k * im_inv))
    amp_scale = W0 / w_out
    _, _, r2 = _grid(n, dx)
    return (amp_scale * np.exp(-r2 / (w_out * w_out) + 1j * a_ref * r2)).astype(np.complex128)


def align_global_phase(u_asm: np.ndarray, u_ref: np.ndarray, mask: np.ndarray) -> np.ndarray:
    inner = np.sum(u_asm[mask] * np.conj(u_ref[mask]))
    return u_asm * np.exp(-1j * np.angle(inner))


def fit_quadratic_phase_rad_m2(u: np.ndarray, dx: float, mask: np.ndarray) -> float:
    _, _, r2 = _grid(u.shape[0], dx)
    ref = u[u.shape[0] // 2, u.shape[1] // 2]
    z = (u[mask] / ref).astype(np.complex128)
    phi = np.unwrap(np.angle(z))
    coef = np.polyfit(r2[mask], phi, 1)
    return float(coef[0])


def verify_delta(delta_mm: float, n: int, dx: float) -> dict:
    _, _, r2 = _grid(n, dx)
    mask = r2 <= FIT_R_M * FIT_R_M
    u_asm = round_trip_asm(n, dx, delta_mm)
    u_ref = abcd_gaussian_reference(n, dx, delta_mm)
    u_al = align_global_phase(u_asm, u_ref, mask)
    denom = float(np.linalg.norm(u_ref[mask]))
    rel_l2 = float(np.linalg.norm(u_al[mask] - u_ref[mask]) / (denom + 1e-30))
    a_ref = fit_quadratic_phase_rad_m2(u_ref, dx, mask)
    a_asm = fit_quadratic_phase_rad_m2(u_al, dx, mask)
    if abs(delta_mm) < 1e-9:
        curv_err = float(abs(a_asm - a_ref))
        curv_rel = float("nan")
    else:
        curv_err = float(abs(a_asm - a_ref))
        curv_rel = curv_err / (abs(a_ref) + 1e-30)
    return {
        "delta_mm": delta_mm,
        "grid_n": n,
        "dx_m": dx,
        "complex_field_l2_residual_pct": 100.0 * rel_l2,
        "a_ref_rad_per_m2": a_ref,
        "a_asm_rad_per_m2": a_asm,
        "curvature_abs_error_rad_per_m2": curv_err,
        "curvature_relative_error_pct": 100.0 * curv_rel if np.isfinite(curv_rel) else float("nan"),
        "fit_region_r_um": FIT_R_M * 1e6,
        "curvature_fit_label": "reference_assisted_complex_phase_radial_fit",
    }