"""Supplementary S5.6 peak-spacing fringe extraction (read-only analysis helper)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks, peak_prominences

PIXEL_MM = 0.013
NBINS_DEFAULT = 720


@dataclass
class FringeExtractionResult:
    status: str
    f_cycles_per_mm: float
    n_centers: int
    centers_mm: list[float]
    mean_spacing_mm: float
    fringe_normal_deg: float
    period_px: float
    profile_u_mm: np.ndarray
    profile_intensity: np.ndarray
    details: dict[str, Any]


def _illumination_mask(img: np.ndarray, floor_pct: float = 12.0) -> np.ndarray:
    z = np.asarray(img, dtype=np.float64)
    z = z - float(np.min(z))
    peak = float(np.max(z)) + 1e-12
    return (z >= (floor_pct / 100.0) * peak).astype(np.float64)


def estimate_fringe_normal_deg(img: np.ndarray, mask: np.ndarray, *, smooth_sigma_px: float = 3.0) -> float:
    z = np.asarray(img, dtype=np.float64)
    z = (z - float(np.mean(z[mask > 0.5]))) * mask
    z = gaussian_filter(z, smooth_sigma_px)
    h, w = z.shape
    wy, wx = np.hanning(h), np.hanning(w)
    spec = np.fft.fftshift(np.fft.fft2(z * np.outer(wy, wx)))
    mag = np.abs(spec)
    cy, cx = h // 2, w // 2
    r_dc = max(3, int(min(h, w) * 0.02))
    mag[cy - r_dc : cy + r_dc + 1, cx - r_dc : cx + r_dc + 1] = 0
    yy, xx = np.indices(mag.shape)
    rr = np.hypot(yy - cy, xx - cx)
    band = rr >= max(5, r_dc + 2)
    mag = np.where(band, mag, 0.0)
    iy, ix = np.unravel_index(int(np.argmax(mag)), mag.shape)
    return float(math.degrees(math.atan2(iy - cy, ix - cx)))


def _project_profile(
    img: np.ndarray,
    mask: np.ndarray,
    normal_deg: float,
    *,
    nbins: int = NBINS_DEFAULT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    phi = math.radians(normal_deg)
    u_px = xx * math.cos(phi) + yy * math.sin(phi)
    m = mask > 0.5
    u_px_m = u_px[m]
    val = img[m]
    if u_px_m.size < 32:
        u_px_m = u_px.ravel()
        val = img.ravel()
        mflat = np.ones_like(val, dtype=bool)
    else:
        mflat = None
    umin, umax = float(np.min(u_px_m)), float(np.max(u_px_m))
    if umax <= umin:
        return np.array([]), np.array([]), np.array([])
    edges = np.linspace(umin, umax, nbins + 1)
    centers_px = 0.5 * (edges[:-1] + edges[1:])
    prof = np.full(nbins, np.nan, dtype=np.float64)
    counts = np.zeros(nbins, dtype=np.int32)
    for i in range(nbins):
        sel = (u_px_m >= edges[i]) & (u_px_m < edges[i + 1])
        counts[i] = int(np.count_nonzero(sel))
        if counts[i] >= 2:
            prof[i] = float(np.mean(val[sel]))
    u_mm = centers_px * PIXEL_MM
    return u_mm, prof, counts


def _estimate_period_px(u_mm: np.ndarray, prof_raw: np.ndarray) -> float:
    y = np.asarray(prof_raw, dtype=np.float64)
    m = np.isfinite(y)
    if m.sum() < 8:
        return 40.0
    y = y - float(np.nanmean(y[m]))
    x = np.asarray(u_mm, dtype=np.float64)
    dx = float(np.nanmedian(np.diff(x[m]))) if m.sum() > 2 else PIXEL_MM
    n = len(y)
    spec = np.abs(np.fft.rfft(np.nan_to_num(y, nan=0.0)))
    freqs = np.fft.rfftfreq(n, d=dx)
    spec[0] = 0.0
    if spec.size <= 1:
        return 40.0
    i = int(np.argmax(spec[1:])) + 1
    f = float(freqs[i])
    if f <= 1e-9:
        return 40.0
    period_mm = 1.0 / f
    return max(4.0, period_mm / PIXEL_MM)


def extract_experimental_peak_spacing(
    img: np.ndarray,
    *,
    normal_deg: float | None = None,
    prominence_range_frac: float = 0.06,
    prominence_std_frac: float = 0.02,
    min_sep_period_frac: float = 0.45,
    illum_floor_pct: float = 12.0,
    nbins: int = NBINS_DEFAULT,
) -> FringeExtractionResult:
    mask = _illumination_mask(img, floor_pct=illum_floor_pct)
    if normal_deg is None:
        normal_deg = estimate_fringe_normal_deg(img, mask, smooth_sigma_px=3.0)
    u_mm, prof_raw, counts = _project_profile(img, mask, normal_deg, nbins=nbins)
    if u_mm.size == 0:
        return FringeExtractionResult(
            "NOT_EVALUABLE", float("nan"), 0, [], float("nan"), normal_deg, float("nan"), u_mm, prof_raw, {}
        )
    period_px = _estimate_period_px(u_mm, prof_raw)
    sigma_sm = min(6.0, max(1.0, period_px / 8.0))
    filled = np.array(prof_raw, dtype=np.float64)
    valid = np.isfinite(filled)
    if valid.any():
        x_idx = np.arange(len(filled))
        filled[~valid] = np.interp(x_idx[~valid], x_idx[valid], filled[valid])
    sm_img = gaussian_filter(np.asarray(img, dtype=np.float64), sigma_sm)
    _, prof_sm, _ = _project_profile(sm_img, mask, normal_deg, nbins=nbins)
    y = np.asarray(prof_sm, dtype=np.float64)
    m = np.isfinite(y)
    if m.sum() < 8:
        return FringeExtractionResult(
            "NOT_EVALUABLE", float("nan"), 0, [], float("nan"), normal_deg, period_px, u_mm, y, {}
        )
    y_work = y.copy()
    y_work[~m] = np.nan
    r_prof = float(np.nanmax(y_work) - np.nanmin(y_work))
    s_prof = float(np.nanstd(y_work))
    p_min = max(prominence_range_frac * r_prof, prominence_std_frac * s_prof)
    du = float(np.nanmedian(np.diff(u_mm[m])))
    min_dist_bins = max(1, int(round((min_sep_period_frac * period_px * PIXEL_MM) / max(du, 1e-9))))
    peaks, props = find_peaks(np.nan_to_num(y_work, nan=np.nanmin(y_work[m])), prominence=p_min, distance=min_dist_bins)
    accepted: list[tuple[float, float]] = []
    for i in peaks:
        if counts[i] >= 2:
            accepted.append((float(u_mm[i]), float(y_work[i])))
    accepted.sort(key=lambda t: t[0])
    centers = [c for c, _ in accepted]
    if len(centers) < 2:
        st = "NOT_RESOLVED" if len(centers) == 1 else "NOT_EVALUABLE"
        return FringeExtractionResult(
            st, float("nan"), len(centers), centers, float("nan"), normal_deg, period_px, u_mm, y_work,
            {"prominence_min": p_min, "min_dist_bins": min_dist_bins, "sigma_sm_px": sigma_sm},
        )
    spacings = [centers[j + 1] - centers[j] for j in range(len(centers) - 1)]
    d_bar = float(np.mean(spacings))
    f = 1.0 / d_bar
    return FringeExtractionResult(
        "EVALUABLE",
        f,
        len(centers),
        centers,
        d_bar,
        normal_deg,
        period_px,
        u_mm,
        y_work,
        {
            "prominence_min": p_min,
            "adjacent_spacings_mm": spacings,
            "min_dist_bins": min_dist_bins,
            "sigma_sm_px": sigma_sm,
        },
    )


def extract_simulation_historical_column_peaks(
    img: np.ndarray,
    *,
    prominence_frac: float = 0.20,
    illum_floor_pct: float = 12.0,
) -> FringeExtractionResult:
    """Supplementary S6: 20% prominence on unsmoothed column-averaged profiles."""
    mask = _illumination_mask(img, floor_pct=illum_floor_pct)
    z = np.asarray(img, dtype=np.float64)
    col = np.array([float(np.mean(z[:, j][mask[:, j] > 0.5])) if np.any(mask[:, j] > 0.5) else np.nan for j in range(z.shape[1])])
    x_px = np.arange(col.size, dtype=np.float64)
    m = np.isfinite(col)
    if m.sum() < 8:
        return FringeExtractionResult(
            "NOT_EVALUABLE", float("nan"), 0, [], float("nan"), 0.0, float("nan"), x_px * PIXEL_MM, col, {}
        )
    r = float(np.nanmax(col) - np.nanmin(col))
    p_min = prominence_frac * r
    peaks, _ = find_peaks(np.nan_to_num(col, nan=np.nanmin(col[m])), prominence=p_min)
    centers_mm = [float(x_px[i] * PIXEL_MM) for i in peaks]
    centers_mm.sort()
    if len(centers_mm) < 2:
        st = "NOT_RESOLVED" if len(centers_mm) == 1 else "NOT_EVALUABLE"
        return FringeExtractionResult(
            st, float("nan"), len(centers_mm), centers_mm, float("nan"), 90.0, float("nan"),
            x_px * PIXEL_MM, col, {"prominence_min": p_min, "method": "column_average_S6"},
        )
    sp = [centers_mm[j + 1] - centers_mm[j] for j in range(len(centers_mm) - 1)]
    d_bar = float(np.mean(sp))
    return FringeExtractionResult(
        "EVALUABLE",
        1.0 / d_bar,
        len(centers_mm),
        centers_mm,
        d_bar,
        90.0,
        float("nan"),
        x_px * PIXEL_MM,
        col,
        {"prominence_min": p_min, "adjacent_spacings_mm": sp, "method": "column_average_S6"},
    )


def local_modulation_contrast(profile_y: np.ndarray, peak_idx: int) -> float | float:
    y = np.asarray(profile_y, dtype=np.float64)
    if peak_idx <= 0 or peak_idx >= len(y) - 1:
        return float("nan")
    i_max = peak_idx
    left = max(0, i_max - 5)
    right = min(len(y), i_max + 6)
    seg = y[left:right]
    if seg.size < 3:
        return float("nan")
    i_min_idx = left + int(np.argmin(seg))
    i_max_v = float(y[i_max])
    i_min_v = float(y[i_min_idx])
    denom = i_max_v + i_min_v
    if denom <= 0:
        return float("nan")
    return (i_max_v - i_min_v) / denom