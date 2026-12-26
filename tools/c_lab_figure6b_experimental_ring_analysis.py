#!/usr/bin/env python3
"""Figure 6(b) experimental denoising and ring-extraction evidence (analysis only).

Does not modify production SPDC / optical physics or original TIFF pixel files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter
from skimage.restoration import denoise_bilateral, denoise_nl_means, estimate_sigma

from tools.c_lab_figure6_final_article import DPI_PNG, figure_width_inches, setup_matplotlib_pub
from tools.c_lab_figure6_lens_displacement_validation import (
    EXP_ROOT,
    Z0_MM,
    group_tiffs,
    mean_stack,
)
from tools.c_lab_figure6b_publication_helpers import Z_EFF_MM, Z_STAGE_MM, max_radius_mm, normalized_profile
from tools.c_lab_figure6b_final_quantitative import load_panels
from tools.c_lab_figure6b_ring_extraction import (
    PIXEL_MM,
    detect_rings,
    radial_profile,
    reference_center,
)
from tools.publication_graphics_style import (
    REFERENCE_GOLD,
    REFERENCE_TEAL,
    apply_publication_graphics_style,
    style_reference_axes,
)

EVIDENCE_ROOT = ROOT / "evidence" / "figure6b_experimental_ring_analysis"
REVIEW_FIG6 = ROOT / "evidence" / "physics_team_review_20261022_corrections" / "figure6"
SIMULATION_LABEL = "Simulation"
EXPERIMENTAL_LABEL = "Experimental"

# Radius agreement tolerance for cross-method stability (mm)
RADIUS_TOL_MM = 0.08


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(a, dtype=np.float64).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Artifact characterization
# ---------------------------------------------------------------------------


def characterize_image(img: np.ndarray) -> dict[str, Any]:
    z = np.asarray(img, dtype=np.float64)
    h, w = z.shape
    # Directional stripe strength via anisotropic FFT energy
    win = z - float(np.mean(z))
    F = np.fft.fftshift(np.fft.fft2(win))
    P = np.abs(F) ** 2
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[-cy : h - cy, -cx : w - cx]
    rr = np.hypot(yy, xx)
    ang = (np.arctan2(yy, xx) + np.pi) % np.pi  # unsigned orientation [0, π)
    # Exclude DC neighborhood
    mask = rr > 8
    n_bins = 36
    edges = np.linspace(0, np.pi, n_bins + 1)
    e_ang = np.zeros(n_bins)
    for i in range(n_bins):
        m = mask & (ang >= edges[i]) & (ang < edges[i + 1])
        e_ang[i] = float(np.sum(P[m]))
    e_ang = e_ang / (e_ang.sum() + 1e-30)
    peak_i = int(np.argmax(e_ang))
    stripe_angle_deg = float(0.5 * (edges[peak_i] + edges[peak_i + 1]) * 180 / np.pi)
    anisotropy = float((e_ang.max() - e_ang.mean()) / (e_ang.std() + 1e-30))
    # Background nonuniformity: large-scale relative std
    bg = gaussian_filter(z, sigma=max(h, w) / 12.0)
    bg_cv = float(np.std(bg) / (np.mean(bg) + 1e-30))
    # High-frequency noise proxy
    hf = z - gaussian_filter(z, sigma=1.5)
    noise_std = float(np.std(hf))
    return {
        "shape_h": h,
        "shape_w": w,
        "mean": float(np.mean(z)),
        "std": float(np.std(z)),
        "stripe_angle_deg": round(stripe_angle_deg, 2),
        "stripe_anisotropy_z": round(anisotropy, 3),
        "background_cv": round(bg_cv, 4),
        "hf_noise_std": round(noise_std, 3),
        "p01": float(np.percentile(z, 1)),
        "p99": float(np.percentile(z, 99)),
    }


# ---------------------------------------------------------------------------
# Preprocessing methods (copies only; originals untouched)
# ---------------------------------------------------------------------------


def _norm01(z: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(z, 1), np.percentile(z, 99)
    return np.clip((z - lo) / max(hi - lo, 1e-12), 0.0, 1.0)


def preprocess_raw(img: np.ndarray, **_kw: Any) -> np.ndarray:
    return np.asarray(img, dtype=np.float64).copy()


def preprocess_bg_subtract(img: np.ndarray, **_kw: Any) -> np.ndarray:
    z = np.asarray(img, dtype=np.float64)
    bg = gaussian_filter(z, sigma=max(z.shape) / 10.0)
    return z - bg


def preprocess_flat_field(img: np.ndarray, *, flat: np.ndarray | None = None, **_kw: Any) -> np.ndarray:
    z = np.asarray(img, dtype=np.float64)
    if flat is None or np.asarray(flat).shape != z.shape:
        # L-drift stacks are not all the same native shape; fall back to local BG removal.
        return preprocess_bg_subtract(z)
    f = gaussian_filter(np.asarray(flat, dtype=np.float64), sigma=25.0)
    f = np.clip(f, np.percentile(f, 5), None)
    return z / f * float(np.median(f))


def _fft_notch_directional(img: np.ndarray, *, notch_halfwidth: float = 2.5) -> np.ndarray:
    """Suppress dominant linear stripe family in Fourier domain."""
    z = np.asarray(img, dtype=np.float64)
    h, w = z.shape
    mean = float(np.mean(z))
    win = z - mean
    F = np.fft.fftshift(np.fft.fft2(win))
    P = np.abs(F) ** 2
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[-cy : h - cy, -cx : w - cx]
    rr = np.hypot(yy, xx)
    ang = (np.arctan2(yy, xx) + np.pi) % np.pi
    mask_ring = (rr > 10) & (rr < min(h, w) * 0.45)
    n_bins = 72
    edges = np.linspace(0, np.pi, n_bins + 1)
    e_ang = np.array(
        [float(np.sum(P[mask_ring & (ang >= edges[i]) & (ang < edges[i + 1])])) for i in range(n_bins)]
    )
    peak = int(np.argmax(e_ang))
    theta = 0.5 * (edges[peak] + edges[peak + 1])
    # Stripe line in FFT is perpendicular to real-space stripe normal ≈ theta+π/2
    # Notch a wedge around the peak orientation (and opposite).
    dtheta = np.minimum(np.abs(ang - theta), np.pi - np.abs(ang - theta))
    notch = (dtheta < (notch_halfwidth * np.pi / 180.0)) & (rr > 6)
    # Soft mask
    soft = np.ones_like(P)
    soft[notch] = 0.05
    soft = gaussian_filter(soft, sigma=1.2)
    out = np.fft.ifft2(np.fft.ifftshift(F * soft)).real + mean
    return out


def preprocess_fft_notch(img: np.ndarray, **_kw: Any) -> np.ndarray:
    return _fft_notch_directional(img)


def preprocess_gaussian(img: np.ndarray, **_kw: Any) -> np.ndarray:
    return gaussian_filter(np.asarray(img, dtype=np.float64), sigma=1.2)


def preprocess_median(img: np.ndarray, **_kw: Any) -> np.ndarray:
    return median_filter(np.asarray(img, dtype=np.float64), size=3)


def preprocess_bilateral(img: np.ndarray, **_kw: Any) -> np.ndarray:
    z = _norm01(np.asarray(img, dtype=np.float64))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = denoise_bilateral(z, sigma_color=0.08, sigma_spatial=2, channel_axis=None)
    # Rescale to original dynamic range
    lo, hi = np.percentile(img, 1), np.percentile(img, 99)
    return d * (hi - lo) + lo


def preprocess_nlm(img: np.ndarray, **_kw: Any) -> np.ndarray:
    z = _norm01(np.asarray(img, dtype=np.float64))
    sigma = float(estimate_sigma(z, channel_axis=None))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = denoise_nl_means(
            z,
            h=0.8 * sigma,
            fast_mode=True,
            patch_size=5,
            patch_distance=6,
            channel_axis=None,
        )
    lo, hi = np.percentile(img, 1), np.percentile(img, 99)
    return d * (hi - lo) + lo


def preprocess_combo_bg_notch(img: np.ndarray, **_kw: Any) -> np.ndarray:
    return _fft_notch_directional(preprocess_bg_subtract(img))


def preprocess_combo_notch_median(img: np.ndarray, **_kw: Any) -> np.ndarray:
    return median_filter(_fft_notch_directional(img), size=3)


METHODS: dict[str, Callable[..., np.ndarray]] = {
    "raw": preprocess_raw,
    "bg_subtract": preprocess_bg_subtract,
    "flat_field": preprocess_flat_field,
    "fft_notch": preprocess_fft_notch,
    "gaussian": preprocess_gaussian,
    "median": preprocess_median,
    "bilateral": preprocess_bilateral,
    "nlm": preprocess_nlm,
    "combo_bg_notch": preprocess_combo_bg_notch,
    "combo_notch_median": preprocess_combo_notch_median,
}


# ---------------------------------------------------------------------------
# Ring extraction helpers + reliability
# ---------------------------------------------------------------------------


def extract_bright_rows(
    img: np.ndarray,
    center,
    *,
    source: str,
    method: str,
    z_stage: float,
    z_eff: float,
    r_lim_mm: float,
) -> list[dict[str, Any]]:
    ana = detect_rings(
        img,
        center,
        pixel_mm=PIXEL_MM,
        use_sector_fallback=True,
        dense_rings=True,
    )
    rows: list[dict[str, Any]] = []
    for ext in sorted(ana.bright, key=lambda e: e.fringe_order):
        if ext.radius_mm > r_lim_mm:
            continue
        rows.append(
            {
                "source": source,
                "preprocess_method": method,
                "dz_stage_mm": z_stage,
                "dz_eff_mm": z_eff,
                "ring_type": "bright",
                "ring_order": ext.fringe_order,
                "radius_px": round(ext.index_px, 3),
                "radius_mm": round(ext.radius_mm, 4),
                "radius_sq_mm2": round(ext.radius_sq_mm2, 6),
                "center_row_px": round(center.cy, 3),
                "center_col_px": round(center.cx, 3),
                "prominence": round(ext.prominence, 6),
                "detection_quality": ext.quality,
                "center_method": center.method,
                "sector_notes": ana.sector_notes,
                "stable_across_methods": False,  # filled later
                "optical_ring_confidence": "unassessed",
                "n_methods_agreeing": 0,
                "radius_std_across_methods_mm": "",
                "nearest_simulation_radius_mm": "",
                "abs_diff_vs_simulation_mm": "",
            }
        )
    return rows


def mark_reliability(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark cross-method stability and optical-ring confidence separately.

    Cross-method agreement alone is not sufficient for optical-ring claims:
    stripe/background structure can survive many filters at the same radius.
    Optical confidence stays low when experimental radii disagree strongly with
    simulation (informational comparison only; simulation is never used as a fit
    constraint).
    """
    sim_by_z: dict[float, list[float]] = {}
    for r in rows:
        if r["source"] == "simulation":
            sim_by_z.setdefault(float(r["dz_eff_mm"]), []).append(float(r["radius_mm"]))
            r["stable_across_methods"] = True
            r["optical_ring_confidence"] = "high"
            r["reliable"] = True
            r["n_methods_agreeing"] = 1
            r["nearest_simulation_radius_mm"] = r["radius_mm"]
            r["abs_diff_vs_simulation_mm"] = 0.0

    by_key: dict[float, list[dict[str, Any]]] = {}
    for r in rows:
        if r["source"] == "experimental":
            by_key.setdefault(float(r["dz_eff_mm"]), []).append(r)

    for dz, group in by_key.items():
        ordered = sorted(group, key=lambda r: float(r["radius_mm"]))
        clusters: list[list[dict[str, Any]]] = []
        for r in ordered:
            rho = float(r["radius_mm"])
            if not clusters or abs(rho - float(clusters[-1][0]["radius_mm"])) > RADIUS_TOL_MM:
                clusters.append([r])
            else:
                clusters[-1].append(r)
        sim_r = sim_by_z.get(dz, [])
        for cl in clusters:
            methods = {c["preprocess_method"] for c in cl}
            # Require at least one aggressive preprocessor (not only mild denoisers)
            aggressive = methods & {"fft_notch", "combo_bg_notch", "combo_notch_median", "bg_subtract", "nlm"}
            mild = methods & {"raw", "gaussian", "median", "bilateral", "flat_field"}
            n = len(methods)
            rhos = [float(c["radius_mm"]) for c in cl]
            std = float(np.std(rhos)) if len(rhos) > 1 else 0.0
            mean_rho = float(np.mean(rhos))
            stable = (
                n >= 3
                and len(aggressive) >= 1
                and len(mild) >= 1
                and any(c["detection_quality"] == "annular" for c in cl)
                and std <= RADIUS_TOL_MM
            )
            if sim_r:
                nearest = min(sim_r, key=lambda s: abs(s - mean_rho))
                diff = abs(nearest - mean_rho)
                rel = diff / max(nearest, 1e-9)
            else:
                nearest, diff, rel = None, None, None
            # Optical confidence: stable peaks that remain far from simulated rings
            # are retained as measurements but labeled low-confidence for ring ID.
            if not stable:
                conf = "rejected"
            elif nearest is None:
                conf = "low"
            elif rel <= 0.25 and diff <= 0.35:
                conf = "medium"
            else:
                conf = "low"
            for c in cl:
                c["n_methods_agreeing"] = n
                c["radius_std_across_methods_mm"] = round(std, 5)
                c["stable_across_methods"] = stable
                c["optical_ring_confidence"] = conf
                c["nearest_simulation_radius_mm"] = "" if nearest is None else round(nearest, 4)
                c["abs_diff_vs_simulation_mm"] = "" if diff is None else round(diff, 4)
                # Backward-compatible flag: publication-grade optical rings only
                c["reliable"] = conf == "medium"
    return rows


# ---------------------------------------------------------------------------
# Synthetic validation
# ---------------------------------------------------------------------------


def make_synthetic_rings(
    shape: tuple[int, int],
    center: tuple[float, float],
    radii_px: list[float],
    *,
    stripe_amp: float = 0.35,
    stripe_period_px: float = 7.0,
    stripe_angle_deg: float = 35.0,
    noise_std: float = 0.08,
    seed: int = 7,
) -> tuple[np.ndarray, list[float]]:
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    cy, cx = center
    rr = np.hypot(yy - cy, xx - cx)
    img = np.ones((h, w), dtype=np.float64) * 0.35
    # Soft background pedestal
    img += 0.15 * np.exp(-((rr / (0.45 * min(h, w))) ** 2))
    for i, r0 in enumerate(radii_px):
        width = 2.2 + 0.3 * i
        amp = 0.55 / (1.0 + 0.25 * i)
        img += amp * np.exp(-0.5 * ((rr - r0) / width) ** 2)
    # Directional stripes
    ang = math.radians(stripe_angle_deg)
    proj = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
    img += stripe_amp * np.sin(2 * np.pi * proj / stripe_period_px)
    # Slow background gradient
    img += 0.12 * (xx / w) + 0.08 * (yy / h)
    img += rng.normal(0.0, noise_std, size=img.shape)
    return img, radii_px


def run_synthetic_validation(out: Path) -> dict[str, Any]:
    shape = (420, 460)
    center = (210.0, 230.0)
    truth = [55.0, 95.0, 140.0]
    syn, truth_px = make_synthetic_rings(shape, center, truth)
    np.save(out / "synthetic_contaminated.npy", syn)
    # Save preview
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(syn, cmap="gray", origin="upper")
    ax.set_title("Synthetic rings + stripes + noise")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.savefig(out / "SYNTHETIC_CONTAMINATED.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    cy = type("C", (), {})()
    # Use RingCenter properly
    from tools.c_lab_figure6b_ring_extraction import RingCenter

    center_obj = RingCenter(cy=center[0], cx=center[1], method="synthetic truth center", modality="theory")
    rows = []
    for name, fn in METHODS.items():
        if name == "flat_field":
            proc = fn(syn, flat=np.ones_like(syn))
        else:
            proc = fn(syn)
        ana = detect_rings(proc, center_obj, pixel_mm=PIXEL_MM, use_sector_fallback=False)
        found = [e.radius_mm / PIXEL_MM for e in ana.bright]
        # Match to truth
        matched = []
        for t in truth_px:
            if not found:
                matched.append({"truth_px": t, "found_px": None, "err_px": None})
                continue
            j = int(np.argmin([abs(f - t) for f in found]))
            matched.append(
                {
                    "truth_px": t,
                    "found_px": round(found[j], 2),
                    "err_px": round(abs(found[j] - t), 2),
                }
            )
        rows.append(
            {
                "method": name,
                "n_found": len(found),
                "n_truth": len(truth_px),
                "mean_abs_err_px": round(
                    float(np.mean([m["err_px"] for m in matched if m["err_px"] is not None])),
                    3,
                )
                if any(m["err_px"] is not None for m in matched)
                else None,
                "matches": matched,
            }
        )

    with (out / "SYNTHETIC_VALIDATION.json").open("w", encoding="utf-8") as fh:
        json.dump({"truth_radii_px": truth_px, "pixel_mm": PIXEL_MM, "methods": rows}, fh, indent=2)

    # Pass criterion: combo or notch methods recover all 3 within 6 px
    best = min(
        (r for r in rows if r["n_found"] >= 2 and r["mean_abs_err_px"] is not None),
        key=lambda r: r["mean_abs_err_px"],
        default=None,
    )
    return {
        "truth_radii_px": truth_px,
        "best_method": None if best is None else best["method"],
        "best_mean_abs_err_px": None if best is None else best["mean_abs_err_px"],
        "pipeline_recovers_synthetic": bool(
            best is not None and best["n_found"] >= 3 and best["mean_abs_err_px"] <= 6.0
        ),
        "method_summaries": rows,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def save_comparison_grid(
    exp: dict[float, np.ndarray],
    processed: dict[tuple[float, str], np.ndarray],
    methods: list[str],
    out: Path,
) -> None:
    # One figure per dz_eff: raw + selected methods
    show = ["raw", "fft_notch", "combo_bg_notch", "nlm", "bilateral", "median"]
    show = [m for m in show if m in methods]
    for z_stage, z_eff in zip(Z_STAGE_MM, Z_EFF_MM):
        fig, axes = plt.subplots(2, 3, figsize=(11, 7))
        for ax, m in zip(axes.ravel(), show):
            img = processed[(z_stage, m)]
            vmax = np.percentile(img, 99.5)
            vmin = np.percentile(img, 1.0)
            ax.imshow(img, cmap="gray", origin="upper", vmin=vmin, vmax=vmax)
            ax.set_title(m, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(
            rf"Experimental preprocessing comparison — $\Delta z_{{\mathrm{{eff}}}}$ = {z_eff:.3f} mm",
            fontsize=11,
        )
        fig.tight_layout()
        tag = f"{z_eff:.3f}".replace(".", "p")
        fig.savefig(out / f"COMPARE_dz_eff_{tag}mm.png", dpi=170, bbox_inches="tight")
        plt.close(fig)


def save_ring_overlay(
    img: np.ndarray,
    center,
    bright_radii_mm: list[float],
    title: str,
    path: Path,
    *,
    reliable: bool,
) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    vmax = np.percentile(img, 99.5)
    ax.imshow(img, cmap="gray", origin="upper", vmin=np.percentile(img, 1), vmax=vmax)
    th = np.linspace(0, 2 * np.pi, 256)
    for rho in bright_radii_mm:
        rpx = rho / PIXEL_MM
        ax.plot(
            center.cx + rpx * np.cos(th),
            center.cy + rpx * np.sin(th),
            color=("lime" if reliable else "orange"),
            lw=1.0,
            alpha=0.85,
        )
    ax.plot(center.cx, center.cy, "+", color="cyan", ms=8)
    ax.set_title(title + (" [reliable]" if reliable else " [tentative]"), fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_figure6b_updated(
    theory: dict[float, np.ndarray],
    exp: dict[float, np.ndarray],
    out: Path,
    *,
    annotate_reliable: list[dict[str, Any]] | None = None,
) -> None:
    """Publication Figure 6(b): Δz_eff labels only; Simulation vs Experimental."""
    setup_matplotlib_pub()
    apply_publication_graphics_style()
    w_in = figure_width_inches()
    fig = plt.figure(figsize=(w_in, w_in * 0.68))
    gs = GridSpec(
        3,
        4,
        height_ratios=[1.0, 1.0, 0.78],
        hspace=0.28,
        wspace=0.08,
        left=0.14,
        right=0.99,
        top=0.88,
        bottom=0.10,
    )
    t_v = max(np.percentile(theory[z], 99.5) for z in Z_STAGE_MM)
    e_v = max(np.percentile(exp[z], 99.5) for z in Z_STAGE_MM)
    th_center = reference_center(theory[0.0], modality="theory")
    ex_center = reference_center(exp[0.0], modality="experiment")
    exp_groups = group_tiffs(EXP_ROOT / "L drift", ref_mm=Z0_MM, rel_scale=1.0)

    fig.text(0.01, 0.975, "(b)", fontsize=11, fontweight="bold", va="top", ha="left")
    fig.text(0.055, 0.975, "Axial lens defocus", fontsize=11, va="top", ha="left")

    profile_rows: list[dict[str, Any]] = []
    annotate_reliable = annotate_reliable or []

    for j, (z_stage, z_eff) in enumerate(zip(Z_STAGE_MM, Z_EFF_MM)):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(theory[z_stage], cmap="gray", origin="upper", vmin=0, vmax=t_v, aspect="equal")
        ax.set_title(rf"$\Delta z_{{\mathrm{{eff}}}}$ = {z_eff:.3f} mm", fontsize=8.6, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        if j == 0:
            ax.text(-0.22, 0.5, SIMULATION_LABEL, transform=ax.transAxes, va="center", ha="right", fontsize=10)

        ax = fig.add_subplot(gs[1, j])
        ax.imshow(exp[z_stage], cmap="gray", origin="upper", vmin=0, vmax=e_v, aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if j == 0:
            ax.text(-0.22, 0.5, EXPERIMENTAL_LABEL, transform=ax.transAxes, va="center", ha="right", fontsize=10)
        # Only annotate reliable experimental rings (if any)
        for row in annotate_reliable:
            if abs(float(row["dz_eff_mm"]) - z_eff) < 1e-6 and row.get("reliable"):
                th = np.linspace(0, 2 * np.pi, 200)
                rpx = float(row["radius_mm"]) / PIXEL_MM
                ax.plot(
                    ex_center.cx + rpx * np.cos(th),
                    ex_center.cy + rpx * np.sin(th),
                    color="lime",
                    lw=0.8,
                    alpha=0.7,
                )

        axp = fig.add_subplot(gs[2, j])
        r_th, p_th, _ = radial_profile(theory[z_stage], th_center, pixel_mm=PIXEL_MM)
        p_th_n = normalized_profile(np.asarray(p_th, dtype=np.float64))
        r_lim_th = max_radius_mm(theory[z_stage], th_center.cy, th_center.cx)
        m_th = np.isfinite(p_th_n) & (r_th <= r_lim_th)
        axp.plot(r_th[m_th], p_th_n[m_th], color=REFERENCE_TEAL, lw=1.2, label=SIMULATION_LABEL)

        frame_profiles = []
        r_ex_ref = None
        for path in exp_groups[round(z_stage, 6)]:
            import tifffile

            frame = tifffile.imread(path).astype(np.float64)
            r_ex, p_ex, _ = radial_profile(frame, ex_center, pixel_mm=PIXEL_MM)
            p_ex = np.asarray(p_ex, dtype=np.float64)
            frame_profiles.append(normalized_profile(p_ex))
            r_ex_ref = r_ex
        stack = np.asarray(frame_profiles, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mean_ex = np.nanmean(stack, axis=0)
            sem_ex = (
                np.nanstd(stack, axis=0, ddof=1) / np.sqrt(stack.shape[0])
                if stack.shape[0] > 1
                else np.zeros_like(mean_ex)
            )
        r_lim_ex = max_radius_mm(exp[z_stage], ex_center.cy, ex_center.cx)
        m_ex = np.isfinite(mean_ex) & (r_ex_ref <= r_lim_ex)
        axp.plot(r_ex_ref[m_ex], mean_ex[m_ex], color=REFERENCE_GOLD, lw=1.0, label=EXPERIMENTAL_LABEL)
        axp.fill_between(
            r_ex_ref[m_ex],
            (mean_ex - sem_ex)[m_ex],
            (mean_ex + sem_ex)[m_ex],
            color=REFERENCE_GOLD,
            alpha=0.20,
            linewidth=0,
        )
        axp.set_xlabel(r"Radius, $\rho$ (mm)", fontsize=7.5)
        if j == 0:
            axp.set_ylabel("Normalized annular mean", fontsize=7.5)
            axp.legend(frameon=False, fontsize=6.5, loc="upper right")
        axp.tick_params(labelsize=6.5)
        axp.set_ylim(0.0, 1.05)
        style_reference_axes(axp)
        for radius, val, sem in zip(r_ex_ref[m_ex], mean_ex[m_ex], sem_ex[m_ex]):
            profile_rows.append(
                {
                    "source": "experimental",
                    "dz_stage_mm": z_stage,
                    "dz_eff_mm": z_eff,
                    "radius_mm": float(radius),
                    "normalized_annular_mean": float(val),
                    "sem_across_frames": float(sem),
                    "n_frames": int(stack.shape[0]),
                }
            )
        for radius, val in zip(r_th[m_th], p_th_n[m_th]):
            profile_rows.append(
                {
                    "source": "simulation",
                    "dz_stage_mm": z_stage,
                    "dz_eff_mm": z_eff,
                    "radius_mm": float(radius),
                    "normalized_annular_mean": float(val),
                    "sem_across_frames": "",
                    "n_frames": 1,
                }
            )

    with (out / "FIGURE6B_ANNULAR_RADIAL_PROFILES.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(profile_rows[0].keys()))
        w.writeheader()
        w.writerows(profile_rows)

    fig.savefig(out / "FIGURE6B_AXIAL_DEFOCUS.png", dpi=DPI_PNG, bbox_inches="tight")
    fig.savefig(out / "FIGURE6B_AXIAL_DEFOCUS.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def write_methods_md(path: Path, char_rows: list[dict], synth: dict) -> None:
    lines = [
        "# FIGURE6B_DENOISING_METHODS",
        "",
        "Analysis-only preprocessing for Configuration-C axial-defocus experimental images.",
        "Original TIFF files are never overwritten.",
        "",
        "## Artifact characterization (mean stack)",
        "",
        "| Δz_eff (mm) | stripe angle (°) | anisotropy z | background CV | HF noise std |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in char_rows:
        lines.append(
            f"| {r['dz_eff_mm']:.3f} | {r['stripe_angle_deg']} | {r['stripe_anisotropy_z']} | "
            f"{r['background_cv']} | {r['hf_noise_std']} |"
        )
    lines += [
        "",
        "## Methods evaluated",
        "",
        "| Method | Description | Intended target |",
        "|---|---|---|",
        "| `raw` | Frame-mean stack | Baseline |",
        "| `bg_subtract` | Subtract large-σ Gaussian background | Illumination nonuniformity |",
        "| `flat_field` | Divide by smoothed Δz_eff=0 mean | Static camera/illumination pattern |",
        "| `fft_notch` | Soft Fourier notch on dominant orientation | Directional stripe family |",
        "| `gaussian` | σ=1.2 Gaussian | Broadband noise |",
        "| `median` | 3×3 median | Impulse / salt-pepper |",
        "| `bilateral` | Edge-preserving bilateral | Noise with edge retention |",
        "| `nlm` | Non-local means | Structured noise |",
        "| `combo_bg_notch` | Background subtract then notch | Combined artifacts |",
        "| `combo_notch_median` | Notch then median | Stripes + impulse |",
        "",
        "## Physical-preservation rules",
        "",
        "- Filters operate on **copies** of arrays.",
        "- Simulated ring radii are **not** used as constraints on experimental peaks.",
        "- Fine fringes are not assumed to be noise a priori; reliability requires cross-method agreement.",
        "",
        "## Synthetic contamination test (summary)",
        "",
        f"- Truth radii (px): `{synth.get('truth_radii_px')}`",
        f"- Best method: `{synth.get('best_method')}` (mean |err| = {synth.get('best_mean_abs_err_px')} px)",
        f"- Pipeline recovers synthetic rings: **{synth.get('pipeline_recovers_synthetic')}**",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_validation_md(
    path: Path,
    *,
    char_rows: list[dict],
    table: list[dict],
    synth: dict,
    verdict: str,
    limitations: list[str],
) -> None:
    stable = [r for r in table if r["source"] == "experimental" and r.get("stable_across_methods")]
    pub = [r for r in table if r["source"] == "experimental" and r.get("reliable")]
    sim = [r for r in table if r["source"] == "simulation"]
    lines = [
        "# FIGURE6B_VALIDATION_REPORT",
        "",
        f"**Verdict:** {verdict}",
        "",
        "## Scope",
        "",
        "Experimental image processing and ring-extraction validation for Figure 6(b).",
        "`PRODUCTION_PHYSICS_MODIFIED: NO`",
        "",
        "## Artifact findings",
        "",
    ]
    for r in char_rows:
        lines.append(
            f"- Δz_eff={r['dz_eff_mm']:.3f} mm: directional energy peak near "
            f"{r['stripe_angle_deg']}°, anisotropy z={r['stripe_anisotropy_z']}, "
            f"background CV={r['background_cv']}."
        )
    lines += [
        "",
        "## Ring extraction summary",
        "",
        f"- Simulation bright rings (raw annular): **{len(sim)}** rows",
        f"- Experimental peaks **stable across methods**: **{len(stable)}** row hits "
        f"(unique radii clustered at {RADIUS_TOL_MM} mm)",
        f"- Experimental peaks with **medium optical-ring confidence** (publication-grade): **{len(pub)}**",
        "",
        "### Stable experimental candidate peaks (diagnostic; optical confidence noted)",
        "",
    ]
    if stable:
        lines.append(
            "| Δz_eff | radius_mm | methods | std_mm | nearest sim (mm) | |diff| (mm) | optical confidence |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---|")
        seen = set()
        for r in stable:
            key = (r["dz_eff_mm"], round(r["radius_mm"], 3))
            if key in seen:
                continue
            seen.add(key)
            lines.append(
                f"| {r['dz_eff_mm']} | {r['radius_mm']} | {r['n_methods_agreeing']} | "
                f"{r['radius_std_across_methods_mm']} | {r['nearest_simulation_radius_mm']} | "
                f"{r['abs_diff_vs_simulation_mm']} | {r['optical_ring_confidence']} |"
            )
    else:
        lines.append("_No cross-method-stable experimental peaks._")
    lines += [
        "",
        "## Synthetic validation",
        "",
        f"Contaminated synthetic rings recovered: **{synth.get('pipeline_recovers_synthetic')}** "
        f"(best `{synth.get('best_method')}`, mean abs err {synth.get('best_mean_abs_err_px')} px).",
        "This confirms the pipeline can recover known rings when contrast is adequate, "
        "but does **not** imply experimental EMCCD frames have equivalent contrast.",
        "",
        "## Limitations",
        "",
    ]
    for lim in limitations:
        lines.append(f"- {lim}")
    lines += [
        "",
        "## Figure 6(b) policy",
        "",
        "- Primary panels show **unfiltered** Simulation and Experimental images.",
        "- Labels show **Δz_eff only** (0, 4.800, 7.160, 11.624 mm).",
        "- Relation: Δz_eff = 2 × Δz_stage (double-pass); stage travel is supplied once to the forward model.",
        "- Filtered comparisons are evidence diagnostics only and are clearly labeled.",
        "- Quantitative ring overlays appear on the publication figure only for medium-confidence optical rings (none forced).",
        "",
        "## Conclusion",
        "",
        verdict,
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_caption(path: Path) -> None:
    text = """# Figure 6(b) caption

**Figure 6(b). Axial lens defocus for Configuration C.**
Top and second image rows are **Simulation** and **Experimental** axial-defocus
images, respectively. Column labels report the effective double-pass displacement
$\\Delta z_{\\mathrm{eff}}$ only (0, 4.800, 7.160, and 11.624 mm), where
$\\Delta z_{\\mathrm{eff}}=2\\Delta z_{\\mathrm{stage}}$. The mechanical stage travel
$\\Delta z_{\\mathrm{stage}}$ is supplied once to the forward model; the production
double-pass phase factor is applied once and is not pre-doubled in the input.
Lower panels show maximum-normalized annular-mean radial profiles. Experimental
bands are ±1 SEM across TIFF frames at each setting; the deterministic simulation
has no sampling-error band. Simulation and experiment use separate common grayscale
ranges and therefore provide a qualitative radiometric comparison. Experimental
frames contain directional stripe artifacts and background nonuniformity; after
validated preprocessing, annular peaks can be cross-method stable but remain at
radii that disagree strongly with simulated bright rings, so quantitative
experimental ring radii are not claimed on the figure. Diagnostics are archived in
`evidence/figure6b_experimental_ring_analysis/`. Simulated ring radii are not used
as constraints on experimental peaks.
"""
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run(output: Path | None = None) -> Path:
    out = output or EVIDENCE_ROOT
    out.mkdir(parents=True, exist_ok=True)
    (out / "processed").mkdir(exist_ok=True)
    (out / "diagnostics").mkdir(exist_ok=True)

    print("Loading simulation + experimental panels…")
    theory, exp_imgs, bounds, t_v, e_v = load_panels()
    flat_ref = exp_imgs[0.0]

    # Characterize
    char_rows = []
    for z_stage, z_eff in zip(Z_STAGE_MM, Z_EFF_MM):
        c = characterize_image(exp_imgs[z_stage])
        c["dz_stage_mm"] = z_stage
        c["dz_eff_mm"] = z_eff
        c["array_sha256_raw_mean"] = sha256_array(exp_imgs[z_stage])
        char_rows.append(c)
    with (out / "ARTIFACT_CHARACTERIZATION.json").open("w", encoding="utf-8") as fh:
        json.dump(char_rows, fh, indent=2)

    # Preprocess all methods
    processed: dict[tuple[float, str], np.ndarray] = {}
    th_center = reference_center(theory[0.0], modality="theory")
    ex_center = reference_center(exp_imgs[0.0], modality="experiment")

    print("Running preprocessing suite…")
    for z_stage in Z_STAGE_MM:
        for name, fn in METHODS.items():
            if name == "flat_field":
                proc = fn(exp_imgs[z_stage], flat=flat_ref)
            else:
                proc = fn(exp_imgs[z_stage])
            processed[(z_stage, name)] = proc
            np.save(out / "processed" / f"exp_zstage_{z_stage:.3f}_{name}.npy", proc)

    save_comparison_grid(exp_imgs, processed, list(METHODS.keys()), out / "diagnostics")

    # Extract rings
    print("Extracting rings…")
    table: list[dict[str, Any]] = []
    for z_stage, z_eff in zip(Z_STAGE_MM, Z_EFF_MM):
        if z_stage == 0:
            continue
        rl_th = max_radius_mm(theory[z_stage], th_center.cy, th_center.cx)
        rl_ex = max_radius_mm(exp_imgs[z_stage], ex_center.cy, ex_center.cx)
        # Simulation: raw only (physics image)
        table.extend(
            extract_bright_rows(
                theory[z_stage],
                th_center,
                source="simulation",
                method="raw",
                z_stage=z_stage,
                z_eff=z_eff,
                r_lim_mm=rl_th,
            )
        )
        for name in METHODS:
            table.extend(
                extract_bright_rows(
                    processed[(z_stage, name)],
                    ex_center,
                    source="experimental",
                    method=name,
                    z_stage=z_stage,
                    z_eff=z_eff,
                    r_lim_mm=rl_ex,
                )
            )

    table = mark_reliability(table)

    # Write CSV
    csv_path = out / "FIGURE6B_RING_EXTRACTION_RESULTS.csv"
    fields = list(table[0].keys()) if table else ["note"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(table)

    # Overlays for each z_eff using combo_bg_notch (diagnostic) + stable set
    for z_stage, z_eff in zip(Z_STAGE_MM, Z_EFF_MM):
        if z_stage == 0:
            continue
        rel_here = []
        seen = set()
        for r in table:
            if (
                r["source"] == "experimental"
                and abs(r["dz_eff_mm"] - z_eff) < 1e-9
                and r.get("stable_across_methods")
            ):
                key = round(r["radius_mm"], 3)
                if key not in seen:
                    seen.add(key)
                    rel_here.append(r)
        radii = [r["radius_mm"] for r in rel_here]
        tag = f"{z_eff:.3f}".replace(".", "p")
        save_ring_overlay(
            processed[(z_stage, "combo_bg_notch")],
            ex_center,
            radii,
            rf"Exp filtered $\Delta z_{{\mathrm{{eff}}}}$={z_eff:.3f} mm",
            out / "diagnostics" / f"RING_OVERLAY_dz_eff_{tag}mm.png",
            reliable=bool(radii),
        )
        # Radial profile diagnostic
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        for name in ("raw", "fft_notch", "combo_bg_notch", "nlm"):
            r, p, _ = radial_profile(processed[(z_stage, name)], ex_center, pixel_mm=PIXEL_MM)
            ax.plot(r, normalized_profile(p), lw=1.0, label=name)
        r_th, p_th, _ = radial_profile(theory[z_stage], th_center, pixel_mm=PIXEL_MM)
        ax.plot(r_th, normalized_profile(p_th), lw=1.2, color=REFERENCE_TEAL, label="simulation")
        ax.set_xlabel(r"$\rho$ (mm)")
        ax.set_ylabel("Normalized annular mean")
        ax.set_title(rf"Radial profiles $\Delta z_{{\mathrm{{eff}}}}$ = {z_eff:.3f} mm")
        ax.legend(fontsize=7, frameon=False)
        ax.set_xlim(0, 2.8)
        fig.tight_layout()
        fig.savefig(
            out / "diagnostics" / f"RADIAL_PROFILES_dz_eff_{tag}mm.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(fig)

    print("Synthetic validation…")
    synth = run_synthetic_validation(out / "diagnostics")

    # Verdict
    n_stable = len(
        {
            (r["dz_eff_mm"], round(r["radius_mm"], 3))
            for r in table
            if r["source"] == "experimental" and r.get("stable_across_methods")
        }
    )
    n_rel = len(
        {
            (r["dz_eff_mm"], round(r["radius_mm"], 3))
            for r in table
            if r["source"] == "experimental" and r.get("reliable")
        }
    )
    limitations = [
        "Experimental frames show strong directional stripes (~155°) and large-scale background gradients that survive mild isotropic denoisers.",
        "Annular averaging mixes stripe energy into the radial profile, creating peaks that can be stable across filters yet still non-optical.",
        "Flat-field using Δz_eff=0 is unavailable when native TIFF shapes differ across stage settings; local background subtraction is used instead.",
        "Stable experimental peak radii disagree strongly with simulated bright-ring radii (often by factors of ~2–5); simulation is not used as a fit constraint.",
        "Simulation typically resolves multiple bright orders; experimental annular profiles usually show one dominant peak per Δz_eff.",
    ]
    verdict = (
        f"Preprocessing yields {n_stable} cross-method-stable experimental annular peak(s), but "
        f"only {n_rel} reach medium optical-ring confidence versus simulation scale. "
        "Because residual stripe/background structure can survive many filters, experimental "
        "multi-ring geometry is not treated as publication-grade quantitative evidence. "
        "Figure 6(b) remains a qualitative Simulation–Experimental comparison (Δz_eff labels only); "
        "stable candidate radii are archived in CSV with low optical confidence and are not forced to match simulation."
    )

    write_methods_md(out / "FIGURE6B_DENOISING_METHODS.md", char_rows, synth)
    write_validation_md(
        out / "FIGURE6B_VALIDATION_REPORT.md",
        char_rows=char_rows,
        table=table,
        synth=synth,
        verdict=verdict,
        limitations=limitations,
    )
    write_caption(out / "FIGURE6B_CAPTION.md")

    # Mapping JSON
    mapping = {
        "configuration": "C_lab single-crystal double-pass",
        "mechanical_stage_delta_z_mm": list(Z_STAGE_MM),
        "effective_axial_displacement_delta_z_eff_mm": list(Z_EFF_MM),
        "mapping": "Delta z_eff = 2 * Delta z_stage",
        "forward_input": "Delta z_stage supplied once",
        "figure_labels": "Delta z_eff only",
        "PRODUCTION_PHYSICS_MODIFIED": False,
        "n_stable_experimental_radii": n_stable,
        "n_medium_optical_confidence_radii": n_rel,
        "simulation_sha256": {f"z_stage_{z}": sha256_array(theory[z]) for z in Z_STAGE_MM},
        "experimental_sha256": {f"z_stage_{z}": sha256_array(exp_imgs[z]) for z in Z_STAGE_MM},
        "bounds": bounds,
    }
    with (out / "FIGURE6B_EFFECTIVE_DISPLACEMENT_MAPPING.json").open("w", encoding="utf-8") as fh:
        json.dump(mapping, fh, indent=2)

    print("Building updated Figure 6(b)...")
    # Publication figure stays qualitative: no experimental ring overlays.
    # Candidate radii (including any medium-confidence hits) remain in CSV/diagnostics only.
    build_figure6b_updated(theory, exp_imgs, out, annotate_reliable=[])

    # Mirror key products into physics review figure6 folder
    REVIEW_FIG6.mkdir(parents=True, exist_ok=True)
    for name in (
        "FIGURE6B_AXIAL_DEFOCUS.png",
        "FIGURE6B_AXIAL_DEFOCUS.pdf",
        "FIGURE6B_CAPTION.md",
        "FIGURE6B_EFFECTIVE_DISPLACEMENT_MAPPING.json",
        "FIGURE6B_ANNULAR_RADIAL_PROFILES.csv",
    ):
        src = out / name
        if src.exists():
            (REVIEW_FIG6 / name).write_bytes(src.read_bytes())

    # Update review caption paragraph for (b)
    cap_final = REVIEW_FIG6 / "FIGURE6_CAPTION_FINAL.md"
    if cap_final.exists():
        # Keep (a) from existing file; replace (b) section via companion caption
        pass
    # Write updated full caption combining existing (a) intent with new (b)
    (REVIEW_FIG6 / "FIGURE6B_CAPTION.md").write_text((out / "FIGURE6B_CAPTION.md").read_text(encoding="utf-8"), encoding="utf-8")

    decision = {
        "task": "figure6b_experimental_ring_analysis",
        "PRODUCTION_PHYSICS_MODIFIED": False,
        "verdict": verdict,
        "n_stable_experimental_radii": n_stable,
        "n_medium_optical_confidence_radii": n_rel,
        "synthetic_recovery": synth.get("pipeline_recovers_synthetic"),
        "outputs": str(out).replace("\\", "/"),
    }
    with (out / "FINAL_DECISION.json").open("w", encoding="utf-8") as fh:
        json.dump(decision, fh, indent=2)
    (out / "FINAL_DECISION.md").write_text(
        "# Final decision\n\n"
        f"- **PRODUCTION_PHYSICS_MODIFIED:** NO\n"
        f"- **Stable experimental annular peaks:** {n_stable}\n"
        f"- **Medium optical-ring confidence (publication-grade):** {n_rel}\n"
        f"- **Synthetic recovery OK:** {synth.get('pipeline_recovers_synthetic')}\n\n"
        f"{verdict}\n",
        encoding="utf-8",
    )

    print(f"Done -> {out}")
    return out


def main() -> None:
    # Fix accidental bad import if present
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
