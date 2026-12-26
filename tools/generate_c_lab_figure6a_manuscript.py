#!/usr/bin/env python3
"""Historical Figure 6(a) forward model — I_minus, Nov-9 fringe-detection settings.

LEGACY reproduction entry point; production diagnostics may use I_plus via
``c_lab_figure6_lens_displacement_validation.run_theory``.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from camera.c_lab_display_zoom import apply_fixed_crop, export_zoom_config_from_setup, resolve_fixed_crop_window
from setup_params import resolve_setup_selection
from tools.c_lab_figure6_lens_displacement_validation import N, PIXEL_UM, TRANS_DX_UM, run_theory as _run_theory_iplus
from tools.c_lab_isolated_pilot import DeltaKCalibrationState, run_forward_case
from tools.c_lab_rabbit_object_orientation_correction import DISPLAY_ROT90_K
from tools.z2.physics import ref_from_T

PIXEL_MM = PIXEL_UM * 1e-3
SIM_PROMINENCE_FRAC = 0.20
HISTORICAL_REF_PHASE_RAD = math.pi


def run_theory_iminus(
    setup_base,
    dk: DeltaKCalibrationState,
    bounds: dict[str, int],
    *,
    dx_um: float = 0.0,
    dz_um: float = 0.0,
) -> np.ndarray:
    """Display-cropped I_minus for historical Figure 6(a) (C_lab, Δz=0 panels)."""
    setup = setup_base.overridden(
        enable_lens_rings=True,
        lens_shift_x_um=float(dx_um),
        lens_shift_y_um=0.0,
        delta_z_um=float(dz_um),
        use_derived_K_defocus=False,
        defocus_span_px=0.0,
        K_defocus_px_per_um=0.0,
    )
    ref = ref_from_T(np.ones((N, N), dtype=np.float32))
    case = run_forward_case(setup, ref, dk, grid_n=N)
    i_minus = np.asarray(case["I_minus"], dtype=np.float64)
    # Historical convention: I_minus port for manuscript panels (φ_ref = π in Nov-9 report).
    # Do not force delta_L_mm here; the resolved C_lab profile supplies the working OPD.
    oriented = np.rot90(i_minus, k=DISPLAY_ROT90_K)
    return apply_fixed_crop(oriented, bounds)


def analytical_frequency_cycles_per_mm(dx_um: float, *, lambda_s_nm: float = 810.0, f_c_mm: float = 150.0) -> float:
    if abs(dx_um) < 1e-9:
        return 0.0
    return 2.0 * abs(dx_um) / (lambda_s_nm * f_c_mm) * 1000.0


def _illumination_mask(img: np.ndarray, *, floor_frac: float) -> np.ndarray:
    z = np.asarray(img, dtype=np.float64)
    z = z - float(np.min(z))
    peak = float(np.max(z)) + 1e-12
    return z >= floor_frac * peak


def _merge_plateau_crests(col: np.ndarray, peak_idx: list[int]) -> list[int]:
    """Nov-9 rule: flat crests merge when the intervening valley stays above 98% of the lower crest."""
    if not peak_idx:
        return []
    order = sorted(int(i) for i in peak_idx)
    merged = [order[0]]
    for p in order[1:]:
        prev = merged[-1]
        segment = col[prev : p + 1]
        valley = float(np.min(segment))
        lower = float(min(col[prev], col[p]))
        if lower > 0.0 and valley >= 0.98 * lower:
            if col[p] > col[prev]:
                merged[-1] = p
        else:
            merged.append(p)
    return merged


def detect_simulation_frequency_column(
    img: np.ndarray,
    *,
    dx_um: float,
) -> dict[str, Any]:
    """Nov-9 simulation rule: unsmoothed column means, 20% prominence, mask 8% or 12%."""
    if abs(dx_um) < 1e-9:
        return {
            "status": "ALIGNED_REFERENCE_CONVENTION",
            "f_cycles_per_mm": float("nan"),
            "n_centers": 1,
            "centers_mm": [],
            "sim_source": "aligned_reference_convention",
            "note": "zero displacement; no periodic image-derived frequency",
        }
    floor = 0.08 if dx_um <= 30.0 else 0.12
    mask = _illumination_mask(img, floor_frac=floor)
    z = np.asarray(img, dtype=np.float64)
    col = np.array(
        [
            float(np.mean(z[:, j][mask[:, j] > 0.5])) if np.any(mask[:, j] > 0.5) else np.nan
            for j in range(z.shape[1])
        ]
    )
    x_mm = np.arange(col.size, dtype=np.float64) * PIXEL_MM
    m = np.isfinite(col)
    if m.sum() < 8:
        return {"status": "NOT_EVALUABLE", "f_cycles_per_mm": float("nan"), "n_centers": 0, "centers_mm": []}
    r = float(np.nanmax(col) - np.nanmin(col))
    peaks, props = find_peaks(
        np.nan_to_num(col, nan=np.nanmin(col[m])),
        prominence=SIM_PROMINENCE_FRAC * r,
        distance=1,
    )
    peak_idx = _merge_plateau_crests(col, list(peaks))
    centers = sorted(float(x_mm[i]) for i in peak_idx)
    if len(centers) < 2:
        st = "NOT_RESOLVED" if len(centers) == 1 else "NOT_EVALUABLE"
        return {
            "status": st,
            "f_cycles_per_mm": float("nan"),
            "n_centers": len(centers),
            "centers_mm": centers,
            "rejected_nonperiodic": len(peaks) != len(peak_idx),
        }
    sp = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
    d_bar = float(np.mean(sp))
    return {
        "status": "EVALUABLE",
        "f_cycles_per_mm": 1.0 / d_bar,
        "n_centers": len(centers),
        "centers_mm": centers,
        "mean_spacing_mm": d_bar,
        "adjacent_spacings_mm": sp,
    }


def load_historical_experimental_frequencies() -> dict[float, float]:
    """Locked experimental frequencies (corrected center audit)."""
    path = (
        ROOT
        / "revision"
        / "REV-04_Historical_Evidence_9Nov"
        / "Figure6a_Experimental_Fringe_Center_Correction"
        / "Experimental_Frequency_Comparison.csv"
    )
    out: dict[float, float] = {}
    if not path.is_file():
        return out
    import csv

    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            dx = float(row["lens_displacement_um"])
            out[dx] = float(row["corrected_experimental_frequency_cycles_per_mm"])
    return out