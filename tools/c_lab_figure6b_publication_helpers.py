"""Figure 6(b) mechanical displacement constants and shared profile helpers."""
from __future__ import annotations

import hashlib

import numpy as np

from setup_params import idler_lens_equivalent_propagation_um
from tools.c_lab_figure6_lens_displacement_validation import AXIAL_DZ_MM, run_theory
from tools.c_lab_figure6b_ring_extraction import PIXEL_MM

FIGURE6B_DELTA_Z_MM = tuple(AXIAL_DZ_MM)
Z_STAGE_MM = list(FIGURE6B_DELTA_Z_MM)
Z_EFF_MM = list(FIGURE6B_DELTA_Z_MM)

_EQUIVALENT_D = idler_lens_equivalent_propagation_um


def array_sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(a, dtype=np.float64).tobytes()).hexdigest()


def theory_effective_double_pass_display(setup, dk, bounds, dz_um: float) -> np.ndarray:
    """Production I_plus at mechanical ``dz_um``; ``pass_factor=2`` applies inside optics."""
    return run_theory(setup, dk, bounds, dz_um=dz_um)


def max_radius_mm(img: np.ndarray, cy: float, cx: float) -> float:
    h, w = img.shape
    rmax = min(cy, cx, h - 1 - cy, w - 1 - cx)
    return float(rmax * PIXEL_MM)


def normalized_profile(raw: np.ndarray) -> np.ndarray:
    """Shape comparison overlay (simulation a.u. vs experimental ADU)."""
    y = np.asarray(raw, dtype=np.float64)
    m = np.isfinite(y)
    if not np.any(m):
        return y
    z = y.copy()
    z[m] = z[m] - float(np.median(z[m]))
    pk = float(np.max(z[m]))
    if pk > 0:
        z[m] = z[m] / pk
    return z