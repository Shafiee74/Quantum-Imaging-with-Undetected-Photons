"""Phase-independent moment cache for Rabbit70 Figure 5 I_minus reconstruction."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

import optics
from tools.c_lab_isolated_pilot import DeltaKCalibrationState, run_forward_case

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "public_outputs" / "figure5" / "figure5_rabbit70_runtime"


def theory_roi_cumulative_90(n1: np.ndarray, n2: np.ndarray) -> np.ndarray:
    s = np.asarray(n1, float) + np.asarray(n2, float)
    flat = s.ravel()
    order = np.argsort(flat)[::-1]
    cs = np.cumsum(flat[order])
    idx = int(np.searchsorted(cs, 0.9 * cs[-1]))
    mask = np.zeros(flat.size, bool)
    mask[order[: idx + 1]] = True
    return mask.reshape(s.shape)


def capture_phase_independent_case(
    setup,
    ref,
    dk: DeltaKCalibrationState,
    *,
    grid_n: int,
    delta_l_mm: float = 0.0,
) -> dict[str, Any]:
    run_setup = setup.overridden(delta_L_mm=float(delta_l_mm), relative_interferometric_phase=0.0)
    case = run_forward_case(run_setup, ref, dk, grid_n=grid_n)
    cap = case["cap"]
    mode_plus0 = np.asarray(cap["I_plus_pre_psf"], dtype=np.float64)
    mode_minus0 = np.asarray(cap["I_minus_pre_psf"], dtype=np.float64)
    out_plus0 = np.asarray(case["I_plus"], dtype=np.float64)
    out_minus0 = np.asarray(case["I_minus"], dtype=np.float64)
    sigma = None
    pre_psf_plus = None
    for item in cap.get("gaussian_inputs") or []:
        blurred = gaussian_filter(np.asarray(item["array"], dtype=np.float64), sigma=float(item["sigma"]))
        if blurred.shape == out_plus0.shape and np.allclose(blurred, out_plus0, atol=1e-8, rtol=1e-6):
            pre_psf_plus = np.asarray(item["array"], dtype=np.float64)
            sigma = float(item["sigma"])
            break
    if pre_psf_plus is None or sigma is None:
        raise RuntimeError("Could not recover the Figure 5 pre-PSF I_plus field from the forward capture")
    scale = np.ones_like(mode_plus0)
    nz = np.abs(mode_plus0) > 1e-18
    if not np.any(nz):
        raise RuntimeError("Figure 5 I_plus mode is identically zero; cannot recover intensity scale")
    scale[nz] = pre_psf_plus[nz] / mode_plus0[nz]
    return {
        "setup": run_setup,
        "case": case,
        "N1": np.asarray(cap["N1"], dtype=np.float64),
        "N2": np.asarray(cap["N2"], dtype=np.float64),
        "C12": np.asarray(cap["C12"], dtype=np.complex128),
        "theta0": float(cap["theta"]),
        "delta_phi": np.asarray(cap["delta_phi"], dtype=np.float64),
        "mode0": mode_minus0,
        "mode_plus0": mode_plus0,
        "pre_psf0": pre_psf_plus,
        "out0": out_minus0,
        "out_plus0": out_plus0,
        "scale": scale,
        "sigma": sigma,
        "topology": cap.get("interference_topology"),
        "delta_L_mm": float(delta_l_mm),
    }


def cache_path(label: str) -> Path:
    return CACHE_DIR / f"{label}_phase_independent_moments.npz"


def save_cache(label: str, cache: dict[str, Any]) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = cache_path(label)
    np.savez_compressed(
        path,
        N1=cache["N1"],
        N2=cache["N2"],
        C12=cache["C12"],
        theta0=np.asarray(cache["theta0"]),
        delta_phi=cache["delta_phi"],
        scale=cache["scale"],
        sigma=np.asarray(cache["sigma"]),
        delta_L_mm=np.asarray(cache["delta_L_mm"]),
        out0=cache["out0"],
        out_plus0=cache["out_plus0"],
        mode_plus0=cache.get("mode_plus0", cache["pre_psf0"]),
    )
    return path


def load_cache(label: str, setup) -> dict[str, Any] | None:
    path = cache_path(label)
    if not path.is_file():
        return None
    data = np.load(path)
    return {
        "setup": setup.overridden(delta_L_mm=float(data["delta_L_mm"]), relative_interferometric_phase=0.0),
        "N1": np.asarray(data["N1"], dtype=np.float64),
        "N2": np.asarray(data["N2"], dtype=np.float64),
        "C12": np.asarray(data["C12"], dtype=np.complex128),
        "theta0": float(data["theta0"]),
        "delta_phi": np.asarray(data["delta_phi"], dtype=np.float64),
        "scale": np.asarray(data["scale"], dtype=np.float64),
        "sigma": float(data["sigma"]),
        "delta_L_mm": float(data["delta_L_mm"]),
        "out0": np.asarray(data["out0"], dtype=np.float64),
        "topology": "single_crystal_double_pass_physical",
    }


def load_or_capture(label: str, setup, ref, dk, *, grid_n: int, delta_l_mm: float = 0.0) -> dict[str, Any]:
    # Always recapture after a profile, source or mask change.
    cache = capture_phase_independent_case(setup, ref, dk, grid_n=grid_n, delta_l_mm=delta_l_mm)
    save_cache(label, cache)
    return cache


def reconstruct_iminus(cache: dict[str, Any], phi: float) -> np.ndarray:
    setup = cache["setup"].overridden(relative_interferometric_phase=float(phi))
    c12_phi = np.asarray(cache["C12"], dtype=np.complex128) * np.exp(1j * float(phi))
    _ip, im, topology = optics.interfere_from_moments_for_architecture(
        setup,
        cache["N1"],
        cache["N2"],
        c12_phi,
        theta=float(cache["theta0"]),
        delta_phi=cache["delta_phi"],
    )
    if topology != "single_crystal_double_pass_physical":
        raise RuntimeError(f"Unexpected interference topology {topology}")
    pre = np.asarray(cache["scale"], dtype=np.float64) * np.asarray(im, dtype=np.float64)
    return np.asarray(gaussian_filter(pre, sigma=float(cache["sigma"])), dtype=np.float64)


def verify_reconstruction(cache: dict[str, Any], setup, ref, dk, *, grid_n: int, phi: float) -> dict[str, float]:
    recon = reconstruct_iminus(cache, phi)
    direct = run_forward_case(
        setup.overridden(delta_L_mm=float(cache["delta_L_mm"]), relative_interferometric_phase=float(phi)),
        ref,
        dk,
        grid_n=grid_n,
    )
    target = np.asarray(direct["I_minus"], dtype=np.float64)
    err = float(np.max(np.abs(recon - target)))
    return {
        "phi_rad": float(phi),
        "max_abs_error": err,
        "allclose": bool(np.allclose(recon, target, atol=1e-8, rtol=1e-6)),
    }
