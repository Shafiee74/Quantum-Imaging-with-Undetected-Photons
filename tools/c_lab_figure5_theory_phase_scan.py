#!/usr/bin/env python3
"""I_plus diagnostic with the S5.5 ROI. See check_figure5_relay.py for I_minus and zero path mismatch."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.gridspec import GridSpec

from camera.c_lab_display_zoom import (
    export_gray16_tiff,
    export_zoom_config_from_setup,
    float_to_display_u16,
    resolve_fixed_crop_window,
)
from setup_params import resolve_setup_selection

from tools.c_lab_isolated_pilot import DeltaKCalibrationState, run_forward_case
from tools.c_lab_l2_ms1_mi1_calculated_dk0_rabbit_images import object_mask_original
from tools.c_lab_rabbit_object_orientation_correction import DISPLAY_ROT90_K, N, theory_display
from tools.visibility import fit_integrated
from tools.z2.physics import ref_from_T

EVIDENCE_ROOT = ROOT / "evidence" / "c_lab_figure5_theory_phase_scan"
N_PHASE = 181
LAMBDA_I_UM = 1.550
EXP_REF_DZ_UM = (0.0, 25.0, 50.0, 75.0, 100.0)


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def mirror_um_from_phase(phi_rad: np.ndarray) -> np.ndarray:
    return np.asarray(phi_rad, dtype=np.float64) * LAMBDA_I_UM / (4.0 * np.pi)


def phase_from_mirror_um_one_period(dz_um: float) -> float:
    return float(4.0 * np.pi * dz_um / LAMBDA_I_UM) % (2.0 * np.pi)


def roi_mean(img: np.ndarray, roi: np.ndarray) -> float:
    return float(np.mean(np.asarray(img, dtype=np.float64)[roi.astype(bool)]))


def roi_sum(img: np.ndarray, roi: np.ndarray) -> float:
    return float(np.sum(np.asarray(img, dtype=np.float64)[roi.astype(bool)]))


def sinusoid(phi: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a + b * np.cos(phi) + c * np.sin(phi)


def fit_report(phases: np.ndarray, means: np.ndarray) -> dict[str, Any]:
    fit = fit_integrated(phases, means)
    y = np.asarray(means, dtype=np.float64)
    fitted = np.asarray(fit["fitted_adu"], dtype=np.float64)
    residual = y - fitted
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {
        "A": fit["dc_adu"],
        "B": fit["cos_coeff_adu"],
        "C": fit["sin_coeff_adu"],
        "fitted_amplitude": fit["amplitude_adu"],
        "phase_offset_rad_atan2_minus_C_B": fit["phase_offset_rad"],
        "mean_intensity_all_samples": float(np.mean(y)),
        "fit_residual_rms": float(np.sqrt(np.mean(residual**2))),
        "r_squared": r2,
        "max_relative_residual_to_amplitude": fit["max_relative_residual_to_amplitude"],
    }


def forward_i_plus(setup, ref, dk, phi: float) -> np.ndarray:
    case = run_forward_case(
        setup.overridden(relative_interferometric_phase=float(phi)),
        ref,
        dk,
        grid_n=N,
    )
    return np.asarray(case["I_plus"], dtype=np.float64)


def build_theory_roi(setup, dk):
    """Rank the full native envelope as in Supplement S5.5."""
    ref = ref_from_T(np.ones((N, N), dtype=np.float32))
    case = run_forward_case(setup.overridden(relative_interferometric_phase=0.0),
                            ref, dk, grid_n=N)
    weights = np.asarray(case["cap"]["N1"] + case["cap"]["N2"], dtype=np.float64)
    if not np.isfinite(weights).all() or weights.min() < 0 or weights.sum() <= 0:
        raise ValueError("Invalid source envelope")
    order = np.argsort(-weights.ravel(), kind="stable")
    energy = weights.ravel()[order].cumsum()
    count = int(energy.searchsorted(.90 * energy[-1])) + 1
    mask = np.zeros(weights.size, dtype=bool)
    mask[order[:count]] = True
    return mask.reshape(weights.shape), {"grid_shape_hw":[N,N], "roi_pixel_count":count,
        "method":"Highest N1+N2 first until 90% integrated energy, native grid, stable ties"}


def sweep_case(
    setup,
    ref,
    dk,
    phases: np.ndarray,
    roi: np.ndarray,
    label: str,
    log_every: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    means = np.zeros(len(phases), dtype=np.float64)
    sums = np.zeros(len(phases), dtype=np.float64)
    for i, phi in enumerate(phases):
        img = forward_i_plus(setup, ref, dk, float(phi))
        means[i] = roi_mean(img, roi)
        sums[i] = roi_sum(img, roi)
        if log_every and (i % log_every == 0 or i == len(phases) - 1):
            print(f"  [{label}] phase {i + 1}/{len(phases)} phi={phi:.4f} roi_mean={means[i]:.6g}")
    return means, sums


def render_images_at_phases(
    setup,
    dk,
    bounds: dict[str, int],
    roi: np.ndarray,
    phi_hi: float,
    phi_lo: float,
) -> dict[str, Any]:
    ref_clear = ref_from_T(np.ones((N, N), dtype=np.float32))
    ref_rb = ref_from_T(object_mask_original().astype(np.float32))
    out: dict[str, Any] = {}
    for phase_key, phi in (("constructive", phi_hi), ("destructive", phi_lo)):
        dz = mirror_um_from_phase(phi)
        for cond, ref in (("no_object", ref_clear), ("rabbit", ref_rb)):
            i_plus = forward_i_plus(setup, ref, dk, phi)
            disp = theory_display(i_plus, bounds)
            key = f"{phase_key}_{cond}"
            out[key] = {
                "I_plus_native": i_plus,
                "display_419x455": disp,
                "phi_rad": float(phi),
                "dz_um_one_period_axis": float(dz),
                "roi_mean_au": roi_mean(i_plus, roi),
            }
    return out


def save_tiffs(images: dict[str, Any], out: Path, scale: float) -> None:
    mapping = {
        "THEORY_CONSTRUCTIVE_NO_OBJECT_419x455.tif": "constructive_no_object",
        "THEORY_CONSTRUCTIVE_RABBIT_419x455.tif": "constructive_rabbit",
        "THEORY_DESTRUCTIVE_NO_OBJECT_419x455.tif": "destructive_no_object",
        "THEORY_DESTRUCTIVE_RABBIT_419x455.tif": "destructive_rabbit",
    }
    for fname, key in mapping.items():
        u16 = float_to_display_u16(images[key]["display_419x455"], scale)
        export_gray16_tiff(out / fname, u16)


def build_combined_figure(
    out_png: Path,
    out_pdf: Path,
    phases: np.ndarray,
    dz: np.ndarray,
    means_no: np.ndarray,
    means_rb: np.ndarray,
    fit_no: dict[str, Any],
    fit_rb: dict[str, Any],
    images: dict[str, Any],
    sim_vmax: float,
) -> None:
    phi_dense = np.linspace(0, 2 * np.pi, 720)
    fit_curve_no = sinusoid(phi_dense, fit_no["A"], fit_no["B"], fit_no["C"])
    fit_curve_rb = sinusoid(phi_dense, fit_rb["A"], fit_rb["B"], fit_rb["C"])

    fig = plt.figure(figsize=(14, 14))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.35, 1.0], hspace=0.38, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(phases, means_no, "o", ms=3, color="#4c72b0", label="Simulation no-object (sampled)")
    ax.plot(phases, means_rb, "o", ms=3, color="#8172b3", label="Simulation rabbit (sampled)")
    ax.plot(phi_dense, fit_curve_no, "-", lw=1.5, color="#4c72b0", alpha=0.85, label="Fit no-object")
    ax.plot(phi_dense, fit_curve_rb, "-", lw=1.5, color="#8172b3", alpha=0.85, label="Fit rabbit")
    ax.set_xlim(0, 2 * np.pi)
    ax.set_xlabel(r"Phase $\varphi$ (rad)")
    ax.set_ylabel("ROI mean signal intensity (a.u.)")
    ax.set_title("(a) Simulation ROI mean intensity vs interferometric phase (production $I_+$)", fontsize=11)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax_top = ax.twiny()
    ax_top.set_xlim(0, LAMBDA_I_UM / 2.0)
    ax_top.set_xlabel(r"Mirror displacement $\Delta z$ ($\mu$m, one $0\to2\pi$ period)")
    for dz_ref in EXP_REF_DZ_UM:
        phi_ref = phase_from_mirror_um_one_period(dz_ref)
        ax.axvline(phi_ref, color="0.75", ls="--", lw=0.8, zorder=0)
    ax.text(
        0.01,
        0.02,
        "Light dashed lines: experimental step phases mod $2\\pi$ (0–100 µm reference only)",
        transform=ax.transAxes,
        fontsize=7,
        color="0.45",
    )

    panels = [
        ("constructive_no_object", "Constructive-like\nno-object"),
        ("constructive_rabbit", "Constructive-like\nrabbit"),
        ("destructive_no_object", "Destructive-like\nno-object"),
        ("destructive_rabbit", "Destructive-like\nrabbit"),
    ]
    for col, (key, title) in enumerate(panels):
        ax_i = fig.add_subplot(gs[1, col])
        block = images[key]
        ax_i.imshow(block["display_419x455"], cmap="gray", origin="upper", vmin=0, vmax=sim_vmax)
        ax_i.set_title(
            f"{title}\n"
            rf"$\varphi$={block['phi_rad']:.3f} rad, "
            rf"$\Delta z$={block['dz_um_one_period_axis']:.4f} $\mu$m\n"
            f"ROI mean={block['roi_mean_au']:.4g} a.u.",
            fontsize=7,
        )
        ax_i.set_xticks([])
        ax_i.set_yticks([])

    fig.suptitle("Figure 5 preparation — theory-only phase scan (C_lab Mi=2 production baseline)", fontsize=12)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def build_image_panel(out_png: Path, images: dict[str, Any], sim_vmax: float) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    panels = [
        ("constructive_no_object", "Constructive no-object"),
        ("constructive_rabbit", "Constructive rabbit"),
        ("destructive_no_object", "Destructive no-object"),
        ("destructive_rabbit", "Destructive rabbit"),
    ]
    for ax, (key, title) in zip(axes, panels):
        block = images[key]
        ax.imshow(block["display_419x455"], cmap="gray", origin="upper", vmin=0, vmax=sim_vmax)
        ax.set_title(
            f"{title}\n"
            rf"$\varphi$={block['phi_rad']:.3f} rad, "
            rf"$\Delta z$={block['dz_um_one_period_axis']:.4f} $\mu$m\n"
            f"ROI={block['roi_mean_au']:.4g} a.u.",
            fontsize=8,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(output: Path | None = None, n_phase: int = N_PHASE) -> Path:
    out = output or EVIDENCE_ROOT / utc_stamp()
    out.mkdir(parents=True, exist_ok=True)

    setup = resolve_setup_selection("C_lab")
    dk = DeltaKCalibrationState(mode="theory")
    phases = np.linspace(0.0, 2.0 * np.pi, int(n_phase), endpoint=False)
    dz = mirror_um_from_phase(phases)

    print("Building theory ROI from no-object forward at phi=0...")
    roi, roi_meta = build_theory_roi(setup, dk)
    np.save(out / "FIGURE5_THEORY_ROI_MASK.npy", roi)
    (out / "FIGURE5_THEORY_ROI_METADATA.json").write_text(json.dumps(roi_meta, indent=2), encoding="utf-8")

    ref_clear = ref_from_T(np.ones((N, N), dtype=np.float32))
    I_ref = forward_i_plus(setup, ref_clear, dk, 0.0)
    _, bounds = resolve_fixed_crop_window(I_ref, export_zoom_config_from_setup(setup))

    print(f"Phase sweep ({len(phases)} samples)...")
    means_no, sums_no = sweep_case(setup, ref_clear, dk, phases, roi, "no_object")
    ref_rb = ref_from_T(object_mask_original().astype(np.float32))
    means_rb, sums_rb = sweep_case(setup, ref_rb, dk, phases, roi, "rabbit")

    fit_no = fit_report(phases, means_no)
    fit_rb = fit_report(phases, means_rb)
    fit_payload = {
        "model": "I(phi) = A + B*cos(phi) + C*sin(phi)",
        "phase_offset_convention": "phi0 = atan2(-C, B) from fit_integrated (phase of cosine maximum)",
        "lambda_i_um": LAMBDA_I_UM,
        "mirror_relation": "phi = 4*pi*dz/lambda_i, dz_um = phi*lambda_i/(4*pi)",
        "one_period_dz_um_max": float(LAMBDA_I_UM / 2.0),
        "no_object": fit_no,
        "rabbit": fit_rb,
        "production_files_modified": False,
    }
    (out / "FIGURE5_THEORY_FIT_REPORT.json").write_text(json.dumps(fit_payload, indent=2), encoding="utf-8")

    idx_hi = int(np.argmax(means_no))
    idx_lo = int(np.argmin(means_no))
    phi_hi = float(phases[idx_hi])
    phi_lo = float(phases[idx_lo])
    summary = {
        "constructive_like": {
            "source": "no_object sampled curve maximum",
            "index": idx_hi,
            "phi_rad": phi_hi,
            "dz_um_one_period_axis": float(dz[idx_hi]),
            "roi_mean_no_object_au": float(means_no[idx_hi]),
            "roi_mean_rabbit_au": float(means_rb[idx_hi]),
        },
        "destructive_like": {
            "source": "no_object sampled curve minimum",
            "index": idx_lo,
            "phi_rad": phi_lo,
            "dz_um_one_period_axis": float(dz[idx_lo]),
            "roi_mean_no_object_au": float(means_no[idx_lo]),
            "roi_mean_rabbit_au": float(means_rb[idx_lo]),
        },
        "fit_no_object": {"A": fit_no["A"], "B": fit_no["B"], "C": fit_no["C"]},
        "fit_rabbit": {"A": fit_rb["A"], "B": fit_rb["B"], "C": fit_rb["C"]},
    }
    (out / "FIGURE5_THEORY_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Rendering constructive/destructive theory images...")
    images = render_images_at_phases(setup, dk, bounds, roi, phi_hi, phi_lo)
    sim_vmax = float(
        max(np.percentile(block["display_419x455"], 99.5) for block in images.values())
    )
    scale = sim_vmax
    save_tiffs(images, out, scale)

    with (out / "FIGURE5_THEORY_PHASE_SCAN.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "phase_rad",
                "dz_um_one_period",
                "roi_mean_no_object_au",
                "roi_sum_no_object_au",
                "roi_mean_rabbit_au",
                "roi_sum_rabbit_au",
            ]
        )
        for i in range(len(phases)):
            w.writerow(
                [
                    phases[i],
                    dz[i],
                    means_no[i],
                    sums_no[i],
                    means_rb[i],
                    sums_rb[i],
                ]
            )

    build_combined_figure(
        out / "FIGURE5_THEORY_PHASE_SCAN.png",
        out / "FIGURE5_THEORY_PHASE_SCAN.pdf",
        phases,
        dz,
        means_no,
        means_rb,
        fit_no,
        fit_rb,
        images,
        sim_vmax,
    )
    build_image_panel(out / "FIGURE5_THEORY_IMAGE_PANEL.png", images, sim_vmax)

    sinusoidal_ok = (
        fit_no["r_squared"] > 0.99
        and fit_rb["r_squared"] > 0.99
        and fit_no["max_relative_residual_to_amplitude"] < 0.05
        and fit_rb["max_relative_residual_to_amplitude"] < 0.05
    )

    (out / "FINAL_DECISION.md").write_text(
        f"""# Figure 5 theory-only phase scan

- **Evidence:** `{out}`
- **Setup:** `{setup.setup_id}` (L={setup.crystal_length_mm} mm, Ms={setup.far_field_signal_relay_magnification}, Mi={setup.far_field_idler_relay_magnification})
- **Intensity:** production `I_plus` via `run_forward_case`, phase via `relative_interferometric_phase`
- **Display:** rot90(k={DISPLAY_ROT90_K}) + fixed export crop 419×455
- **Rabbit:** production `object_mask_original()` (flip_x={setup.rabbit_object_flip_x})
- **PRODUCTION_FILES_MODIFIED:** NO

## Fit (no-object)
| Quantity | Value |
|----------|-------|
| A | {fit_no['A']:.6g} |
| B | {fit_no['B']:.6g} |
| C | {fit_no['C']:.6g} |
| Amplitude √(B²+C²) | {fit_no['fitted_amplitude']:.6g} |
| φ₀ (atan2(-C,B)) | {fit_no['phase_offset_rad_atan2_minus_C_B']:.6g} rad |
| Mean (samples) | {fit_no['mean_intensity_all_samples']:.6g} |
| Residual RMS | {fit_no['fit_residual_rms']:.6g} |
| R² | {fit_no['r_squared']:.6f} |

## Fit (rabbit)
| Quantity | Value |
|----------|-------|
| A | {fit_rb['A']:.6g} |
| B | {fit_rb['B']:.6g} |
| C | {fit_rb['C']:.6g} |
| Amplitude √(B²+C²) | {fit_rb['fitted_amplitude']:.6g} |
| φ₀ (atan2(-C,B)) | {fit_rb['phase_offset_rad_atan2_minus_C_B']:.6g} rad |
| Mean (samples) | {fit_rb['mean_intensity_all_samples']:.6g} |
| Residual RMS | {fit_rb['fit_residual_rms']:.6g} |
| R² | {fit_rb['r_squared']:.6f} |

## Constructive / destructive (from no-object sampled curve)
| State | φ (rad) | Δz (µm, one period) | ROI mean no-obj | ROI mean rabbit |
|-------|---------|----------------------|-----------------|-----------------|
| Constructive-like | {phi_hi:.6f} | {dz[idx_hi]:.6f} | {means_no[idx_hi]:.6g} | {means_rb[idx_hi]:.6g} |
| Destructive-like | {phi_lo:.6f} | {dz[idx_lo]:.6f} | {means_no[idx_lo]:.6g} | {means_rb[idx_lo]:.6g} |

## Sinusoidal trend
Simulation ROI mean intensity follows a clean sinusoidal trend: **{"YES" if sinusoidal_ok else "REVIEW"}** (R²>{0.99}, relative residual vs amplitude <0.05).

## Outputs
- FIGURE5_THEORY_PHASE_SCAN.png / .pdf
- FIGURE5_THEORY_PHASE_SCAN.csv
- FIGURE5_THEORY_FIT_REPORT.json
- FIGURE5_THEORY_ROI_MASK.npy / FIGURE5_THEORY_ROI_METADATA.json
- THEORY_*_419x455.tif (×4)
- FIGURE5_THEORY_IMAGE_PANEL.png
""",
        encoding="utf-8",
    )

    print(f"Done: {out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--n-phase", type=int, default=N_PHASE)
    args = p.parse_args()
    run(args.output, n_phase=args.n_phase)


if __name__ == "__main__":
    main()
