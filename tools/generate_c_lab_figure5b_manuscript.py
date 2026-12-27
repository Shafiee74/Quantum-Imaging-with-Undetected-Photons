#!/usr/bin/env python3
"""Public Figure 5(b) Rabbit70 theory-panel reproduction.

Uses the manuscript crop, rot90 orientation, 500 um scale bar, 90-percent ROI,
and native I_minus display convention. The corrected architecture-specific double-pass intensity is reported without
rescaling. Experimental TIFF frames are not included in the public package.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from camera.c_lab_display_zoom import apply_fixed_crop
from object_maps.c_lab_rabbit70_object_map import load_rabbit70_transmission_grid
from setup_params import resolve_setup_selection
from tools.c_lab_figure5_rabbit70_moments import (
    load_or_capture,
    reconstruct_iminus,
    theory_roi_cumulative_90,
)
from tools.c_lab_figure5_rabbit70_public import PROFILE, write_runtime_record
from tools.c_lab_isolated_pilot import DeltaKCalibrationState
from tools.c_lab_manuscript_convention import DELTA_L_MM, THEORY_OUTPUT_PORT, THEORY_ROI_PIXELS
from tools.c_lab_rabbit_object_orientation_correction import DISPLAY_ROT90_K
from tools.publication_graphics_style import apply_publication_graphics_style, style_reference_axes
from tools.z2.physics import ref_from_T

ART = ROOT / "public_outputs" / "figure5"
N = 1024
PIXEL_PITCH_UM = 13.0
THEORY_DISPLAY_BOUNDS = {"row0": 302, "row1": 721, "col0": 284, "col1": 739}
HISTORICAL = {
    ("no_object", "high-signal"): 0.1644154105270563,
    ("rabbit", "high-signal"): 0.10581258336677248,
    ("no_object", "low-signal"): 0.0,
    ("rabbit", "low-signal"): 0.05801897509934613,
}


def theory_display_iminus(native: np.ndarray) -> np.ndarray:
    oriented = np.rot90(np.asarray(native, dtype=np.float64), k=DISPLAY_ROT90_K)
    return apply_fixed_crop(oriented, THEORY_DISPLAY_BOUNDS)


def draw_scale_bar(ax: plt.Axes, shape: tuple[int, int]) -> None:
    length_px = 500.0 / PIXEL_PITCH_UM
    y = shape[0] - 19
    x1 = shape[1] - 17
    x0 = x1 - length_px
    ax.plot([x0, x1], [y, y], color="white", lw=3.0, solid_capstyle="butt")
    ax.text((x0 + x1) / 2, y - 8, "500 µm", color="white", fontsize=9, ha="center", va="bottom")


def run_theory_panels() -> dict:
    setup = resolve_setup_selection(PROFILE)
    dk = DeltaKCalibrationState(mode="theory")
    ref_clear = ref_from_T(np.ones((N, N), dtype=np.float32))
    ref_rb = ref_from_T(load_rabbit70_transmission_grid(setup).astype(np.float32))
    cache_clear = load_or_capture("no_object", setup, ref_clear, dk, grid_n=N, delta_l_mm=DELTA_L_MM)
    cache_rb = load_or_capture("rabbit70", setup, ref_rb, dk, grid_n=N, delta_l_mm=DELTA_L_MM)
    roi = theory_roi_cumulative_90(cache_clear["N1"], cache_clear["N2"])
    phases = {"high-signal": float(np.pi), "low-signal": 0.0}
    rows = []
    images = []
    caches = {"no_object": cache_clear, "rabbit": cache_rb}
    for condition in ("no_object", "rabbit"):
        for state, phi in phases.items():
            native = reconstruct_iminus(caches[condition], phi)
            display = theory_display_iminus(native)
            images.append(display)
            hist = HISTORICAL[(condition, state)]
            mean = float(native[roi].mean())
            rows.append(
                {
                    "condition": condition,
                    "state": state,
                    "phi_rad": phi,
                    "forward_roi_mean_au": mean,
                    "historical_roi_mean_au": hist,
                    "discrepancy_au": mean - hist,
                    "theory_roi_pixels": int(roi.sum()),
                    "historical_manuscript_roi_pixels": THEORY_ROI_PIXELS,
                    "display_crop": THEORY_DISPLAY_BOUNDS,
                    "display_rot90_k": DISPLAY_ROT90_K,
                    "scale_bar_um": 500.0,
                    "output_port": THEORY_OUTPUT_PORT,
                    "delta_L_mm": DELTA_L_MM,
                    "profile": PROFILE,
                    "source": "forward_model_moment_reconstruction",
                    "intensity_normalization": "display vmax = 99.5 percentile of panel images; ROI means unnormalized",
                }
            )
    vmax = float(max(np.percentile(im, 99.5) for im in images))
    summary = {
        "source": "forward_model",
        "historical_reference": "Figure5b_Final_Data.csv theory rows",
        "theory_roi_pixels": int(roi.sum()),
        "historical_roi_pixels": THEORY_ROI_PIXELS,
        "display_vmax_99p5": vmax,
        "panels": rows,
        "complete_figure5b_reproduction_claimed": False,
    }
    summary["historical_status"] = (
        "PASS"
        if int(roi.sum()) == THEORY_ROI_PIXELS
        and all(abs(r["discrepancy_au"]) < 1e-6 for r in rows)
        else "FAIL"
    )
    reference = ROOT / "reproducibility/figure5/Figure5b_corrected_simulation_panels.npz"
    errors = {}
    with np.load(reference, allow_pickle=False) as expected:
        for image, row in zip(images, rows, strict=True):
            key = row["condition"] + "_" + row["state"].split("-")[0]
            target = expected[key]
            if target.shape != image.shape:
                raise ValueError(f"{key} crop shape mismatch")
            errors[key] = float(np.max(np.abs(image - target)))
    summary["max_pixel_errors"] = errors
    ok = len(errors) == 4 and all(err <= 1e-8 for err in errors.values())
    summary["status"] = "PASS" if ok and int(roi.sum()) == THEORY_ROI_PIXELS else "FAIL"
    ART.mkdir(parents=True, exist_ok=True)
    csv_path = ART / "Figure5b_Rabbit70_Theory.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (ART / "Figure5b_Rabbit70_Comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    apply_publication_graphics_style()
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 8.0))
    for ax, image, row in zip(axes.ravel(), images, rows):
        ax.imshow(image, cmap="gray", origin="upper", vmin=0, vmax=vmax, aspect="equal")
        draw_scale_bar(ax, image.shape)
        ax.set_title(f"{row['condition']} {row['state']}")
        ax.set_xticks([])
        ax.set_yticks([])
        style_reference_axes(ax)
    fig.savefig(ART / "Figure5b_Rabbit70_Theory.png", dpi=200)
    plt.close(fig)
    write_runtime_record(
        "generate_c_lab_figure5b_manuscript",
        {
            "theory_roi_pixels": int(roi.sum()),
            "display_crop": THEORY_DISPLAY_BOUNDS,
            "display_rot90_k": DISPLAY_ROT90_K,
            "display_vmax_99p5": vmax,
            "intensity_normalization": "ROI means unnormalized; display uses 99.5 percentile",
        },
    )
    print(json.dumps({"status": summary["status"], "panels": rows}, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-config-only", action="store_true")
    parser.add_argument("--theory-only", action="store_true")
    args = parser.parse_args()
    if args.record_config_only:
        write_runtime_record("generate_c_lab_figure5b_manuscript")
        return
    if args.theory_only:
        result = run_theory_panels()
        if result["status"] != "PASS":
            raise SystemExit("Mismatch against REV12.6 reference")
        return
    raise SystemExit(
        "Public Figure 5(b) reproduction uses --theory-only or --record-config-only. "
        "Raw experimental EMCCD/TIFF data are not included. "
        "The experimental row of Figure 5(b) requires unpublished TIFF frames."
    )


if __name__ == "__main__":
    main()
