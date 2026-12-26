#!/usr/bin/env python3
"""C_lab camera display zoom — fixed 455×419 centered crop evidence export."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from camera.c_lab_display_zoom import (
    apply_fixed_crop,
    export_gray16_tiff,
    export_zoom_config_from_setup,
    float_to_display_u16,
    resolve_fixed_crop_window,
)
from setup_params import resolve_setup_selection
from tools.c_lab_isolated_pilot import DeltaKCalibrationState, run_forward_case
from tools.c_lab_l2_ms1_mi1_calculated_dk0_rabbit_images import object_mask_original
from tools.z2.physics import ref_from_T

N = 1024
PITCH_UM = 13.0
EVIDENCE_ROOT = ROOT / "evidence" / "c_lab_camera_zoom_crop_455x419"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def simulate_native_frames(setup) -> tuple[np.ndarray, np.ndarray]:
    """Native 1024 camera intensities from production I_plus (S_cam already in moments)."""
    dk = DeltaKCalibrationState(mode="theory")
    mask = object_mask_original()
    ref_clear = ref_from_T(np.ones((N, N), dtype=np.float32))
    ref_rb = ref_from_T(mask.astype(np.float32))
    no = run_forward_case(setup, ref_clear, dk, grid_n=N)
    rb = run_forward_case(setup, ref_rb, dk, grid_n=N)
    native_no = np.asarray(no["I_plus"], dtype=np.float64)
    native_rb = np.asarray(rb["I_plus"], dtype=np.float64)
    return native_no, native_rb


def run(output: Path | None = None) -> Path:
    out = output or EVIDENCE_ROOT / utc_stamp()
    out.mkdir(parents=True, exist_ok=True)
    setup = resolve_setup_selection("C_lab")
    cfg = export_zoom_config_from_setup(setup)
    native_no, native_rb = simulate_native_frames(setup)
    crop_meta, bounds = resolve_fixed_crop_window(native_no, cfg)
    scale = max(float(native_no.max()), float(native_rb.max()), 1e-30)

    u16_no_full = float_to_display_u16(native_no, scale)
    u16_rb_full = float_to_display_u16(native_rb, scale)
    export_gray16_tiff(out / "NATIVE_NO_OBJECT_1024_GRAY16.tif", u16_no_full)
    export_gray16_tiff(out / "NATIVE_WITH_RABBIT_1024_GRAY16.tif", u16_rb_full)

    zoom_no = apply_fixed_crop(u16_no_full, bounds)
    zoom_rb = apply_fixed_crop(u16_rb_full, bounds)
    export_gray16_tiff(out / "ZOOM_NO_OBJECT_455x419_GRAY16.tif", zoom_no)
    export_gray16_tiff(out / "ZOOM_WITH_RABBIT_455x419_GRAY16.tif", zoom_rb)

    crop_window = {
        **crop_meta,
        "bounds": bounds,
        "fixed_for_all_conditions": True,
        "native_shape_hw": list(native_no.shape),
        "zoom_shape_hw": list(zoom_no.shape),
        "shared_display_scale_max": scale,
        "resize_after_crop": cfg.resize_after_crop,
        "interpolation": cfg.interpolation,
    }
    (out / "CROP_WINDOW_METADATA.json").write_text(json.dumps(crop_window, indent=2, default=float) + "\n", encoding="utf-8")

    report = {
        "config": asdict(cfg),
        "setup_id": setup.setup_id,
        "center_row_col": [crop_meta["center_detection"]["center_row"], crop_meta["center_detection"]["center_col"]],
        "crop_bounds": bounds,
        "native_dtype_export": "uint16",
        "zoom_equals_native_slice": bool(
            np.array_equal(zoom_no, u16_no_full[bounds["row0"] : bounds["row1"], bounds["col0"] : bounds["col1"]])
        ),
        "physics_modified": False,
        "note": "Quantitative physics arrays remain native 1024; zoom is export/display crop only.",
    }
    (out / "ZOOM_CONFIGURATION_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = [
        "# C_lab camera zoom — fixed centered crop (455×419)",
        "",
        f"- **Center (row, col):** {report['center_row_col']}",
        f"- **Crop rows:** [{bounds['row0']}:{bounds['row1']}) **cols:** [{bounds['col0']}:{bounds['col1']})",
        f"- **Zoom shape:** {zoom_no.shape[0]} rows × {zoom_no.shape[1]} cols (H×W)",
        f"- **True crop (no resize):** {report['zoom_equals_native_slice']}",
        f"- **Same window for rabbit:** fixed_for_all_conditions=true",
        "",
        "Native 1024×1024 quantitative grid unchanged; zoom applies only to exported TIFFs.",
    ]
    (out / "ZOOM_CONFIGURATION_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Panel figure
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    r0, r1, c0, c1 = bounds["row0"], bounds["row1"], bounds["col0"], bounds["col1"]
    vmax = float(u16_no_full.max())
    for ax, img, title in zip(
        axes[0],
        (u16_no_full, zoom_no),
        ("Native no-object 1024", "Zoom crop no-object 419×455"),
    ):
        ax.imshow(img, cmap="gray", origin="upper", vmin=0, vmax=vmax)
        if "Native" in title:
            rect = plt.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor="cyan", linewidth=1.2)
            ax.add_patch(rect)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax, img, title in zip(
        axes[1],
        (u16_rb_full, zoom_rb),
        ("Native rabbit 1024 (same crop box)", "Zoom crop rabbit 419×455"),
    ):
        ax.imshow(img, cmap="gray", origin="upper", vmin=0, vmax=vmax)
        if "Native" in title:
            rect = plt.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor="cyan", linewidth=1.2)
            ax.add_patch(rect)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / "ZOOM_COMPARISON_PANEL.png", dpi=150)
    plt.close(fig)

    # Preview PNGs
    plt.imsave(out / "NATIVE_NO_OBJECT_1024_PREVIEW.png", u16_no_full, cmap="gray", origin="upper")
    plt.imsave(out / "ZOOM_NO_OBJECT_455x419_PREVIEW.png", zoom_no, cmap="gray", origin="upper")

    print(f"evidence={out}")
    return out


def main() -> None:
    run()


if __name__ == "__main__":
    main()
