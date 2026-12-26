#!/usr/bin/env python3
"""Build the frozen C_lab Rabbit70 object from the immutable Y1 silhouette.

This is a one-time deterministic asset builder.  It changes neither the Y1
source mask nor any optical parameter.  The source silhouette is cropped to
its foreground support, mapped to the report's frozen 4.732 x 5.681 mm
physical bounding box, mirrored once in object x to preserve the documented
C_lab object-plane orientation, and sampled on the 13 um object grid.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT
    / "evidence"
    / "taskY1_rabbit_ground_truth"
    / "data"
    / "frozen"
    / "mask_rabbit.npy"
)
OUTPUT = ROOT / "public_outputs" / "rabbit70" / "rebuilt"
SOURCE_SHA256 = "2302a5e97c352a92c812c8f83c84d4f7d21b9157e05c7fa712f88c4dc2590683"
GRID_N = 1024
PITCH_UM = 13.0
NOMINAL_WIDTH_MM = 4.732
NOMINAL_HEIGHT_MM = 5.681


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict[str, object]:
    if sha256(SOURCE) != SOURCE_SHA256:
        raise RuntimeError("frozen Y1 source hash changed")
    source = np.asarray(np.load(SOURCE), dtype=np.uint8)
    foreground = source >= 1
    rows, cols = np.where(foreground)
    if rows.size == 0:
        raise RuntimeError("frozen Y1 source contains no foreground")
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(cols.min()), int(cols.max()) + 1
    cropped = foreground[r0:r1, c0:c1].astype(np.float64)

    # The report freezes the physical dimensions to millimetre precision.
    # Mapping the dimensionless cropped contour to those axes preserves the
    # shape and orientation; the tiny 0.032% x/y scale difference is below the
    # rounding precision of the stated dimensions and is recorded explicitly.
    h, w = cropped.shape
    src_x_um = np.linspace(
        -0.5 * NOMINAL_WIDTH_MM * 1000.0,
        0.5 * NOMINAL_WIDTH_MM * 1000.0,
        w,
        dtype=np.float64,
    )
    src_y_um = np.linspace(
        -0.5 * NOMINAL_HEIGHT_MM * 1000.0,
        0.5 * NOMINAL_HEIGHT_MM * 1000.0,
        h,
        dtype=np.float64,
    )
    axis_um = (np.arange(GRID_N, dtype=np.float64) - 0.5 * (GRID_N - 1)) * PITCH_UM
    xx, yy = np.meshgrid(axis_um, axis_um)
    col = (xx - src_x_um[0]) / (src_x_um[1] - src_x_um[0])
    row = (yy - src_y_um[0]) / (src_y_um[1] - src_y_um[0])
    sampled = map_coordinates(
        cropped,
        [row, col],
        order=0,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )
    # Frozen C_lab object-plane orientation.  The later far-field mapping is
    # signed and must not apply another hidden mirror.
    mask = (sampled[:, ::-1] >= 0.5).astype(np.uint8)

    out_rows, out_cols = np.where(mask == 1)
    support = {
        "row_min": int(out_rows.min()),
        "row_max": int(out_rows.max()),
        "col_min": int(out_cols.min()),
        "col_max": int(out_cols.max()),
        "width_px": int(out_cols.max() - out_cols.min() + 1),
        "height_px": int(out_rows.max() - out_rows.min() + 1),
    }
    support["width_mm_on_grid"] = support["width_px"] * PITCH_UM * 1e-3
    support["height_mm_on_grid"] = support["height_px"] * PITCH_UM * 1e-3
    scale_x = NOMINAL_WIDTH_MM * 1000.0 / w
    scale_y = NOMINAL_HEIGHT_MM * 1000.0 / h
    metadata: dict[str, object] = {
        "asset_version": "C_lab_Rabbit70_v1",
        "source_path": str(SOURCE.relative_to(ROOT)),
        "source_sha256": SOURCE_SHA256,
        "source_native_shape_hw": [int(source.shape[0]), int(source.shape[1])],
        "source_foreground_bbox_rc_exclusive": [r0, r1, c0, c1],
        "source_cropped_shape_hw": [h, w],
        "source_foreground_value": 1,
        "source_background_value": 0,
        "physical_object_semantics": {
            "value_1": "reflective_rabbit_feature",
            "value_0": "blocked_nonreflective_background",
            "coefficient": "intensity_reflectance_R",
            "interaction_count": 1,
            "terminal_mirror_convention": "reflective_object_replaces_end_mirror",
        },
        "nominal_physical_width_mm": NOMINAL_WIDTH_MM,
        "nominal_physical_height_mm": NOMINAL_HEIGHT_MM,
        "scale_rule": "frozen_report_dimensions_from_70_percent_signal_containment",
        "source_scale_x_um_per_px": scale_x,
        "source_scale_y_um_per_px": scale_y,
        "reported_dimension_rounding_anisotropy_fraction": abs(scale_x - scale_y)
        / (0.5 * (scale_x + scale_y)),
        "grid_shape_hw": [GRID_N, GRID_N],
        "grid_pitch_um": PITCH_UM,
        "grid_origin": "centered_pixel_coordinates",
        "orientation": "frozen_object_plane_flip_x_of_native_Y1_contour",
        "additional_runtime_flip": False,
        "support_on_grid": support,
        "foreground_pixel_count": int(mask.sum()),
        "foreground_fraction": float(mask.mean()),
        "binary_values": [0, 1],
        "interpolation": "nearest_neighbor_binary",
        "appearance_tuning": False,
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT / "mask_rabbit70.npy", mask)
    (OUTPUT / "rabbit70_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fig, ax = plt.subplots(figsize=(5, 5), dpi=160)
    extent = [axis_um[0] * 1e-3, axis_um[-1] * 1e-3, axis_um[-1] * 1e-3, axis_um[0] * 1e-3]
    ax.imshow(mask, cmap="gray", vmin=0, vmax=1, extent=extent, interpolation="nearest")
    ax.set_xlabel("object x (mm)")
    ax.set_ylabel("object y (mm)")
    ax.set_title("Frozen C_lab Rabbit70 reflectance")
    fig.tight_layout()
    fig.savefig(OUTPUT / "mask_rabbit70_preview.png")
    plt.close(fig)
    return metadata


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, sort_keys=True))
