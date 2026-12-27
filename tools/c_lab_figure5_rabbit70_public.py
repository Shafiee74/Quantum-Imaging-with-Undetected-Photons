"""Shared Rabbit70 runtime recording for public Figure 5 reproduction."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from object_maps.c_lab_rabbit70_object_map import (
    load_rabbit70_transmission_grid,
    rabbit70_metadata,
)
from setup_params import resolve_setup_selection, resolved_spatial_mapping, setup_selection_info

ROOT = Path(__file__).resolve().parents[1]
PROFILE = "C_lab_rabbit70"
RUNTIME_DIR = ROOT / "public_outputs" / "figure5" / "figure5_rabbit70_runtime"
MASK_PATH = ROOT / "object_maps" / "data" / "c_lab_rabbit70" / "mask_rabbit70.npy"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_double_pass_detection_path() -> dict[str, Any]:
    import optics
    import tools.c_lab_isolated_pilot as pilot

    if not hasattr(optics, "interfere_from_moments_for_architecture"):
        raise RuntimeError(
            "Corrected architecture-specific double-pass detection is missing from optics.py"
        )
    hooked = getattr(pilot, "_INTERFERE_ORIG", None)
    if hooked is not optics.interfere_from_moments_for_architecture:
        raise RuntimeError(
            "Figure 5 forward capture is not hooked to interfere_from_moments_for_architecture"
        )
    optics_path = Path(optics.__file__).resolve()
    return {
        "detection_function": "optics.interfere_from_moments_for_architecture",
        "detection_law": "I_DP_minus = N1+N2 - 2 Re[C12 exp(i(theta+delta_phi))]",
        "isolated_pilot_hook": "interfere_from_moments_for_architecture",
        "optics_path": str(optics_path),
        "optics_sha256": sha256_file(optics_path),
    }


def resolve_rabbit70_runtime() -> dict[str, Any]:
    setup = resolve_setup_selection(PROFILE)
    mapping = resolved_spatial_mapping(setup)
    mask = load_rabbit70_transmission_grid(setup)
    meta = rabbit70_metadata(setup)
    detection = assert_double_pass_detection_path()
    import optics

    detection["physical_far_field_signal_marginal_enabled"] = bool(
        optics._physical_far_field_signal_marginal_enabled(setup)
    )
    record = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "profile": PROFILE,
        "setup_id": str(setup.setup_id),
        "selection": setup_selection_info(setup),
        "crystal_length_mm": float(setup.crystal_length_mm),
        "lambda_s_nm": float(setup.lambda_s_nm),
        "lambda_i_nm": float(setup.lambda_i_nm),
        "pixel_um": float(setup.pixel_um),
        "far_field_signal_relay_magnification": float(setup.far_field_signal_relay_magnification),
        "far_field_idler_relay_magnification": float(setup.far_field_idler_relay_magnification),
        "signed_object_to_camera_magnification": float(
            mapping["signed_object_to_camera_magnification"]
        ),
        "delta_L_mm_yaml": float(getattr(setup, "delta_L_mm", float("nan"))),
        "figure5_delta_L_mm_applied": 0.0,
        "yaml_detector_output_port": str(setup.detector_output_port),
        "manuscript_detection_port": "I_minus",
        "object_type": str(setup.object_type),
        "object_interaction_count": int(setup.object_interaction_count),
        "rabbit70_aperture_width_mm": float(setup.y1_rabbit_aperture_width_mm),
        "rabbit70_aperture_height_mm": float(setup.y1_rabbit_aperture_height_mm),
        "mask_path": "object_maps/data/c_lab_rabbit70/mask_rabbit70.npy",
        "mask_file_sha256": sha256_file(MASK_PATH),
        "mask_array_sha256_float32": hashlib.sha256(
            np.asarray(mask, dtype=np.float32).tobytes()
        ).hexdigest(),
        "mask_ones": int(np.count_nonzero(mask)),
        "mask_metadata": meta,
        "detection": detection,
        "intensity_normalization": "none; ROI means are native I_minus arbitrary units",
        "independent_y1_profile": "C_lab",
        "historical_replay_distinguished_from_forward_model": True,
        "figure5b_complete_reproduction_claimed": False,
    }
    if abs(record["crystal_length_mm"] - 2.0) > 1e-12:
        raise RuntimeError(f"Rabbit70 L={record['crystal_length_mm']} != 2.0")
    if abs(record["far_field_signal_relay_magnification"] - 1.0) > 1e-12:
        raise RuntimeError("Rabbit70 Ms != 1.0")
    if abs(record["far_field_idler_relay_magnification"] - 1.0) > 1e-12:
        raise RuntimeError("Rabbit70 Mi != 1.0")
    if abs(record["signed_object_to_camera_magnification"] + 0.5225806451612903) > 1e-12:
        raise RuntimeError(
            "Rabbit70 signed magnification "
            f"{record['signed_object_to_camera_magnification']} != -0.5225806451612903"
        )
    if abs(record["lambda_s_nm"] - 810.0) > 1e-12 or abs(record["lambda_i_nm"] - 1550.0) > 1e-12:
        raise RuntimeError("Rabbit70 wavelengths are not 810/1550 nm")
    if abs(record["pixel_um"] - 13.0) > 1e-12:
        raise RuntimeError("Rabbit70 pixel pitch is not 13 um")
    if abs(record["rabbit70_aperture_width_mm"] - 4.732) > 1e-12:
        raise RuntimeError("Rabbit70 aperture width is not 4.732 mm")
    if abs(record["rabbit70_aperture_height_mm"] - 5.681) > 1e-12:
        raise RuntimeError("Rabbit70 aperture height is not 5.681 mm")
    if not record["detection"]["physical_far_field_signal_marginal_enabled"]:
        raise RuntimeError("Rabbit70 physical far-field signal marginal is not enabled")
    return record


def write_runtime_record(script_name: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    record = resolve_rabbit70_runtime()
    record["script"] = script_name
    if extra:
        record.update(extra)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    out = RUNTIME_DIR / f"{script_name}_runtime_configuration.json"
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Wrote runtime configuration {out}")
    return record
