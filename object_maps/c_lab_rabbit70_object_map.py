"""Opt-in C_lab Rabbit70 synthetic object map.

This loader is independent of the Y1 production map in
``object_maps/c_lab_y1_rabbit_physical.py``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import zoom

from setup_params import SetupParams, resolve_setup_selection

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MASK = ROOT / "object_maps" / "data" / "c_lab_rabbit70" / "mask_rabbit70.npy"
DEFINITION_PATH = ROOT / "object_maps" / "data" / "c_lab_rabbit70" / "Rabbit70_Physical_Definition.json"
EXPECTED_ARRAY_SHA256 = "6d7e20153d4aa7c9ff8098a363a3be2e06b23e3d7cc3f3fb0e16fea9c114762e"
FROZEN_FILE = ROOT / "evidence/rabbit70/mask_rabbit70.npy"
FROZEN_SHA = "fe4f7dc50f0a9847a9f799f7e08b144e1d56bbcb3773659760194568675b8bc6"
EXPECTED_ONES = 101762
EXPECTED_BBOX = (330, 693, 293, 730)


def _sha256_array_float32(mask: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(mask, dtype=np.float32).tobytes()).hexdigest()


def _load_mask_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.asarray(np.load(path), dtype=np.float64)
    data = np.load(path)
    if "T" in data.files:
        return np.asarray(data["T"], dtype=np.float64)
    if "mask_rabbit70" in data.files:
        return np.asarray(data["mask_rabbit70"], dtype=np.float64)
    raise KeyError(f"Rabbit70 mask file {path} has no T or mask_rabbit70 array")


def verify_rabbit70_mask(mask: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(mask, dtype=np.float64)
    if arr.shape != (1024, 1024):
        raise RuntimeError(f"Rabbit70 mask shape {arr.shape} != (1024, 1024)")
    unique = set(np.unique(arr).tolist())
    if not unique.issubset({0.0, 1.0}):
        raise RuntimeError(f"Rabbit70 mask is not binary: {sorted(unique)}")
    ones = int(np.count_nonzero(arr))
    ys, xs = np.nonzero(arr)
    bbox = (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()))
    array_sha = _sha256_array_float32(arr)
    if ones != EXPECTED_ONES or bbox != EXPECTED_BBOX or array_sha != EXPECTED_ARRAY_SHA256:
        raise RuntimeError(
            "Rabbit70 mask failed geometry/hash verification: "
            f"ones={ones}, bbox={bbox}, array_sha256={array_sha}"
        )
    return {
        "shape": [1024, 1024],
        "ones": ones,
        "bbox_col_min_col_max_row_min_row_max": list(bbox),
        "array_sha256_float32": array_sha,
        "frozen_original_file_sha256_expected": FROZEN_SHA,
        "frozen_original_file_recovered": (
            FROZEN_FILE.is_file()
            and hashlib.sha256(FROZEN_FILE.read_bytes()).hexdigest() == FROZEN_SHA
            and np.array_equal(arr, np.load(FROZEN_FILE, allow_pickle=False))
        ),
    }


def load_rabbit70_transmission_grid(
    setup: SetupParams | str | None = None,
    *,
    grid_n: int | None = None,
) -> np.ndarray:
    """Return recovered Rabbit70 T(x,y) resampled to the requested object grid."""
    if not isinstance(setup, SetupParams):
        setup = resolve_setup_selection(setup or "C_lab_rabbit70")
    rel = getattr(setup, "rabbit70_mask_npz", None)
    path = Path(rel) if rel else DEFAULT_MASK
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(
            f"Rabbit70 mask not found at {path}. See "
            "object_maps/data/c_lab_rabbit70/BUILD_PROCEDURE.md."
        )
    T = _load_mask_array(path)
    verify_rabbit70_mask(T)
    n = int(grid_n or T.shape[0])
    if n != T.shape[0]:
        T = zoom(T, n / T.shape[0], order=0)
    return np.clip(T, 0.0, 1.0)


def rabbit70_metadata(setup: SetupParams | str | None = None) -> dict[str, Any]:
    if not isinstance(setup, SetupParams):
        setup = resolve_setup_selection(setup or "C_lab_rabbit70")
    if not DEFINITION_PATH.is_file():
        raise FileNotFoundError(DEFINITION_PATH)
    meta = json.loads(DEFINITION_PATH.read_text(encoding="utf-8"))
    meta["resolved_setup_id"] = str(setup.setup_id)
    return meta
