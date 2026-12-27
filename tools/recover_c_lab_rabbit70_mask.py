#!/usr/bin/env python3
"""Recover or verify the staged Rabbit70 geometry-matched raster."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from object_maps.c_lab_rabbit70_object_map import (  # noqa: E402
    DEFAULT_MASK,
    EXPECTED_ARRAY_SHA256,
    verify_rabbit70_mask,
)

FROZEN_ORIGINAL_SHA256 = "fe4f7dc50f0a9847a9f799f7e08b144e1d56bbcb3773659760194568675b8bc6"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recover_from_npz(npz_path: Path, out_path: Path) -> None:
    data = np.load(npz_path)
    if "mask_rabbit70" not in data.files:
        raise KeyError(f"{npz_path} has no mask_rabbit70 array")
    mask = np.asarray(data["mask_rabbit70"], dtype=np.float32)
    verify_rabbit70_mask(mask)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, mask)
    file_sha = sha256_file(out_path)
    print(f"wrote {out_path}")
    print(f"array_sha256_float32 {EXPECTED_ARRAY_SHA256}")
    print(f"staged_file_sha256 {file_sha}")
    print(f"frozen_original_sha256_expected {FROZEN_ORIGINAL_SHA256}")
    print("frozen_original_recovered", verify_rabbit70_mask(mask)["frozen_original_file_recovered"])


def verify_staged(path: Path) -> None:
    mask = np.asarray(np.load(path), dtype=np.float64)
    info = verify_rabbit70_mask(mask)
    print(f"verified {path}")
    print(f"file_sha256 {sha256_file(path)}")
    for key, value in info.items():
        print(f"{key} {value}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-npz", type=Path)
    parser.add_argument("--verify-staged", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_MASK)
    args = parser.parse_args()
    if args.from_npz is not None:
        recover_from_npz(args.from_npz, args.out)
        return
    if args.verify_staged:
        verify_staged(args.out)
        return
    parser.error("choose --from-npz or --verify-staged")


if __name__ == "__main__":
    main()
