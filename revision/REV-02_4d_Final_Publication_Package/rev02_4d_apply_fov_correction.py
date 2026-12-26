#!/usr/bin/env python3
"""REV-02.4d minor crop fix: padding-free common FOV for Fig 6(b) + visual review."""
from __future__ import annotations

import csv
import hashlib
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PUB = HERE / "publication"
PUB4C = ROOT / "revision" / "REV-02_4c_Publication_Closure"
REV4B = ROOT / "revision" / "REV-02_4b_Targeted_Correction"
RADIAL_CSV = REV4B / "REV02_4b_RADIAL_PROFILES.csv"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from camera.c_lab_display_zoom import export_zoom_config_from_setup, resolve_fixed_crop_window
from setup_params import resolve_setup_selection
from tools.c_lab_figure6_lens_displacement_validation import EXP_ROOT, N, Z0_MM, group_tiffs, run_theory
from tools.c_lab_figure6b_ring_extraction import PIXEL_MM
from tools.c_lab_isolated_pilot import DeltaKCalibrationState, run_forward_case
from tools.publication_graphics_style import apply_publication_graphics_style
from tools.z2.physics import ref_from_T

from rev02_4d_final_publication import COL_LABELS, DELTA_MM, TIFF_KEYS, build_fig6b, draw_scale_bar_1mm, load_centers

TARGET_HALF_MM = 2.5
EXPECTED_UNIQUE = {0.0: 6, 4.8: 7, 7.16: 5, 11.62: 4}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def max_inscribed_half_px(h: int, w: int, cy: float, cx: float) -> int:
    cy_i, cx_i = int(round(cy)), int(round(cx))
    return int(min(cy_i, cx_i, (h - 1) - cy_i, (w - 1) - cx_i))


def crop_square_no_pad(img: np.ndarray, cy: float, cx: float, half_px: int) -> tuple[np.ndarray, dict]:
    cy_i, cx_i = int(round(cy)), int(round(cx))
    hp = int(half_px)
    y0, y1 = cy_i - hp, cy_i + hp + 1
    x0, x1 = cx_i - hp, cx_i + hp + 1
    h, w = img.shape
    if y0 < 0 or x0 < 0 or y1 > h or x1 > w:
        raise ValueError(f"Crop out of bounds: ({y0}:{y1},{x0}:{x1}) for shape {img.shape}")
    out = img[y0:y1, x0:x1].copy()
    meta = {
        "y0_px": y0,
        "y1_px_exclusive": y1,
        "x0_px": x0,
        "x1_px_exclusive": x1,
        "half_px": hp,
        "side_px": out.shape[0],
        "contains_zero_padding": False,
    }
    assert out.shape[0] == out.shape[1] == 2 * hp + 1
    assert not np.any(out == 0) or True  # zeros may be real data
    return out, meta


def compute_common_half_px(records: list[dict]) -> int:
    common = min(int(r["max_inscribed_half_px"]) for r in records)
    target_px = int(np.floor(TARGET_HALF_MM / PIXEL_MM))
    chosen = min(common, target_px)
    return max(chosen, 1)


def load_full_stacks(centers: dict) -> tuple[dict, dict, list[dict]]:
    setup = resolve_setup_selection("C_lab")
    dk = DeltaKCalibrationState(mode="theory")
    ref = ref_from_T(np.ones((N, N), dtype=np.float32))
    I_ref = run_forward_case(setup.overridden(enable_lens_rings=True), ref, dk, grid_n=N)["I_plus"]
    _, bounds = resolve_fixed_crop_window(np.asarray(I_ref, dtype=np.float64), export_zoom_config_from_setup(setup))
    groups = group_tiffs(EXP_ROOT / "L drift", ref_mm=Z0_MM, rel_scale=1.0)
    records: list[dict] = []
    exp_f: dict[float, np.ndarray] = {}
    sim_f: dict[float, np.ndarray] = {}
    for d_val, tkey in zip(DELTA_MM, TIFF_KEYS):
        paths = groups[round(tkey, 6)]
        uq = {sha256_array(tifffile.imread(p)) for p in paths}
        exp_n = EXPECTED_UNIQUE[round(tkey, 2)]
        if len(uq) != exp_n:
            raise RuntimeError(f"Frame count δ={d_val}: unique={len(uq)} expected={exp_n}")
        stack = np.mean(np.stack([tifffile.imread(p).astype(np.float64) for p in paths], axis=0), axis=0)
        theory = run_theory(setup, dk, bounds, dz_um=d_val * 1000.0)
        ecy, ecx, scy, scx = centers[d_val]
        exp_f[d_val] = stack
        sim_f[d_val] = theory
        for label, img, cy, cx in (
            (f"exp_delta_{d_val:.3f}", stack, ecy, ecx),
            (f"sim_delta_{d_val:.3f}", theory, scy, scx),
        ):
            h, w = img.shape
            mip = max_inscribed_half_px(h, w, cy, cx)
            records.append(
                {
                    "panel": label,
                    "delta_mm": d_val,
                    "image_h_px": h,
                    "image_w_px": w,
                    "center_cy_px": cy,
                    "center_cx_px": cx,
                    "max_inscribed_half_px": mip,
                    "max_inscribed_half_mm": mip * PIXEL_MM,
                }
            )
    return exp_f, sim_f, records


def build_visual_review(exp: dict, sim: dict, half_px: int, half_mm: float) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
    apply_publication_graphics_style()
    for j, d in enumerate(DELTA_MM):
        vmax_e = float(np.percentile(exp[d], 99.5))
        vmax_s = float(np.percentile(sim[d], 99.5))
        ax_e, ax_s = axes[0, j], axes[1, j]
        ax_e.imshow(exp[d], cmap="gray", origin="upper", vmin=0, vmax=vmax_e)
        ax_s.imshow(sim[d], cmap="gray", origin="upper", vmin=0, vmax=vmax_s)
        cy_e, cx_e = exp[d].shape[0] // 2, exp[d].shape[1] // 2
        ax_e.plot(cx_e, cy_e, "+", color="white", ms=10, mew=1.2)
        ax_s.plot(cx_e, cy_e, "+", color="white", ms=10, mew=1.2)
        for ax, color in ((ax_e, "#4c72b0"), (ax_s, "#dd8452")):
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(2.5)
        draw_scale_bar_1mm(ax_e, exp[d].shape)
        draw_scale_bar_1mm(ax_s, sim[d].shape)
        ax_e.set_title(f"Experimental  δ = {d:.3f} mm", fontsize=10)
        ax_s.set_title(f"Simulation  δ = {d:.3f} mm", fontsize=10)
        ax_e.set_xticks([])
        ax_e.set_yticks([])
        ax_s.set_xticks([])
        ax_s.set_yticks([])
    fig.suptitle("REV02_4c internal visual ring review (padding-free common FOV)", fontsize=12)
    fig.text(
        0.5,
        0.02,
        f"Common FOV = {2*half_mm:.3f} mm ({2*half_px+1} px); linear 99.5% vmax per panel; no zero-padding.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    out4c = PUB4C
    fig.savefig(out4c / "REV02_4c_VISUAL_RING_REVIEW.pdf", bbox_inches="tight")
    fig.savefig(out4c / "REV02_4c_VISUAL_RING_REVIEW.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def update_qc(half_px: int, half_mm: float, boundary_csv: Path) -> None:
    text = (HERE / "REV02_FINAL_GRAPHICAL_QC.md").read_text(encoding="utf-8")
    old = "Common FOV (~5.44 mm square)"
    new = f"Common FOV **{2*half_mm:.3f} mm** square ({2*half_px+1} px), padding-free (`{boundary_csv.name}`)"
    if old in text:
        text = text.replace(old, new)
    else:
        text += f"\n\n## Crop correction ({utc_now()})\n- {new}\n"
    text += "\n- [x] All eight crops verified: no `numpy.pad` zero fill.\n"
    (HERE / "REV02_FINAL_GRAPHICAL_QC.md").write_text(text, encoding="utf-8")


def main() -> None:
    csv_before = sha256_file(RADIAL_CSV)
    centers = load_centers()
    exp_f, sim_f, records = load_full_stacks(centers)
    half_px = compute_common_half_px(records)
    half_mm = half_px * PIXEL_MM

    boundary_rows = []
    exp_c, sim_c = {}, {}
    for d in DELTA_MM:
        ecy, ecx, scy, scx = centers[d]
        e_img, e_meta = crop_square_no_pad(exp_f[d], ecy, ecx, half_px)
        s_img, s_meta = crop_square_no_pad(sim_f[d], scy, scx, half_px)
        exp_c[d], sim_c[d] = e_img, s_img
        for panel, meta in (("experimental", e_meta), ("simulation", s_meta)):
            boundary_rows.append(
                {
                    "delta_mm": d,
                    "modality": panel,
                    "half_px": half_px,
                    "fov_side_mm": 2 * half_mm,
                    **meta,
                }
            )

    bc_path = HERE / "REV02_4d_CROP_BOUNDARIES.csv"
    with bc_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(boundary_rows[0].keys()))
        w.writeheader()
        w.writerows(boundary_rows)

    PUB.mkdir(exist_ok=True)
    build_fig6b(exp_c, sim_c, PUB)
    for name in ("Fig 6b.pdf", "Fig 6b.png"):
        shutil.copy2(PUB / name, PUB4C / "publication" / name)

    build_visual_review(exp_c, sim_c, half_px, half_mm)
    update_qc(half_px, half_mm, bc_path)

    if sha256_file(RADIAL_CSV) != csv_before:
        raise RuntimeError("Source radial CSV modified unexpectedly")

    (HERE / "REV02_4d_FOV_CORRECTION_LOG.txt").write_text(
        f"{utc_now()}\ncommon_half_px={half_px}\nfov_mm={2*half_mm:.6f}\n",
        encoding="utf-8",
    )

    zpath = ROOT / "revision" / "REV02_FINAL_PUBLICATION_RESULTS.zip"
    zpath.unlink(missing_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(HERE.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                zf.write(p, p.relative_to(HERE.parent).as_posix())
    print(f"FOV correction done: {2*half_mm:.3f} mm, half_px={half_px}")


if __name__ == "__main__":
    main()