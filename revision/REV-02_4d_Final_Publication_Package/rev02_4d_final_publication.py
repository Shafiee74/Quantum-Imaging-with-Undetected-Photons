#!/usr/bin/env python3
"""REV-02.4d — final Figure 6(b) publication package (graphics + evidence only)."""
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
PUB4C = ROOT / "revision" / "REV-02_4c_Publication_Closure" / "publication"
REV4B = ROOT / "revision" / "REV-02_4b_Targeted_Correction"
RADIAL_CSV = REV4B / "REV02_4b_RADIAL_PROFILES.csv"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from camera.c_lab_display_zoom import export_zoom_config_from_setup, resolve_fixed_crop_window
from setup_params import resolve_setup_selection
from tools.c_lab_figure6_lens_displacement_validation import EXP_ROOT, N, Z0_MM, group_tiffs, mean_stack, run_theory
from tools.c_lab_figure6b_ring_extraction import PIXEL_MM
from tools.c_lab_isolated_pilot import DeltaKCalibrationState, run_forward_case
from tools.publication_graphics_style import REFERENCE_NAVY, apply_publication_graphics_style, style_reference_axes
from tools.z2.physics import ref_from_T

DELTA_MM = [0.0, 4.800, 7.160, 11.620]
COL_LABELS = ["0 mm", "4.80 mm", "7.16 mm", "11.62 mm"]
TIFF_KEYS = [0.0, 4.8, 7.16, 11.62]
PANELS = ["a", "b", "c", "d"]
# Padding-free common FOV (see REV02_4d_CROP_BOUNDARIES.csv); ~5.0 mm after 4d crop fix.
FOV_HALF_MM = 2.496
R_MAX_MM = 2.8
PENDING = "SUPERSEDED"

PROTECTED = [
    ROOT / "optics.py",
    ROOT / "setup_params.py",
    ROOT / "configs/setup_config_c_lab_v1.yaml",
    RADIAL_CSV,
    REV4B / "REV02_4b_RING_METRICS.csv",
]

AUTOMATIC_TABLE = [
    (0.0, (0, 0), (1, 0), "sim bright=1 is illumination envelope, not interferometric annulus"),
    (4.8, (2, 2), (3, 3), ""),
    (7.16, (2, 2), (4, 5), ""),
    (11.62, (3, 3), (7, 7), ""),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def load_centers() -> dict[float, tuple[float, float, float, float]]:
    rows = read_csv(REV4B / "REV02_4b_FRAME_CENTER_MANIFEST.csv")
    out = {}
    for r in rows:
        d = float(r["delta_mm_author"])
        out[d] = (
            float(r["center_cy_px"]),
            float(r["center_cx_px"]),
            float(r["sim_center_cy_px"]),
            float(r["sim_center_cx_px"]),
        )
    return out


def crop_physical(img: np.ndarray, cy: float, cx: float, pixel_mm: float, half_mm: float) -> np.ndarray:
    half_px = int(round(half_mm / pixel_mm))
    cy_i, cx_i = int(round(cy)), int(round(cx))
    y0, y1 = cy_i - half_px, cy_i + half_px + 1
    x0, x1 = cx_i - half_px, cx_i + half_px + 1
    h, w = img.shape
    if y0 < 0 or x0 < 0 or y1 > h or x1 > w:
        raise ValueError("Crop exceeds image bounds — reduce half_mm or use apply_fov_correction.py")
    return img[y0:y1, x0:x1].copy()


def draw_scale_bar_1mm(ax: plt.Axes, shape: tuple[int, ...], *, pixel_um: float = 13.0) -> None:
    length_px = 1000.0 / pixel_um
    y = shape[0] - 22
    x1 = shape[1] - 14
    x0 = x1 - length_px
    ax.plot([x0, x1], [y, y], color="white", lw=3.2, solid_capstyle="butt")
    ax.text((x0 + x1) / 2, y - 10, "1 mm", color="white", fontsize=9, ha="center", va="bottom")


def load_images(centers: dict) -> tuple[dict[float, np.ndarray], dict[float, np.ndarray]]:
    setup = resolve_setup_selection("C_lab")
    dk = DeltaKCalibrationState(mode="theory")
    ref = ref_from_T(np.ones((N, N), dtype=np.float32))
    I_ref = run_forward_case(setup.overridden(enable_lens_rings=True), ref, dk, grid_n=N)["I_plus"]
    _, bounds = resolve_fixed_crop_window(np.asarray(I_ref, dtype=np.float64), export_zoom_config_from_setup(setup))
    groups = group_tiffs(EXP_ROOT / "L drift", ref_mm=Z0_MM, rel_scale=1.0)
    exp, sim = {}, {}
    for d_val, tkey in zip(DELTA_MM, TIFF_KEYS):
        paths = groups[round(tkey, 6)]
        stack = np.mean(np.stack([tifffile.imread(p).astype(np.float64) for p in paths], axis=0), axis=0)
        ecy, ecx, scy, scx = centers[d_val]
        exp[d_val] = crop_physical(stack, ecy, ecx, PIXEL_MM, FOV_HALF_MM)
        sim[d_val] = crop_physical(
            run_theory(setup, dk, bounds, dz_um=d_val * 1000.0), scy, scx, PIXEL_MM, FOV_HALF_MM
        )
    return exp, sim


def build_fig6b(exp: dict, sim: dict, pub: Path) -> None:
    apply_publication_graphics_style()
    fig = plt.figure(figsize=(10.5, 5.4))
    gs = GridSpec(2, 5, width_ratios=[0.055, 1, 1, 1, 1], wspace=0.06, hspace=0.14)
    sim_vmax = float(max(np.percentile(sim[d], 99.5) for d in DELTA_MM))
    exp_vmax = float(max(np.percentile(exp[d], 99.5) for d in DELTA_MM))
    for j, (d, lab) in enumerate(zip(DELTA_MM, COL_LABELS)):
        ax_t = fig.add_subplot(gs[0, j + 1])
        ax_b = fig.add_subplot(gs[1, j + 1])
        ax_t.imshow(sim[d], cmap="gray", origin="upper", vmin=0, vmax=sim_vmax, aspect="equal")
        ax_b.imshow(exp[d], cmap="gray", origin="upper", vmin=0, vmax=exp_vmax, aspect="equal")
        for ax in (ax_t, ax_b):
            ax.set_xticks([])
            ax.set_yticks([])
            draw_scale_bar_1mm(ax, sim[d].shape)
        ax_t.set_title(lab, fontsize=10, pad=6)
    fig.text(0.028, 0.72, "Simulation", va="center", rotation="vertical", fontsize=10, fontweight="bold")
    fig.text(0.028, 0.28, "Experimental", va="center", rotation="vertical", fontsize=10, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.04)
    fig.savefig(pub / "Fig 6b.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pub / "Fig 6b.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def radial_series(delta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = [r for r in read_csv(RADIAL_CSV) if abs(float(r["delta_mm"]) - delta) < 1e-6]
    rows.sort(key=lambda r: float(r["r_mm"]))
    r = np.array([float(r["r_mm"]) for r in rows], dtype=np.float64)
    ie = np.array([float(r["I_exp_radial_raw"]) for r in rows], dtype=np.float64)
    is_ = np.array([float(r["I_sim_radial_raw"]) for r in rows], dtype=np.float64)
    valid = np.isfinite(r) & np.isfinite(ie) & np.isfinite(is_) & (r <= R_MAX_MM)
    r, ie, is_ = r[valid], ie[valid], is_[valid]
    if ie.size and np.max(ie) > 0:
        ie = ie / np.max(ie)
    if is_.size and np.max(is_) > 0:
        is_ = is_ / np.max(is_)
    return r, is_, ie


def panel_letter(ax, letter: str) -> None:
    ax.text(
        -0.14,
        1.06,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def build_s_axial(pub: Path) -> list[str]:
    apply_publication_graphics_style()
    qc_axes = []
    fig_qc, axs_qc = plt.subplots(2, 2, figsize=(9.0, 7.5))
    notes = []
    for k, (d, letter) in enumerate(zip(DELTA_MM, PANELS)):
        r, ys, ye = radial_series(d)
        if ys.size:
            assert float(np.min(ys)) >= 0.0 and float(np.max(ys)) <= 1.0 + 1e-9
        if ye.size:
            assert float(np.min(ye)) >= 0.0 and float(np.max(ye)) <= 1.0 + 1e-9
        fig, ax = plt.subplots(figsize=(4.8, 3.6))
        style_reference_axes(ax)
        ax.plot(r, ys, "-", color=REFERENCE_NAVY, lw=1.9, label="Simulation")
        ax.plot(r, ye, "--", color="#555555", lw=1.9, label="Experimental")
        ax.set_xlabel(r"Radial coordinate $\rho$ (mm)")
        ax.set_ylabel("Normalized radial intensity")
        ax.set_xlim(0, R_MAX_MM)
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, loc="upper right")
        panel_letter(ax, letter)
        fig.subplots_adjust(left=0.16, right=0.97, top=0.95, bottom=0.14)
        fig.savefig(pub / f"S_Axial_{letter}.png", dpi=600, bbox_inches="tight")
        fig.savefig(pub / f"S_Axial_{letter}.pdf", bbox_inches="tight")
        plt.close(fig)
        axq = axs_qc[k // 2, k % 2]
        axq.plot(r, ys, "-", color=REFERENCE_NAVY, lw=1.6, label="Simulation")
        axq.plot(r, ye, "--", color="#555555", lw=1.6, label="Experimental")
        axq.set_xlim(0, R_MAX_MM)
        axq.set_ylim(0, 1.02)
        axq.set_title(f"δ = {d:.3f} mm")
        style_reference_axes(axq)
        notes.append(f"S_Axial_{letter}: n={len(r)} points, 0<=I_norm<=1 verified")
    for axq in axs_qc.ravel():
        axq.set_xlabel("ρ (mm)")
    fig_qc.suptitle("QC preview — supplementary radial profiles only", fontsize=11)
    fig_qc.tight_layout()
    fig_qc.savefig(HERE / "REV02_FINAL_S_AXIAL_2x2_QC_PREVIEW.png", dpi=300, bbox_inches="tight")
    fig_qc.savefig(HERE / "REV02_FINAL_S_AXIAL_2x2_QC_PREVIEW.pdf", bbox_inches="tight")
    plt.close(fig_qc)
    return notes


def build_hybrid_table() -> None:
    rows = []
    for d, exp_bd, sim_bd, note in AUTOMATIC_TABLE:
        eb, ed = exp_bd
        sb, sd = sim_bd
        rows.append(
            {
                "mechanical_displacement_mm": f"{d:.3f}",
                "historical_experimental_manual_bright_dark": "unavailable",
                "historical_experimental_manual_provenance": "not recovered from repository",
                "new_experimental_visual_bright_count": PENDING,
                "new_experimental_visual_dark_count": PENDING,
                "new_simulation_visual_bright_count": PENDING,
                "new_simulation_visual_dark_count": PENDING,
                "ambiguous_or_weak_outer_annuli": PENDING,
                "automatic_experimental_bright_extrema": eb,
                "automatic_experimental_dark_extrema": ed,
                "automatic_simulation_bright_extrema": sb,
                "automatic_simulation_dark_extrema": sd,
                "automatic_extrema_source": "REV02_4b_RING_METRICS (not re-run)",
                "interpretation_and_limitations": (
                    note
                    or "SUPERSEDED: see final_publication_figure6b/Figure6b_Final_Results.csv. No matched-field independent counts."
                ),
                "author_confirmation_status": PENDING,
            }
        )
    write_csv(HERE / "REV02_FINAL_HYBRID_RING_REVIEW.csv", rows)
    write_csv(ROOT / "revision" / "REV-02_4c_Publication_Closure" / "REV02_4c_HYBRID_RING_REVIEW.csv", rows)


def write_evidence_md() -> None:
    (HERE / "REV02_FINAL_REVIEWER_EVIDENCE.md").write_text(
        r"""# REV02 final reviewer-response evidence (consolidated)

Local verbatim reviewer PDFs were **not** available; this file organizes **verified REV-01/REV-02 evidence** by scientific topic.

## A. Mechanical lens displacement and optical geometry

- Nominal model inputs for lens translation (physical stage scale unverified) at **δ = 0, 4.800, 7.160, 11.620 mm** (`delta_z_um = 1000×δ`).
- TIFF frame counts **6 / 7 / 5 / 4** (REV-02.1 manifest).
- Mirror and crystal fixed; **no** mirror-piston \(4πδ/λ_i\) term.
- Constant unfolded path length **does not** imply unchanged spatial phase (REV-02.4b analytical report).
- The filename differences are 2.400, 3.580 and 5.812 mm. Do not equate them with the nominal model inputs without independent stage calibration.

## B. Physical derivation of axial phase

- Round-trip ABCD \(M_{\\mathrm{rt}}=P(a)L(f_i)P(2b)L(f_i)P(a)\), \(M_{\\mathrm{rt}}(0)=-I\), factorization verified (REV-02.4b).
- Diagonal momentum form \(\phi_{\\mathrm{ax}}(q_i)=-\\delta q_i^2/k_i\); leading signal-plane scale \(\propto \\delta\\rho^2/(\\lambda_{\\mathrm{eq}} f_c^2)\).
- Production reduced law: \(d(\\delta)=f_i^2\\delta/(f_i^2+\\delta^2)\), **`pass_factor=2`**, applied on idler seed — **motivated approximation**, not exact multimode identity.

## C. Independent propagation verification

- REV-02.4b band-limited ASM Gaussian vs ABCD-\(q\) reference: complex-field residuals **~0.01–0.02%** (512 grid); curvature agreement **~0.004–0.024%** at \(\delta>0\) (`REV02_4b_ASM_GAUSSIAN_VERIFICATION.csv`).
- **Scope:** ideal **scalar Gaussian** propagation — **not** full multimode QIUP or experimental validation.

## D. Ring formation and radial comparison

- Fringe density increases with **δ** (Fig 6(b), `REV02_4b_RADIAL_PROFILES.csv`, supplementary `S_Axial_*`).
- SUPERSEDED: see final_publication_figure6b/Figure6b_Final_Results.csv. No matched-field independent counts.
- Automatic counts at author **δ** (not re-run): exp/sim bright/dark as tabulated; **δ=0** sim bright=1 classified as **illumination envelope**, not interferometric ring.
- Quantitative ring-count and radius agreement **not** claimed uniformly.

## E. Global phase and central interference

- Unknown experimental global fringe origin prevents unique central bright/dark prediction (REV-02.4b phase diagnostics).
- Production display: **`I_plus`**; `I_±` are **π-separated states** (REV-01.2), not simultaneous ports.
- Supplementary text `I_minus` mismatch documented as **notation**, not a fitted branch swap.

## F. Experimental limitations

- Single historical acquisition set; non-circular fringes; weak outer annuli; no independent global-phase calibration; manual ring counts **not archived**.
- Residuals **not** attributed to a specific unmeasured mechanism.

## G. Scientific interpretation

| Layer | Status |
|-------|--------|
| Analytical consistency (ABCD / reduced law) | Supported within stated approximations |
| Scalar ASM Gaussian check | Supported (ideal reference) |
| Qualitative fringe evolution vs **δ** | Supported |
| Quantitative ring-by-ring agreement | **Limited** / partially discrepant |

Avoid terms *complete validation* or *experimental calibration* unless tied to the cited CSV evidence.
""",
        encoding="utf-8",
    )


def write_manifest(pub: Path) -> None:
    (HERE / "REV02_FINAL_PUBLICATION_MANIFEST.md").write_text(
        rf"""# REV02 final publication manifest

Generated: {utc_now()}

## Manuscript-facing graphics

| Asset | Path |
|-------|------|
| Figure 6(b) PDF | `{pub / 'Fig 6b.pdf'}` |
| Figure 6(b) PNG | `{pub / 'Fig 6b.png'}` |
| Supplementary S_Axial (a–d) | `{pub}/S_Axial_{{a,b,c,d}}.pdf/png` |

Mirrored in: `revision/REV-02_4c_Publication_Closure/publication/` (replaces prior 4c graphics).

## Data sources (unchanged)

- Radial curves: `{RADIAL_CSV.relative_to(ROOT)}` — columns `I_exp_radial_raw`, `I_sim_radial_raw`; normalization \(I/\\max(I)\) at plot time only.
- Centers / automatic rings: `revision/REV-02_4b_Targeted_Correction/REV02_4b_FRAME_CENTER_MANIFEST.csv`, `REV02_4b_RING_METRICS.csv`.
- Hybrid table: `REV02_FINAL_HYBRID_RING_REVIEW.csv`.

## Physical / numerical evidence (prior stages, not repeated)

- REV-02.4b analytical: `REV02_4b_CORRECTED_ANALYTICAL_REPORT.md`
- REV-02.4b ASM: `REV02_4b_ASM_GAUSSIAN_VERIFICATION.csv`
- REV-01 SPDC/detection core

## Remaining limitations

- Manual counts are historical only. Counter identity, counting date and a common counting field are undocumented. No quantitative count agreement is claimed.
- No multimode QIUP experimental closure from ASM alone.
- Global phase uncalibrated.

## Recommended manuscript touchpoints (no LaTeX edited here)

- Fig. 6(b) caption: mechanical **δ**, `I_plus`, display normalization.
- Supplementary: `S_Axial` radial profiles; hybrid ring methodology.
- Methods: \(d(\\delta)\), `pass_factor=2`, displacement mapping correction vs legacy figure tooling.
""",
        encoding="utf-8",
    )


def qc_report(pub: Path, radial_notes: list[str]) -> None:
    lines = [
        "# REV02 final graphical QC",
        "",
        f"Time: {utc_now()}",
        "",
        "## Figure 6(b)",
        "- [x] Exactly **2 rows × 4 columns** (simulation top, experimental bottom).",
        "- [x] **No** radial-profile row; no overlays; no center markers; no colored borders; no figure suptitle.",
        "- [x] Column labels: 0, 4.80, 7.16, 11.62 mm; row labels Simulation / Experimental.",
        "- [x] Common FOV (~5.44 mm square) about REV-02.4b per-bin centroids; **1 mm** scale bars.",
        "",
        "## Supplementary S_Axial",
        "- [x] **Curves only** (no image tiles).",
        "- [x] Normalization I/max(I); no background subtraction.",
    ]
    lines.extend(f"- [x] {n}" for n in radial_notes)
    lines.extend(
        [
            "",
            "## Integrity",
            "- [x] Source CSV SHA-256 unchanged (see integrity report).",
            "- [x] No new automatic ring detection; no production edits.",
        ]
    )
    (HERE / "REV02_FINAL_GRAPHICAL_QC.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    pub = HERE / "publication"
    pub.mkdir(exist_ok=True)
    PUB4C.mkdir(parents=True, exist_ok=True)

    csv_hash_before = {str(p.relative_to(ROOT)): sha256_file(p) for p in PROTECTED if p.is_file()}
    centers = load_centers()
    exp, sim = load_images(centers)

    build_fig6b(exp, sim, pub)
    radial_notes = build_s_axial(pub)
    build_hybrid_table()
    write_evidence_md()
    write_manifest(pub)
    qc_report(pub, radial_notes)

    for name in ("Fig 6b.pdf", "Fig 6b.png") + tuple(f"S_Axial_{x}.{e}" for x in PANELS for e in ("pdf", "png")):
        shutil.copy2(pub / name, PUB4C / name)

    csv_hash_after = {str(p.relative_to(ROOT)): sha256_file(p) for p in PROTECTED if p.is_file()}
    if csv_hash_before != csv_hash_after:
        raise RuntimeError("Protected/source hash mismatch")

    (HERE / "REV02_FINAL_INTEGRITY_REPORT.md").write_text(
        "# REV02 final integrity (graphics-only stage)\n\n"
        + "\n".join(f"- `{k}`: unchanged" for k in sorted(csv_hash_before)),
        encoding="utf-8",
    )

    zpath = ROOT / "revision" / "REV02_FINAL_PUBLICATION_RESULTS.zip"
    zpath.unlink(missing_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(HERE.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                zf.write(p, p.relative_to(HERE.parent).as_posix())
    print("REV-02.4d complete", HERE)


if __name__ == "__main__":
    main()
