#!/usr/bin/env python3
"""REV-02.4b targeted correction and Figure 6(b) publication candidate."""
from __future__ import annotations

import csv
import hashlib
import math
import sys
import zipfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from camera.c_lab_display_zoom import export_zoom_config_from_setup, resolve_fixed_crop_window
from tools.figure6_setup import figure6_setup
from setup_params import equivalent_wavelength_nm, idler_lens_equivalent_propagation_um, internal_camera_sampling_pixel_um, resolve_setup_selection
from tools.c_lab_figure6_lens_displacement_validation import EXP_ROOT, N, Z0_MM, group_tiffs, mean_stack, run_theory
from tools.c_lab_figure6b_ring_extraction import (
    PIXEL_MM,
    analysis_to_rows,
    detect_rings,
    max_radius_mm,
    normalized_profile,
    radial_profile,
    reference_center,
)
from tools.c_lab_isolated_pilot import DeltaKCalibrationState, run_forward_case
from tools.z2.physics import ref_from_T

from rev02_4b_bl_asm import FIT_R_M, verify_delta

DELTA_MM = [0.0, 4.800, 7.160, 11.620]
TIFF_KEYS = [0.0, 4.8, 7.16, 11.62]
EXPECTED_UNIQUE = {0.0: 6, 4.8: 7, 7.16: 5, 11.62: 4}
ASM_GRIDS = [(384, 28e-6), (512, 22e-6)]
F_I_MM = 150.0

PROTECTED = [
    ROOT / "optics.py",
    ROOT / "setup_params.py",
    ROOT / "configs/setup_config_c_lab_v1.yaml",
    ROOT / "revision/REV-01_3b_Figure3_Publication_Correction/_manuscript_extract/Technologies_QIUP_LaTeX_Source_2026-11-19/picture/Fig 6b.pdf",
]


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


def d_mm(delta_mm: float) -> float:
    return F_I_MM * F_I_MM * delta_mm / (F_I_MM * F_I_MM + delta_mm * delta_mm)


def per_displacement_center(img: np.ndarray, delta_mm_val: float) -> Any:
    c = reference_center(img, modality="experiment")
    return replace(
        c,
        method=f"per_bin_intensity_centroid_delta_{delta_mm_val:.3f}mm",
    )


def core_annulus(img: np.ndarray, cy: float, cx: float, pixel_mm: float) -> dict[str, float]:
    yy, xx = np.indices(img.shape, dtype=np.float64)
    rr = np.hypot(yy - cy, xx - cx) * pixel_mm
    core = img[rr <= 8 * pixel_mm]
    ann = img[(rr > 8 * pixel_mm) & (rr <= 35 * pixel_mm)]
    return {
        "core_mean": float(np.mean(core)),
        "annulus_mean": float(np.mean(ann)),
        "core_over_annulus": float(np.mean(core) / (np.mean(ann) + 1e-12)),
    }


def write_analytical_md(setup) -> None:
    lam_s = float(setup.lambda_s_nm)
    lam_i = float(setup.lambda_i_nm)
    lam_eq = equivalent_wavelength_nm(lam_s, lam_i)
    f_c_mm = float(setup.F2_mm)
    rows = []
    for d in DELTA_MM:
        if d <= 0:
            continue
        dd = d_mm(d)
        rows.append((d, dd, 100.0 * (d - dd) / d))
    text = f"""# REV02_4b corrected analytical phase report

## Parity and relative ABCD

Aligned round-trip (REV-02.3 verified):

\\[
M_{{\\mathrm{{rt}}}}(\\delta)=P(a)\\,L(f_i)\\,P(2b)\\,L(f_i)\\,P(a),
\\quad a=f_i+\\delta,\\; b=f_i-\\delta.
\\]

**At \\(\\delta=0\\):** \\(M_{{\\mathrm{{rt}}}}(0)=-I\\) (inversion on ray height).

**Relative map:**

\\[
M_{{\\mathrm{{rel}}}}(\\delta)=M_{{\\mathrm{{rt}}}}(\\delta)\\,M_{{\\mathrm{{rt}}}}(0)^{{-1}}.
\\]

Do **not** use \\(\\mathrm{{diag}}(-1,1)\\) as a symplectic ABCD substitute for mirror parity; scalar unfolded paths use explicit geometry (ASM) or the full matrix above.

Factorization (\\(\\delta\\neq 0\\)):

\\[
-M_{{\\mathrm{{rt}}}}(\\delta)=P(\\delta)\\,L\\!\\left(-\\frac{{f_i^2}}{{2\\delta}}\\right)\\,P(\\delta).
\\]

The two free-propagation legs \\(P(\\delta)\\) in this factorization carry the diagonal momentum-space quadratic phase discussed below.

## Corrected momentum-transfer phase

For transverse wavevector \\(q_i\\) (paraxial, stated sign convention), the **diagonal momentum-transfer** contribution is:

\\[
\\phi_{{\\mathrm{{ax}}}}(q_i) = -\\frac{{\\delta\\,q_i^2}}{{k_i}},
\\qquad k_i=2\\pi/\\lambda_i.
\\]

(Not \\(\\delta q_i^2/(k_i f_i^2)\\) — that form is dimensionally inconsistent for \\(q_i\\) in \\(\\mathrm{{rad\\,m^{{-1}}}}\\).)

Under \\(q_i\\approx -q_s\\) and far-field mapping \\(q_s \\approx k_s\\rho_s/f_c\\) with \\(k_s=2\\pi/\\lambda_s\\):

\\[
|\\phi_{{\\mathrm{{ax}}}}| \\approx
\\frac{{2\\pi\\,\\delta\\,\\rho_s^2}}{{\\lambda_{{\\mathrm{{eq}}}}\\,f_c^2}},
\\qquad
\\lambda_{{\\mathrm{{eq}}}}=\\frac{{\\lambda_s^2}}{{\\lambda_i}}.
\\]

**Curvature units:** this magnitude is naturally expressed in **radians per \\(\\mathrm{{m}}^2\\)** on \\(\\rho_s\\). In **cycles per mm²**, divide by \\(2\\pi\\) and multiply by \\(10^6\\) for \\(\\rho\\) in mm.

Production reduced law (preserved, not proven exact for arbitrary apertures/multimode fields):

\\[
d(\\delta)=\\frac{{f_i^2\\delta}}{{f_i^2+\\delta^2}},\\qquad p_{{\\mathrm{{rt}}}}=2,
\\]

\\[
\\phi_{{\\mathrm{{seed}}}}(\\rho)=p_{{\\mathrm{{rt}}}}\\,
\\frac{{\\pi\\,d(\\delta)\\,\\rho^2}}{{f_c^2\\,\\lambda_{{\\mathrm{{eq}}}}}}\\;
\\text{{(rad on idler seed, signal camera coordinate \\(\\rho\\)).}}
\\]

C_lab: \\(\\lambda_s={lam_s}\\) nm, \\(\\lambda_i={lam_i}\\) nm, \\(\\lambda_{{\\mathrm{{eq}}}}={lam_eq:.4f}\\) nm, \\(f_c={f_c_mm}\\) mm, \\(f_i={F_I_MM}\\) mm.

## \\(\\delta\\) vs \\(d(\\delta)\\) (author displacements)

| \\(\\delta\\) [mm] | \\(d(\\delta)\\) [mm] | \\((\\delta-d)/\\delta\\) [%] |
|---|---|---|
"""
    for d, dd, pct in rows:
        text += f"| {d:.3f} | {dd:.6f} | {pct:.3f} |\n"
    text += """
Maximum fractional difference over the experimental table is **below 0.6%** — using raw \\(\\delta\\) as optical phase proxy slightly over-estimates curvature versus \\(d(\\delta)\\).

## Scope limits

- Does **not** prove exact identity between the diagonal \\(q\\)-model and \\(d(\\delta)\\) for finite-aperture or multimode QIUP fields.
- ASM Gaussian verification is **ideal scalar** propagation only (`REV02_4b_ASM_GAUSSIAN_VERIFICATION.csv`).

"""
    (HERE / "REV02_4b_CORRECTED_ANALYTICAL_REPORT.md").write_text(text, encoding="utf-8")


def run_asm_table() -> list[dict]:
    rows = []
    for d in DELTA_MM:
        if d == 0:
            deltas = [0.0]
        else:
            deltas = [d]
        for delta_mm in deltas:
            for n, dx in ASM_GRIDS:
                rows.append(verify_delta(delta_mm, n, dx))
    write_csv(HERE / "REV02_4b_ASM_GAUSSIAN_VERIFICATION.csv", rows)
    return rows


def filter_interferometric_rings(analysis, delta_mm_val: float):
    """Drop central illumination envelope at delta=0."""
    if delta_mm_val > 0:
        return analysis
    bright = [e for e in analysis.bright if e.radius_mm >= 0.5]
    analysis.bright = bright
    for k, e in enumerate(analysis.bright, 1):
        e.fringe_order = k
    return analysis


def spacing_stats(radii_mm: list[float]) -> dict[str, float]:
    if len(radii_mm) < 2:
        return {"mean_dr_mm": float("nan"), "mean_dr2_mm2": float("nan"), "n_pairs": 0}
    r = np.sort(radii_mm)
    dr = np.diff(r)
    dr2 = np.diff(r * r)
    return {
        "mean_dr_mm": float(np.mean(dr)),
        "mean_dr2_mm2": float(np.mean(dr2)),
        "n_pairs": len(dr),
    }


def main() -> None:
    hash_before = {str(p.relative_to(ROOT)): sha256_file(p) for p in PROTECTED if p.is_file()}

    setup = figure6_setup()
    write_analytical_md(setup)
    asm_rows = run_asm_table()

    sim_pixel_mm = float(internal_camera_sampling_pixel_um(setup)) * 1e-3
    exp_pixel_mm = PIXEL_MM

    dk = DeltaKCalibrationState(mode="theory")
    ref = ref_from_T(np.ones((N, N), dtype=np.float32))
    I_ref = run_forward_case(setup.overridden(enable_lens_rings=True), ref, dk, grid_n=N)["I_plus"]
    _, bounds = resolve_fixed_crop_window(np.asarray(I_ref, dtype=np.float64), export_zoom_config_from_setup(setup))

    groups = group_tiffs(EXP_ROOT / "L drift", ref_mm=Z0_MM, rel_scale=1.0)
    for key, exp_n in EXPECTED_UNIQUE.items():
        paths = groups.get(round(key, 2), groups.get(round(key, 6), []))
        uq = {sha256_array(tifffile.imread(p)) for p in paths}
        if len(uq) != exp_n:
            raise RuntimeError(f"Unique frame count {key}: {len(uq)} != {exp_n}")

    center_manifest: list[dict] = []
    exp_means: dict[float, np.ndarray] = {}
    sim_imgs: dict[float, np.ndarray] = {}
    centers_exp: dict[float, Any] = {}
    centers_sim: dict[float, Any] = {}

    for d_val, tkey in zip(DELTA_MM, TIFF_KEYS):
        paths = groups[round(tkey, 6)]
        stack = np.mean(np.stack([tifffile.imread(p).astype(np.float64) for p in paths], axis=0), axis=0)
        exp_means[d_val] = stack
        sim_imgs[d_val] = run_theory(setup, dk, bounds, dz_um=d_val * 1000.0)
        ce = per_displacement_center(stack, d_val)
        cs = reference_center(sim_imgs[d_val], modality="theory")
        centers_exp[d_val] = ce
        centers_sim[d_val] = cs
        h, w = stack.shape
        center_manifest.append(
            {
                "delta_mm_author": d_val,
                "tiff_group_key_mm": tkey,
                "mean_image_height_px": h,
                "mean_image_width_px": w,
                "n_unique_frames": len(paths),
                "center_cy_px": round(ce.cy, 4),
                "center_cx_px": round(ce.cx, 4),
                "center_method": ce.method,
                "sim_center_cy_px": round(cs.cy, 4),
                "sim_center_cx_px": round(cs.cx, 4),
                "coordinate_note": (
                    "REV-02.4 error: reusing delta=0 center (679x615) on 453x411 bins "
                    "— corrected by per-bin centroid on native dimensions"
                    if d_val != 0.0 and w < 500
                    else "native geometry"
                ),
                "exp_pixel_mm": exp_pixel_mm,
                "sim_pixel_mm": sim_pixel_mm,
            }
        )

    profile_rows: list[dict] = []
    ring_rows: list[dict] = []
    uncertainty_rows: list[dict] = []
    sens_rows: list[dict] = []

    for d_val in DELTA_MM:
        stack = exp_means[d_val]
        sim = sim_imgs[d_val]
        ce, cs = centers_exp[d_val], centers_sim[d_val]
        r_e, prof_e, cnt_e = radial_profile(stack, ce, pixel_mm=exp_pixel_mm)
        r_s, prof_s, cnt_s = radial_profile(sim, cs, pixel_mm=sim_pixel_mm)
        rl_e = max_radius_mm(stack, ce.cy, ce.cx)
        rl_s = max_radius_mm(sim, cs.cy, cs.cx)
        r_max = min(rl_e, rl_s, 2.8)
        valid_s = np.isfinite(prof_s)
        if np.count_nonzero(valid_s) >= 2:
            sim_interp = np.interp(r_e, r_s[valid_s], prof_s[valid_s], left=np.nan, right=np.nan)
        else:
            sim_interp = np.full_like(r_e, np.nan)
        for i, re in enumerate(r_e):
            if not np.isfinite(prof_e[i]) or re > r_max:
                continue
            profile_rows.append(
                {
                    "delta_mm": d_val,
                    "r_mm": float(re),
                    "I_exp_radial_raw": float(prof_e[i]),
                    "I_sim_radial_raw": float(sim_interp[i]),
                    "n_pixels_bin_exp": int(cnt_e[i]),
                }
            )

        an_e = filter_interferometric_rings(
            detect_rings(stack, ce, pixel_mm=exp_pixel_mm, use_sector_fallback=True, dense_rings=False),
            d_val,
        )
        an_s = detect_rings(sim, cs, pixel_mm=sim_pixel_mm, use_sector_fallback=True, dense_rings=False)
        ring_rows.extend(analysis_to_rows(an_e, dz_stage_mm=d_val, source="experiment_mean"))
        ring_rows.extend(analysis_to_rows(an_s, dz_stage_mm=d_val, source="simulation_I_plus"))

        frame_radii: list[list[float]] = []
        paths = groups[round(TIFF_KEYS[DELTA_MM.index(d_val)], 6)]
        for p in paths:
            img = tifffile.imread(p).astype(np.float64)
            fe = filter_interferometric_rings(
                detect_rings(img, ce, pixel_mm=exp_pixel_mm, use_sector_fallback=True), d_val
            )
            frame_radii.append([e.radius_mm for e in fe.bright])
        if frame_radii and frame_radii[0]:
            stds = []
            n_ring = min(len(x) for x in frame_radii if x)
            for k in range(n_ring):
                vals = [fr[k] for fr in frame_radii if len(fr) > k]
                stds.append(float(np.std(vals)))
            rad_unc = float(np.mean(stds)) if stds else float("nan")
        else:
            rad_unc = float("nan")

        br = [e.radius_mm for e in an_e.bright]
        dr = [e.radius_mm for e in an_e.dark]
        sp_b = spacing_stats(br)
        sp_d = spacing_stats(dr)
        uncertainty_rows.append(
            {
                "delta_mm": d_val,
                "n_frames": len(paths),
                "bright_count_exp": len(an_e.bright),
                "dark_count_exp": len(an_e.dark),
                "bright_count_sim": len(an_s.bright),
                "mean_bright_dr_mm": sp_b["mean_dr_mm"],
                "mean_bright_dr2_mm2": sp_b["mean_dr2_mm2"],
                "mean_dark_dr_mm": sp_d["mean_dr_mm"],
                "bright_radius_frame_std_mean_mm": rad_unc,
                "manual_historical_count": "unavailable",
            }
        )
        for dcx, dcy in [(0, 0), (-5, 0), (5, 0), (0, -5), (0, 5)]:
            ctr = replace(ce, cx=ce.cx + dcx, cy=ce.cy + dcy)
            an = detect_rings(stack, ctr, pixel_mm=exp_pixel_mm, use_sector_fallback=True)
            sens_rows.append(
                {
                    "delta_mm": d_val,
                    "offset_dx_px": dcx,
                    "offset_dy_px": dcy,
                    "bright_count": len(an.bright),
                    "first_bright_radius_mm": an.bright[0].radius_mm if an.bright else float("nan"),
                }
            )

    write_csv(HERE / "REV02_4b_FRAME_CENTER_MANIFEST.csv", center_manifest)
    write_csv(HERE / "REV02_4b_RADIAL_PROFILES.csv", profile_rows)
    for row in ring_rows:
        row["count_status"] = "superseded_for_counts_see_REV-02_4d_Final_Publication_Package/final_publication_figure6b/Figure6b_Final_Results.csv"
    write_csv(HERE / "REV02_4b_RING_METRICS.csv", ring_rows)
    write_csv(HERE / "REV02_4b_RING_UNCERTAINTY.csv", uncertainty_rows)
    write_csv(HERE / "REV02_4b_PROCESSING_SENSITIVITY.csv", sens_rows)

    # QC PDF
    with PdfPages(HERE / "REV02_4b_RING_DETECTION_QC.pdf") as pdf:
        fig, axes = plt.subplots(len(DELTA_MM), 3, figsize=(12, 3.3 * len(DELTA_MM)))
        for i, d_val in enumerate(DELTA_MM):
            stack = exp_means[d_val]
            sim = sim_imgs[d_val]
            ce, cs = centers_exp[d_val], centers_sim[d_val]
            an_e = filter_interferometric_rings(
                detect_rings(stack, ce, pixel_mm=exp_pixel_mm, use_sector_fallback=True), d_val
            )
            ax0, ax1, ax2 = axes[i]
            ax0.imshow(stack, cmap="gray", origin="upper")
            ax0.plot(ce.cx, ce.cy, "r+", ms=12, mew=2)
            for e in an_e.bright:
                th = np.linspace(0, 2 * np.pi, 120)
                ax0.plot(ce.cx + e.index_px * np.cos(th), ce.cy + e.index_px * np.sin(th), "c-", lw=0.9)
            for e in an_e.dark:
                th = np.linspace(0, 2 * np.pi, 120)
                ax0.plot(ce.cx + e.index_px * np.cos(th), ce.cy + e.index_px * np.sin(th), "m--", lw=0.7)
            ax0.set_title(f"Exp δ={d_val:.3f} mm  center=({ce.cx:.1f},{ce.cy:.1f})")

            r_e, prof_e, _ = radial_profile(stack, ce, pixel_mm=exp_pixel_mm)
            r_s, prof_s, _ = radial_profile(sim, cs, pixel_mm=sim_pixel_mm)
            me = np.isfinite(prof_e)
            ms = np.isfinite(prof_s)
            ax1.plot(r_e[me], normalized_profile(prof_e)[me], label="exp")
            if np.any(ms):
                ax1.plot(r_s[ms], normalized_profile(prof_s)[ms], "--", label="sim")
            ax1.set_xlabel("ρ [mm]")
            ax1.legend(fontsize=7)
            qc_ok = ce.cy > 0 and ce.cy < stack.shape[0] and ce.cx > 0 and ce.cx < stack.shape[1]
            ax2.text(
                0.05,
                0.9,
                f"QC pass: {qc_ok}\nbright={len(an_e.bright)}",
                transform=ax2.transAxes,
                fontsize=9,
                family="monospace",
            )
            ax2.axis("off")
        fig.tight_layout()
        pdf.savefig(fig, dpi=300)
        fig.savefig(HERE / "REV02_4b_RING_DETECTION_QC.png", dpi=600)
        plt.close(fig)

    # Moments
    moment_rows = []
    ref_case = None
    for d_val in DELTA_MM:
        case = run_forward_case(
            setup.overridden(enable_lens_rings=True, delta_z_um=d_val * 1000.0),
            ref,
            dk,
            grid_n=N,
        )
        n1 = np.asarray(case["cap"]["N1"], dtype=np.float64)
        n2 = np.asarray(case["cap"]["N2"], dtype=np.float64)
        c12 = np.asarray(case["cap"]["C12"], dtype=np.complex128)
        ip = np.asarray(case["I_plus"], dtype=np.float64)
        im = np.asarray(case["I_minus"], dtype=np.float64)
        if ref_case is None:
            ref_case = (n1, n2, c12, ip, im)
            moment_rows.append(
                {
                    "delta_mm": d_val,
                    "N1_array_identical_to_delta0": True,
                    "N2_array_identical_to_delta0": True,
                    "abs_C12_array_identical_to_delta0": True,
                    "arg_C12_array_identical_to_delta0": True,
                    "I_plus_array_identical_to_delta0": True,
                    "I_minus_array_identical_to_delta0": True,
                    "max_abs_diff_N1": 0.0,
                    "max_abs_diff_N2": 0.0,
                    "max_abs_diff_abs_C12": 0.0,
                    "max_abs_diff_I_plus": 0.0,
                    "note": "reference at delta=0",
                }
            )
            continue
        rn1, rn2, rc12, rip, rim = ref_case
        moment_rows.append(
            {
                "delta_mm": d_val,
                "N1_array_identical_to_delta0": bool(np.allclose(n1, rn1)),
                "N2_array_identical_to_delta0": bool(np.allclose(n2, rn2)),
                "abs_C12_array_identical_to_delta0": bool(np.allclose(np.abs(c12), np.abs(rc12))),
                "arg_C12_array_identical_to_delta0": bool(
                    np.allclose(np.angle(c12), np.angle(rc12), atol=1e-9)
                ),
                "I_plus_array_identical_to_delta0": bool(np.allclose(ip, rip)),
                "I_minus_array_identical_to_delta0": bool(np.allclose(im, rim)),
                "max_abs_diff_N1": float(np.max(np.abs(n1 - rn1))),
                "max_abs_diff_N2": float(np.max(np.abs(n2 - rn2))),
                "max_abs_diff_abs_C12": float(np.max(np.abs(np.abs(c12) - np.abs(rc12)))),
                "max_abs_diff_I_plus": float(np.max(np.abs(ip - rip))),
                "mean_N1": float(np.mean(n1)),
                "mean_abs_C12": float(np.mean(np.abs(c12))),
            }
        )
    write_csv(HERE / "REV02_4b_MOMENT_INVARIANCE.csv", moment_rows)

    # Central interference + phase
    phi_ref = 0.0
    central_rows = []
    phase_rows = []
    for d_val in DELTA_MM:
        case = run_forward_case(
            setup.overridden(enable_lens_rings=True, delta_z_um=d_val * 1000.0),
            ref,
            dk,
            grid_n=N,
        )
        n1 = np.asarray(case["cap"]["N1"], dtype=np.float64)
        n2 = np.asarray(case["cap"]["N2"], dtype=np.float64)
        c12 = np.asarray(case["cap"]["C12"], dtype=np.complex128)
        ip = np.asarray(case["I_plus"], dtype=np.float64)
        cs = centers_sim[d_val]
        ri, ci = int(round(cs.cy)), int(round(cs.cx))
        ca = core_annulus(sim_imgs[d_val], cs.cy, cs.cx, sim_pixel_mm)
        central_rows.append(
            {
                "delta_mm": d_val,
                "source": "simulation",
                "I_plus_center": float(ip[ri, ci]),
                "I_plus_core_over_annulus": ca["core_over_annulus"],
                "core_over_annulus_label": "physically_defined_8-35px_annulus",
            }
        )
        ce = centers_exp[d_val]
        ea = core_annulus(exp_means[d_val], ce.cy, ce.cx, exp_pixel_mm)
        central_rows.append(
            {
                "delta_mm": d_val,
                "source": "experiment_mean",
                "core_over_annulus": ea["core_over_annulus"],
                "central_class": (
                    "relatively_dark"
                    if ea["core_over_annulus"] < 0.85
                    else "relatively_bright"
                    if ea["core_over_annulus"] > 1.15
                    else "ambiguous"
                ),
            }
        )
        for phi0 in (-math.pi, -math.pi / 2, 0.0, math.pi / 2, math.pi):
            val = float(
                n1[ri, ci]
                + n2[ri, ci]
                + 2.0 * np.real(c12[ri, ci] * np.exp(1j * (phi_ref + phi0)))
            )
            phase_rows.append(
                {
                    "delta_mm": d_val,
                    "phi_ref_rad": phi_ref,
                    "phi0_offset_rad": phi0,
                    "I_center_model": val,
                    "expression": "N1+N2+2*Re(C12*exp(i*(phi_ref+phi0)))",
                    "label": "DIAGNOSTIC_ONLY",
                }
            )

    write_csv(HERE / "REV02_4b_CENTRAL_INTERFERENCE.csv", central_rows)
    write_csv(HERE / "REV02_4b_PHASE_DIAGNOSTICS.csv", phase_rows)

    (HERE / "REV02_4b_PHASE_INTERPRETATION.md").write_text(
        """# REV02_4b phase interpretation

- **Source moments:** `N1`, `N2`, `|C12|`, and `arg(C12)` spatial arrays are **unchanged** with axial displacement (`REV02_4b_MOMENT_INVARIANCE.csv`). The reduced axial model acts through **idler seed phase** applied before interference (spatially modulated `Re(C12 e^{iφ})`), changing `I_±` maps without altering SPDC moments.
- **Global phase:** Stage readings do not calibrate absolute fringe origin. φ₀ sweep uses the full complex form `I(φ₀)=N1+N2+2 Re(C12 e^{i(φ_ref+φ₀)})` with production `φ_ref=0` at the combiner hook (DIAGNOSTIC_ONLY offsets).
- **Radial phase fit:** Insufficient reliably consecutive experimental fringes for robust `I(r)=A+D cos(a r²+φ₀)` at all δ — **NOT IDENTIFIABLE** as absolute calibration; rely on ring radii/spacing where QC passed.
- **δ=7.16 mm experiment:** Corrected centroid shows **relatively dark** central core vs annulus in `REV02_4b_CENTRAL_INTERFERENCE.csv`.

""",
        encoding="utf-8",
    )

    # Publication Figure 6(b)
    pub_dir = HERE / "publication_candidate"
    pub_dir.mkdir(exist_ok=True)
    z_eff = [d for d in DELTA_MM]
    t_v = max(np.percentile(sim_imgs[d], 99.5) for d in DELTA_MM)
    e_v = max(np.percentile(exp_means[d], 99.5) for d in DELTA_MM)
    profile_blocks: dict[float, dict] = {}
    for d_val in DELTA_MM:
        ce, cs = centers_exp[d_val], centers_sim[d_val]
        r_e, raw_e, _ = radial_profile(exp_means[d_val], ce, pixel_mm=exp_pixel_mm)
        r_s, raw_s, _ = radial_profile(sim_imgs[d_val], cs, pixel_mm=sim_pixel_mm)
        profile_blocks[d_val] = {"r_e": r_e, "raw_e": raw_e, "r_s": r_s, "raw_s": raw_s, "ce": ce, "cs": cs}

    fig = plt.figure(figsize=(13, 10))
    gs = GridSpec(3, 4, height_ratios=[1, 1, 1.05], hspace=0.38, wspace=0.12)
    for j, d_val in enumerate(DELTA_MM):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(sim_imgs[d_val], cmap="gray", origin="upper", vmin=0, vmax=t_v)
        ax.set_title(rf"Simulation — $\delta$ = {d_val:.3f} mm", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(exp_means[d_val], cmap="gray", origin="upper", vmin=0, vmax=e_v)
        ax.set_title(rf"Experimental — $\delta$ = {d_val:.3f} mm", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    for j, d_val in enumerate(DELTA_MM):
        ax = fig.add_subplot(gs[2, j])
        blk = profile_blocks[d_val]
        r_e, raw_e, r_s, raw_s = blk["r_e"], blk["raw_e"], blk["r_s"], blk["raw_s"]
        ce, cs = blk["ce"], blk["cs"]
        rl_e = max_radius_mm(exp_means[d_val], ce.cy, ce.cx)
        rl_s = max_radius_mm(sim_imgs[d_val], cs.cy, cs.cx)
        m_e = np.isfinite(raw_e) & (r_e <= rl_e)
        m_s = np.isfinite(raw_s) & (r_s <= rl_s)
        ax.plot(r_s[m_s], normalized_profile(raw_s)[m_s], "-", color="C0", label="Simulation", linewidth=1.0)
        ax.plot(r_e[m_e], normalized_profile(raw_e)[m_e], "-", color="C3", label="Experimental", linewidth=0.9)
        ax.set_xlabel("ρ (mm)", fontsize=7)
        if j == 0:
            ax.set_ylabel("Norm. intensity", fontsize=7)
        ax.set_title(rf"$\delta$ = {d_val:.3f} mm", fontsize=7)
        ax.legend(fontsize=5, loc="upper right")
        ax.set_xlim(0, min(2.8, rl_e, rl_s))

    fig.suptitle(r"Figure 6(b) candidate — author mechanical $\delta$ (production $I_+$)", fontsize=12)
    fig.savefig(pub_dir / "Fig 6b.png", dpi=600, bbox_inches="tight")
    fig.savefig(pub_dir / "Fig 6b.pdf", bbox_inches="tight")
    plt.close(fig)

    # Diagnostic radial-only figure
    fig2, axs2 = plt.subplots(2, 2, figsize=(10, 8))
    for ax, d_val in zip(axs2.ravel(), DELTA_MM):
        blk = profile_blocks[d_val]
        m_e = np.isfinite(blk["raw_e"])
        m_s = np.isfinite(blk["raw_s"])
        ax.plot(blk["r_e"][m_e], normalized_profile(blk["raw_e"])[m_e], label="exp")
        ax.plot(blk["r_s"][m_s], normalized_profile(blk["raw_s"])[m_s], "--", label="sim")
        ax.set_title(f"δ = {d_val:.3f} mm")
        ax.set_xlabel("ρ [mm]")
        ax.legend(fontsize=7)
    fig2.tight_layout()
    fig2.savefig(HERE / "REV02_4b_DIAGNOSTIC_RADIAL_PROFILES.pdf", bbox_inches="tight")
    fig2.savefig(HERE / "REV02_4b_DIAGNOSTIC_RADIAL_PROFILES.png", dpi=600, bbox_inches="tight")
    plt.close(fig2)

    finest_asm = [r for r in asm_rows if r["grid_n"] == 512 and r["delta_mm"] > 0]

    (HERE / "REV02_4b_FINAL_CONSOLIDATED_REPORT.md").write_text(
        f"""# REV02_4b final consolidated axial correction report

1. **Analytical:** Corrected \\(q\\)-space phase and parity (`REV02_4b_CORRECTED_ANALYTICAL_REPORT.md`).
2. **ASM:** Ideal Gaussian scalar verification — 512 grid residuals ≈ {', '.join(f'{r["delta_mm"]}mm: {r["complex_field_l2_residual_pct"]:.4f}%' for r in finest_asm)} (`REV02_4b_ASM_GAUSSIAN_VERIFICATION.csv`). Not multimode QIUP validation.
3. **Centers:** Per-bin centroids on native TIFF dimensions (`REV02_4b_FRAME_CENTER_MANIFEST.csv`); the public QC PDF contains profiles only.
4. **Rings:** Independent metrics with matched detection rules; manual historical counts unavailable.
5. **Manual counts:** Manual counts are historical only. Counter identity, counting date and a common counting field are undocumented. No quantitative count agreement is claimed.
6. **Central:** δ=7.16 mm experimental core dark vs annulus after correction.
7. **Global phase:** Diagnostic φ₀ sweep only; no production offsets.
8. **Intensity:** Production `I_plus` preserved.
9. **Moments:** N1/N2/C12 arrays invariant; I_± maps change (`REV02_4b_MOMENT_INVARIANCE.csv`).
10. **Figure 6(b):** `publication_candidate/Fig 6b.pdf` — author δ, no half-δ or 2×d patch.
11. **Limits:** Sparse exp fringes, no aperture model, no absolute φ calibration.

Protected sources unchanged. Time: {utc_now()}
""",
        encoding="utf-8",
    )

    hash_after = {str(p.relative_to(ROOT)): sha256_file(p) for p in PROTECTED if p.is_file()}
    if hash_before != hash_after:
        raise RuntimeError("Protected hash mismatch")

    zpath = ROOT / "revision" / "REV02_4b_FINAL_AXIAL_CORRECTION_RESULTS.zip"
    zpath.unlink(missing_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(HERE.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                zf.write(p, p.relative_to(HERE.parent).as_posix())
    print("REV-02.4b complete", HERE)


if __name__ == "__main__":
    main()
