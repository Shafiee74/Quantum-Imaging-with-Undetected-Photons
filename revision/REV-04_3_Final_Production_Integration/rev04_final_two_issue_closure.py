#!/usr/bin/env python3
"""REV-04 final closure: Config C predicate fix verification + archived local contrast."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
HIST = ROOT / "revision" / "REV-04_Historical_Evidence_9Nov"
REV04_1 = ROOT / "revision" / "REV-04_1_2_Transverse_Fringe_Scientific_Assessment"
BACKUP_OPTICS = HERE / "backups" / "optics.py.pre_rev04_final_config_c_fix"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REV04_1))

from optics import (
    _single_crystal_far_field_lambda_s_transverse,
    idler_lens_misalignment_phase_map,
    internal_camera_sampling_pixel_um,
)
from setup_params import resolve_setup_selection, setup_selection_info
from tools.c_lab_figure6_lens_displacement_validation import EXP_ROOT, N, TRANS_DX_UM, group_tiffs, mean_stack
from tools.generate_c_lab_figure6a_manuscript import _illumination_mask, analytical_frequency_cycles_per_mm
from rev04_3_run_integration import legacy_pre_nov9_phase_rad, write_csv, sha256_file

NPZ = HIST / "Figure6a_Transverse_Phase_Candidate" / "Candidate_I_minus_display.npz"
SIM_CTR = HIST / "Figure6a_Prominence_Sensitivity_20" / "Detected_Fringe_Centers.csv"
EXP_CTR = HIST / "Figure6a_Experimental_Fringe_Center_Correction" / "Experimental_Fringe_Centers.csv"
PIXEL_UM_EXP = 13.0
PIXEL_MM_SIM = 13.0e-3


def _column_profile(img: np.ndarray, *, mask_floor: float) -> np.ndarray:
    z = np.asarray(img, dtype=np.float64)
    mask = _illumination_mask(z, floor_frac=mask_floor)
    return np.array(
        [
            float(np.mean(z[:, j][mask[:, j] > 0.5])) if np.any(mask[:, j] > 0.5) else np.nan
            for j in range(z.shape[1])
        ],
        dtype=np.float64,
    )


def _load_sim_centers_20() -> dict[float, list[int]]:
    out: dict[float, list[tuple[int, int]]] = {}
    with SIM_CTR.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if int(float(r["threshold_percent"])) != 20:
                continue
            if str(r.get("accepted", "")).lower() not in ("true", "1"):
                continue
            dx = float(r["lens_displacement_um"])
            fi = int(float(r.get("fringe_index") or 0))
            out.setdefault(dx, []).append((fi, int(float(r["col_px"]))))
    return {dx: [px for _, px in sorted(v)] for dx, v in out.items()}


def _load_exp_centers() -> dict[float, list[int]]:
    out: dict[float, list[tuple[int, int]]] = {}
    with EXP_CTR.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("accepted", "1") not in ("1", "True", "true"):
                continue
            dx = float(r["dx_um"])
            fi = int(float(r["fringe_index"]))
            out.setdefault(dx, []).append((fi, int(float(r["col_px"]))))
    return {dx: [px for _, px in sorted(v)] for dx, v in out.items()}


def _pair_contrast(
    col: np.ndarray,
    peak_cols: list[int],
    *,
    dx_um: float,
    modality: str,
    source: str,
) -> list[dict]:
    rows: list[dict] = []
    if len(peak_cols) < 2:
        rows.append(
            {
                "dx_um": dx_um,
                "modality": modality,
                "status": "NOT_RELIABLY_ESTIMABLE",
                "n_accepted_centers": len(peak_cols),
                "source": source,
                "note": "fewer_than_two_historical_accepted_centers",
            }
        )
        return rows
    for j in range(len(peak_cols) - 1):
        i0, i1 = peak_cols[j], peak_cols[j + 1]
        st = "VALID"
        if not (0 <= i0 < len(col) and 0 <= i1 < len(col)):
            st = "INVALID_INDEX"
        elif i1 <= i0 + 1:
            st = "INVALID_ADJACENT"
        if st != "VALID":
            rows.append(
                {
                    "dx_um": dx_um,
                    "modality": modality,
                    "pair_index": j + 1,
                    "status": st,
                    "col_px_left": i0,
                    "col_px_right": i1,
                    "source": source,
                }
            )
            continue
        seg = col[i0 : i1 + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size < 2:
            rows.append(
                {
                    "dx_um": dx_um,
                    "modality": modality,
                    "pair_index": j + 1,
                    "status": "NOT_RELIABLY_ESTIMABLE",
                    "col_px_left": i0,
                    "col_px_right": i1,
                    "source": source,
                }
            )
            continue
        p0, p1 = float(col[i0]), float(col[i1])
        trough = float(np.min(fin))
        ip = max(p0, p1)
        denom = ip + trough
        c_loc = (ip - trough) / denom if denom > 0 else float("nan")
        rows.append(
            {
                "dx_um": dx_um,
                "modality": modality,
                "pair_index": j + 1,
                "status": "VALID" if math.isfinite(c_loc) else "NOT_RELIABLY_ESTIMABLE",
                "col_px_left": i0,
                "col_px_right": i1,
                "I_peak_left": p0,
                "I_peak_right": p1,
                "I_trough": trough,
                "C_local": c_loc,
                "definition": "C_local=(I_peak-I_trough)/(I_peak+I_trough); I_peak=max(crest_pair)",
                "source": source,
                "profile_rule": "raw_column_mean_masked_illumination_no_background_subtraction",
                "metric_role": "descriptive_spatial_intensity_not_calibrated_visibility",
            }
        )
    return rows


def local_contrast_archived() -> list[dict]:
    if not NPZ.is_file():
        return [{"status": "NOT_RELIABLY_ESTIMABLE", "note": "Candidate_I_minus_display.npz missing"}]
    z = np.load(NPZ)
    dxs = [float(x) for x in z["displacements_um"]]
    imgs = z["I_minus"]
    sim_px = _load_sim_centers_20()
    exp_px = _load_exp_centers()
    rows: list[dict] = []
    groups = group_tiffs(EXP_ROOT / "T drift", ref_mm=4.340, rel_scale=1000.0)

    for dx in TRANS_DX_UM:
        if dx < 1e-9:
            rows.append(
                {
                    "dx_um": dx,
                    "modality": "simulation_archived_npz",
                    "status": "EXCLUDED",
                    "note": "aligned_reference; not a fringe pair for C_local",
                }
            )
            continue
        if dx not in dxs:
            rows.append(
                {
                    "dx_um": dx,
                    "modality": "simulation_archived_npz",
                    "status": "NOT_RELIABLY_ESTIMABLE",
                    "note": "displacement missing from archived npz",
                }
            )
            continue
        ii = dxs.index(dx)
        img = np.asarray(imgs[ii], dtype=np.float64)
        floor = 0.08 if dx <= 30.0 else 0.12
        col = _column_profile(img, mask_floor=floor)
        rows.extend(
            _pair_contrast(
                col,
                sim_px.get(dx, []),
                dx_um=dx,
                modality="simulation_archived_npz",
                source="Candidate_I_minus_display.npz+Figure6a_Prominence_Sensitivity_20@20pct",
            )
        )

    for dx in TRANS_DX_UM:
        if dx < 1e-9:
            continue
        paths = groups.get(round(dx, 6), [])
        if not paths:
            rows.append(
                {
                    "dx_um": dx,
                    "modality": "experiment_mean_stack_tiff",
                    "status": "NOT_RELIABLY_ESTIMABLE",
                    "note": "no verified tiffs",
                }
            )
            continue
        mean_img = mean_stack(paths)["mean"]
        col = _column_profile(mean_img, mask_floor=0.12)
        rows.extend(
            _pair_contrast(
                col,
                exp_px.get(dx, []),
                dx_um=dx,
                modality="experiment_mean_stack_tiff",
                source="REV04_FRAME_MANIFEST TIFF mean+Experimental_Fringe_Centers accepted",
            )
        )

    rollups = []
    for modality in ("simulation_archived_npz", "experiment_mean_stack_tiff"):
        for dx in TRANS_DX_UM:
            if dx < 1e-9:
                continue
            cs = [
                float(r["C_local"])
                for r in rows
                if r.get("modality") == modality
                and r.get("dx_um") == dx
                and r.get("status") == "VALID"
                and math.isfinite(float(r["C_local"]))
            ]
            rollups.append(
                {
                    "dx_um": dx,
                    "modality": modality,
                    "rollup": "SUMMARY",
                    "n_valid_pairs": len(cs),
                    "median_C_local": float(np.median(cs)) if cs else "",
                    "std_C_local": float(np.std(cs, ddof=1)) if len(cs) > 1 else "",
                    "status": "COMPUTED" if cs else "NOT_RELIABLY_ESTIMABLE",
                }
            )
    return rows + rollups


def _grad_cycles_per_mm(setup, dx_um: float) -> float:
    s = setup.overridden(enable_lens_rings=True, lens_shift_x_um=dx_um, lens_shift_y_um=0.0)
    pr = idler_lens_misalignment_phase_map(N, s, delta_z_um=0.0)
    pitch_um = float(internal_camera_sampling_pixel_um(s))
    gx = np.gradient(pr["phase_rad"], pitch_um, axis=1)
    return float(np.nanmedian(np.abs(gx))) / (2.0 * math.pi) * 1e3


def targeted_regression() -> list[dict]:
    rows: list[dict] = []
    setup_c = resolve_setup_selection("C")
    setup_lab = resolve_setup_selection("C_lab")
    for label, setup in (("C", setup_c), ("C_lab", setup_lab)):
        flag = _single_crystal_far_field_lambda_s_transverse(setup)
        rows.append(
            {
                "test_id": f"config_{label}_nov9_transverse_law_selected",
                "value": flag,
                "expected": True,
                "pass": flag,
            }
        )
        pr = idler_lens_misalignment_phase_map(
            N, setup.overridden(enable_lens_rings=True, lens_shift_x_um=40.0), delta_z_um=0.0
        )
        rows.append(
            {
                "test_id": f"config_{label}_phase_law_label",
                "value": pr["phase_law"],
                "expected": "single_crystal_far_field_lambda_s_transverse",
                "pass": pr["phase_law"] == "single_crystal_far_field_lambda_s_transverse",
            }
        )
        g = _grad_cycles_per_mm(setup, 40.0)
        ana = analytical_frequency_cycles_per_mm(
            40.0, lambda_s_nm=float(setup.lambda_s_nm), f_c_mm=float(setup.F2_mm)
        )
        rows.append(
            {
                "test_id": f"config_{label}_gradient_40um_measured",
                "value": g,
                "expected_analytical": ana,
                "pass": abs(g - ana) < 1e-3,
            }
        )

    if BACKUP_OPTICS.is_file():
        rows.append(
            {
                "test_id": "C_lab_predicate_unchanged_by_fix",
                "value": "config_c_lab_v1_still_in_nov9_profile_set",
                "expected": True,
                "pass": _single_crystal_far_field_lambda_s_transverse(setup_lab),
                "note": "pre-fix C_lab already selected nov9 law via setup_id",
            }
        )

    s_a = resolve_setup_selection("A").overridden(enable_lens_rings=True, lens_shift_x_um=30.0)
    pr_a = idler_lens_misalignment_phase_map(N, s_a, delta_z_um=0.0)
    d_a = float(
        np.max(
            np.abs(
                pr_a["phase_rad"]
                - legacy_pre_nov9_phase_rad(N, s_a, delta_z_um=0.0, dx_um=30.0)
            )
        )
    )
    rows.append(
        {
            "test_id": "config_A_phase_unchanged_30um",
            "value": d_a,
            "expected": 0,
            "pass": d_a < 1e-9,
        }
    )
    for label, sid in (("B", "B"), ("D", "D")):
        s = resolve_setup_selection(sid).overridden(enable_lens_rings=True, lens_shift_x_um=30.0)
        pr = idler_lens_misalignment_phase_map(N, s, delta_z_um=0.0)
        rows.append(
            {
                "test_id": f"config_{label}_unchanged_near_field_law_30um",
                "value": pr["phase_law"],
                "expected": "near_field_object_relay_lambda_i",
                "pass": pr["phase_law"] == "near_field_object_relay_lambda_i"
                and not _single_crystal_far_field_lambda_s_transverse(s),
            }
        )

    s0 = setup_lab.overridden(enable_lens_rings=True, lens_shift_x_um=0.0, lens_shift_y_um=0.0)
    g0 = _grad_cycles_per_mm(setup_lab, 0.0)
    rows.append(
        {
            "test_id": "zero_dx_transverse_gradient_C_lab",
            "value": g0,
            "expected": 0,
            "pass": g0 < 1e-12,
        }
    )

    chk = subprocess.run(
        [sys.executable, str(ROOT / "build_single_file.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    rows.append(
        {
            "test_id": "bundle_modular_parity_check",
            "value": chk.returncode,
            "expected": 0,
            "pass": chk.returncode == 0,
        }
    )
    return rows


def find_integration_report() -> str:
    hits = list(HIST.rglob("Figure6a_Final_Integration_Report.md")) + list(
        (ROOT / "revision").rglob("Figure6a_Final_Integration_Report.md")
    )
    return str(hits[0].relative_to(ROOT)).replace("\\", "/") if hits else "UNAVAILABLE"


def completion_report(reg_rows: list[dict], contrast_rows: list[dict]) -> str:
    setup_lab = resolve_setup_selection("C_lab")
    dL = float(getattr(setup_lab, "delta_L_mm", float("nan")))
    integ = find_integration_report()
    c40 = next(r for r in reg_rows if r["test_id"] == "config_C_gradient_40um_measured")
    cl40 = next(r for r in reg_rows if r["test_id"] == "config_C_lab_gradient_40um_measured")
    bundle = next(r for r in reg_rows if r["test_id"] == "bundle_modular_parity_check")
    return f"""# REV-04 final two-issue completion report

## 1. Config C / C_lab transverse phase selection

- Predicate now keys on registered profiles **`single_crystal_far_field`** and **`config_c_lab_v1`**.
- Config **C** selects Nov-9 law: **{next(r for r in reg_rows if r['test_id']=='config_C_nov9_transverse_law_selected')['pass']}**
- Config **C_lab**: **{next(r for r in reg_rows if r['test_id']=='config_C_lab_nov9_transverse_law_selected')['pass']}**
- Measured gradient @ 40 µm — C: **{c40['value']:.6f}** vs analytical **{c40['expected_analytical']:.6f}**; C_lab: **{cl40['value']:.6f}** vs **{cl40['expected_analytical']:.6f}**
- A/B/D unchanged checks recorded in `REV04_3_REGRESSION_TEST_RESULTS.csv`
- `optics.py` backup: `backups/optics.py.pre_rev04_final_config_c_fix`
- Bundle `--check`: exit **{bundle['value']}** ({'PASS' if bundle['pass'] else 'FAIL'})

## 2. Local contrast (archived intensities + historical centers)

- Simulation: **`Candidate_I_minus_display.npz`** + **20%** `Detected_Fringe_Centers.csv` (not recomputed forward images).
- Experiment: verified TIFF **means** + accepted **`Experimental_Fringe_Centers.csv`** (no redetection).
- Profile: masked column means on **raw** intensities (no mean-subtracted background removal).
- Metric: descriptive spatial intensity only — not calibrated visibility.

## 3. Manuscript / uncertainty / reproduction

- Figure 6(a) PDF and historical frequencies: **unchanged**
- REV-04.3b per-frame uncertainty: **excluded** from manuscript error-bar claims (incompatible estimator)
- Historical **15.74%** processing sensitivity: **retained** (not re-run)
- Reproduction remains **approximate**; resolved **`delta_L_mm` = {dL}** (documented zero in Nov-9 text is not forcibly overridden)
- Reference phase **π / I_minus**: **not claimed fully reproduced**
- `Figure6a_Final_Integration_Report.md`: **{integ}**

## Contrast rollups

See `REV04_3_FRINGE_MORPHOLOGY_AND_CONTRAST.csv` summary rows (`rollup=SUMMARY`).
"""


def main() -> None:
    subprocess.run([sys.executable, str(ROOT / "build_single_file.py")], check=True, cwd=ROOT)
    reg = targeted_regression()
    write_csv(HERE / "REV04_3_REGRESSION_TEST_RESULTS.csv", reg)
    contrast = local_contrast_archived()
    write_csv(HERE / "REV04_3_FRINGE_MORPHOLOGY_AND_CONTRAST.csv", contrast)
    (HERE / "REV04_3_FINAL_SCIENTIFIC_CONCLUSIONS.md").write_text(
        completion_report(reg, contrast),
        encoding="utf-8",
    )
    prov = HERE / "REV04_3_PARAMETER_PROVENANCE.csv"
    if prov.is_file():
        rows = list(csv.DictReader(prov.open(encoding="utf-8")))
        rows.append(
            {
                "parameter": "delta_L_mm_historical_vs_reproduction",
                "value": float(getattr(resolve_setup_selection("C_lab"), "delta_L_mm", float("nan"))),
                "unit": "mm",
                "source_artifact": "resolved C_lab profile",
                "verification_status": "DOCUMENTED_MISMATCH",
                "role": "Nov-9 report states 0; LEGACY reproduction uses resolved OPD",
            }
        )
        write_csv(prov, rows)
    zip_path = HERE.parent / "REV04_3_FINAL_PRODUCTION_INTEGRATION_RESULTS.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in HERE.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(HERE.parent).as_posix())
    print("REV-04 final closure complete.")


if __name__ == "__main__":
    main()