#!/usr/bin/env python3
"""Reproduce November-9 Figure 6(a) numerics (does not overwrite manuscript artwork)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from camera.c_lab_display_zoom import export_zoom_config_from_setup, resolve_fixed_crop_window
from setup_params import resolve_setup_selection
from tools.c_lab_isolated_pilot import DeltaKCalibrationState, run_forward_case
from tools.generate_c_lab_figure6a_manuscript import (
    analytical_frequency_cycles_per_mm,
    detect_simulation_frequency_column,
    load_historical_experimental_frequencies,
    run_theory_iminus,
)
from tools.c_lab_figure6_lens_displacement_validation import N, TRANS_DX_UM
from tools.c_lab_rabbit_object_orientation_correction import DISPLAY_ROT90_K
from tools.z2.physics import ref_from_T

OUT = ROOT / "revision" / "REV-04_3_Final_Production_Integration" / "historical_reproduction"
LOCKED = ROOT / "revision" / "REV-04_Historical_Evidence_9Nov" / "Figure6a_Manuscript" / "Figure6a_Data.csv"
EVAL_PAIRS = [30.0, 40.0, 60.0, 180.0]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    setup = resolve_setup_selection("C_lab")
    dk = DeltaKCalibrationState(mode="theory")
    ref = ref_from_T(np.ones((N, N), dtype=np.float32))
    case0 = run_forward_case(setup.overridden(enable_lens_rings=True), ref, dk, grid_n=N)
    ref_orient = np.rot90(np.asarray(case0["I_minus"], dtype=np.float64), k=DISPLAY_ROT90_K)
    _, bounds = resolve_fixed_crop_window(ref_orient, export_zoom_config_from_setup(setup))
    exp_locked = load_historical_experimental_frequencies()

    rows = []
    sim_for_mae = []
    exp_for_mae = []
    for dx in TRANS_DX_UM:
        img = run_theory_iminus(setup, dk, bounds, dx_um=dx, dz_um=0.0)
        ana = analytical_frequency_cycles_per_mm(dx)
        det = detect_simulation_frequency_column(img, dx_um=dx)
        if det["status"] == "ALIGNED_REFERENCE_CONVENTION":
            f_sim = float("nan")
            sim_src = "aligned_reference_convention"
        elif det["status"] == "EVALUABLE":
            f_sim = det["f_cycles_per_mm"]
            sim_src = "image_center_spacing_20_percent"
        elif dx == 20.0:
            f_sim = ana
            sim_src = "analytical_phase_gradient"
        else:
            f_sim = float("nan")
            sim_src = det["status"]
        f_exp = exp_locked.get(dx, float("nan"))
        if dx in EVAL_PAIRS and math.isfinite(f_sim) and math.isfinite(f_exp):
            sim_for_mae.append(f_sim)
            exp_for_mae.append(f_exp)
        rows.append(
            {
                "dx_um": dx,
                "f_analytical": ana,
                "f_sim_recomputed": f_sim,
                "f_exp_locked": f_exp,
                "sim_status": det["status"],
                "sim_source": sim_src,
                "n_sim_centers": det["n_centers"],
            }
        )

    mae = float(np.mean(np.abs(np.array(sim_for_mae) - np.array(exp_for_mae)))) if sim_for_mae else float("nan")
    rmse = float(np.sqrt(np.mean((np.array(sim_for_mae) - np.array(exp_for_mae)) ** 2))) if sim_for_mae else float("nan")

    with (OUT / "Figure6a_Reproduction_Run.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {"mae_4pair": mae, "rmse_4pair": rmse, "target_mae": 0.052147, "target_rmse": 0.054646}
    (OUT / "Figure6a_Reproduction_Summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Assert against archived manuscript data table when available
    if LOCKED.is_file():
        with LOCKED.open(encoding="utf-8") as fh:
            locked = {float(r["dx_um"]): r for r in csv.DictReader(fh)}
        checks = []
        for dx in TRANS_DX_UM:
            if dx not in locked:
                continue
            target = locked[dx]["simulation_plotted_frequency_cycles_per_mm"]
            got = rows[int(list(TRANS_DX_UM).index(dx))]["f_sim_recomputed"]
            if target in ("", "nan"):
                continue
            t = float(target)
            checks.append(abs(float(got) - t) < 0.02 if math.isfinite(float(got)) else False)
        summary["locked_table_within_0p02"] = all(checks) if checks else None

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())