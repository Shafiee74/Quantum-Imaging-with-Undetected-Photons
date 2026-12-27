#!/usr/bin/env python3
"""Public Figure 5(a) Rabbit70 forward-model reproduction.

Uses C_lab_rabbit70, delta_L_mm=0, manuscript I_minus, and the corrected
architecture-specific double-pass detector. The corrected architecture-specific double-pass intensity is reported without
rescaling. No parameter fit is applied.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from object_maps.c_lab_rabbit70_object_map import load_rabbit70_transmission_grid
from setup_params import resolve_setup_selection
from tools.c_lab_figure5_rabbit70_moments import (
    load_or_capture,
    reconstruct_iminus,
    theory_roi_cumulative_90,
    verify_reconstruction,
)
from tools.c_lab_figure5_rabbit70_public import PROFILE, write_runtime_record
from tools.c_lab_isolated_pilot import DeltaKCalibrationState
from tools.c_lab_manuscript_convention import DELTA_L_MM, THEORY_OUTPUT_PORT, THEORY_ROI_PIXELS
from tools.publication_graphics_style import apply_publication_graphics_style
from tools.z2.physics import ref_from_T

ART = ROOT / "public_outputs" / "figure5"
N = 1024
FOUR_PHASES = (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi)
HISTORICAL = {
    "no_object_min": 0.0,
    "no_object_max": 0.16441541053121836,
    "rabbit_min": 0.04849064474942273,
    "rabbit_max": 0.11543519021409672,
    "rabbit_contrast": 0.40838,
    "roi_pixels": 234498,
    "four_phase": {
        0.0: {"no_object": 0.0, "rabbit": 0.04849064474942273},
        0.5 * np.pi: {"no_object": 0.08220770526560918, "rabbit": 0.08196291748495443},
        np.pi: {"no_object": 0.16441541053121836, "rabbit": 0.11543519021409672},
        1.5 * np.pi: {"no_object": 0.08220770526560918, "rabbit": 0.08196291748495443},
    },
}


def contrast(y: np.ndarray) -> float:
    return float((np.max(y) - np.min(y)) / (np.max(y) + np.min(y)))


def run_theory_curve(n_phase: int) -> dict:
    setup = resolve_setup_selection(PROFILE)
    dk = DeltaKCalibrationState(mode="theory")
    ref_clear = ref_from_T(np.ones((N, N), dtype=np.float32))
    ref_rb = ref_from_T(load_rabbit70_transmission_grid(setup).astype(np.float32))
    cache_clear = load_or_capture("no_object", setup, ref_clear, dk, grid_n=N, delta_l_mm=DELTA_L_MM)
    cache_rb = load_or_capture("rabbit70", setup, ref_rb, dk, grid_n=N, delta_l_mm=DELTA_L_MM)
    recon_check = verify_reconstruction(cache_clear, setup, ref_clear, dk, grid_n=N, phi=float(np.pi))
    if not recon_check["allclose"]:
        raise RuntimeError(f"Moment reconstruction failed: {recon_check}")
    roi = theory_roi_cumulative_90(cache_clear["N1"], cache_clear["N2"])
    phases = np.linspace(0.0, 2.0 * np.pi, int(n_phase), endpoint=False)
    rows = []
    y_clear = []
    y_rb = []
    for phi in phases:
        clear = reconstruct_iminus(cache_clear, float(phi))
        rabbit = reconstruct_iminus(cache_rb, float(phi))
        m_clear = float(clear[roi].mean())
        m_rb = float(rabbit[roi].mean())
        y_clear.append(m_clear)
        y_rb.append(m_rb)
        rows.append(
            {
                "phi_rad": float(phi),
                "I_minus_no_object": m_clear,
                "I_minus_rabbit70": m_rb,
                "theory_roi_pixels": int(roi.sum()),
                "output_port": THEORY_OUTPUT_PORT,
                "delta_L_mm": DELTA_L_MM,
                "profile": PROFILE,
                "source": "forward_model_moment_reconstruction",
            }
        )
    y_clear_a = np.asarray(y_clear, dtype=np.float64)
    y_rb_a = np.asarray(y_rb, dtype=np.float64)
    four = []
    for phi in FOUR_PHASES:
        four.append(
            {
                "phi_rad": float(phi),
                "forward_no_object": float(reconstruct_iminus(cache_clear, float(phi))[roi].mean()),
                "forward_rabbit70": float(reconstruct_iminus(cache_rb, float(phi))[roi].mean()),
                "historical_no_object": HISTORICAL["four_phase"][phi]["no_object"],
                "historical_rabbit70": HISTORICAL["four_phase"][phi]["rabbit"],
            }
        )
    # Include the exact phase extrema even when pi is off the scan grid.
    clear_extrema = np.array([r["forward_no_object"] for r in four])
    rabbit_extrema = np.array([r["forward_rabbit70"] for r in four])
    summary = {
        "source": "forward_model",
        "historical_reference": "Figure5a_Final_Data.csv theory samples",
        "theory_roi_pixels": int(roi.sum()),
        "historical_roi_pixels": THEORY_ROI_PIXELS,
        "roi_match": int(roi.sum()) == THEORY_ROI_PIXELS,
        "no_object_min": float(np.min(clear_extrema)),
        "no_object_max": float(np.max(clear_extrema)),
        "rabbit_min": float(np.min(rabbit_extrema)),
        "rabbit_max": float(np.max(rabbit_extrema)),
        "no_object_contrast": contrast(clear_extrema),
        "rabbit_contrast": contrast(rabbit_extrema),
        "four_nominal_phases": four,
        "reconstruction_check": recon_check,
        "historical": HISTORICAL,
        "discrepancy": {
            "no_object_max": float(np.max(clear_extrema)) - HISTORICAL["no_object_max"],
            "rabbit_min": float(np.min(rabbit_extrema)) - HISTORICAL["rabbit_min"],
            "rabbit_max": float(np.max(rabbit_extrema)) - HISTORICAL["rabbit_max"],
            "rabbit_contrast": contrast(rabbit_extrema) - HISTORICAL["rabbit_contrast"],
            "roi_pixels": int(roi.sum()) - THEORY_ROI_PIXELS,
        },
    }
    summary["historical_status"] = (
        "PASS"
        if summary["roi_match"]
        and abs(summary["discrepancy"]["no_object_max"]) < 1e-6
        and abs(summary["discrepancy"]["rabbit_min"]) < 1e-6
        and abs(summary["discrepancy"]["rabbit_max"]) < 1e-6
        and abs(summary["discrepancy"]["rabbit_contrast"]) < 1e-4
        else "FAIL"
    )
    # The 181-point endpoint-free grid misses pi. Check the exact
    # quadratures separately from the sampled extrema and old half-scale data.
    data = ROOT / "reproducibility" / "figure5"
    reference = json.loads((data / "Figure5a_Rabbit70_FourPhase.json").read_text(
        encoding="utf-8"))["four_nominal_phases"]
    columns = ("phi_rad", "forward_no_object", "forward_rabbit70")
    def matrix(records, fields):
        return np.array([[float(r[key]) for key in fields] for r in records])
    delta = matrix(four, columns) - matrix(reference, columns)
    summary["four_phase_max_error"] = float(np.max(np.abs(delta)))
    ok = summary["roi_match"] and summary["four_phase_max_error"] <= 1e-8
    if n_phase == 181:
        with (data / "Figure5a_Rabbit70_Theory.csv").open(encoding="utf-8-sig") as src:
            columns = ("phi_rad", "I_minus_no_object", "I_minus_rabbit70")
            errors = matrix(rows, columns) - matrix(csv.DictReader(src), columns)
        summary["curve_max_error"] = float(np.max(np.abs(errors)))
        ok = ok and summary["curve_max_error"] <= 1e-8
    summary["status"] = "PASS" if ok else "FAIL"
    ART.mkdir(parents=True, exist_ok=True)
    csv_path = ART / "Figure5a_Rabbit70_Theory.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (ART / "Figure5a_Rabbit70_Comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    apply_publication_graphics_style()
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(phases, y_clear_a, label="no object")
    ax.plot(phases, y_rb_a, label="Rabbit70")
    ax.set_xlabel("phase (rad)")
    ax.set_ylabel("I_minus ROI mean")
    ax.legend()
    fig.savefig(ART / "Figure5a_Rabbit70_Theory.png", dpi=200)
    plt.close(fig)
    write_runtime_record(
        "generate_c_lab_figure5a_manuscript",
        {
            "theory_roi_pixels": int(roi.sum()),
            "intensity_normalization": "none",
            "reconstruction_check": recon_check,
        },
    )
    print(json.dumps({"status": summary["status"], "discrepancy": summary["discrepancy"]}, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-config-only", action="store_true")
    parser.add_argument("--theory-only", action="store_true")
    parser.add_argument("--n-phase", type=int, default=181)
    args = parser.parse_args()
    if args.record_config_only:
        write_runtime_record("generate_c_lab_figure5a_manuscript")
        return
    if args.theory_only:
        result = run_theory_curve(args.n_phase)
        if result["status"] != "PASS":
            raise SystemExit("Mismatch against REV12.6 reference")
        return
    raise SystemExit(
        "Public Figure 5(a) reproduction uses --theory-only or --record-config-only. "
        "Raw experimental EMCCD/TIFF data are not included."
    )


if __name__ == "__main__":
    main()
