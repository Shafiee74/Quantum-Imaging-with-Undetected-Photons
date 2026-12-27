"""Recompute the four axial simulation crops without opening camera files."""
import csv
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camera.c_lab_display_zoom import export_zoom_config_from_setup, resolve_fixed_crop_window
from setup_params import resolve_setup_selection
from tools.c_lab_figure6_lens_displacement_validation import AXIAL_DZ_MM, N, run_theory
from tools.c_lab_isolated_pilot import DeltaKCalibrationState, run_forward_case
from tools.z2.physics import ref_from_T

EXPECTED_DZ_MM = (0.0, 4.800, 7.160, 11.620)
EXPECTED_EXP_COUNTS = {4.8: 3, 7.16: 4, 11.62: 6}
EXPECTED_SIM_COUNTS = {4.8: 2, 7.16: 4, 11.62: 6}


def main():
    publication = ROOT / "revision/REV-02_4d_Final_Publication_Package"
    output = ROOT / "public_outputs/axial"
    output.mkdir(parents=True, exist_ok=True)
    setup = resolve_setup_selection("C_lab")
    print(
        "resolved",
        "profile C_lab",
        "L_mm", float(setup.crystal_length_mm),
        "Ms", float(setup.far_field_signal_relay_magnification),
        "Mi", float(setup.far_field_idler_relay_magnification),
        "delta_L_mm_yaml", float(setup.delta_L_mm),
        "port_yaml", setup.detector_output_port,
        "figure6b_port", "I_plus",
        "figure6b_delta_L_mm", 0.0,
        "unity_relay_override", False,
        "pass_factor", 2,
        "mechanical_dz_mm", list(AXIAL_DZ_MM),
    )
    if tuple(AXIAL_DZ_MM) != EXPECTED_DZ_MM:
        raise RuntimeError(f"Figure 6(b) mechanical displacements {AXIAL_DZ_MM} != {EXPECTED_DZ_MM}")
    dk = DeltaKCalibrationState(mode="theory")
    ref = ref_from_T(np.ones((N, N), dtype=np.float32))
    image = run_forward_case(
        setup.overridden(enable_lens_rings=True, delta_L_mm=0.0),
        ref,
        dk,
        grid_n=N,
    )["I_plus"]
    _, bounds = resolve_fixed_crop_window(np.asarray(image, dtype=np.float64), export_zoom_config_from_setup(setup))
    print("resolved_crop", bounds)
    with (publication / "REV02_4d_CROP_BOUNDARIES.csv").open() as f:
        crops = {float(r["delta_mm"]): r for r in csv.DictReader(f) if r["modality"] == "simulation"}
    with (publication / "final_publication_figure6b/Figure6b_Final_Results.csv").open() as f:
        results = {float(r["delta_z_mm"]): r for r in csv.DictReader(f)}
    passed = True
    for dz, exp_count in EXPECTED_EXP_COUNTS.items():
        row = results[dz]
        if int(row["exp_manual_bright_count"]) != exp_count:
            print("FAIL experimental bright-ring count", dz, row["exp_manual_bright_count"], "expected", exp_count)
            passed = False
        if int(row["sim_auto_bright_count"]) != EXPECTED_SIM_COUNTS[dz]:
            print("FAIL simulation bright-ring count", dz, row["sim_auto_bright_count"], "expected", EXPECTED_SIM_COUNTS[dz])
            passed = False
        if float(row["delta_L_mm_figure6b"]) != 0.0:
            print("FAIL stored delta_L_mm", dz, row["delta_L_mm_figure6b"])
            passed = False
    for dz in AXIAL_DZ_MM:
        frame = run_theory(setup, dk, bounds, dz_um=dz * 1000)
        row = crops[dz]
        y, yy, x, xx = (int(row[k]) for k in ("y0_px", "y1_px_exclusive", "x0_px", "x1_px_exclusive"))
        result = frame[y:yy, x:xx]
        name = "array_sim_H1_dL0_dz" + f"{dz:.3f}".replace(".", "p") + ".npy"
        np.save(output / name, result)
        target = np.load(publication / "final_publication_figure6b/sim_intensity_arrays_dL0" / name)
        ok = result.shape == target.shape and np.allclose(result, target, atol=1e-8, rtol=1e-6)
        print(dz, "mm", "PASS" if ok else "FAIL", "max abs error", np.max(np.abs(result - target)), "shape", result.shape)
        passed &= ok
    print("Figure 6(b)", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
