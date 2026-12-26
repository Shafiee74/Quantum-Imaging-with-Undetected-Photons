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


def main():
    publication = ROOT / "revision/REV-02_4d_Final_Publication_Package"
    output = ROOT / "public_outputs/axial"
    output.mkdir(parents=True, exist_ok=True)
    setup = resolve_setup_selection("C_lab")
    dk = DeltaKCalibrationState(mode="theory")
    ref = ref_from_T(np.ones((N, N), dtype=np.float32))
    image = run_forward_case(setup.overridden(enable_lens_rings=True), ref, dk, grid_n=N)["I_plus"]
    _, bounds = resolve_fixed_crop_window(np.asarray(image, dtype=np.float64), export_zoom_config_from_setup(setup))
    with (publication / "REV02_4d_CROP_BOUNDARIES.csv").open() as f:
        crops = {float(r["delta_mm"]): r for r in csv.DictReader(f) if r["modality"] == "simulation"}
    passed = True
    for dz in AXIAL_DZ_MM:
        frame = run_theory(setup, dk, bounds, dz_um=dz * 1000)
        row = crops[dz]
        y, yy, x, xx = (int(row[k]) for k in ("y0_px", "y1_px_exclusive", "x0_px", "x1_px_exclusive"))
        result = frame[y:yy, x:xx]
        name = "array_sim_H1_dL0_dz" + f"{dz:.3f}".replace(".", "p") + ".npy"
        np.save(output / name, result)
        target = np.load(publication / "final_publication_figure6b/sim_intensity_arrays_dL0" / name)
        ok = result.shape == target.shape and np.allclose(result, target, atol=1e-8, rtol=1e-6)
        print(dz, "mm", "PASS" if ok else "FAIL", "max abs error", np.max(np.abs(result-target)))
        passed &= ok
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
