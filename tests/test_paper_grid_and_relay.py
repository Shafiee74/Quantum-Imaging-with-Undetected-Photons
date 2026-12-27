"""Regression checks for the manuscript geometry and published detector data."""
import csv
import numpy as np
from setup_params import resolve_setup_selection
from tools.figure6_setup import figure6_setup
from tools.figure3e_paper import replay_paper
from tools import figure3e_fixed_detector_evidence as grid


def test_paper_points_from_raw_intensities(tmp_path):
    replay_paper(tmp_path)
    with (tmp_path / "figure3e_from_intensities.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 20
    key = "response_relative_L2_vs_N240"
    def series(data):
        return {(r["configuration"], int(r["N_num"])): float(r[key]) for r in data}
    assert series(rows) == series(grid._read_csv(grid.REFERENCE_DATA))


def test_figure6_no_object_relays_leave_y1_unchanged():
    setup = figure6_setup()
    assert setup.far_field_idler_relay_magnification == 1
    assert setup.far_field_signal_relay_magnification == 1
    assert resolve_setup_selection("C_lab").far_field_idler_relay_magnification == 2


def test_figure6_no_object_intensities():
    from tools.public_figure6a import run_theory_iminus, TRANS_DX_UM
    from tools.public_figure6b import run_theory, AXIAL_DZ_MM, DeltaKCalibrationState
    old, new = resolve_setup_selection("C_lab"), figure6_setup()
    dk = DeltaKCalibrationState(mode="theory")
    for dx in TRANS_DX_UM:
        np.testing.assert_array_equal(run_theory_iminus(old, dk, dx_um=dx),
                                      run_theory_iminus(new, dk, dx_um=dx))
    bounds = dict(row0=302, row1=721, col0=284, col1=739, out_height=419, out_width=455)
    for dz in AXIAL_DZ_MM:
        np.testing.assert_array_equal(run_theory(old, dk, bounds, dz_um=dz*1000),
                                      run_theory(new, dk, bounds, dz_um=dz*1000))


def test_historical_forward_grid(tmp_path):
    arrays = grid.generate_fixed_detector_evidence(tmp_path, historical=True)["arrays"]
    with np.load(grid.REFERENCE_MAPS) as archive:
        assert set(arrays) == set(archive.files)
        for key in arrays:
            np.testing.assert_array_equal(arrays[key], archive[key], err_msg=key)
    assert grid.compare_csv_to_validated_reference(tmp_path / grid.CSV_NAME)["exact_numeric_match"]
