"""Final Figure 5 publication-input and Rabbit70 integrity tests."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from object_maps.c_lab_rabbit70_object_map import (
    load_rabbit70_transmission_grid,
    verify_rabbit70_mask,
)
from setup_params import resolve_setup_selection, resolved_spatial_mapping

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reproducibility" / "figure5"


def test_rabbit70_mask_loads_and_matches_geometry() -> None:
    mask = load_rabbit70_transmission_grid("C_lab_rabbit70")
    info = verify_rabbit70_mask(mask)
    assert mask.shape == (1024, 1024)
    assert info["ones"] == 101762
    assert info["frozen_original_file_recovered"] is True
    frozen = np.load(ROOT / "evidence/rabbit70/mask_rabbit70.npy", allow_pickle=False)
    np.testing.assert_array_equal(mask, frozen)


def test_rabbit70_profile_selection_and_physical_parameters() -> None:
    setup = resolve_setup_selection("C_lab_rabbit70")
    mapping = resolved_spatial_mapping(setup)
    assert setup.setup_id == "config_c_lab_joint_spdc_rabbit70_v1"
    assert float(setup.crystal_length_mm) == 2.0
    assert float(setup.far_field_signal_relay_magnification) == 1.0
    assert float(setup.far_field_idler_relay_magnification) == 1.0
    assert abs(float(mapping["signed_object_to_camera_magnification"]) + 0.5225806451612903) < 1e-12


def test_independent_y1_profile_is_preserved() -> None:
    setup = resolve_setup_selection("C_lab")
    mapping = resolved_spatial_mapping(setup)
    assert setup.setup_id == "config_c_lab_v1"
    assert float(setup.far_field_idler_relay_magnification) == 2.0
    assert abs(float(mapping["signed_object_to_camera_magnification"]) + 0.26129032258064516) < 1e-12


def test_final_figure5_extrema_and_panels() -> None:
    data = json.loads((DATA / "Figure5a_Rabbit70_FourPhase.json").read_text(encoding="utf-8"))
    by_phi = {round(float(r["phi_rad"]), 12): r for r in data["four_nominal_phases"]}
    assert by_phi[0.0]["forward_no_object"] == 0.0
    assert abs(by_phi[round(math.pi, 12)]["forward_no_object"] - 0.3288308210624367) < 1e-15
    assert abs(by_phi[0.0]["forward_rabbit70"] - 0.09682329843516786) < 1e-15
    assert abs(by_phi[round(math.pi, 12)]["forward_rabbit70"] - 0.2310300472034482) < 1e-15
    panels = np.load(DATA / "Figure5b_corrected_simulation_panels.npz")
    for key in ("no_object_high", "rabbit_high", "no_object_low", "rabbit_low"):
        assert panels[key].shape == (419, 455)


def test_figure5_scripts_select_rabbit70_and_double_pass() -> None:
    helper = (ROOT / "tools" / "c_lab_figure5_rabbit70_public.py").read_text(encoding="utf-8")
    script_a = (ROOT / "tools" / "generate_c_lab_figure5a_manuscript.py").read_text(encoding="utf-8")
    script_b = (ROOT / "tools" / "generate_c_lab_figure5b_manuscript.py").read_text(encoding="utf-8")
    pub = (ROOT / "tools" / "c_lab_figure5_publication.py").read_text(encoding="utf-8")
    assert 'PROFILE = "C_lab_rabbit70"' in helper
    assert "interfere_from_moments_for_architecture" in helper
    assert "resolve_setup_selection(PROFILE)" in script_a
    assert "resolve_setup_selection(PROFILE)" in script_b
    assert "Figure5a_Rabbit70_FourPhase.json" in pub
    assert "0.5 *" not in pub.split("def draw_figure5a")[1].split("def draw_figure5b")[0]
