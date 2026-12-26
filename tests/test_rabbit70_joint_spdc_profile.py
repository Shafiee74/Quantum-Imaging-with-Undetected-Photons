from __future__ import annotations

import numpy as np

from tools.rabbit70_spatial_fix_validation import (
    MASK_SHA256,
    load_c_lab_rabbit70_object_map,
)
from tools.rabbit70_kernels import (
    far_field_idler_marginal_from_spdc,
    far_field_object_conditioned_reference_from_spdc,
    far_field_object_conditioned_transfer_from_spdc,
    far_field_signal_marginal_from_spdc,
    idler_conditioned_seed_from_parts,
    spdc_michelson_return_moments,
)
from tools.rabbit70_kernels import resolve_setup_selection, resolved_spatial_mapping


def _bbox_at_fraction(a: np.ndarray, fraction: float) -> tuple[int, int]:
    rows, cols = np.where(a >= fraction * float(np.max(a)))
    return int(cols.max() - cols.min() + 1), int(rows.max() - rows.min() + 1)


def test_rabbit70_profile_and_frozen_asset_contract() -> None:
    setup = resolve_setup_selection("C_lab_rabbit70")
    loaded = load_c_lab_rabbit70_object_map(setup)
    mapping = resolved_spatial_mapping(setup)
    assert setup.setup_id == "config_c_lab_v1"  # production geometry host
    assert setup.object_type == "reflective"
    assert setup.object_interaction_count == 1
    assert setup.far_field_signal_relay_magnification == 1.0
    assert setup.far_field_idler_relay_magnification == 1.0
    assert setup.delta_L_mm == 0.0
    assert loaded["metadata"]["nominal_physical_width_mm"] == 4.732
    assert loaded["metadata"]["nominal_physical_height_mm"] == 5.681
    assert mapping["signed_object_to_camera_magnification"] == -810.0 / 1550.0
    assert loaded["mask_sha256"] == MASK_SHA256
    assert loaded["T"].shape == (1024, 1024)
    assert set(np.unique(loaded["T"])) == {0.0, 1.0}


def test_signal_and_idler_marginals_are_independent_and_match_report_supports() -> None:
    setup = resolve_setup_selection("C_lab_rabbit70")
    signal = far_field_signal_marginal_from_spdc(setup, (1024, 1024))["intensity"]
    idler = far_field_idler_marginal_from_spdc(setup, (1024, 1024))["intensity"]
    signal_wh = _bbox_at_fraction(signal, 0.1)
    idler_wh = _bbox_at_fraction(idler, 0.1)
    assert signal_wh == (344, 344)  # 4.472 mm at 13 um/px
    assert idler_wh == (656, 656)  # 8.528 mm at 13 um/px
    assert not np.allclose(signal, idler)


def test_conditioned_transfer_preserves_basic_object_limits_and_jensen_bound() -> None:
    setup = resolve_setup_selection("C_lab_rabbit70")
    n = 64
    interior = np.s_[12:-12, 12:-12]
    for amplitude in (0.0, np.sqrt(0.4), 1.0):
        field = np.full((n, n), amplitude * np.exp(0.37j), dtype=np.complex128)
        out = far_field_object_conditioned_transfer_from_spdc(field, setup)
        assert np.max(np.abs(out["field"]) ** 2 - out["intensity_transfer"]) <= 2e-7
        assert np.allclose(
            np.mean(out["intensity_transfer"][interior]), amplitude**2, atol=2e-3
        )
        if amplitude > 0.0:
            phase = np.angle(np.mean(out["field"][interior]))
            assert abs(np.angle(np.exp(1j * (phase - 0.37)))) < 2e-3


def test_optimized_kernel_agrees_with_reduced_joint_spdc_reference() -> None:
    setup = resolve_setup_selection("C_lab_rabbit70")
    n = 32
    yy, xx = np.indices((n, n))
    field = ((xx > n // 2) & (yy > 5) & (yy < n - 5)).astype(np.float64)
    optimized = far_field_object_conditioned_transfer_from_spdc(field, setup)
    reference = far_field_object_conditioned_reference_from_spdc(
        field, setup, pump_radial_samples=40, angular_samples=64
    )
    live = reference["D"] > 0.1 * float(np.max(reference["D"]))
    assert np.mean(
        np.abs(
            optimized["intensity_transfer"][live]
            - reference["intensity_transfer"][live]
        )
    ) < 0.12
    assert np.mean(np.abs(optimized["field"][live] - reference["field"][live])) < 0.12


def test_stimulated_intensity_uses_E_abs_t_squared_not_abs_E_t_squared() -> None:
    t_cond = np.full((3, 3), 0.5 + 0.0j)
    T_cond = np.full((3, 3), 0.5)
    seed = idler_conditioned_seed_from_parts(1.0, 1.0, t_cond, T_cond)
    source = spdc_michelson_return_moments(
        0.1,
        0.2,
        seed["t_seed"],
        1.0 + 0.0j,
        idler_return_intensity=seed["T_seed"],
    )
    assert np.allclose(source["N2_spont_source"], 0.2)
    assert np.allclose(source["N2_stim_source"], 0.2 * 0.5 * 0.1)
    assert np.allclose(source["N2_source"], 0.21)
    assert np.all(np.abs(source["C12_source"]) ** 2 <= source["N1_source"] * source["N2_source"])


def test_october_visibility_with_archived_geometry():
    from tools.rabbit70_spatial_fix_validation import moments
    from tools.generate_rabbit70_opd0_figure5a import encircled_energy_roi
    clear, current, archived = moments()
    roi, _ = encircled_energy_roi(clear["N1"] + clear["N2"])
    assert roi.sum() == 278477
    visibility = 2 * abs(archived["C12"][roi].mean()) / (
        archived["N1"] + archived["N2"])[roi].mean()
    np.testing.assert_allclose(visibility, 0.4093289552715467, rtol=1e-9)
    assert not np.array_equal(current["C12"], archived["C12"])
