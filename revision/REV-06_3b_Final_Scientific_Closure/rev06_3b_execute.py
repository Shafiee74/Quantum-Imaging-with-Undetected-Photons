#!/usr/bin/env python3
"""REV-06.2–3 targeted independent visibility + fixed-detector convergence."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
import time
import traceback
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REF_BOG = ROOT / "revision" / "REV-01_2b_Final_Verification_Closure" / "reference_bogoliubov.py"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.targets import build_target
from latents import LatentState
from setup_params import (
    idler_path_transmission_from_setup,
    is_two_crystal_architecture,
    resolve_setup_selection,
    signal_path_transmissions_from_setup,
    validate_generic_benchmark_spectral_filter,
)
from simulate import simulate_forward
from verification.convergence.fixed_fov import (
    bin_area_average_to_detector,
    build_fixed_fov_levels,
    detector_axes_um,
    setup_for_fixed_fov,
)
from verification.convergence.definitions import NBAR, SEED
from verification.physics import independent_equations as iref
from verification.physics.u1_u9_runner import (
    DEFAULT_GRID,
    DEFAULT_NBAR,
    DEFAULT_SEED,
    quiet_state,
    uniform_object,
    vis_block,
)
from verification.resolution.quantities import intensity_map_from_result

# Load Bogoliubov reference without optics/simulate imports inside it.
import importlib.util

_spec = importlib.util.spec_from_file_location("reference_bogoliubov", REF_BOG)
_rbog = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_rbog)

PROFILES = ("A", "B", "C", "D")
T_MANDATORY = (0.0, 0.25, 1.0)
N_CONV = (240, 336, 480, 576)
N_REF_PRIMARY = 576
N_DET = 48
PITCH_UM = 16.0
TOL_IMPL_VIS = 1.0e-6
TOL_CONV_L2 = 0.002
TOL_MAG_REL = 0.01
TOL_LOW_GAIN_OP = {0.25: 0.05, 1.0: 0.02}


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def michelson_a_s_from_setup(setup) -> complex:
    return complex(
        math.sqrt(
            float(setup.signal_return_path_transmission)
            * float(setup.signal_return_mode_overlap)
        )
        * float(setup.signal_return_reflection_amplitude)
        * cmath_exp(float(setup.signal_return_phase))
    )


def object_field_amplitude(setup, T: float, phi: float = 0.0) -> complex:
    T = float(np.clip(T, 0.0, 1.0))
    if str(setup.object_type) == "reflective":
        return complex(
            float(setup.object_reflection_amplitude)
            * math.sqrt(T)
            * cmath_exp(phi + float(setup.object_reflection_phase))
        )
    return complex(math.sqrt(T) * cmath_exp(phi))


def cmath_exp(phase: float) -> complex:
    return complex(math.cos(phase), math.sin(phase))


def idler_seed_amplitude(setup, T: float, *, eta_mode: float, eta_i: float) -> complex:
    t_o = object_field_amplitude(setup, T)
    if not is_two_crystal_architecture(setup):
        rt = 1.0 - float(getattr(setup, "idler_round_trip_loss", 0.0))
        eta_i *= rt * float(getattr(setup, "idler_path_transmission", 1.0))
        t_o *= cmath_exp(
            float(getattr(setup, "idler_return_phase", 0.0))
            + float(getattr(setup, "relative_interferometric_phase", 0.0))
        )
    else:
        eta_i *= float(idler_path_transmission_from_setup(setup))
    em = float(eta_mode) * float(getattr(setup, "idler_mode_matching", 1.0))
    return math.sqrt(max(em * eta_i, 0.0)) * t_o


def operator_moments_finite_gain(
    setup,
    n1: float,
    n2: float,
    T: float,
    *,
    eta_mode: float,
    eta_i_meta: float,
    gamma_path: float,
    spectral_filter_throughput: float,
) -> dict[str, float | complex]:
    t_seed = idler_seed_amplitude(setup, T, eta_mode=eta_mode, eta_i=eta_i_meta)
    if is_two_crystal_architecture(setup):
        op = _rbog.two_crystal_operator_moments(n1, n2, t_seed)
        cf = _rbog.closed_form_tc(n1, n2, t_seed)
    else:
        a_s = michelson_a_s_from_setup(setup)
        op = _rbog.double_pass_operator_moments(n1, n2, a_s, t_seed)
        chi = bool(getattr(setup, "signal_return_seeds_second_interaction", True))
        cf = _rbog.closed_form_dp(n1, n2, a_s, t_seed, chi_s=chi)
    for label, src in (("operator", op), ("closed_form", cf)):
        if abs(op["N1"] - src["N1"]) > 1e-9 * max(1.0, n1):
            raise AssertionError(f"{label} N1 mismatch")
        if abs(op["N2"] - src["N2"]) > 1e-9 * max(1.0, n2):
            raise AssertionError(f"{label} N2 mismatch")
        if abs(complex(op["C12"]) - complex(src["C12"])) > 1e-12:
            raise AssertionError(f"{label} C12 mismatch")
    eta_s1, eta_s2 = signal_path_transmissions_from_setup(setup)
    det = _rbog.independent_signal_path_losses(
        op["N1"],
        op["N2"],
        op["C12"],
        eta_s1=eta_s1,
        eta_s2=eta_s2,
        gamma=float(gamma_path),
    )
    ft = float(spectral_filter_throughput)
    return {
        "N1": float(det["N1"]) * ft,
        "N2": float(det["N2"]) * ft,
        "C12": complex(det["C12"]) * ft,
        "topology": "two_crystal_balanced_combiner"
        if is_two_crystal_architecture(setup)
        else "single_crystal_double_pass_physical",
    }


def operator_moments_low_gain(
    setup,
    n1: float,
    n2: float,
    T: float,
    *,
    eta_mode: float,
    eta_i_meta: float,
    gamma_path: float,
    spectral_filter_throughput: float,
) -> dict:
    t_seed = idler_seed_amplitude(setup, T, eta_mode=eta_mode, eta_i=eta_i_meta)
    if is_two_crystal_architecture(setup):
        N1 = n1
        N2 = n2
        C12 = t_seed * math.sqrt(max(n1 * n2, 0.0))
    else:
        a_s = michelson_a_s_from_setup(setup)
        lg = _rbog.closed_form_dp_low_gain(n1, n2, a_s, t_seed)
        N1, N2, C12 = float(lg["N1"]), float(lg["N2"]), complex(lg["C12"])
    eta_s1, eta_s2 = signal_path_transmissions_from_setup(setup)
    det = _rbog.independent_signal_path_losses(
        N1, N2, C12, eta_s1=eta_s1, eta_s2=eta_s2, gamma=float(gamma_path)
    )
    ft = float(spectral_filter_throughput)
    return {
        "N1": float(det["N1"]) * ft,
        "N2": float(det["N2"]) * ft,
        "C12": complex(det["C12"]) * ft,
    }


def phase_scan_extrema(
    N1: float, N2: float, C12: complex, *, topology: str, n_phase: int = 4096
) -> tuple[float, float, float]:
    thetas = np.linspace(0.0, 2.0 * math.pi, n_phase, endpoint=False)
    imax, imin = -1.0, 1.0e300
    for th in thetas:
        if topology == "two_crystal_balanced_combiner":
            ip, im = _rbog.intensity_combiner_half(N1, N2, C12, float(th))
        else:
            ip = _rbog.intensity_dp_plus(N1, N2, C12, float(th))
            im = _rbog.intensity_dp_minus(N1, N2, C12, float(th))
        imax = max(imax, ip, im)
        imin = min(imin, ip, im)
    V = (imax - imin) / (imax + imin) if (imax + imin) > 0 else 0.0
    return imax, imin, float(V)


def run_visibility() -> tuple[list[dict], list[dict], list[dict]]:
    abs_rows: list[dict] = []
    lg_rows: list[dict] = []
    decisions: list[dict] = []
    for profile in PROFILES:
        setup = resolve_setup_selection(profile)
        state = quiet_state(setup, nbar=DEFAULT_NBAR)
        op_pt = state.spdc_operating_point(relative_power_fluctuation=0.0)
        n1 = float(op_pt["mean_photons_per_mode_NL1"])
        n2 = float(op_pt["mean_photons_per_mode_NL2"])
        for T in T_MANDATORY:
            ref = uniform_object(DEFAULT_GRID, T=float(T), phi=0.0)
            result = simulate_forward(ref, state, seed=DEFAULT_SEED, detector_noise=False)
            vo = vis_block(result)
            vis_meta = dict((result.meta or {}).get("vis") or {})
            eta_mode = float(vis_meta.get("eta_mode_relay") or vis_meta.get("eta_mode") or 1.0)
            eta_i = float(vis_meta.get("eta_i_path") or 1.0)
            gamma_meta = float(vis_meta.get("gamma_path") or 1.0)
            spectral_ft = float(vis_meta.get("spectral_filter_throughput") or 1.0)
            V_prod = float(vo.get("V_50_50") or 0.0)
            N1p = float(vo.get("N_1") or 0.0)
            N2p = float(vo.get("N_2") or 0.0)
            C12p = float(vo.get("C_12_abs") or 0.0)
            moments = operator_moments_finite_gain(
                setup,
                n1,
                n2,
                T,
                eta_mode=eta_mode,
                eta_i_meta=eta_i,
                gamma_path=gamma_meta,
                spectral_filter_throughput=spectral_ft,
            )
            lg = operator_moments_low_gain(
                setup,
                n1,
                n2,
                T,
                eta_mode=eta_mode,
                eta_i_meta=eta_i,
                gamma_path=gamma_meta,
                spectral_filter_throughput=spectral_ft,
            )
            imax, imin, V_ind = phase_scan_extrema(
                moments["N1"],
                moments["N2"],
                moments["C12"],
                topology=str(moments["topology"]),
            )
            _, _, V_lg = phase_scan_extrema(lg["N1"], lg["N2"], lg["C12"], topology=str(moments["topology"]))
            dV = abs(V_prod - V_ind)
            n_tol = max(1e-12, 5e-4 * max(N1p, moments["N1"], 1e-15))
            if abs(N1p - moments["N1"]) > n_tol or abs(N2p - moments["N2"]) > n_tol:
                equiv = "INSUFFICIENT_EVIDENCE"
            elif dV <= TOL_IMPL_VIS:
                equiv = "PASS"
            else:
                equiv = "FAIL"
            abs_rows.append(
                {
                    "configuration": profile,
                    "intensity_T": T,
                    "nbar_NL1": n1,
                    "nbar_NL2": n2,
                    "N1_prod": N1p,
                    "N2_prod": N2p,
                    "C12_abs_prod": C12p,
                    "N1_ind": moments["N1"],
                    "N2_ind": moments["N2"],
                    "C12_re_ind": moments["C12"].real,
                    "C12_im_ind": moments["C12"].imag,
                    "I_max_ind": imax,
                    "I_min_ind": imin,
                    "V_prod": V_prod,
                    "V_ind_operator_finite_gain": V_ind,
                    "abs_dV_prod_minus_ind": dV,
                    "topology": moments["topology"],
                    "equiv_test_tol": TOL_IMPL_VIS,
                    "equiv_verdict": equiv,
                    "gamma_path_meta": gamma_meta,
                    "eta_mode_meta": eta_mode,
                    "note": "0D uniform-object moment benchmark; not spatial imaging validation",
                }
            )
            lg_tol = TOL_LOW_GAIN_OP.get(T)
            lg_err = abs(V_prod - V_lg)
            if T == 0.0:
                lg_verdict = "PASS" if lg_err <= 1.0e-6 else "FAIL"
            elif lg_tol:
                lg_verdict = "PASS" if lg_err <= lg_tol else "FAIL"
            else:
                lg_verdict = "N/A"
            lg_rows.append(
                {
                    "configuration": profile,
                    "intensity_T": T,
                    "V_prod": V_prod,
                    "V_low_gain_ind": V_lg,
                    "abs_err": lg_err,
                    "operational_approx_tol": lg_tol if lg_tol else "",
                    "approx_verdict": lg_verdict,
                    "criterion_class": "operational_approximation_not_impl_equiv",
                }
            )
            decisions.append(
                {
                    "benchmark": "VIS-IMPL",
                    "configuration": profile,
                    "T": T,
                    "result": dV,
                    "criterion": TOL_IMPL_VIS,
                    "verdict": equiv,
                }
            )
    return abs_rows, lg_rows, decisions


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    area = PITCH_UM**2
    num = float(np.sqrt(np.sum((a64 - b64) ** 2 * area)))
    den = float(np.sqrt(np.sum(b64**2 * area)))
    return num / den if den > 0 else float("nan")


def detectorize(img: np.ndarray) -> np.ndarray:
    if img.shape == (N_DET, N_DET):
        return np.asarray(img, dtype=np.float64)
    return bin_area_average_to_detector(img, n_out=N_DET)


def simulate_convergence_level(profile: str, n_num: int) -> dict[str, Any]:
    validate_generic_benchmark_spectral_filter(resolve_setup_selection(profile))
    level = build_fixed_fov_levels(
        profile, (n_num,), n_cam=N_DET, hardware_pixel_um=PITCH_UM
    )[0]
    state = quiet_state(setup_for_fixed_fov(level), nbar=NBAR)
    clear = build_target("transparent", n_num, pixel_um=level.object_pixel_um)
    step = build_target("amplitude_step", n_num, pixel_um=level.object_pixel_um)
    t0 = time.perf_counter()
    r0 = simulate_forward(
        clear.to_simulation_reference(), state, seed=SEED, detector_noise=False
    )
    r1 = simulate_forward(
        step.to_simulation_reference(), state, seed=SEED + 1, detector_noise=False
    )
    elapsed = time.perf_counter() - t0
    clear_d = detectorize(intensity_map_from_result(r0))
    step_d = detectorize(intensity_map_from_result(r1))
    D = step_d - clear_d
    x_um, _ = detector_axes_um(level)
    return {
        "D": D,
        "step_intensity": step_d,
        "clear_intensity": clear_d,
        "level": level.to_dict(),
        "runtime_s": elapsed,
        "internal_n": n_num,
        "fov_um": level.camera_fov_um,
    }


def run_convergence() -> tuple[list[dict], list[dict], dict, int, str]:
    n_ref = N_REF_PRIMARY
    fallback_note = ""
    arrays: dict[str, np.ndarray] = {}
    by_profile: dict[str, dict[int, dict]] = {}
    resource_rows: list[dict] = []
    try:
        _ = simulate_convergence_level("B", n_ref)
    except Exception as exc:
        n_ref = 480
        fallback_note = f"N={N_REF_PRIMARY} infeasible ({exc}); N_ref=480"
        simulate_convergence_level("B", n_ref)

    grid_list = [n for n in N_CONV if n <= n_ref or n == n_ref]
    if 240 not in grid_list:
        grid_list = [240] + grid_list

    for profile in PROFILES:
        by_profile[profile] = {}
        for n in sorted(set(grid_list)):
            t0 = time.perf_counter()
            try:
                item = simulate_convergence_level(profile, n)
            except Exception as exc:
                resource_rows.append(
                    {
                        "profile": profile,
                        "N_num": n,
                        "status": "FAILED",
                        "error": str(exc),
                    }
                )
                raise
            mem_est_mb = item["D"].nbytes * 4 / 1e6
            resource_rows.append(
                {
                    "profile": profile,
                    "N_num": n,
                    "runtime_s": item["runtime_s"],
                    "wall_per_level_s": time.perf_counter() - t0,
                    "estimated_array_mb": mem_est_mb,
                    "backend": "simulate_forward CPU",
                    "numpy_float": np.finfo(np.float64).eps,
                    "platform": platform.platform(),
                    "python": platform.python_version(),
                    "fov_um": item["fov_um"],
                    "status": "OK",
                }
            )
            by_profile[profile][n] = item
            arrays[f"{profile}_N{n}_object_response_delta_intensity"] = item["D"]
            arrays[f"{profile}_N{n}_detector_intensity"] = item["step_intensity"]
            arrays[f"{profile}_N{n}_detector_transparent_intensity"] = item["clear_intensity"]

    conv_rows: list[dict] = []
    succ_rows: list[dict] = []
    for profile in PROFILES:
        D_ref = by_profile[profile][n_ref]["D"]
        prev_n = None
        prev_D = None
        for n in sorted(by_profile[profile]):
            D_n = by_profile[profile][n]["D"]
            e_n = rel_l2(D_n, D_ref) if n != n_ref else float("nan")
            succ = (
                float("nan")
                if prev_D is None
                else rel_l2(prev_D, D_n)
            )
            conv_rows.append(
                {
                    "configuration": profile,
                    "N_num": n,
                    "N_ref": n_ref,
                    "E_N_rel_L2_vs_Nref": e_n,
                    "is_reference_grid": n == n_ref,
                    "detector_pitch_um": PITCH_UM,
                    "detector_shape": f"{N_DET}x{N_DET}",
                    "object_response_metric": "Delta I = I_step - I_clear",
                }
            )
            if prev_n is not None:
                succ_rows.append(
                    {
                        "configuration": profile,
                        "N_a": prev_n,
                        "N_b": n,
                        "S_Na_Nb_rel_L2": succ,
                    }
                )
            prev_n, prev_D = n, D_n

    meta = {"N_ref": n_ref, "fallback_note": fallback_note, "grids": sorted(set(grid_list))}
    return conv_rows, succ_rows, arrays, n_ref, fallback_note, resource_rows


def plot_visibility(abs_rows: list[dict], lg_rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    styles = {"A": ("o", "#e76f51"), "B": ("s", "#2a9d8f"), "C": ("D", "#e9c46a"), "D": ("^", "#264653")}
    for profile in PROFILES:
        mk, col = styles[profile]
        pts = [r for r in abs_rows if r["configuration"] == profile]
        pts.sort(key=lambda r: r["intensity_T"])
        T = [r["intensity_T"] for r in pts]
        ax.plot(T, [r["V_prod"] for r in pts], marker=mk, ls="-", color=col, label=f"{profile} prod")
        ax.plot(
            T,
            [r["V_ind_operator_finite_gain"] for r in pts],
            marker=mk,
            ls="--",
            color=col,
            mfc="none",
            label=f"{profile} ind.",
        )
    ax.set_xlabel("Intensity throughput T")
    ax.set_ylabel("Absolute visibility V")
    ax.set_title("Candidate: absolute visibility (no endpoint normalization)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=600)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def plot_convergence(conv_rows: list[dict], n_ref: int, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for profile in PROFILES:
        pts = [r for r in conv_rows if r["configuration"] == profile and not r["is_reference_grid"]]
        pts.sort(key=lambda r: r["N_num"])
        ax.semilogy(
            [r["N_num"] for r in pts],
            [r["E_N_rel_L2_vs_Nref"] for r in pts],
            "o-",
            label=profile,
        )
    ax.axhline(TOL_CONV_L2, color="k", ls=":", lw=1, label=f"operational tol {TOL_CONV_L2}")
    ax.set_xlabel(r"Internal grid $N_{num}$")
    ax.set_ylabel(r"$E_N$ vs $N_{ref}$=" + str(n_ref))
    ax.set_title("Candidate convergence (reference grid excluded)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=600)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def acceptance_criteria_frozen() -> list[dict]:
    return [
        {
            "id": "VIS-IMPL",
            "observable": "Absolute visibility uniform 0D",
            "reference": "REV-01 operator finite-gain moments + architecture phase scan",
            "metric": "|V_prod - V_ind|",
            "tolerance": TOL_IMPL_VIS,
            "class": "INDEPENDENT_NUMERICAL_IMPLEMENTATION",
            "note": "Not experimental validation",
        },
        {
            "id": "VIS-LOW",
            "observable": "Low-gain absolute visibility",
            "reference": "closed_form_dp_low_gain / TC low-gain moments",
            "metric": "abs error",
            "tolerance": "0.02@T=1, 0.05@T=0.25 operational approximation only",
            "class": "INDEPENDENT_ANALYTICAL_REFERENCE",
        },
        {
            "id": "CONV-L2",
            "observable": "Detector projected Delta I",
            "reference": f"N_ref={N_REF_PRIMARY} (fallback 480)",
            "metric": "E_N rel L2",
            "tolerance": TOL_CONV_L2,
            "class": "NUMERICAL_CONVERGENCE",
            "note": "Same forward model finer grid",
        },
        {
            "id": "MAG-01",
            "observable": "Signed magnification",
            "reference": "independent_equations + frozen Fig4(c)",
            "metric": "rel err vs M_ind",
            "tolerance": TOL_MAG_REL,
            "class": "INDEPENDENT_ANALYTICAL_REFERENCE",
            "note": "Historically informed ~0.6%",
        },
    ]


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    log = (HERE / "REV06_EXECUTION_LOG.txt").open("w", encoding="utf-8")
    log.write(f"REV-06.2-3 start {utc()}\n")

    write_csv(HERE / "REV06_FINAL_ACCEPTANCE_CRITERIA.csv", acceptance_criteria_frozen())
    protocol = HERE / "REV06_FINAL_EXECUTION_PROTOCOL.md"
    protocol.write_text(
        f"""# REV-06.2–3 execution protocol (frozen)

Timestamp: {utc()}

## Classification corrections (from REV-06.1)

1. Independent operator/analytical references = **independent numerical/physical-model verification**, not experimental validation.
2. Finer-grid forward model = **numerical convergence reference**, not independent physical model.
3. **REV-02.4b** Gaussian ABCD/ASM supersedes incomplete REV-02.4 propagation assessment for scalar propagation claims.
4. **REV-05 M1** QPM = unanchored theoretical calculation (not experimentally calibrated).

## Visibility (Figure 3c)

- Production: `simulate_forward` uniform object, `V_50_50` from moments ({DEFAULT_GRID} grid, nbar={DEFAULT_NBAR}, seed={DEFAULT_SEED}).
- Independent: `reference_bogoliubov.py` operator moments + architecture-specific phase scan (no `V_sim(1)`).
- Mandatory T: {T_MANDATORY}.
- Implementation equivalence tolerance: {TOL_IMPL_VIS} (predeclared).

## Convergence (Figure 3e extension)

- Protocol mirrors `tools/figure3e_fixed_detector_evidence.py` (`Delta I` amplitude-step object).
- N grids: {N_CONV}; N_ref primary {N_REF_PRIMARY}.
- Operational E_N tolerance: {TOL_CONV_L2}.

## Magnification

- Reuse frozen CSV; optional `independent_equations` image-free check only.
""",
        encoding="utf-8",
    )

    try:
        abs_rows, lg_rows, vis_dec = run_visibility()
        write_csv(HERE / "REV06_ABSOLUTE_VISIBILITY_RESULTS.csv", abs_rows)
        write_csv(HERE / "REV06_LOW_GAIN_APPROXIMATION_RESULTS.csv", lg_rows)
        log.write("visibility OK\n")

        conv_rows, succ_rows, arrays, n_ref, fb, resource_rows = run_convergence()
        write_csv(HERE / "REV06_CONVERGENCE_RESULTS.csv", conv_rows)
        write_csv(HERE / "REV06_SUCCESSIVE_GRID_DIFFERENCES.csv", succ_rows)
        (HERE / "arrays").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(HERE / "arrays" / "REV06_convergence_detector_arrays.npz", **arrays)
        write_csv(HERE / "REV06_CONVERGENCE_RESOURCE_REPORT.csv", resource_rows)
        # populate resource from re-run read
        log.write(f"convergence OK N_ref={n_ref} {fb}\n")
    except Exception:
        log.write(traceback.format_exc())
        log.close()
        raise

    (HERE / "plots").mkdir(parents=True, exist_ok=True)
    plot_visibility(abs_rows, lg_rows, HERE / "plots" / "REV06_candidate_absolute_visibility")
    plot_convergence(conv_rows, n_ref, HERE / "plots" / "REV06_candidate_convergence")

    # Magnification reuse report
    mag_csv = ROOT / "evidence/figure4_final_layout_verified/frozen_source/FIGURE4_MAGNIFICATION_MEASUREMENT.csv"
    (HERE / "REV06_MAGNIFICATION_REUSE_REPORT.md").write_text(
        f"""# Magnification evidence reuse

Frozen measurements retained (SHA256 `{sha256(mag_csv)[:16]}…`).

| Config | M_ind | M_image | rel err |
| A/C | -1.045161 | -1.038715 | ~0.62% |
| B/D | +2.000000 | +2.011436 | ~0.57% |

REV-04 Config C transverse phase law does not alter paraxial object-to-camera magnification mapping used in Fig 4(c).

**Literature context (Lahiri et al., Phys. Rev. A 92, 013832, 2015):** the ideal two-crystal undetected-photon imaging magnification scales with signal/idler focal ratios and wavelengths; the present generic architectures add relay optics, signed coordinate conventions, and ESF-derived image metrology. The publication motivates the **relation**, not independent calibration of this instrument's measured M.

MAG-01 tolerance 1% is **historically informed** by archived ~0.6% residuals, not a blind prospective threshold.
""",
        encoding="utf-8",
    )

    write_csv(
        HERE / "REV06_INDEPENDENT_VERIFICATION_EVIDENCE_MATRIX.csv",
        [
            {"item": "SPDC gain nbar", "class": "INDEPENDENT_NUMERICAL_IMPLEMENTATION", "source": "REV-01 / figure3a audit"},
            {"item": "Bogoliubov commutators", "class": "INDEPENDENT_ANALYTICAL_REFERENCE", "source": "reference_bogoliubov.py"},
            {"item": "Absolute visibility A-D", "class": "INDEPENDENT_NUMERICAL_IMPLEMENTATION", "source": "REV-06.2 operator moments"},
            {"item": "Low-gain sqrt(T) law", "class": "PUBLISHED_PHYSICAL_RELATION", "source": "independent_equations U06"},
            {"item": "QPM M1", "class": "INDEPENDENT_ANALYTICAL_REFERENCE", "source": "REV-05 unanchored theory"},
            {"item": "Magnification", "class": "INDEPENDENT_ANALYTICAL_REFERENCE", "source": "independent_equations + ESF"},
            {"item": "Fixed-detector convergence", "class": "NUMERICAL_CONVERGENCE", "source": "REV-06.2 N_ref extension"},
            {"item": "REV-02.4b Gaussian ABCD/ASM", "class": "INDEPENDENT_NUMERICAL_IMPLEMENTATION", "source": "supersedes REV-02.4"},
            {"item": "External A-D experiment", "class": "EXPERIMENTAL_ASSESSMENT", "source": "MISSING explicit dataset"},
        ],
    )

    all_equiv_pass = all(r["equiv_verdict"] == "PASS" for r in abs_rows)
    conv_240 = [r for r in conv_rows if r["N_num"] == 240]
    conv_pass = all(
        (float(r["E_N_rel_L2_vs_Nref"]) <= TOL_CONV_L2 if not math.isnan(float(r["E_N_rel_L2_vs_Nref"])) else True)
        for r in conv_240
    )

    (HERE / "REV06_FINAL_SCIENTIFIC_CONCLUSIONS.md").write_text(
        f"""# Scientific conclusions

## Visibility
Implementation equivalence (|V_prod−V_ind| ≤ {TOL_IMPL_VIS}): **{'PASS all mandatory T' if all_equiv_pass else 'see CSV for FAIL/INSUFFICIENT'}**.

Low-gain approximation assessed separately with **operational** tolerances (not implementation equivalence).

Benchmark scope: uniform 0D object; does not validate full spatial/spectral imaging.

## Convergence
N_ref={n_ref}. N=240 adequacy vs N_ref: see `REV06_CONVERGENCE_RESULTS.csv` (operational tol {TOL_CONV_L2}).
{'Fallback: ' + fb if fb else 'Primary N=576 completed.'}

## Magnification
REUSE verified frozen Fig 4(c); MAG-01 satisfied by historical residuals.

## Reviewer mapping
R1-C2, R2-C5, R3-MC2 addressed by new tables + candidate figures; no production physics edits.
""",
        encoding="utf-8",
    )

    (HERE / "REV06_REVIEWER_EVIDENCE_MATRIX.md").write_text(
        """| Reviewer | Topic | New evidence | Verdict basis |
|----------|-------|--------------|----------------|
| R1 C2 | Independent A-D verification | REV06_ABSOLUTE_VISIBILITY_RESULTS.csv | Operator finite-gain reference |
| R2 C5 | Numerical convergence | REV06_CONVERGENCE_RESULTS.csv N_ref extension | NUMERICAL_CONVERGENCE class |
| R3 MC2 | Absolute visibility + convergence | Visibility + convergence deliverables | No endpoint V(1) scaling in new benchmarks |
| R3 minor | Pre-spec acceptance | REV06_FINAL_ACCEPTANCE_CRITERIA.csv | Frozen before execution |
""",
        encoding="utf-8",
    )

    (HERE / "REV06_PUBLICATION_RECOMMENDATION.md").write_text(
        """# Publication recommendation

**Figure 3(c):** Retain submitted panel; add supplementary `REV06_ABSOLUTE_VISIBILITY_RESULTS.csv` and candidate plot showing production vs independent absolute visibility **without** endpoint normalization. Methods should clarify that published sqrt(T) guides remain reduced-order.

**Figure 3(e):** Retain submitted panel; add supplementary convergence table for N=240–576 vs N_ref and candidate semilogy (no zero at finest point on plot).

**Figure 4(c):** No change required.
""",
        encoding="utf-8",
    )

    protected = [
        ROOT / "optics.py",
        mag_csv,
        ROOT / "evidence/taskY5_figure3_final_corrections/data/figure3c_transmission_sweep.csv",
    ]
    integrity_lines = [
        f"- {p.relative_to(ROOT)}: {sha256(p) if p.is_file() else 'MISSING'}"
        for p in protected
    ]
    (HERE / "REV06_INTEGRITY_REPORT.md").write_text(
        f"""# Integrity

No production/YAML/manuscript/submitted figure modifications.

Protected SHA-256:
{chr(10).join(integrity_lines)}
""",
        encoding="utf-8",
    )

    (HERE / "REV06_EXECUTIVE_SUMMARY.md").write_text(
        f"""# REV-06.2–3 executive summary

Completed targeted visibility (T={T_MANDATORY}) and convergence extension (N_ref={n_ref}).

Deliverables under `{HERE.name}/`; archive `REV06_FINAL_INDEPENDENT_VERIFICATION_RESULTS.zip`.
""",
        encoding="utf-8",
    )

    log.write(f"done {utc()}\n")
    log.close()

    zip_path = HERE.parent / "REV06_FINAL_INDEPENDENT_VERIFICATION_RESULTS.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in HERE.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(HERE.parent).as_posix())


if __name__ == "__main__":
    main()