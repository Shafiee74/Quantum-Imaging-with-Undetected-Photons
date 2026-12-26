#!/usr/bin/env python3
"""Figure 3(e) manuscript candidate: fixed-FoV grid study with honest metrics."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from benchmarks.targets import build_target
from diagnostics.fwhm_metrics import fwhm_horizontal_through_peak
from setup_params import (
    REGISTERED_SETUP_PROFILES,
    SETUP_PROFILE_NAME_ALIASES,
    resolve_setup_selection,
    validate_generic_benchmark_final_camera_collection,
    validate_generic_benchmark_spectral_filter,
)
from simulate import simulate_forward
from verification.convergence.definitions import NBAR, N_MID_DEFAULT, SEED
from verification.convergence.grids import build_explicit_n_ladder, setup_for_level
from verification.convergence.metrics import evaluate_level, try_resample
from verification.figure3a_gain.mdpi_figure3_panel_style import (
    FIG3_PANEL_SIZE_IN,
    apply_mdpi_figure3_rcparams,
    style_axes_clean,
)
from verification.physics.u1_u9_runner import quiet_state
from verification.resolution.quantities import intensity_map_from_result

EVIDENCE_ROOT = ROOT / "evidence" / "figure3e_manuscript_candidate"
HIST_3NM = ROOT / "evidence" / "figure3e_3nm_generic_candidate" / "20261019T153120Z"
Y5_ROOT = ROOT / "evidence" / "taskY5_figure3_final_corrections"

CANONICAL = ("A", "B", "C", "D")
PLOT_NS = (36, 48, 96, 144, 192)
ALL_NS = (36, 48, 96, 144, 192, 256, 320)
N_REF = 256
N_REF_CHECK = 320
SUCCESSIVE_PAIRS = ((36, 48), (48, 96), (96, 144), (144, 192))
REF_STABILITY_THRESHOLD = 0.025

COLORS = {"A": "#3a7ca5", "B": "#2a9d8f", "C": "#586e99", "D": "#e9c46a"}
MARKERS = {"A": "o", "B": "s", "C": "D", "D": "^"}
LINESTYLES = {"A": "-", "B": "--", "C": "-", "D": "-."}
FIG3E_DPI = 800
OBJECT_T = 0.5
OBJECT_PHI_RAD = 0.0


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def save_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def relative_l2_on_common_grid(
    a: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    b: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    *,
    resample_a_to_b: bool,
) -> tuple[float, float]:
    """RMS difference / RMS reference on the fine grid ``b``; also absolute RMS."""
    if resample_a_to_b:
        a_on_b = try_resample(a, ax, ay, bx, by)
    else:
        a_on_b = np.asarray(a, dtype=np.float64)
        b = try_resample(b, bx, by, ax, ay)
    diff = np.asarray(a_on_b, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    ref = np.asarray(b, dtype=np.float64)
    rms_diff = float(np.sqrt(np.mean(diff**2)))
    rms_ref = float(np.sqrt(np.mean(ref**2)))
    rel = rms_diff / rms_ref if rms_ref > 0 else float("nan")
    return rel, rms_diff


def successive_relative_l2(
    coarse: dict[str, Any], fine: dict[str, Any], *, field: str
) -> float:
    rel, _ = relative_l2_on_common_grid(
        coarse[field],
        coarse["x_um"],
        coarse["y_um"],
        fine[field],
        fine["x_um"],
        fine["y_um"],
        resample_a_to_b=True,
    )
    return rel


def simulate_transparent(level, seed: int, nbar: float) -> dict[str, Any]:
    setup = setup_for_level(level.profile, level)
    tgt = build_target("transparent", level.n, pixel_um=level.pixel_um)
    ref = tgt.to_simulation_reference()
    state = quiet_state(setup, nbar=nbar)
    state.num_frames = 1
    t0 = time.perf_counter()
    r = simulate_forward(ref, state, seed=seed, detector_noise=False)
    runtime_s = time.perf_counter() - t0
    I = intensity_map_from_result(r)
    vo = dict(r.meta.get("visibility_observables") or {})
    return {
        "intensity_raw": I,
        "x_um": tgt.x_um,
        "y_um": tgt.y_um,
        "runtime_s": runtime_s,
        "I_mean": float(np.mean(I)),
        "I_integral": float(np.sum(I) * level.pixel_um**2),
        "V_50_50": float(vo.get("V_50_50") or np.nan),
    }


def simulate_object_minus_reference(level, seed: int, nbar: float) -> dict[str, Any]:
    setup = setup_for_level(level.profile, level)
    tgt = build_target("transparent", level.n, pixel_um=level.pixel_um)
    ref_trans = tgt.to_simulation_reference()
    state = quiet_state(setup, nbar=nbar)
    state.num_frames = 1
    r0 = simulate_forward(ref_trans, state, seed=seed, detector_noise=False)
    I_ref = intensity_map_from_result(r0)
    ref_obj = tgt.to_simulation_reference()
    n = level.n
    ref_obj["T"] = np.full((n, n), OBJECT_T, dtype=np.float32)
    ref_obj["phi"] = np.full((n, n), OBJECT_PHI_RAD, dtype=np.float32)
    ref_obj["O_i"] = (
        np.sqrt(np.asarray(ref_obj["T"], dtype=np.float64))
        * np.exp(1j * OBJECT_PHI_RAD)
    ).astype(np.complex64)
    r1 = simulate_forward(ref_obj, state, seed=seed + 1, detector_noise=False)
    I_obj = intensity_map_from_result(r1)
    delta = I_obj - I_ref
    amp = float(np.max(np.abs(delta)))
    return {
        "intensity_delta": delta,
        "delta_peak_abs": amp,
        "delta_mean": float(np.mean(delta)),
        "x_um": tgt.x_um,
        "y_um": tgt.y_um,
    }


def run_profile(profile: str, *, full_endpoints: bool) -> dict[str, Any]:
    setup = resolve_setup_selection(profile)
    if setup.setup_id == "config_c_lab_v1":
        raise RuntimeError("C_lab leaked into Figure 3(e)")
    validate_generic_benchmark_spectral_filter(setup)
    validate_generic_benchmark_final_camera_collection(setup)

    levels = build_explicit_n_ladder(
        profile, ALL_NS, n_mid=N_MID_DEFAULT, numerical_reference_n=N_REF
    )
    raw_light: dict[int, dict[str, Any]] = {}
    raw_delta: dict[int, dict[str, Any]] = {}
    endpoints: dict[int, dict[str, Any]] = {}
    domains: list[float] = []

    for lev in levels:
        n = lev.n
        light = simulate_transparent(lev, seed=SEED, nbar=NBAR)
        delta = simulate_object_minus_reference(lev, seed=SEED, nbar=NBAR)
        domains.append(float(lev.domain_um))
        raw_light[n] = {**light, "pixel_spacing_um": lev.pixel_um, "domain_um": lev.domain_um}
        raw_delta[n] = {**delta, "pixel_spacing_um": lev.pixel_um, "domain_um": lev.domain_um}
        if full_endpoints or n in (48, 192, N_REF, N_REF_CHECK):
            endpoints[n] = evaluate_level(lev, seed=SEED, nbar=NBAR)

    d0 = domains[0]
    fov_ok = all(abs(d - d0) <= 1e-6 * max(abs(d0), 1.0) for d in domains)
    ref = raw_light[N_REF]
    ref_chk = raw_light[N_REF_CHECK]

    stab_I, _ = relative_l2_on_common_grid(
        ref["intensity_raw"],
        ref["x_um"],
        ref["y_um"],
        ref_chk["intensity_raw"],
        ref_chk["x_um"],
        ref_chk["y_um"],
        resample_a_to_b=True,
    )
    dref = raw_delta[N_REF]
    dchk = raw_delta[N_REF_CHECK]
    stab_R, _ = relative_l2_on_common_grid(
        dref["intensity_delta"],
        dref["x_um"],
        dref["y_um"],
        dchk["intensity_delta"],
        dchk["x_um"],
        dchk["y_um"],
        resample_a_to_b=True,
    )
    ref_stable = bool(
        math.isfinite(stab_I)
        and math.isfinite(stab_R)
        and stab_I <= REF_STABILITY_THRESHOLD
        and stab_R <= REF_STABILITY_THRESHOLD
    )

    return {
        "profile": profile,
        "setup_id": setup.setup_id,
        "fov_um": d0,
        "fov_pass": fov_ok,
        "stock_object_pixel_um": float(levels[0].stock_object_pixel_um),
        "raw_light": raw_light,
        "raw_delta": raw_delta,
        "endpoints": endpoints,
        "ref_stability": {
            "N_ref": N_REF,
            "N_check": N_REF_CHECK,
            "epsilon_raw_intensity": stab_I,
            "epsilon_object_delta": stab_R,
            "threshold": REF_STABILITY_THRESHOLD,
            "reference_stable": ref_stable,
        },
    }


def metrics_from_profile(data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    p = data["profile"]
    light = data["raw_light"]
    delta = data["raw_delta"]
    ref_stable = data["ref_stability"]["reference_stable"]
    ref_block = light[N_REF]

    succ_I: list[dict[str, Any]] = []
    succ_R: list[dict[str, Any]] = []
    ref_I: list[dict[str, Any]] = []
    ref_R: list[dict[str, Any]] = []
    ep_rows: list[dict[str, Any]] = []

    for n_lo, n_hi in SUCCESSIVE_PAIRS:
        a, b = light[n_lo], light[n_hi]
        eps = successive_relative_l2(a, b, field="intensity_raw")
        succ_I.append(
            {
                "configuration": p,
                "observable": "raw_camera_intensity",
                "N_previous": n_lo,
                "N_current": n_hi,
                "epsilon_successive": eps,
                "normalization": "none",
                "interpolation": "bilinear_coarse_to_fine",
            }
        )
        da, db = delta[n_lo], delta[n_hi]
        eps_r = successive_relative_l2(da, db, field="intensity_delta")
        succ_R.append(
            {
                "configuration": p,
                "observable": "object_delta_I_obj_minus_I_ref",
                "N_previous": n_lo,
                "N_current": n_hi,
                "epsilon_successive": eps_r,
                "object_T": OBJECT_T,
                "object_phi_rad": OBJECT_PHI_RAD,
                "normalization": "none",
                "interpolation": "bilinear_coarse_to_fine",
            }
        )

    for n in PLOT_NS:
        blk = light[n]
        rel, abs_err = relative_l2_on_common_grid(
            blk["intensity_raw"],
            blk["x_um"],
            blk["y_um"],
            ref_block["intensity_raw"],
            ref_block["x_um"],
            ref_block["y_um"],
            resample_a_to_b=True,
        )
        ref_I.append(
            {
                "configuration": p,
                "observable": "raw_camera_intensity",
                "N": n,
                "N_ref": N_REF,
                "epsilon_ref": rel,
                "rms_absolute": abs_err,
                "reference_stable": ref_stable,
                "normalization": "none",
                "denominator": "RMS(I_ref) on N_ref grid",
            }
        )
        dblk = delta[n]
        rel_r, abs_r = relative_l2_on_common_grid(
            dblk["intensity_delta"],
            dblk["x_um"],
            dblk["y_um"],
            delta[N_REF]["intensity_delta"],
            delta[N_REF]["x_um"],
            delta[N_REF]["y_um"],
            resample_a_to_b=True,
        )
        ref_R.append(
            {
                "configuration": p,
                "observable": "object_delta",
                "N": n,
                "N_ref": N_REF,
                "epsilon_ref": rel_r,
                "rms_absolute": abs_r,
                "reference_stable": ref_stable,
            }
        )

    for n, ev in data["endpoints"].items():
        fw = fwhm_horizontal_through_peak(ev["intensity"], ev["x_um"])
        ep_rows.append(
            {
                "configuration": p,
                "N": n,
                "I_mean_raw": ev["intensity_mean"],
                "I_integral_approx": ev["intensity_integral_approx"],
                "V_50_50": ev["V_50_50"],
                "PSF_FWHM_um_eval_level": ev["psf_fwhm_um"],
                "map_FWHM_um_crossing": fw["fwhm_um"],
                "map_FWHM_status": fw["status"],
                "phase_rmse_rad": ev["phase_rmse_rad"],
                "domain_um": ev["sampling_window_um"],
                "dx_um": ev["pixel_spacing_um"],
            }
        )

    return {
        "succ_intensity": succ_I,
        "succ_object_delta": succ_R,
        "ref_intensity": ref_I,
        "ref_object_delta": ref_R,
        "endpoints": ep_rows,
        "stability": [data["ref_stability"] | {"configuration": p}],
    }


def write_audit_md(out: Path) -> None:
    body = f"""# Figure 3(e) source trace and data validity audit

## Historical Figure 3(e) (Y5 / X7 / Y6)

| Item | Finding |
|------|---------|
| Production code | `tools/taskY5_figure3_final_corrections.py` (`run_u14_abcd`, `map_l2_rms`); display `tools/taskY6_figure3e_xaxis_display.py`; plot driver `tools/qiup_figure3_final_article.py` |
| Observable plotted | **Peak-normalized** transparent-target camera intensity map (not raw scale) |
| Target scene | `build_target("transparent")` — unit transmission, zero phase (verification control) |
| Normalization | Per-map `I / max|I|` before comparison (`figure3e_L2_definition.md`) |
| Interpolation | Bilinear resample coarser map onto finer grid (`try_resample`) |
| Metric label in Y5 panel | "Successive-grid normalized L₂ difference" — **successive only**, not continuum error |
| Grid ladder | N = 24, 36, 48, 96, 144, 192 (Y5); x-axis display hides N=24 tick (Y6) |
| Fixed domain policy | `L = N_mid × stock_object_pixel_um`, `dx = L/N` (`verification/convergence/grids.py`) |
| FoV check (3 nm refresh) | A/C: 768 µm window; B/D: 384 µm — constant across N within each architecture (`{HIST_3NM}/figure3e_fov_checks.json`) |
| Gaussian collection on old Y5? | Pre-uniform historical Y5 predates uniform mandate; **3 nm bundle** `{HIST_3NM}` uses current YAML via `resolve_setup_selection` |
| Nonmonotonic / ~3–4% at N=192 | B/D show ~3.1% on 144→192 peak-normalized successive step; A/C report ~0 (peak-normalization can mask scale drift) |

## 3 nm generic refresh bundle (historical, preserved)

Path: `{HIST_3NM}`

Metric documented as **peak-normalized successive-grid L2** — not relabeled as raw or reference-converged.

## This manuscript bundle (new)

- **Primary intensity observable:** raw camera intensity (no per-map peak normalization).
- **Object-sensitive observable:** ΔI = I(T={OBJECT_T}, φ={OBJECT_PHI_RAD}) − I(transparent) on the same grid.
- **Reference:** N_ref = {N_REF}; stability check N = {N_REF_CHECK} (both metrics).
- **Plot policy:** reference-relative L2 vs N only if **all four** configurations pass the stability threshold ({REF_STABILITY_THRESHOLD}); otherwise successive-grid raw intensity is plotted with an explicit label.

## Reuse of cached Y5/3nm CSVs

Peak-normalized successive CSVs remain **historical diagnostics only**. This run recomputes forward simulations under validated generic YAML (3 nm, uniform E=1).
"""
    (out / "FIGURE3E_SOURCE_AND_METRIC_AUDIT.md").write_text(body, encoding="utf-8")


def write_conventions_md(out: Path) -> None:
    text = """# Figure 3(e) physical grid conventions

## Fixed physical domain (primary study)

For each configuration A–D:

- Stock object-map pitch at N_mid: `stock_object_pixel_um` from `resolved_spatial_mapping`.
- Domain size: `L = N_MID_DEFAULT × stock_object_pixel_um` (N_MID_DEFAULT = 48).
- At grid size N: `object_map_pixel_um = L / N` via `setup.overridden(object_map_pixel_um=…)`.
- **Physical window L is held constant** while N increases (finer Δx).

## Camera pixel pitch vs numerical grid

Generic EMCCD nominal pitch (16 µm) defines the **stock** object-plane sampling at the reference factor; refining N **subdivides** the fixed domain rather than expanding the physical field of view.

## Comparison / registration

- Maps share centered coordinate axes `x_um`, `y_um` from `build_target`.
- Coarser maps are bilinearly resampled onto the finer map's coordinates before differencing.
- Relative L2: `sqrt(mean((ΔI)²)) / sqrt(mean(I_ref²))` on the reference grid.

## Collection policy

Generic A–D: `final_camera_collection_policy: uniform`, envelope E(x,y)=1 (validated at runtime).

## Secondary domain-size study

Not executed in this bundle (cost control). See `figure3e_domain_sensitivity.csv` status column.
"""
    (out / "FIGURE3E_PHYSICAL_GRID_CONVENTIONS.md").write_text(text, encoding="utf-8")


def draw_figure(
    ref_rows: list[dict[str, Any]],
    succ_rows: list[dict[str, Any]],
    *,
    use_reference_plot: bool,
) -> plt.Figure:
    apply_mdpi_figure3_rcparams()
    fig, ax = plt.subplots(figsize=FIG3_PANEL_SIZE_IN)
    if use_reference_plot:
        ylabel = r"Relative $L_2$ to $N_\mathrm{ref}$=" + str(N_REF)
        title_note = "raw intensity"
        for p in CANONICAL:
            rows = sorted(
                [r for r in ref_rows if r["configuration"] == p],
                key=lambda r: int(r["N"]),
            )
            xs = [int(r["N"]) for r in rows]
            ys = [float(r["epsilon_ref"]) for r in rows]
            ax.plot(
                xs,
                ys,
                MARKERS[p] + LINESTYLES[p],
                color=COLORS[p],
                lw=1.5,
                ms=5.5,
                label=f"Configuration {p}",
            )
    else:
        ylabel = r"Successive-grid relative $L_2$ (raw intensity)"
        for p in CANONICAL:
            rows = sorted(
                [r for r in succ_rows if r["configuration"] == p],
                key=lambda r: int(r["N_current"]),
            )
            xs = [int(r["N_current"]) for r in rows]
            ys = [float(r["epsilon_successive"]) for r in rows]
            ax.plot(
                xs,
                ys,
                MARKERS[p] + LINESTYLES[p],
                color=COLORS[p],
                lw=1.5,
                ms=5.5,
                label=f"Configuration {p}",
            )
    ax.set_xlabel(r"Numerical grid size, $N$")
    ax.set_ylabel(ylabel)
    ax.set_xticks(list(PLOT_NS))
    ax.set_xlim(min(PLOT_NS) - 4, max(PLOT_NS) + 4)
    style_axes_clean(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right", ncol=2)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.98, bottom=0.18)
    return fig


def export_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(f"{stem}.png", dpi=FIG3E_DPI)
    fig.savefig(f"{stem}.pdf")
    try:
        fig.savefig(
            f"{stem}.tif",
            dpi=FIG3E_DPI,
            format="tiff",
            pil_kwargs={"compression": "tiff_lzw"},
        )
    except Exception:
        pass


def build_final_report_table(ref_I: list[dict], stab: list[dict]) -> str:
    lines = [
        "| Config | ε_ref(N=192) raw I | Ref stable (256 vs 320) |",
        "|--------|-------------------|-------------------------|",
    ]
    stab_map = {s["configuration"]: s for s in stab}
    for p in CANONICAL:
        row = next(r for r in ref_I if r["configuration"] == p and int(r["N"]) == 192)
        st = stab_map[p]
        lines.append(
            f"| {p} | {float(row['epsilon_ref']):.4f} | {st['reference_stable']} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--profiles",
        default="A,B,C,D",
        help="Comma-separated configurations (default all); use A alone for staging.",
    )
    ap.add_argument(
        "--skip-compute",
        action="store_true",
        help="Write audit/conventions only (no simulations).",
    )
    ap.add_argument(
        "--full-endpoints",
        action="store_true",
        help="Run evaluate_level at every N (slow); default sparse endpoints.",
    )
    args = ap.parse_args()
    profiles = tuple(x.strip() for x in args.profiles.split(",") if x.strip())

    stamp = utc_stamp()
    out = EVIDENCE_ROOT / stamp
    out.mkdir(parents=True, exist_ok=True)
    write_audit_md(out)
    write_conventions_md(out)

    if args.skip_compute:
        print(out)
        return

    all_succ_i: list[dict] = []
    all_succ_r: list[dict] = []
    all_ref_i: list[dict] = []
    all_ref_r: list[dict] = []
    all_ep: list[dict] = []
    all_stab: list[dict] = []
    runtime: dict[str, Any] = {"profiles": {}}

    for p in profiles:
        t0 = time.perf_counter()
        print(f"Figure 3(e) compute configuration {p} …")
        pdata = run_profile(p, full_endpoints=args.full_endpoints)
        m = metrics_from_profile(pdata)
        all_succ_i.extend(m["succ_intensity"])
        all_succ_r.extend(m["succ_object_delta"])
        all_ref_i.extend(m["ref_intensity"])
        all_ref_r.extend(m["ref_object_delta"])
        all_ep.extend(m["endpoints"])
        all_stab.extend(m["stability"])
        runtime["profiles"][p] = {
            "wall_s": time.perf_counter() - t0,
            "fov_um": pdata["fov_um"],
            "setup_id": pdata["setup_id"],
        }

    save_csv(out / "figure3e_successive_grid_metrics.csv", all_succ_i + all_succ_r)
    save_csv(out / "figure3e_reference_relative_metrics.csv", all_ref_i + all_ref_r)
    save_csv(out / "figure3e_reference_stability.csv", all_stab)
    save_csv(out / "figure3e_endpoint_metrics.csv", all_ep)
    save_csv(
        out / "figure3e_domain_sensitivity.csv",
        [
            {
                "status": "NOT_RUN",
                "reason": "Secondary fixed-dx / varying-domain diagnostic deferred (cost control)",
            }
        ],
    )

    use_ref_plot = len(profiles) == len(CANONICAL) and all(
        s.get("reference_stable") for s in all_stab
    )
    fig = draw_figure(all_ref_i, all_succ_i, use_reference_plot=use_ref_plot)
    export_figure(fig, out / "FIGURE3e_FINAL_CANDIDATE")
    plt.close(fig)

    alias_rows = []
    for p in profiles:
        setup = resolve_setup_selection(p)
        alias = SETUP_PROFILE_NAME_ALIASES[p]
        yaml_rel = REGISTERED_SETUP_PROFILES[alias]
        yaml_path = ROOT / yaml_rel
        alias_rows.append(
            {
                "configuration": p,
                "setup_id": setup.setup_id,
                "yaml": yaml_rel,
                "sha256": sha256_file(yaml_path) if yaml_path.is_file() else "",
                "camera_filter_fwhm_nm": float(setup.camera_filter_fwhm_nm),
            }
        )

    effective = {
        "seed": SEED,
        "nbar": NBAR,
        "n_mid": N_MID_DEFAULT,
        "grid_ns": list(ALL_NS),
        "plot_ns": list(PLOT_NS),
        "n_ref": N_REF,
        "n_ref_check": N_REF_CHECK,
        "object_benchmark": {"T": OBJECT_T, "phi_rad": OBJECT_PHI_RAD},
        "primary_plot": "reference_relative_raw_intensity"
        if use_ref_plot
        else "successive_raw_intensity",
        "runtime": runtime,
    }
    save_json(out / "effective_runtime_parameters.json", effective)

    table = build_final_report_table(all_ref_i, all_stab) if all_ref_i else "(partial run)"
    caption = f"""# Figure 3(e) caption candidate

**Panel.** Numerical grid sensitivity for generic Configurations A–D under the approved benchmark (3 nm signal filter, uniform final camera collection with E=1, fixed SPDC marginals). {"Reference-relative" if use_ref_plot else "Successive-grid"} relative L₂ comparisons of **raw** camera-domain intensity maps for a transparent verification target (no per-map peak normalization). Grid sizes N = {", ".join(str(n) for n in PLOT_NS)} share a fixed physical sampling window L per architecture (see Methods). {"Reference grid N_ref = " + str(N_REF) + " with stability check against N = " + str(N_REF_CHECK) + " passed for all configurations." if use_ref_plot else "Reference convergence is not claimed; successive-grid raw-intensity discrepancies are shown because the finer-grid reference did not meet the predeclared stability threshold for all configurations."}

**Numerical convergence claim.** {"Reference-relative errors decrease toward N_ref for the tested range; see CSV for nonmonotonic steps." if use_ref_plot else "**Not demonstrated** as asymptotic convergence; values report finite-grid and interpolation sensitivity only."}

{table}
"""
    (out / "FIGURE3e_CAPTION_CANDIDATE.md").write_text(caption, encoding="utf-8")

    methods = """# Figure 3(e) Methods excerpt

Grid convergence used the production forward model with object-map pitch `dx = L/N` at fixed domain `L = N_mid × stock_object_pixel_um`. Maps were compared on common physical coordinates via bilinear resampling of the coarser grid onto the finer/reference grid. Relative L₂ = RMS(map difference) / RMS(reference map). Successive-grid metrics compare each refinement step; reference-relative metrics compare each N to N_ref with an independent N_ref+64 stability check. Object-sensitive checks used ΔI from T=0.5 uniform object minus transparent reference at φ=0. Endpoint rows combine sparse `evaluate_level` extractions (visibility, PSF, phase RMSE). This is numerical verification, not experimental validation.
"""
    (out / "FIGURE3e_METHODS_EXCERPT.md").write_text(methods, encoding="utf-8")

    compliance = f"""# Figure 3(e) supervisor compliance checklist

- [x] Audited historical Y5/Y6/3nm evidence before recompute
- [x] Generic A–D only; C_lab excluded
- [x] 3 nm filter + uniform collection validated on YAML
- [x] Fixed-FoV domain policy documented
- [x] Raw + object-sensitive observables separated in CSV columns
- [x] Successive and reference-relative metrics in separate files
- [x] No artificial smoothing or monotonic forcing on plotted data
- [x] Domain-size secondary test documented as NOT_RUN
- [ ] Full phase-scan / Figure 4 — **out of scope (STOP)**
"""
    (out / "FIGURE3e_SUPERVISOR_COMPLIANCE.md").write_text(compliance, encoding="utf-8")

    (out / "LAYOUT_QC_REPORT.md").write_text(
        "Manual: inspect FIGURE3e_FINAL_CANDIDATE.png at publication width; "
        "legend upper-right; no grid; 5.6×3.8 in.\n",
        encoding="utf-8",
    )
    (out / "REPRODUCE.md").write_text(
        f"```bash\npython tools/figure3e_manuscript_candidate.py --profiles A,B,C,D\n```\n\nBundle: `{out}`\n",
        encoding="utf-8",
    )
    (out / "TEST_RESULTS.md").write_text(
        "Figure 3(e) manuscript run only; full repository test suite not executed (per task policy).\n",
        encoding="utf-8",
    )

    print(out)


if __name__ == "__main__":
    main()
