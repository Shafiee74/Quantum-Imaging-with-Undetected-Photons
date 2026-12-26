#!/usr/bin/env python3
"""Figure 3(e) fixed-FOV numerical refinement — corrected sampling evidence."""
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

from benchmarks.targets import build_target
from setup_params import (
    resolve_setup_selection,
    validate_generic_benchmark_final_camera_collection,
    validate_generic_benchmark_spectral_filter,
)
from verification.convergence.definitions import NBAR, N_MID_DEFAULT, SEED
from verification.convergence.fixed_fov import (
    FixedFoVLevel,
    build_fixed_fov_levels,
    setup_for_fixed_fov,
    simulate_intensity_on_detector,
)
from verification.convergence.metrics import try_resample
from verification.figure3a_gain.mdpi_figure3_panel_style import (
    FIG3_PANEL_SIZE_IN,
    apply_mdpi_figure3_rcparams,
    style_axes_clean,
)
from verification.physics.u1_u9_runner import quiet_state

EVIDENCE_ROOT = ROOT / "evidence" / "figure3e_fixed_fov_corrected"
CANONICAL = ("A", "B", "C", "D")
N_CAM = N_MID_DEFAULT
NUM_NS = (48, 96, 144, 192)
PLOT_NS = (96, 144, 192)
N_REF = 384
N_REF_CHECK = 480
SUCCESSIVE = ((96, 144), (144, 192))
REF_STABILITY_THRESHOLD = 0.05
OBJECT_T = 0.5
COLORS = {"A": "#3a7ca5", "B": "#2a9d8f", "C": "#586e99", "D": "#e9c46a"}
MARKERS = {"A": "o", "B": "s", "C": "D", "D": "^"}
LINESTYLES = {"A": "-", "B": "--", "C": "-", "D": "-."}
FIG3E_DPI = 800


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


def rel_l2_maps(
    a: np.ndarray, ax: np.ndarray, ay: np.ndarray, b: np.ndarray, bx: np.ndarray, by: np.ndarray
) -> tuple[float, float]:
    a_on_b = try_resample(a, ax, ay, bx, by)
    diff = a_on_b - b
    rms_d = float(np.sqrt(np.mean(diff**2)))
    rms_r = float(np.sqrt(np.mean(b**2)))
    return (rms_d / rms_r if rms_r > 0 else float("nan"), rms_d)


def run_level_observables(
    level: FixedFoVLevel, *, seed: int
) -> dict[str, Any]:
    setup = setup_for_fixed_fov(level)
    state = quiet_state(setup, nbar=NBAR)
    tgt = build_target("transparent", level.n_num, pixel_um=level.object_pixel_um)
    light = simulate_intensity_on_detector(
        level, tgt.to_simulation_reference(), state, seed=seed
    )
    ref_obj = tgt.to_simulation_reference()
    n = level.n_num
    ref_obj["T"] = np.full((n, n), OBJECT_T, dtype=np.float32)
    ref_obj["phi"] = np.zeros((n, n), dtype=np.float32)
    ref_obj["O_i"] = (np.sqrt(OBJECT_T) * np.ones((n, n), dtype=np.complex64)).astype(
        np.complex64
    )
    obj = simulate_intensity_on_detector(level, ref_obj, state, seed=seed + 1)
    delta = obj["intensity_detector"] - light["intensity_detector"]
    return {
        **light,
        "intensity_delta": delta,
        "delta_std": float(np.std(delta)),
        "delta_mean": float(np.mean(delta)),
    }


def run_profile(profile: str) -> dict[str, Any]:
    setup = resolve_setup_selection(profile)
    validate_generic_benchmark_spectral_filter(setup)
    validate_generic_benchmark_final_camera_collection(setup)
    all_ns = tuple(sorted(set(NUM_NS + (N_REF, N_REF_CHECK))))
    levels = {lev.n_num: lev for lev in build_fixed_fov_levels(profile, all_ns, n_cam=N_CAM)}
    data: dict[int, dict[str, Any]] = {}
    for n, lev in levels.items():
        data[n] = run_level_observables(lev, seed=SEED)
    fov = levels[48].camera_fov_um
    ref = data[N_REF]
    ref_chk = data[N_REF_CHECK]
    stab_i, _ = rel_l2_maps(
        ref["intensity_detector"],
        ref["x_um"],
        ref["y_um"],
        ref_chk["intensity_detector"],
        ref_chk["x_um"],
        ref_chk["y_um"],
    )
    stab_d, _ = rel_l2_maps(
        ref["intensity_delta"],
        ref["x_um"],
        ref["y_um"],
        ref_chk["intensity_delta"],
        ref_chk["x_um"],
        ref_chk["y_um"],
    )
    ref_stable = bool(
        math.isfinite(stab_i)
        and math.isfinite(stab_d)
        and stab_i <= REF_STABILITY_THRESHOLD
        and stab_d <= REF_STABILITY_THRESHOLD
    )
    return {
        "profile": profile,
        "setup_id": setup.setup_id,
        "camera_fov_um": fov,
        "hardware_pixel_um": levels[48].hardware_pixel_um,
        "data": data,
        "ref_stability": {
            "N_ref": N_REF,
            "N_check": N_REF_CHECK,
            "epsilon_raw_intensity": stab_i,
            "epsilon_object_delta": stab_d,
            "threshold": REF_STABILITY_THRESHOLD,
            "reference_stable": ref_stable,
        },
    }


def metrics_from_run(run: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    p = run["profile"]
    data = run["data"]
    ref_stable = run["ref_stability"]["reference_stable"]
    ref_blk = data[N_REF]
    succ: list[dict] = []
    ref_rows: list[dict] = []
    grid_rows: list[dict] = []
    for n, blk in data.items():
        lev = blk["level"]
        grid_rows.append(
            {
                "configuration": p,
                "N_num": n,
                "N_cam": N_CAM,
                "camera_fov_um": lev["camera_fov_um"],
                "internal_camera_pixel_um": lev["internal_camera_pixel_um"],
                "object_domain_um": lev["object_domain_um"],
                "object_pixel_um": lev["object_pixel_um"],
                "hardware_pixel_um": lev["hardware_pixel_um"],
                "I_mean_detector": blk["I_mean"],
                "I_integral_detector": blk["I_integral_detector"],
                "I_integral_internal": blk["I_integral_internal"],
                "delta_std": blk["delta_std"],
                "V_50_50": blk["V_50_50"],
            }
        )
    for n_lo, n_hi in SUCCESSIVE:
        a, b = data[n_lo], data[n_hi]
        eps, _ = rel_l2_maps(
            a["intensity_delta"],
            a["x_um"],
            a["y_um"],
            b["intensity_delta"],
            b["x_um"],
            b["y_um"],
        )
        succ.append(
            {
                "configuration": p,
                "observable": "object_delta_on_fixed_detector",
                "N_previous": n_lo,
                "N_current": n_hi,
                "epsilon_successive": eps,
                "object_T": OBJECT_T,
            }
        )
    for n in PLOT_NS:
        blk = data[n]
        eps, abs_e = rel_l2_maps(
            blk["intensity_delta"],
            blk["x_um"],
            blk["y_um"],
            ref_blk["intensity_delta"],
            ref_blk["x_um"],
            ref_blk["y_um"],
        )
        ref_rows.append(
            {
                "configuration": p,
                "observable": "object_delta_on_fixed_detector",
                "N": n,
                "epsilon_ref": eps,
                "abs_rms": abs_e,
                "reference_stable_for_profile": ref_stable,
                "N_ref": N_REF,
            }
        )
    return {
        "grid": grid_rows,
        "successive": succ,
        "reference": ref_rows,
        "stability": [run["ref_stability"] | {"configuration": p}],
    }


def draw_figure(ref_rows: list[dict], succ_rows: list[dict], *, use_ref: bool) -> plt.Figure:
    apply_mdpi_figure3_rcparams()
    fig, ax = plt.subplots(figsize=FIG3_PANEL_SIZE_IN)
    if use_ref:
        ylabel = rf"Relative $L_2$ vs $N_\mathrm{{ref}}$={N_REF} ($\Delta I$, fixed 48×48 detector)"
        for p in CANONICAL:
            rows = sorted(
                [r for r in ref_rows if r["configuration"] == p], key=lambda r: int(r["N"])
            )
            ax.plot(
                [int(r["N"]) for r in rows],
                [float(r["epsilon_ref"]) for r in rows],
                MARKERS[p] + LINESTYLES[p],
                color=COLORS[p],
                lw=1.5,
                ms=5.5,
                label=f"Configuration {p}",
            )
    else:
        ylabel = r"Successive-grid $L_2$ ($\Delta I$, fixed detector)"
        for p in CANONICAL:
            rows = sorted(
                [r for r in succ_rows if r["configuration"] == p],
                key=lambda r: int(r["N_current"]),
            )
            ax.plot(
                [int(r["N_current"]) for r in rows],
                [float(r["epsilon_successive"]) for r in rows],
                MARKERS[p] + LINESTYLES[p],
                color=COLORS[p],
                lw=1.5,
                ms=5.5,
                label=f"Configuration {p}",
            )
    ax.set_xlabel(r"Internal numerical grid size, $N_\mathrm{num}$")
    ax.set_ylabel(ylabel)
    ax.set_xticks(list(PLOT_NS))
    style_axes_clean(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right", ncol=2)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.98, bottom=0.18)
    return fig


def export_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(f"{stem}.png", dpi=FIG3E_DPI)
    fig.savefig(f"{stem}.pdf")
    try:
        fig.savefig(f"{stem}.tif", dpi=FIG3E_DPI, format="tiff", pil_kwargs={"compression": "tiff_lzw"})
    except Exception:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", default="A,B,C,D")
    args = ap.parse_args()
    profiles = tuple(x.strip() for x in args.profiles.split(",") if x.strip())
    out = EVIDENCE_ROOT / utc_stamp()
    out.mkdir(parents=True, exist_ok=True)

    all_grid: list[dict] = []
    all_succ: list[dict] = []
    all_ref: list[dict] = []
    all_stab: list[dict] = []
    runtime: dict[str, float] = {}

    for p in profiles:
        t0 = time.perf_counter()
        print(f"Fixed-FoV Figure 3(e): {p} …")
        run = run_profile(p)
        m = metrics_from_run(run)
        all_grid.extend(m["grid"])
        all_succ.extend(m["successive"])
        all_ref.extend(m["reference"])
        all_stab.extend(m["stability"])
        runtime[p] = time.perf_counter() - t0

    save_csv(out / "figure3e_fixed_fov_grid_metrics.csv", all_grid)
    save_csv(out / "figure3e_successive_object_delta_metrics.csv", all_succ)
    save_csv(out / "figure3e_reference_relative_metrics.csv", all_ref)
    save_csv(out / "figure3e_reference_stability.csv", all_stab)

    use_ref_plot = len(profiles) == 4 and all(s["reference_stable"] for s in all_stab)
    fig = draw_figure(all_ref, all_succ, use_ref=use_ref_plot)
    export_figure(fig, out / "FIGURE3e_FIXED_FOV_CORRECTED")
    plt.close(fig)

    status = "PARTIAL"
    if use_ref_plot:
        status = "PARTIAL"
    caption_note = (
        "Numerical grid-sensitivity on a fixed 48×48 physical detector (16 µm pitch); "
        "observable ΔI = I(T=0.5) − I(transparent) on the hardware grid after internal refinement."
    )
    if not use_ref_plot:
        caption_note += " Reference grid did not meet stability threshold for all configurations; successive-grid metrics shown."

    (out / "FIGURE3e_CAPTION_CANDIDATE.md").write_text(
        f"# Figure 3(e) — fixed-FOV correction\n\n{caption_note}\n\nStatus: **{status}** (not asymptotic convergence unless independently validated).\n",
        encoding="utf-8",
    )
    (out / "CORRECTION_IMPLEMENTATION.md").write_text(
        """# Implemented correction (Figure 3e)

Per `Report/Figure3e_Technical_Report.docx`:

- **Root cause:** varying array size N expanded the physical camera window at fixed 16 µm pitch.
- **Fix:** opt-in `numerical_verification_internal_camera_pixel_um` decouples internal sampling from hardware `pixel_um`; `fixed_fov_detector_output_n` defines the physical detector count; area-bin internal maps onto the fixed hardware grid.
- **Files:** `setup_params.py` (pitch helpers), `optics.py` (internal pitch in phase/FF maps), `verification/convergence/fixed_fov.py`, this driver.

Legacy production unchanged when verification fields are unset.
""",
        encoding="utf-8",
    )
    (out / "effective_runtime_parameters.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "nbar": NBAR,
                "n_cam": N_CAM,
                "num_ns": list(NUM_NS),
                "n_ref": N_REF,
                "n_ref_check": N_REF_CHECK,
                "object_T": OBJECT_T,
                "runtime_s": runtime,
                "plot_policy": "reference_relative" if use_ref_plot else "successive",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "REPRODUCE.md").write_text(
        f"```bash\npython -m pytest tests/test_figure3e_fixed_fov.py -q\npython tools/figure3e_fixed_fov_corrected.py\n```\n\nBundle: `{out}`\n",
        encoding="utf-8",
    )
    (out / "SCIENTIFIC_INTERPRETATION.md").write_text(
        f"""# Scientific interpretation

- Fixed camera FOV: L_cam = {N_CAM} × hardware pitch (768 µm at 16 µm).
- Object-sensitive ΔI avoids the transparent-target insensitivity for A/C.
- Successive and reference-relative L2 are **not** continuum discretization errors.
- Reference stability threshold: {REF_STABILITY_THRESHOLD}.

See CSV files for actual ε values per configuration.
""",
        encoding="utf-8",
    )
    print(out)


if __name__ == "__main__":
    main()
