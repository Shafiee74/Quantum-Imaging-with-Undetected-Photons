#!/usr/bin/env python3
"""Figure 3(e) object-sensitive (knife-edge R) fixed-FOV validation."""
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
from setup_params import resolve_setup_selection, resolved_spatial_mapping
from simulate import simulate_forward
from verification.convergence.definitions import NBAR, N_MID_DEFAULT, SEED
from verification.convergence.fixed_fov import (
    build_fixed_fov_levels,
    setup_for_fixed_fov,
    simulate_intensity_on_detector,
)
from verification.convergence.grids import build_explicit_n_ladder, setup_for_level
from verification.convergence.metrics import try_resample
from verification.convergence.object_sensitive import (
    edge_roi_mask,
    esf_width_um,
    sensitivity_diagnostics,
    simulate_knife_R_on_detector,
    weighted_rel_l2,
)
from verification.figure3a_gain.mdpi_figure3_panel_style import (
    FIG3_PANEL_SIZE_IN,
    apply_mdpi_figure3_rcparams,
    style_axes_clean,
)
from verification.physics.u1_u9_runner import quiet_state
from verification.resolution.quantities import intensity_map_from_result

EVIDENCE_ROOT = ROOT / "evidence" / "figure3e_object_sensitive_final"
CANONICAL = ("A", "B", "C", "D")
N_CAM = N_MID_DEFAULT
LADDER = (96, 144, 192)
PLOT_NS = LADDER
N_REF = 384
N_REF_CHECK = 480
REF_STAB_THRESH = 0.05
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


def run_pilot_ac() -> tuple[bool, list[dict[str, Any]]]:
    rows: list[dict] = []
    ok = True
    for profile in ("A", "C"):
        for n in (96, 192):
            lev = build_fixed_fov_levels(profile, (n,), n_cam=N_CAM)[0]
            run = simulate_knife_R_on_detector(lev, profile=profile)
            diag = sensitivity_diagnostics(run)
            row = {
                "phase": "pilot",
                "configuration": profile,
                "N_num": n,
                **diag,
            }
            rows.append(row)
            if not diag["passes_spatial_sensitivity"]:
                ok = False
    return ok, rows


def run_profile(profile: str) -> dict[str, Any]:
    ns = tuple(sorted(set(LADDER + (N_REF, N_REF_CHECK))))
    levels = {n: build_fixed_fov_levels(profile, (n,), n_cam=N_CAM)[0] for n in ns}
    runs: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()
    for n, lev in levels.items():
        runs[n] = simulate_knife_R_on_detector(lev, profile=profile)
    wall = time.perf_counter() - t0
    ref = runs[N_REF]
    chk = runs[N_REF_CHECK]
    mask_full = ref["valid_mask"] & chk["valid_mask"]
    stab = weighted_rel_l2(chk["R"], ref["R"], mask_full)
    roi = edge_roi_mask(ref["x_obj_um"]) & mask_full
    stab_roi = weighted_rel_l2(chk["R"], ref["R"], roi)
    ref_stable = bool(math.isfinite(stab) and stab <= REF_STAB_THRESH)
    return {
        "profile": profile,
        "runs": runs,
        "runtime_s": wall,
        "ref_stability": {
            "N_ref": N_REF,
            "N_check": N_REF_CHECK,
            "epsilon_R_full_valid": stab,
            "epsilon_R_edge_roi": stab_roi,
            "reference_stable": ref_stable,
        },
    }


def metrics_table(pdata: dict[str, Any]) -> list[dict[str, Any]]:
    p = pdata["profile"]
    ref = pdata["runs"][N_REF]
    rows: list[dict] = []
    mask_roi = edge_roi_mask(ref["x_obj_um"]) & ref["valid_mask"]
    for n in LADDER:
        run = pdata["runs"][n]
        lev = run["level"]
        m_full = ref["valid_mask"] & run["valid_mask"]
        m_roi = mask_roi & run["valid_mask"]
        eps_full = weighted_rel_l2(run["R"], ref["R"], m_full)
        eps_roi = weighted_rel_l2(run["R"], ref["R"], m_roi)
        esf = esf_width_um(run["R"], run["x_obj_um"], run["valid_mask"])
        rows.append(
            {
                "configuration": p,
                "N_num": n,
                "N_cam": N_CAM,
                "camera_fov_um": lev["camera_fov_um"],
                "internal_camera_pixel_um": lev["internal_camera_pixel_um"],
                "hardware_pixel_um": lev["hardware_pixel_um"],
                "object_domain_um": lev["object_domain_um"],
                "object_pixel_um": lev["object_pixel_um"],
                "valid_pixel_count": run["valid_pixel_count"],
                "valid_fraction": run["valid_fraction"],
                "epsilon_R_full_valid": eps_full,
                "epsilon_R_edge_roi": eps_roi,
                "esf_10_90_um": esf,
                "R_std": float(np.nanstd(run["R"])),
                "N_ref": N_REF,
            }
        )
    return rows


def production_parity_report() -> list[dict[str, Any]]:
    rows: list[dict] = []
    for profile in CANONICAL:
        legacy = build_explicit_n_ladder(profile, (48,), n_mid=N_MID_DEFAULT)[0]
        setup_leg = setup_for_level(profile, legacy)
        tgt = build_target("transparent", 48, pixel_um=legacy.pixel_um)
        state = quiet_state(setup_leg, nbar=NBAR)
        r = simulate_forward(tgt.to_simulation_reference(), state, seed=SEED, detector_noise=False)
        i_leg = intensity_map_from_result(r)
        ff = build_fixed_fov_levels(profile, (48,), n_cam=N_CAM)[0]
        state_ff = quiet_state(setup_for_fixed_fov(ff), nbar=NBAR)
        out = simulate_intensity_on_detector(
            ff, tgt.to_simulation_reference(), state_ff, seed=SEED
        )
        i_ff = out["intensity_detector"]
        diff = i_ff - i_leg
        rms_d = float(np.sqrt(np.mean(diff**2)))
        rms_r = float(np.sqrt(np.mean(i_leg**2)))
        rel = rms_d / rms_r if rms_r > 0 else float("nan")
        sm = resolved_spatial_mapping(setup_leg)
        rows.append(
            {
                "configuration": profile,
                "observable": "transparent_single_frame_N48",
                "legacy_fov_camera_um": 48 * float(sm["camera_pixel_um"]),
                "fixed_fov_camera_um": ff.camera_fov_um,
                "abs_rms": rms_d,
                "relative_L2": rel,
                "interpretation": (
                    "N_num=N_cam=48; internal pitch equals hardware pitch; "
                    "residual reflects dual-path sampling/binning conventions not active at parity point"
                ),
            }
        )
    return rows


def draw_figure(metric_rows: list[dict[str, Any]]) -> plt.Figure:
    apply_mdpi_figure3_rcparams()
    fig, ax = plt.subplots(figsize=FIG3_PANEL_SIZE_IN)
    for p in CANONICAL:
        rows = sorted(
            [r for r in metric_rows if r["configuration"] == p], key=lambda r: int(r["N_num"])
        )
        ax.plot(
            [int(r["N_num"]) for r in rows],
            [float(r["epsilon_R_edge_roi"]) for r in rows],
            MARKERS[p] + LINESTYLES[p],
            color=COLORS[p],
            lw=1.5,
            ms=5.5,
            label=f"Configuration {p}",
        )
    ax.set_xlabel(r"Internal numerical grid size, $N_\mathrm{num}$")
    ax.set_ylabel(r"Relative spatial $L_2$ vs $N_\mathrm{ref}$=384 ($R$, edge ROI)")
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
    ap.add_argument("--pilot-only", action="store_true")
    args = ap.parse_args()
    out = EVIDENCE_ROOT / utc_stamp()
    out.mkdir(parents=True, exist_ok=True)

    pilot_ok, pilot_rows = run_pilot_ac()
    save_csv(out / "pilot_AC_sensitivity.csv", pilot_rows)
    (out / "pilot_AC_result.json").write_text(
        json.dumps({"passes": pilot_ok, "profiles": ["A", "C"], "N": [96, 192]}, indent=2),
        encoding="utf-8",
    )
    if not pilot_ok:
        (out / "SCIENTIFIC_STATUS.md").write_text(
            "# BLOCKED\n\nA/C knife-edge pilot failed spatial-sensitivity gates. Full ladder not run.\n",
            encoding="utf-8",
        )
        print(out)
        return
    if args.pilot_only:
        print(out)
        return

    all_metrics: list[dict] = []
    stab_rows: list[dict] = []
    runtime: dict[str, float] = {}
    all_sensitive = True
    for p in CANONICAL:
        pdata = run_profile(p)
        runtime[p] = pdata["runtime_s"]
        m = metrics_table(pdata)
        all_metrics.extend(m)
        stab = pdata["ref_stability"]
        stab_rows.append({"configuration": p, **stab})
        diag = sensitivity_diagnostics(pdata["runs"][192])
        if not diag["passes_spatial_sensitivity"]:
            all_sensitive = False

    save_csv(out / "figure3e_R_reference_relative_metrics.csv", all_metrics)
    save_csv(out / "figure3e_reference_stability.csv", stab_rows)
    save_csv(out / "production_parity_N48.csv", production_parity_report())

    ref_stable_all = all(s["reference_stable"] for s in stab_rows)
    generate_fig = all_sensitive and ref_stable_all

    if generate_fig:
        fig = draw_figure(all_metrics)
        export_figure(fig, out / "FIGURE3e_OBJECT_SENSITIVE_FINAL")
        plt.close(fig)

    status = "PARTIAL"
    if generate_fig and all(
        float(r["epsilon_R_edge_roi"]) < 0.05
        for r in all_metrics
        if int(r["N_num"]) == 192
    ):
        status = "PASS"
    if not all_sensitive:
        status = "BLOCKED" if not pilot_ok else "PARTIAL"

    (out / "SCIENTIFIC_STATUS.md").write_text(
        f"""# Scientific status: **{status}**

- Fixed-FOV correction: unchanged from prior bundle.
- Observable: knife-edge **R** = A_mod^obj / A_mod^ref (four-step, 5% validity mask).
- Pilot A/C: **{'PASS' if pilot_ok else 'FAIL'}**.
- All four spatially sensitive at N=192: **{all_sensitive}**.
- Reference stable (384 vs 480): **{ref_stable_all}**.
- Figure generated: **{generate_fig}**.

Claim: **numerical grid-sensitivity / stabilization relative to N_ref=384**, not asymptotic continuum convergence unless independently validated.
""",
        encoding="utf-8",
    )
    (out / "REPRODUCE.md").write_text(
        f"```bash\npython tools/figure3e_object_sensitive_final.py --pilot-only\npython tools/figure3e_object_sensitive_final.py\npython -m pytest tests/test_figure3e_object_sensitive.py -q\n```\n\nBundle: `{out}`\n",
        encoding="utf-8",
    )
    (out / "MODIFIED_FILES.md").write_text(
        """| File | Role |
|------|------|
| `verification/convergence/object_sensitive.py` | Knife-edge R on fixed detector |
| `tools/figure3e_object_sensitive_final.py` | This evidence driver |
| `tests/test_figure3e_object_sensitive.py` | Pilot + metrics tests |
""",
        encoding="utf-8",
    )
    save_json = out / "effective_runtime_parameters.json"
    save_json.write_text(
        json.dumps(
            {"seed": SEED, "nbar": NBAR, "n_cam": N_CAM, "ladder": list(LADDER), "n_ref": N_REF, "runtime_s": runtime},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(out)


if __name__ == "__main__":
    main()
