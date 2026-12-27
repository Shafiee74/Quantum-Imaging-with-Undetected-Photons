#!/usr/bin/env python3
"""Publication Figure 5 and contrast/sensitivity reconstruction from stored inputs.

This script does not run a new forward-model simulation. Figure 5(a) uses the
verified Rabbit70 ROI-mean extrema and the accepted experimental means/SEMs.
Figure 5(b) redraws the simulation row from stored corrected display panels.
The experimental row requires unpublished TIFF frames and is not regenerated here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.publication_graphics_style import (
    CONFIGURATION_COLORS,
    CONFIGURATION_LINESTYLES,
    CONFIGURATION_MARKERS,
    apply_publication_graphics_style,
    style_reference_axes,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reproducibility" / "figure5"
OUT = ROOT / "public_outputs" / "figure5" / "rev12_5_publication"
LAMBDA_I_UM = 1.55
MECH_UM = np.array([0.0, 25.0, 50.0, 75.0], dtype=np.float64)
MECH_PHI = (4.0 * np.pi * MECH_UM / LAMBDA_I_UM) % (2.0 * np.pi)


def load_extrema() -> dict:
    data = json.loads((DATA / "Figure5a_Rabbit70_FourPhase.json").read_text(encoding="utf-8"))
    by_phi = {round(float(r["phi_rad"]), 12): r for r in data["four_nominal_phases"]}
    return {
        "no_object_min": float(by_phi[0.0]["forward_no_object"]),
        "no_object_max": float(by_phi[round(math.pi, 12)]["forward_no_object"]),
        "rabbit_min": float(by_phi[0.0]["forward_rabbit70"]),
        "rabbit_max": float(by_phi[round(math.pi, 12)]["forward_rabbit70"]),
    }


def load_experiment() -> dict:
    rows = list(csv.DictReader((DATA / "Figure5_experimental_ROI_summary.csv").open(encoding="utf-8")))
    out = {}
    for cond in ("no_object", "rabbit"):
        sel = [r for r in rows if r["condition"] == cond]
        out[cond] = (
            np.array([float(r["mean_adu"]) for r in sel]),
            np.array([float(r["sem_adu"]) for r in sel]),
        )
    return out


def harmonic(phi, i_min, i_max):
    a = 0.5 * (i_max + i_min)
    d = 0.5 * (i_max - i_min)
    return a - d * np.cos(phi)


def contrast(y):
    y = np.asarray(y, dtype=np.float64)
    return float((y.max() - y.min()) / (y.max() + y.min()))


def draw_figure5a() -> None:
    ext = load_extrema()
    exp = load_experiment()
    phi = np.linspace(0.0, 2.0 * np.pi, 721)
    fig, ax_left = plt.subplots(figsize=(12.0, 4.6))
    ax_left.plot(phi, harmonic(phi, ext["no_object_min"], ext["no_object_max"]), label="Simulation, no object")
    ax_left.plot(phi, harmonic(phi, ext["rabbit_min"], ext["rabbit_max"]), ls="--", label="Simulation, rabbit")
    ax_left.set_ylabel("Simulation ROI mean signal intensity (a.u.)")
    ax_left.set_xlabel(r"Interferometric phase $\varphi_z$ (rad)")
    ax_right = ax_left.twinx()
    ax_right.errorbar(MECH_PHI, exp["no_object"][0], yerr=exp["no_object"][1], fmt="o", label="Experimental, no object")
    ax_right.errorbar(MECH_PHI, exp["rabbit"][0], yerr=exp["rabbit"][1], fmt="^", label="Experimental, rabbit")
    ax_right.set_ylabel("Experimental ROI mean signal intensity (ADU/pixel)")
    ax_left.set_title("ROI mean signal intensity versus interferometric phase", loc="left")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "Fig 5a.pdf")
    fig.savefig(OUT / "Fig 5a.png", dpi=600)
    plt.close(fig)


def draw_figure5b_simulation_row() -> None:
    panels = np.load(DATA / "Figure5b_corrected_simulation_panels.npz")
    images = [panels["no_object_high"], panels["rabbit_high"], panels["no_object_low"], panels["rabbit_low"]]
    vmax = float(max(np.percentile(im, 99.5) for im in images))
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.8))
    titles = [
        "Theory — without object — high-signal",
        "Theory — with object — high-signal",
        "Theory — without object — low-signal",
        "Theory — with object — low-signal",
    ]
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image, cmap="gray", origin="upper", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "Fig 5b_simulation_row.pdf")
    fig.savefig(OUT / "Fig 5b_simulation_row.png", dpi=600)
    plt.close(fig)


S_CONTRAST_A_SIZE = (4.8, 3.6)
S_CONTRAST_A_MARGINS = {"left": 0.14, "right": 0.97, "top": 0.88, "bottom": 0.14}


def load_s_contrast_a_bootstrap() -> dict:
    rows = list(csv.DictReader((DATA / "S_Contrast_a_bootstrap.csv").open(encoding="utf-8")))
    if not rows:
        raise FileNotFoundError("S_Contrast_a_bootstrap.csv is required")
    row = rows[0]
    return {k: float(row[k]) if k not in {"policy", "frame_source", "note", "n_bootstrap"} else row[k] for k in row}


def draw_s_contrast_a(dest: Path | None = None) -> None:
    """Supplementary Figure S4(a); layout from REV-03.6c, REV-12.5 rabbit theory C4."""
    boot = load_s_contrast_a_bootstrap()
    dest = dest or (ROOT / "public_outputs" / "figure5" / "rev12_5_publication")
    apply_publication_graphics_style()
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 10,
            "lines.linewidth": 1.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    col_no, col_rb = "#3a7ca5", "#2a9d8f"
    fig, ax = plt.subplots(figsize=S_CONTRAST_A_SIZE)
    x0, x1 = 0.0, 1.0
    dx = 0.07
    sim_y = [float(boot["C_sim_mechanical4_no_object"]), float(boot["C_sim_mechanical4_rabbit"])]
    exp_y = [float(boot["C_exp_point_no_object"]), float(boot["C_exp_point_rabbit"])]
    exp_lo = [
        float(boot["C_exp_point_no_object"]) - float(boot["C_exp_bootstrap_ci2p5_no_object"]),
        float(boot["C_exp_point_rabbit"]) - float(boot["C_exp_bootstrap_ci2p5_rabbit"]),
    ]
    exp_hi = [
        float(boot["C_exp_bootstrap_ci97p5_no_object"]) - float(boot["C_exp_point_no_object"]),
        float(boot["C_exp_bootstrap_ci97p5_rabbit"]) - float(boot["C_exp_point_rabbit"]),
    ]
    ax.scatter(
        [x0 - dx, x1 - dx],
        sim_y,
        marker="s",
        s=42,
        color=[col_no, col_rb],
        zorder=3,
        label="Simulation (four-point sampling)",
    )
    ax.errorbar(
        [x0 + dx, x1 + dx],
        exp_y,
        yerr=[exp_lo, exp_hi],
        fmt="o",
        ms=6,
        color="#444444",
        ecolor="#444444",
        capsize=4,
        label="Experiment (95% bootstrap CI)",
    )
    ax.set_xticks([x0, x1], ["No object", "Rabbit"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel(r"Four-point modulation contrast, $C_4$")
    ax.set_xlabel("Object condition")
    ax.set_ylim(0, 1.08)
    style_reference_axes(ax)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.text(
        -0.12,
        1.04,
        "(a)",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        clip_on=False,
    )
    fig.subplots_adjust(**S_CONTRAST_A_MARGINS)
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / "S_Contrast_a.png", dpi=600, bbox_inches="tight")
    fig.savefig(dest / "S_Contrast_a.pdf", bbox_inches="tight")
    plt.close(fig)


def write_metrics() -> None:
    ext = load_extrema()
    exp = load_experiment()
    y_no = harmonic(MECH_PHI, ext["no_object_min"], ext["no_object_max"])
    y_rb = harmonic(MECH_PHI, ext["rabbit_min"], ext["rabbit_max"])
    report = {
        "extrema": ext,
        "harmonic": {
            "no_object_A": 0.5 * (ext["no_object_max"] + ext["no_object_min"]),
            "no_object_D": 0.5 * (ext["no_object_max"] - ext["no_object_min"]),
            "rabbit_A": 0.5 * (ext["rabbit_max"] + ext["rabbit_min"]),
            "rabbit_D": 0.5 * (ext["rabbit_max"] - ext["rabbit_min"]),
        },
        "contrast": {
            "no_object_full": (ext["no_object_max"] - ext["no_object_min"]) / (ext["no_object_max"] + ext["no_object_min"]),
            "rabbit_full": (ext["rabbit_max"] - ext["rabbit_min"]) / (ext["rabbit_max"] + ext["rabbit_min"]),
            "no_object_four": contrast(y_no),
            "rabbit_four": contrast(y_rb),
            "experimental_no_object": contrast(exp["no_object"][0]),
            "experimental_rabbit": contrast(exp["rabbit"][0]),
        },
        "wrapped_phases_rad": [float(x) for x in MECH_PHI],
    }
    report["four_position_theory"] = {}
    report["sensitivity"] = {}
    report["harmonic_vs_stored_curve"] = {}
    limits = load_s_contrast_a_bootstrap()
    curve = np.genfromtxt(DATA / "Figure5a_Rabbit70_Theory.csv", delimiter=",",
                          names=True, usecols=(0, 1, 2))
    offsets = np.deg2rad(np.arange(720) * 0.5)
    c = report["contrast"]
    rounded = {}
    for key, y, field in (("no_object", y_no, "I_minus_no_object"),
                          ("rabbit", y_rb, "I_minus_rabbit70")):
        report["four_position_theory"][key] = y.tolist()
        observed = exp[key][0]
        measured = c["experimental_" + key]
        simulated = c[key + "_four"]
        a = report["harmonic"][key + "_A"]
        d = report["harmonic"][key + "_D"]
        shifted = a - d * np.cos(MECH_PHI + offsets[:, None])
        minimum = float(np.min(np.ptp(shifted, axis=1) /
                               (shifted.max(axis=1) + shifted.min(axis=1))))
        upper = limits["C_exp_bootstrap_ci97p5_" + key]
        # Retain exact bootstrap endpoints. The package used five decimals.
        c["unrounded_bootstrap_gap_" + key] = simulated - upper
        for label, value, digits in (
            ("difference", simulated - measured, 4), ("ratio", simulated / measured, 2),
            ("offset_min", minimum, 2), ("bootstrap_gap", simulated - round(upper, 5), 4)):
            c[label + "_" + key] = float(value)
            rounded[label + "_" + key] = round(float(value), digits)
        c["full_minus_four_" + key] = c[key + "_full"] - simulated
        cosines = -np.cos(MECH_PHI)
        q = 2*a*measured / (d*(np.ptp(cosines) - measured*(cosines.max()+cosines.min())))
        sigma = math.sqrt(-2*math.log(q))
        alpha = np.ptp(observed) / np.ptp(y)
        background = observed.min() - alpha*y.min()
        for label, value, digits in (
            ("q_eq", q, 4), ("sigma_phi", sigma, 2),
            ("dz_rms_nm", sigma*LAMBDA_I_UM*1000/(4*np.pi), 0),
            ("B_eq", background, 0), ("B_over_alpha", background/alpha, 5),
            ("b", background/(alpha*a), 3), ("power_overlap", q*q, 3)):
            report["sensitivity"][label + "_" + key] = float(value)
            rounded[label + "_" + key] = round(float(value), digits)
        residual = curve[field] - (a - d*np.cos(curve["phi_rad"]))
        report["harmonic_vs_stored_curve"][key + "_max_abs"] = float(np.max(np.abs(residual)))
        rounded["A_" + key], rounded["D_" + key] = round(a, 6), round(d, 6)
    rounded.update({k: round(v, 5) for k,v in ext.items() if k != "no_object_min"})
    rounded["rabbit_full_contrast"] = round(c["rabbit_full"], 5)
    rounded["rabbit_four_contrast"] = round(c["rabbit_four"], 5)
    report["publication_rounding"] = rounded
    reference = json.loads((DATA / "Figure5_publication_metrics.json").read_text(encoding="utf-8"))
    for section, expected in reference.items():
        if isinstance(expected, dict):
            for name, value in expected.items():
                np.testing.assert_allclose(report[section][name], value, atol=1e-12, rtol=1e-12,
                                           err_msg=f"{section}.{name}")
        else:
            np.testing.assert_allclose(report[section], expected, atol=1e-12, rtol=1e-12)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "Figure5_publication_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--figure5a", action="store_true")
    parser.add_argument("--figure5b-simulation-row", action="store_true")
    parser.add_argument("--s-contrast-a", action="store_true")
    args = parser.parse_args()
    if args.metrics_only or not (args.figure5a or args.figure5b_simulation_row or args.s_contrast_a):
        write_metrics()
    if args.figure5a:
        draw_figure5a()
    if args.figure5b_simulation_row:
        draw_figure5b_simulation_row()
    if args.s_contrast_a:
        draw_s_contrast_a()


if __name__ == "__main__":
    main()
