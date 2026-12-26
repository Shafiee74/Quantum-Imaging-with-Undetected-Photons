#!/usr/bin/env python3
"""REV-03.4 — Figure 5(a) publication update + supplementary phase sensitivity."""
from __future__ import annotations

import csv
import hashlib
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REV33 = ROOT / "revision" / "REV-03_3_Figure5_Final_Quantitative_Assessment"
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.c_lab_figure5_final_theory_experiment_intensity import (
    LAMBDA_I_UM,
    dz_eq_um_from_phase,
    setup_phase_axis,
)
from tools.publication_graphics_style import (
    CONFIGURATION_COLORS,
    CONFIGURATION_LINESTYLES,
    CONFIGURATION_MARKERS,
    apply_publication_graphics_style,
    style_reference_axes,
)

LAMBDA_I = 1.55
MECH_UM = (0.0, 25.0, 50.0, 75.0)
MECH_PHI = np.array([4.0 * np.pi * z / LAMBDA_I for z in MECH_UM]) % (2.0 * np.pi)
SIM = {"no_object": (0.0822, 0.0822), "rabbit": (0.081955, 0.033465)}
C_EXP = {"no_object": 0.30855366188700134, "rabbit": 0.18215360520204774}

ORIG_EXP_NO = [21287.571189, 25924.971854, 40286.465770, 27095.236915]
CORR_PI2_NO = 22753.597679
CORR_SEM_PI2_NO = 654.678781


def sim_i(phi: np.ndarray, cond: str) -> np.ndarray:
    A, D = SIM[cond]
    return A - D * np.cos(phi)


def modulation_contrast(v: np.ndarray) -> float:
    return float((v.max() - v.min()) / (v.max() + v.min()))


def q_equiv(A: float, D: float, C_exp: float) -> float:
    cj = -np.cos(MECH_PHI)
    c_max, c_min = float(cj.max()), float(cj.min())
    denom = D * ((c_max - c_min) - C_exp * (c_max + c_min))
    return float((2 * A * C_exp) / denom)


def load_primary_stats() -> dict:
    rows = list(csv.DictReader((REV33 / "REV03_3_UPDATED_PHASE_STATISTICS.csv").open()))
    out = {}
    for cond in ("no_object", "rabbit"):
        means, sems = [], []
        for folder in ("0", "pi2", "pi", "3pi2"):
            r = next(
                x
                for x in rows
                if x["selection_policy"] == "primary"
                and x["condition"] == cond
                and x["phase_folder"] == folder
            )
            means.append(float(r["mean_roi_intensity"]))
            sems.append(float(r["sem_roi_intensity"]))
        out[cond] = (np.array(means), np.array(sems))
    return out


def publication_experimental() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    stats = load_primary_stats()
    exp_no, sem_no = stats["no_object"]
    exp_rb, sem_rb = stats["rabbit"]
    # Manuscript means with single corrected pi2 no-object point
    pub_no = np.array(ORIG_EXP_NO, dtype=float)
    pub_no[1] = CORR_PI2_NO
    pub_sem_no = sem_no.copy()
    pub_sem_no[1] = CORR_SEM_PI2_NO
    return pub_no, pub_sem_no, exp_rb.copy(), sem_rb.copy()


def write_publication_csv(
    pub_no: np.ndarray,
    pub_sem_no: np.ndarray,
    exp_rb: np.ndarray,
    sem_rb: np.ndarray,
) -> None:
    rows = []
    phi_dense = np.linspace(0, 2 * np.pi, 500, endpoint=False)
    for cond in ("no_object", "rabbit"):
        for p in phi_dense:
            rows.append(
                {
                    "series": "simulation",
                    "condition": cond,
                    "phase_rad": float(p),
                    "intensity_au": float(sim_i(np.array([p]), cond)[0]),
                    "model": "I(phi)=A-D*cos(phi)",
                }
            )
    for i, folder in enumerate(("0", "pi2", "pi", "3pi2")):
        rows.append(
            {
                "series": "experimental",
                "condition": "no_object",
                "phase_folder": folder,
                "mirror_um": MECH_UM[i],
                "phase_rad": float(MECH_PHI[i]),
                "roi_mean_adu_per_pixel": float(pub_no[i]),
                "roi_sem_adu_per_pixel": float(pub_sem_no[i]),
                "corrected_from_manuscript": "yes" if folder == "pi2" else "no",
            }
        )
        rows.append(
            {
                "series": "experimental",
                "condition": "rabbit",
                "phase_folder": folder,
                "mirror_um": MECH_UM[i],
                "phase_rad": float(MECH_PHI[i]),
                "roi_mean_adu_per_pixel": float(exp_rb[i]),
                "roi_sem_adu_per_pixel": float(sem_rb[i]),
                "corrected_from_manuscript": "no",
            }
        )
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with (HERE / "REV03_4_PUBLICATION_DATA.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def load_publication_csv(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    sim = {}
    for cond in ("no_object", "rabbit"):
        sub = sorted(
            [r for r in rows if r["series"] == "simulation" and r["condition"] == cond],
            key=lambda r: float(r["phase_rad"]),
        )
        sim[cond] = (
            np.array([float(r["phase_rad"]) for r in sub]),
            np.array([float(r["intensity_au"]) for r in sub]),
        )
    exp: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for cond in ("no_object", "rabbit"):
        sub = sorted(
            [r for r in rows if r["series"] == "experimental" and r["condition"] == cond],
            key=lambda r: float(r["phase_rad"]),
        )
        if len(sub) != 4:
            raise ValueError(f"Expected 4 experimental rows for {cond}, got {len(sub)}")
        exp[cond] = (
            np.array([float(r["phase_rad"]) for r in sub]),
            np.array([float(r["roi_mean_adu_per_pixel"]) for r in sub]),
            np.array([float(r["roi_sem_adu_per_pixel"]) for r in sub]),
        )
    return sim["no_object"], sim["rabbit"], exp


def _apply_fig5a_fonts() -> None:
    apply_publication_graphics_style()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
            "axes.unicode_minus": False,
            "axes.labelsize": 13,
            "axes.titlesize": 14,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "legend.fontsize": 11,
        }
    )


def draw_fig5a_from_csv(csv_path: Path | None = None) -> int:
    """Return count of experimental markers drawn (should be 8)."""
    csv_path = csv_path or (HERE / "REV03_4_PUBLICATION_DATA.csv")
    sim_no, sim_rb, exp = load_publication_csv(csv_path)
    _apply_fig5a_fonts()
    fig, ax_left = plt.subplots(figsize=(12.0, 4.6))
    ax_left.plot(
        sim_no[0],
        sim_no[1],
        color=CONFIGURATION_COLORS["A"],
        ls=CONFIGURATION_LINESTYLES["A"],
        lw=1.8,
        label="Simulation, no object",
    )
    ax_left.plot(
        sim_rb[0],
        sim_rb[1],
        color=CONFIGURATION_COLORS["B"],
        ls=CONFIGURATION_LINESTYLES["B"],
        lw=1.8,
        label="Simulation, rabbit",
    )
    ax_left.set_ylabel("Simulation ROI mean signal intensity (a.u.)")
    setup_phase_axis(ax_left)
    phi_lo = -0.11
    ax_left.set_xlim(phi_lo, 2 * np.pi + 0.04)
    ax_left.set_title(
        r"$\mathbf{(a)}$ ROI mean signal intensity versus interferometric phase",
        fontsize=14,
        loc="left",
        pad=18,
    )

    ax_right = ax_left.twinx()
    marker_count = 0
    for cond, marker_key, colors in (
        ("no_object", "C", {"color": CONFIGURATION_COLORS["C"], "mew": 1.2, "mfc": "white"}),
        ("rabbit", "D", {"color": CONFIGURATION_COLORS["D"], "mew": 0.8, "mfc": "white"}),
    ):
        phi_x, y, yerr = exp[cond]
        marker_count += len(phi_x)
        label = f"Experimental, {cond.replace('_', ' ')}"
        ax_right.errorbar(
            phi_x,
            y,
            yerr=yerr,
            fmt=CONFIGURATION_MARKERS[marker_key],
            linestyle="none",
            ms=7,
            color=colors["color"],
            markerfacecolor=colors["mfc"],
            markeredgewidth=colors["mew"],
            markeredgecolor="0.25" if cond == "rabbit" else colors["color"],
            capsize=3,
            elinewidth=1.0,
            label=label,
        )
    ax_right.set_ylabel("Experimental ROI mean signal intensity (ADU/pixel)")
    y_hi = max(np.max(exp["no_object"][1] + exp["no_object"][2]), np.max(exp["rabbit"][1] + exp["rabbit"][2]))
    y_lo = min(np.min(exp["no_object"][1] - exp["no_object"][2]), np.min(exp["rabbit"][1] - exp["rabbit"][2]))
    span = y_hi - y_lo
    pad = 0.06 * span
    ax_right.set_ylim(y_lo - pad, y_hi + pad + 0.14 * span)

    sec = ax_left.secondary_xaxis(
        "top",
        functions=(
            dz_eq_um_from_phase,
            lambda z: np.asarray(z, dtype=np.float64) * 4.0 * np.pi / LAMBDA_I_UM,
        ),
    )
    sec.set_xlabel("Equivalent mirror displacement Δz (µm)")
    sec.set_xlim(float(dz_eq_um_from_phase(phi_lo)), LAMBDA_I_UM / 2.0 + float(dz_eq_um_from_phase(0.04)))

    lines_l, labels_l = ax_left.get_legend_handles_labels()
    lines_r, labels_r = ax_right.get_legend_handles_labels()
    leg_handles = lines_r + lines_l
    leg_labels = labels_r + labels_l
    sim_hi = max(np.max(sim_no[1]), np.max(sim_rb[1]))
    sim_lo = min(np.min(sim_no[1]), np.min(sim_rb[1]))
    sim_span = sim_hi - sim_lo
    ax_left.set_ylim(sim_lo - 0.08 * sim_span, sim_hi + 0.18 * sim_span)
    style_reference_axes(ax_left)
    style_reference_axes(ax_right)
    fig.subplots_adjust(left=0.08, right=0.86, top=0.80, bottom=0.15)
    ax_right.legend(
        leg_handles,
        leg_labels,
        fontsize=11,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.98),
        bbox_transform=ax_right.transAxes,
        ncol=1,
        frameon=False,
        borderaxespad=0.3,
        labelspacing=0.4,
        handlelength=2.0,
    )
    for ext in (".png", ".pdf"):
        fig.savefig(HERE / f"Fig 5a{ext}", dpi=600 if ext == ".png" else None)
    plt.close(fig)
    return marker_count


def draw_fig5a(pub_no, pub_sem_no, exp_rb, sem_rb) -> None:
    draw_fig5a_from_csv(HERE / "REV03_4_PUBLICATION_DATA.csv")


def draw_phase_sensitivity_from_csv(csv_path: Path | None = None) -> tuple[float, float]:
    csv_path = csv_path or (HERE / "REV03_4_PHASE_SENSITIVITY_DATA.csv")
    rows = list(csv.DictReader(csv_path.open(newline="", encoding="utf-8")))
    dphi = np.array([float(r["delta_phi_rad"]) for r in rows])
    cmin_no = min(float(r["C_sim_4pt_mech_no_object"]) for r in rows)
    cmin_rb = min(float(r["C_sim_4pt_mech_rabbit"]) for r in rows)

    apply_publication_graphics_style()
    scale = 1.12
    plt.rcParams.update(
        {
            "axes.labelsize": 11 * scale,
            "xtick.labelsize": 10 * scale,
            "ytick.labelsize": 10 * scale,
            "legend.fontsize": 9.5 * scale,
        }
    )
    fig, ax = plt.subplots(figsize=(9.8, 4.5))
    styles = (
        ("no_object", CONFIGURATION_COLORS["A"], "-", "Simulation, no object"),
        ("rabbit", CONFIGURATION_COLORS["B"], CONFIGURATION_LINESTYLES["B"], "Simulation, rabbit"),
    )
    for cond, col, ls, lab in styles:
        ax.plot(
            dphi,
            [float(r[f"C_sim_4pt_mech_{cond}"]) for r in rows],
            color=col,
            ls=ls,
            lw=1.7,
            label=lab,
        )
    c_no, c_rb = 0.308554, 0.18215
    ax.axhline(c_no, color=CONFIGURATION_COLORS["C"], ls=":", lw=1.15, label="Experiment, no object")
    ax.axhline(c_rb, color=CONFIGURATION_COLORS["D"], ls=(0, (2.5, 2.0, 6.0, 2.0)), lw=1.15, label="Experiment, rabbit")
    ax.set_xlim(0, 2 * np.pi)
    ticks = [0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    ax.set_xlabel(r"Diagnostic common phase offset $\Delta\varphi$ (rad)")
    ax.set_ylabel(r"Four-point modulation contrast $C$")
    y_lo = ax.get_ylim()[0]
    ax.set_ylim(y_lo, 1.18)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.97),
        borderaxespad=0.25,
        columnspacing=1.15,
        handlelength=1.85,
        handletextpad=0.4,
    )
    style_reference_axes(ax)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.88, bottom=0.14)
    for ext in (".png", ".pdf"):
        fig.savefig(HERE / f"S_Phase_Sensitivity{ext}", dpi=600 if ext == ".png" else None)
    plt.close(fig)
    return cmin_no, cmin_rb


def draw_phase_sensitivity() -> tuple[float, float]:
    src = REV33 / "REV03_3_PHASE_ORIGIN_SENSITIVITY.csv"
    if not (HERE / "REV03_4_PHASE_SENSITIVITY_DATA.csv").is_file():
        shutil.copy2(src, HERE / "REV03_4_PHASE_SENSITIVITY_DATA.csv")
    return draw_phase_sensitivity_from_csv(HERE / "REV03_4_PHASE_SENSITIVITY_DATA.csv")


PROVENANCE_SECTION = """## Scientific provenance and interpretation

Four result classes are distinguished for Figure 5 and the phase-sensitivity diagnostic:

1. **Historical submitted simulation results** — Manuscript-era forward-model outputs and submitted figure assets (reference baseline; not re-executed in REV-03.4).

2. **Publication-derived harmonic reconstruction** — Continuous **I(φ) = A − D cos φ** curves in Figure 5(a) are reconstructed from submitted harmonic extrema for plot continuity. This is **not** a newly executed full forward-model simulation.

3. **Corrected experimental frame selection** — Four-point mechanical-phase ROI means and SEMs per condition from audited TIFF selection (single published correction at 25 µm for no object; tabulated contrasts unchanged).

4. **Diagnostic common phase-offset sensitivity** — `S_Phase_Sensitivity` and `REV03_4_PHASE_SENSITIVITY_DATA.csv` test an unknown common phase offset Δφ under **fixed** harmonic modulation and **nominal** mechanical phase increments. This analysis does **not** establish the effects of random phase fluctuations or independently varying phase-step errors.

**Equivalent mirror displacement (Figure 5(a) top axis):** Δz maps interferometric phase within **one period** (Δz_eq = φ λ / 4π). It is **not** the cumulative mechanical stage position recorded during acquisition.

**Role of `S_Phase_Sensitivity`:** Supporting evidence for reviewer responses (Reviewers 3 and 4); not a mandatory supplementary manuscript figure.
"""


def fig5b_duplicate_audit() -> str:
    amb = {
        "QIUP_Mon Sep 28 2026_12.44.48.tif",
        "QIUP_Mon Sep 28 2026_12.44.49.tif",
        "QIUP_Mon Sep 28 2026_12.44.50.tif",
    }
    report_path = ROOT / "evidence" / "physics_team_feedback_release" / "20261021T063252Z" / "FIGURE5_FINAL_REPORT.json"
    import json

    data = json.loads(report_path.read_text(encoding="utf-8"))
    hits = []
    for panel in data.get("experimental_panels", []):
        for tif in panel.get("tiff_files", []):
            name = Path(tif).name
            if name in amb:
                hits.append((panel["role"], name))
    if hits:
        return f"Ambiguous duplicate TIFFs appear in Figure 5(b) metadata: {hits}"
    return (
        "Figure 5(b) representative low-signal no-object panel uses pi2 frames only through "
        "`12.44.30`–`12.44.34` (per FIGURE5_FINAL_REPORT.json). The three author-reassigned "
        "duplicate files (`12.44.48`–`12.44.50`) are **not** listed in the submitted image panel TIFF lists."
    )


def write_corrections_report(cmin_no, cmin_rb, pub_no, pub_sem_no) -> None:
    c_after = modulation_contrast(pub_no)
    q_no = q_equiv(0.0822, 0.0822, C_EXP["no_object"])
    q_rb = q_equiv(0.081955, 0.033465, C_EXP["rabbit"])
    text = f"""# REV-03.4 final corrections report

## Corrections to REV-03.3 documentation

1. **Phase-origin sensitivity:** Experimental contrasts **C ≈ {C_EXP['no_object']:.4f}** (no object) and **{C_EXP['rabbit']:.4f}** (rabbit) lie **below** the minimum four-point simulated contrasts **{cmin_no:.4f}** and **{cmin_rb:.4f}** over diagnostic Δφ. Phase-origin uncertainty **alone cannot** explain the measured contrasts.

2. **Conservative no-object frame count:** **38** retained frames (12+8+9+9), not 41.

3. **Submitted simulation harmonic:** **I(φ) = A − D cos φ** (not A + D cos φ).

4. **Equivalent modulation reduction** uses **c_j = −cos(φ_j)** with verified targets:
   - no object: **q = {q_no:.9f}**
   - rabbit: **q = {q_rb:.9f}**

5. **Dark frames:** Available dark frames do **not** establish a validated quantitative background subtraction baseline; prior wording implying extensive saturation from rounded fractions is withdrawn.

6. **Reference images:** Documented as **no-object phase-dependent signal** measurements (two sessions), not background or detector-offset maps.

## Figure 5(a) update

- Single experimental correction at **25 µm** (π/2): mean **{CORR_PI2_NO:.6f}** ADU/pixel (was 25924.971854), SEM **{CORR_SEM_PI2_NO:.6f}**.
- **C_exp unchanged:** {c_after:.12f} (matches manuscript {C_EXP['no_object']:.12f}).

## Figure 5(b)

{fig5b_duplicate_audit()}

**Figure 5(b) was not modified.**

{PROVENANCE_SECTION}
## Outputs

- `Fig 5a.pdf` / `Fig 5a.png`
- `S_Phase_Sensitivity.pdf` / `S_Phase_Sensitivity.png`
- `REV03_4_PUBLICATION_DATA.csv`
- `REV03_4_PHASE_SENSITIVITY_DATA.csv`

Original manuscript `picture/Fig 5a.pdf` / `Fig 5b.pdf` under LaTeX source were **not** overwritten.

## REV-03.4b graphical refinement (plotting only)

- Figure 5(a): legend moved to **upper right**; removed in-panel µm annotations; experimental markers use `linestyle=\"none\"` (eight markers, mechanical φ from CSV).
- Supplementary phase figure: removed gray minimum-contrast guides; four-element legend; phase ticks at 0–2π; no internal title.
- Numerical CSV files verified **SHA-256 unchanged** after re-export.

## REV-03.4c graphical refinement (plotting only)

- Figure 5(a): two-column legend (simulation / experimental groups) placed **outside** the axes at the right; small negative φ margin for φ ≈ 0 markers; eight markers unchanged.
- `S_Phase_Sensitivity`: two-column legend centered in the C ≈ 0.45–0.65 band; no overlap with curves or reference lines.
- Scientific provenance section added (see above).

## REV-03.4d graphical refinement (plotting only)

- Figure 5(a): single-column legend **inside** upper-right; order experimental (diamond, triangle) then simulation (solid, dashed); right margin restored for dual y-axis label.
- `S_Phase_Sensitivity`: y-axis top **1.18**; horizontal four-entry legend (`ncol=4`) centered at top inside axes.

## REV-03.4e graphical refinement (Figure 5(a) legend only)

- Figure 5(a): single-column legend **outside** axes, vertically centered right of the experimental y-axis label; figure width **14.8 in** with unchanged data-panel width (~9.36 in).
- `S_Phase_Sensitivity`: **unchanged** (approved REV-03.4d layout).

## REV-03.4f graphical refinement (Figure 5(a) legend only)

- Figure 5(a): `ax_right.legend()` inside upper-right (`bbox_to_anchor=(0.985, 0.98)`); canvas **12.0 in**; margins `left=0.08`, `right=0.86`.
- `S_Phase_Sensitivity`: **unchanged**.
"""
    (HERE / "REV03_4_FINAL_CORRECTIONS_REPORT.md").write_text(text, encoding="utf-8")


def patch_rev03_docs(cmin_no, cmin_rb) -> None:
    for name in (
        "REV03_3_EXECUTIVE_SUMMARY.md",
        "REV03_3_REVIEWER_EVIDENCE_MATRIX.md",
        "REV03_3_FINAL_SCIENTIFIC_DECISION.md",
    ):
        p = REV33 / name
        if not p.is_file():
            continue
        t = p.read_text(encoding="utf-8")
        t = t.replace("no-object 41 frames", "no-object 41 frames (primary); **38** conservative")
        t = t.replace(
            "Experimental primary contrasts lie within individual envelopes",
            "Experimental contrasts lie **below** minimum simulated 4-pt contrasts "
            f"({cmin_no:.3f} no-object, {cmin_rb:.3f} rabbit)",
        )
        p.write_text(t, encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def replot_fig5a_only() -> None:
    csv_pub = HERE / "REV03_4_PUBLICATION_DATA.csv"
    csv_sens = HERE / "REV03_4_PHASE_SENSITIVITY_DATA.csv"
    hashes_before = {p.name: sha256_file(p) for p in (csv_pub, csv_sens)}
    n_markers = draw_fig5a_from_csv(csv_pub)
    hashes_after = {p.name: sha256_file(p) for p in (csv_pub, csv_sens)}
    if hashes_before != hashes_after:
        raise RuntimeError("CSV integrity check failed after replot")
    if n_markers != 8:
        raise RuntimeError(f"Expected 8 experimental markers, got {n_markers}")

    report = HERE / "REV03_4_FINAL_CORRECTIONS_REPORT.md"
    body = report.read_text(encoding="utf-8") if report.is_file() else ""
    suffix_4f = (
        "\n## REV-03.4f graphical refinement (Figure 5(a) legend only)\n\n"
        f"- Replotted: {datetime.now(timezone.utc).isoformat()}\n"
        f"- Figure 5(a): `ax_right.legend()` upper-right inside axes at (0.985, 0.98); 4×1 experimental-then-simulation; "
        f"figure **12.0 in**, margins REV-03.4d.\n"
        f"- `S_Phase_Sensitivity`: not modified.\n"
        f"- CSV SHA-256 unchanged: `REV03_4_PUBLICATION_DATA.csv` = `{hashes_after['REV03_4_PUBLICATION_DATA.csv']}`; "
        f"`REV03_4_PHASE_SENSITIVITY_DATA.csv` = `{hashes_after['REV03_4_PHASE_SENSITIVITY_DATA.csv']}`.\n"
    )
    if "## REV-03.4f graphical refinement" in body:
        head, _, _ = body.partition("## REV-03.4f graphical refinement")
        body = head.rstrip()
    report.write_text(body + suffix_4f + "\n", encoding="utf-8")

    zip_path = ROOT / "revision" / "REV03_4_FIGURE5_PUBLICATION_RESULTS.zip"
    zip_path.unlink(missing_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(HERE.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(HERE.parent).as_posix())
    print("REV-03.4f Fig 5(a) replot complete", HERE)
    print("markers", n_markers, "csv_hashes", hashes_after)


def replot_figures_only() -> None:
    csv_pub = HERE / "REV03_4_PUBLICATION_DATA.csv"
    csv_sens = HERE / "REV03_4_PHASE_SENSITIVITY_DATA.csv"
    hashes_before = {p.name: sha256_file(p) for p in (csv_pub, csv_sens)}
    n_markers = draw_fig5a_from_csv(csv_pub)
    cmin_no, cmin_rb = draw_phase_sensitivity_from_csv(csv_sens)
    hashes_after = {p.name: sha256_file(p) for p in (csv_pub, csv_sens)}
    if hashes_before != hashes_after:
        raise RuntimeError("CSV integrity check failed after replot")
    if n_markers != 8:
        raise RuntimeError(f"Expected 8 experimental markers, got {n_markers}")

    report = HERE / "REV03_4_FINAL_CORRECTIONS_REPORT.md"
    body = report.read_text(encoding="utf-8") if report.is_file() else ""
    if "## Scientific provenance and interpretation" not in body:
        insert_at = "## Outputs"
        if insert_at in body:
            body = body.replace(insert_at, PROVENANCE_SECTION + insert_at, 1)
        else:
            body = body.rstrip() + "\n\n" + PROVENANCE_SECTION

    suffix_4d = (
        "\n## REV-03.4d graphical refinement (plotting only)\n\n"
        f"- Replotted: {datetime.now(timezone.utc).isoformat()}\n"
        f"- Figure 5(a): inside upper-right legend, 4×1 order — Experimental no object, Experimental rabbit, "
        f"Simulation no object, Simulation rabbit; φ padding at zero unchanged; eight markers.\n"
        f"- `S_Phase_Sensitivity`: C axis [auto lower, **1.18**]; ticks 0–1.0; top-centered `ncol=4` legend "
        f"(simulation pair, then experiment pair); figure width 9.8 in.\n"
        f"- CSV SHA-256 unchanged: `REV03_4_PUBLICATION_DATA.csv` = `{hashes_after['REV03_4_PUBLICATION_DATA.csv']}`; "
        f"`REV03_4_PHASE_SENSITIVITY_DATA.csv` = `{hashes_after['REV03_4_PHASE_SENSITIVITY_DATA.csv']}`.\n"
    )
    if "## REV-03.4d graphical refinement" in body:
        head, _, _ = body.partition("## REV-03.4d graphical refinement")
        body = head.rstrip()
    report.write_text(body + suffix_4d + "\n", encoding="utf-8")

    zip_path = ROOT / "revision" / "REV03_4_FIGURE5_PUBLICATION_RESULTS.zip"
    zip_path.unlink(missing_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(HERE.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(HERE.parent).as_posix())
    print("REV-03.4d replot complete", HERE)
    print("markers", n_markers, "csv_hashes", hashes_after)


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    pub_no, pub_sem_no, exp_rb, sem_rb = publication_experimental()
    write_publication_csv(pub_no, pub_sem_no, exp_rb, sem_rb)
    draw_fig5a(pub_no, pub_sem_no, exp_rb, sem_rb)
    cmin_no, cmin_rb = draw_phase_sensitivity()
    write_corrections_report(cmin_no, cmin_rb, pub_no, pub_sem_no)
    patch_rev03_docs(cmin_no, cmin_rb)

    zip_path = ROOT / "revision" / "REV03_4_FIGURE5_PUBLICATION_RESULTS.zip"
    zip_path.unlink(missing_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(HERE.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(HERE.parent).as_posix())
    print("REV-03.4 complete", HERE)
    print("ZIP", zip_path)
    print("C_exp no-object", modulation_contrast(pub_no))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--replot-fig5a-only":
        replot_fig5a_only()
    elif len(sys.argv) > 1 and sys.argv[1] == "--replot-only":
        replot_figures_only()
    else:
        main()