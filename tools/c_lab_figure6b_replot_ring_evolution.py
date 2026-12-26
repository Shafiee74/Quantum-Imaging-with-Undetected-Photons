#!/usr/bin/env python3
"""Replot ring-radius curves with radius-rank continuity (no CSV regen)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.c_lab_figure6b_publication_helpers import Z_EFF_MM

EV = ROOT / "evidence" / "c_lab_figure6b_theoretical_ring_evolution" / "20261017T124428Z"


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def rank_curves(
    rows: list[dict],
    z_grid: np.ndarray,
    kind: str,
    *,
    max_jump: float = 0.45,
    min_bright_mm: float = 0.35,
) -> dict[int, tuple[list[float], list[float]]]:
    out: dict[int, tuple[list[float], list[float]]] = {k: ([], []) for k in range(1, 6)}
    prev: dict[int, float | None] = {k: None for k in range(1, 6)}
    for z_eff in z_grid:
        if z_eff < 0.05:
            continue
        radii = sorted(
            float(r["radius_mm"])
            for r in rows
            if r.get("ring_type") == kind
            and r.get("radius_mm") not in ("", None)
            and abs(float(r["z_eff_mm"]) - z_eff) < 1e-3
        )
        if kind == "bright":
            radii = [r for r in radii if r >= min_bright_mm]
        for k in range(1, 6):
            xs, ys = out[k]
            if len(radii) >= k:
                rho = radii[k - 1]
                if prev[k] is not None and abs(rho - prev[k]) > max_jump:
                    xs.append(float("nan"))
                    ys.append(float("nan"))
                xs.append(float(z_eff))
                ys.append(rho)
                prev[k] = rho
            else:
                prev[k] = None
    return out


def main() -> None:
    rows = load_rows(EV / "THEORY_RING_RADII.csv")
    z_grid = np.unique([float(r["z_eff_mm"]) for r in rows if r.get("radius_mm")])
    z_grid.sort()

    fig, ax = plt.subplots(figsize=(8, 5))
    colors_b = ["C0", "C1", "C2", "C3", "C4"]
    bright = rank_curves(rows, z_grid, "bright")
    for k in range(1, 5):
        xs, ys = bright[k]
        if xs:
            ax.plot(xs, ys, "-o", color=colors_b[k - 1], label=f"Bright ring {k} (inner→outer rank)", ms=3, lw=1.2)
    dark = rank_curves(rows, z_grid, "dark", max_jump=0.5, min_bright_mm=0.0)
    for k in range(1, 4):
        xs, ys = dark[k]
        if xs:
            ax.plot(xs, ys, "--", color="gray", alpha=0.7, label="Dark rings (rank)" if k == 1 else None, lw=1.0)
    for zr in Z_EFF_MM:
        ax.axvline(zr, color="k", alpha=0.12, lw=0.8)
    ax.set_xlabel(r"Effective axial defocus $\Delta z_{\mathrm{eff}}$ (mm)")
    ax.set_ylabel(r"Ring radius $\rho$ (mm)")
    ax.set_title("Theoretical ring radii vs effective defocus (I+)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(EV / "THEORY_RING_RADIUS_VS_DEFOCUS.png", dpi=220, bbox_inches="tight")
    fig.savefig(EV / "THEORY_RING_RADIUS_VS_DEFOCUS.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Replotted", EV)


if __name__ == "__main__":
    main()
