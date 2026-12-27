"""Recalculate the plotted Figure 3(e) values and independently check Table S5."""
import csv
from pathlib import Path
import numpy as np
from tools import figure3e_fixed_detector_evidence as grid


def paper_rows():
    """Only frozen step and transparent intensities enter the plotted metric."""
    if grid.sha256(grid.REFERENCE_MAPS) != grid.REFERENCE_MAPS_SHA256:
        raise ValueError("Figure 3(e) archived detector maps changed")
    rows = []
    with np.load(grid.REFERENCE_MAPS, allow_pickle=False) as data:
        for profile in grid.PROFILES:
            responses = {}
            for n in grid.N_NUM_LEVELS:
                key = f"{profile}_N{n}_detector_"
                responses[n] = data[key + "intensity"] - data[key + "transparent_intensity"]
            for n, response in responses.items():
                rows.append(dict(configuration=profile, N_num=n,
                                 response_relative_L2_vs_N240=grid._relative_l2(
                                     response, responses[grid.N_REFERENCE])))
    return rows


def replay_paper(folder):
    from tools.qiup_figure3_final_article import draw_panel_e_article
    import matplotlib.pyplot as plt
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows = paper_rows()
    if grid.sha256(grid.REFERENCE_DATA) != grid.REFERENCE_CSV_SHA256:
        raise ValueError("Figure 3(e) published table changed")
    field = "response_relative_L2_vs_N240"
    reference = {(r["configuration"], int(r["N_num"])): float(r[field])
                 for r in grid._read_csv(grid.REFERENCE_DATA)}
    if {(r["configuration"], r["N_num"]): r[field] for r in rows} != reference:
        raise AssertionError("Recalculated detector response differs from the paper")
    grid._save_csv(folder / "figure3e_from_intensities.csv", rows)
    fig, axis = plt.subplots(figsize=(5.6, 3.8), layout="constrained")
    draw_panel_e_article(axis, rows)
    fig.savefig(folder / "figure3e_from_intensities.pdf")
    plt.close(fig)
    return rows


def verify_s5(folder):
    """Simulate all four grids and compare raw arrays and both REV06 metrics."""
    source = grid.ROOT / "revision/REV-06_2_3_Final_Independent_Verification"
    def table(name):
        with (source / name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    ref = {(r["configuration"], int(r["N_num"])): float(r["E_N_rel_L2_vs_Nref"])
           for r in table("REV06_CONVERGENCE_RESULTS.csv") if int(r["N_num"]) != 576}
    adjacent = {(r["configuration"], int(r["N_a"]), int(r["N_b"])): float(r["S_Na_Nb_rel_L2"])
                for r in table("REV06_SUCCESSIVE_GRID_DIFFERENCES.csv")}
    limit = float(next(r["tolerance"] for r in table("REV06_FINAL_ACCEPTANCE_CRITERIA.csv")
                       if r["id"] == "CONV-L2"))
    rows = []
    with np.load(source / "arrays/REV06_convergence_detector_arrays.npz") as archived:
        for profile in grid.PROFILES:
            values = {}
            for n in (240, 336, 480, 576):
                result = grid._simulate_level(profile, n)
                for key, suffix in (("intensity", "detector_intensity"),
                                    ("clear_intensity", "detector_transparent_intensity"),
                                    ("response", "object_response_delta_intensity")):
                    np.testing.assert_array_equal(result[key], archived[f"{profile}_N{n}_{suffix}"])
                values[n] = result["response"]
            row = {"configuration": profile}
            for n, following in ((240, 336), (336, 480), (480, 576)):
                error = grid._relative_l2(values[n], values[576])
                delta = grid._relative_l2(values[n], values[following])
                if error != ref[profile, n] or delta != adjacent[profile, n, following]:
                    raise AssertionError(f"REV06 grid mismatch for {profile} at {n}")
                row[f"E{n}"] = error
                row[f"D{n}_{following}"] = delta
            if not row["E240"] < limit:
                raise AssertionError("REV06 convergence criterion failed")
            rows.append(row)
    grid._save_csv(Path(folder) / "table_s5_forward.csv", rows)
    return rows
