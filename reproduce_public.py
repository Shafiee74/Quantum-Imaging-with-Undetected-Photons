"""Public numerical replay from a clean Git checkout. Never read untracked lab files."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def grid():
    from tools import figure3e_fixed_detector_evidence as g
    import matplotlib.pyplot as plt
    base = Path("public_outputs/grid")
    g.generate_fixed_detector_evidence(base / "reference")
    g.generate_fixed_detector_evidence(base / "computed", replay_current_model=True)
    def table(name):
        with (base / name / g.CSV_NAME).open(encoding="utf-8-sig") as f:
            return {(r["configuration"], int(r["N_num"])): r for r in csv.DictReader(f)}
    ref, current = table("reference"), table("computed")
    if ref.keys() != current.keys() or len(ref) != 20:
        raise ValueError("Incomplete grid")
    field = "response_relative_L2_vs_N240"
    ns = g.N_NUM_LEVELS
    from tools.qiup_figure3_final_article import draw_panel_e_article
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, source, title in zip(axes, [ref, current], ["Published data", "Current model"]):
        draw_panel_e_article(ax, list(source.values()))
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(base / "comparison.png", dpi=180)
    report = g.compare_csv_to_validated_reference(base / "computed" / g.CSV_NAME)
    report["max_plotted_error"] = max(abs(float(ref[k][field])-float(current[k][field]))
                                    for k in ref if k[1] in ns)
    (base / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Maximum plotted difference", report["max_plotted_error"])
    return 0 if report["exact_numeric_match"] else 3


def main():
    os.chdir(ROOT)
    out = ROOT / "public_outputs"
    out.mkdir(exist_ok=True)
    # Keep archived evidence paths below the Windows path limit.
    if os.name == "nt" and len(str(out)) > 95:
        out = Path(tempfile.gettempdir())
    work = Path(tempfile.mkdtemp(prefix="qiup_", dir=out))
    print(work, flush=True)
    (ROOT / "public_outputs/last_run.txt").write_text(str(work), encoding="utf8")
    subprocess.run(["git", "checkout-index", "--all", "--prefix=" + work.as_posix() + "/"], check=True)
    for line in (work / "SHA256SUMS.txt").read_text().splitlines():
        if hashlib.sha256((work / line[66:]).read_bytes()).hexdigest() != line[:64]:
            raise ValueError(line[66:])
    commands = {
        "3a": "tools/figure3a_manuscript_final.py",
        "3b": "tools/figure3b_manuscript_candidate.py",
        "3c": "tools/figure3c_manuscript_candidate.py",
        "3d": "tools/figure3d_manuscript_candidate.py",
        "3e": "reproduce_public.py --grid",
        "4": "replay_figure4.py",
        "5a": "tools/generate_c_lab_figure5a_manuscript.py --theory-only",
        "5b": "tools/generate_c_lab_figure5b_manuscript.py --theory-only",
        "5plots": "tools/c_lab_figure5_publication.py --metrics-only --figure5a --figure5b-simulation-row --s-contrast-a",
        "6a": "tools/public_figure6a.py --public",
        "6b": "tools/public_figure6b.py",
        "rev06": "revision/REV-06_3b_Final_Scientific_Closure/rev06_3b_execute.py",
        "closure": "revision/REV-06_3b_Final_Scientific_Closure/rev06_3b_run_closure.py",
        "rev07": "revision/REV-07_4_Final_Spatial_Transfer_Closure/rev07_4_execute.py",
    }
    snapshot = {p: p.read_bytes() for p in (work / "revision").rglob("*.csv")}
    results = {}
    for key in ["3e","4","6a","6b","5a","5b","5plots","rev06","closure","rev07","3a","3b","3c","3d"]:
        with (work / (key+".log")).open("wb") as log:
            rc = subprocess.run([sys.executable, "-B", *commands[key].split()], cwd=work,
                                stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg")).returncode
        results[key] = "completed" if not rc else "reference mismatch" if key=="3e" and rc==3 else "failed"
        print(key, results[key], flush=True)
        (work / "results.json").write_text(json.dumps(results, indent=2))
    changes = {}
    for p, original in snapshot.items():
        if p.read_bytes() == original:
            continue
        old = list(csv.reader(original.decode("utf-8-sig").splitlines()))
        new = list(csv.reader(p.read_text(encoding="utf-8-sig").splitlines()))
        delta = []
        for a,b in zip(old,new,strict=True):
            for x,y in zip(a,b,strict=True):
                if x!=y:
                    try:
                        delta.append(abs(float(x)-float(y)))
                    except ValueError:
                        delta.append(float("inf"))
        changes[str(p.relative_to(work))] = max(delta,default=0)
    (work / "csv_deltas.json").write_text(json.dumps(changes, indent=2))
    return int(any(v!="completed" for v in results.values()) or any(x>1e-10 for x in changes.values()))


if __name__ == "__main__":
    sys.exit(grid() if sys.argv[1:] == ["--grid"] else main())
