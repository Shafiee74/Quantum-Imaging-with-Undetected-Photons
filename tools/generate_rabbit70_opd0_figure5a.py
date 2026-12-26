"""Simulation-only companion to the archived Figure 5. No TIFFs or fitted coefficients."""
from pathlib import Path
import sys
import csv
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.rabbit70_spatial_fix_validation import OUT, moments, resolve_setup_selection
from optics import resolve_forward


def encircled_energy_roi(envelope: np.ndarray, fraction: float = 0.90) -> tuple[np.ndarray, dict[str, float]]:
    """Fixed Figure-5 ROI: smallest centered disk enclosing 90% of N1+N2."""
    weight = np.clip(np.asarray(envelope, dtype=np.float64), 0.0, None)
    yy, xx = np.indices(weight.shape, dtype=np.float64)
    total = float(np.sum(weight))
    if total <= 0.0:
        raise ValueError("encircled-energy ROI requires positive moment weight")
    cx = float(np.sum(xx * weight) / total)
    cy = float(np.sum(yy * weight) / total)
    radius = np.hypot(xx - cx, yy - cy)
    order = np.argsort(radius.ravel())
    cumulative = np.cumsum(weight.ravel()[order])
    index = min(int(np.searchsorted(cumulative, fraction * total)), order.size - 1)
    radius_px = float(radius.ravel()[order[index]])
    roi = radius <= radius_px
    return roi, {
        "fraction": float(fraction),
        "center_x_px": cx,
        "center_y_px": cy,
        "radius_px": radius_px,
        "pixel_count": int(np.sum(roi)),
        "method": "smallest centered disk enclosing fraction of no-object N1+N2",
    }


def generate():
    OUT.mkdir(exist_ok=True, parents=True)
    clear, rabbit, october = moments()
    weights = clear["N1"] + clear["N2"]
    order = np.argsort(-weights.ravel(), kind="stable")
    energy = weights.ravel()[order].cumsum()
    count = int(energy.searchsorted(.9 * energy[-1])) + 1
    if count != 234498:
        raise ValueError(f"Unexpected manuscript ROI size {count}")
    roi = np.zeros_like(weights, dtype=bool)
    roi.flat[order[:count]] = True
    disk, _ = encircled_energy_roi(weights)
    phi = np.linspace(0, 2*np.pi, 361)
    phases = np.exp(1j*phi)
    fig, ax = plt.subplots(figsize=(7,4), layout="constrained")
    panels, axes = plt.subplots(2,2, figsize=(7,6.6), layout="constrained")
    fwd = resolve_forward(resolve_setup_selection(),1024)
    sigma = np.hypot(fwd.sigma_diffraction_px, fwd.sigma_aberration_px)
    data = {"phase_rad":phi}
    for i,(name,case) in enumerate([("Clear",clear),("Rabbit70",rabbit),("October",october)]):
        dc = case["N1"] + case["N2"]
        cross = 2*case["C12"]
        for label, region in [("manuscript",roi),("disk",disk)]:
            mean = dc[region].mean()
            amplitude = cross[region].mean()
            curve = mean - np.real(amplitude * phases)
            data[name+"_"+label] = curve
            print(name,label,int(region.sum()),"visibility",abs(amplitude)/mean)
            if label == "manuscript" and i < 2:
                ax.plot(phi/np.pi,curve,label=name)
        if i == 2:
            continue
        for j,phase in enumerate([np.pi,0.]):
            signal = dc - np.real(cross*np.exp(1j*phase))
            img = np.rot90(gaussian_filter(signal,sigma),2)[302:721,284:739]
            axis = axes[i,j]
            axis.imshow(img,cmap="gray",vmin=0,vmax=2*weights.max())
            axis.plot([25,25+500/13],[380,380],lw=3,color="white")
            axis.text(44,366,"500 µm",color="white",ha="center",fontsize=9)
            axis.set_title(f"{name}   |   "+("π" if not j else "0"))
            axis.axis("off")
    ax.set(xlabel="Phase / π",ylabel="Mean I− (mode units)",title="OPD zero  ·  Joint SPDC simulation")
    ax.legend()
    with (OUT/"phase_scan.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(data.keys())
        writer.writerows(zip(*data.values()))
    for figure,key in [(fig,"5a"),(panels,"5b")]:
        figure.savefig(OUT/f"simulation_{key}.png",dpi=250)
        plt.close(figure)


if __name__ == "__main__":
    generate()
