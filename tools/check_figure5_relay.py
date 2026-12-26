"""Forward sensitivity on the fixed Figure 5 detector ROI. No camera data."""
import csv
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from setup_params import resolve_setup_selection, resolved_spatial_mapping
from tools.c_lab_figure5_theory_phase_scan import build_theory_roi
from tools.c_lab_isolated_pilot import run_forward_case
from tools.c_lab_isolated_pilot import DeltaKCalibrationState
from object_maps.c_lab_production_object_map import c_lab_rabbit_transmission_grid
from tools.z2.physics import ref_from_T


def archived_mask():
    """Frozen synthetic C_lab_Rabbit70_v1, already flipped in object coordinates."""
    import hashlib
    path = ROOT/'evidence/rabbit70/mask_rabbit70.npy'
    if hashlib.sha256(path.read_bytes()).hexdigest() != 'fe4f7dc50f0a9847a9f799f7e08b144e1d56bbcb3773659760194568675b8bc6':
        raise ValueError("Unexpected Rabbit70 asset")
    return np.load(path, allow_pickle=False)


def main():
    out = ROOT/'public_outputs/relay_sensitivity.csv'
    out.parent.mkdir(exist_ok=True)
    base = resolve_setup_selection('C_lab')
    phases = np.arange(4)*np.pi/2
    with out.open('w', newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['Mi','path_mm','M','condition','mean','cos','sin','contrast','ratio_to_exp','max_fit_residual'])
        for mi,path in [(2.,0.),(1.,0.)]:
            s=base.overridden(far_field_idler_relay_magnification=mi,delta_L_mm=path)
            mag=resolved_spatial_mapping(s)['signed_object_to_camera_magnification']
            roi,_=build_theory_roi(s,DeltaKCalibrationState(mode="theory"))
            if roi.sum()!=234498: raise ValueError("ROI differs from Supplement S5.5")
            for name,obj,exp in [('rabbit70_archive',archived_mask(),.18215360520204774),('rabbit',c_lab_rabbit_transmission_grid(s),.18215360520204774),
                                 ('clear',np.ones(roi.shape),.30855366188700134)]:
                ref=ref_from_T(obj.astype(np.float32))
                dk=DeltaKCalibrationState(mode='theory')
                frames = [run_forward_case(s.overridden(relative_interferometric_phase=float(p)),ref,dk,grid_n=1024)["I_minus"] for p in phases]
                y=np.array([im[roi].mean() for im in frames])
                import matplotlib.pyplot as plt
                fig,axes=plt.subplots(1,2,figsize=(7,3.8),layout="constrained")
                for ax,im,phase in zip(axes,frames[::2],['0','Ï€']):
                    ax.imshow(np.rot90(im,2),cmap="gray",vmin=0,vmax=max(m.max() for m in frames))
                    ax.set_title(f"Simulation  |  {name}  |  Ï† = {phase}")
                    ax.axis("off")
                    ax.plot([750,750+500/13],[942,942],lw=3,color="white")
                    ax.text(770,910,"500 Âµm",color="white",ha="center")
                fig.savefig(out.parent/f"simulated_{name}_Mi{mi:g}.png",dpi=180)
                plt.close(fig)
                X=np.column_stack((np.ones_like(phases),np.cos(phases),np.sin(phases)))
                a,b,c=np.linalg.lstsq(X,y,rcond=None)[0]
                contrast=np.hypot(b,c)/a
                row=[mi,path,mag,name,a,b,c,contrast,contrast/exp,max(abs(y-X@[a,b,c]))]
                writer.writerow(row)
                f.flush()
                print(row,flush=True)


if __name__=='__main__':
    main()
