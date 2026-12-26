"""Validate the frozen synthetic object and compute independent conditioned moments."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.rabbit70_kernels import resolve_setup_selection, far_field_object_conditioned_transfer_from_spdc
from tools.c_lab_isolated_pilot import DeltaKCalibrationState, run_forward_case
from tools.z2.physics import ref_from_T

MASK_SHA256 = "fe4f7dc50f0a9847a9f799f7e08b144e1d56bbcb3773659760194568675b8bc6"
OUT = ROOT / "public_outputs" / "rabbit70"


def load_c_lab_rabbit70_object_map(setup):
    folder = ROOT / "evidence" / "rabbit70"
    path = folder / "mask_rabbit70.npy"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = json.loads((folder / "rabbit70_metadata.json").read_text())
    if digest != MASK_SHA256 or setup.object_map_pixel_um != metadata["grid_pitch_um"]:
        raise ValueError("Mask or pitch does not match the October freeze")
    mask = np.load(path, allow_pickle=False)
    if mask.shape != (1024, 1024) or set(np.unique(mask)) != {0, 1}:
        raise ValueError("Invalid binary mask")
    return dict(T=mask.astype(float), metadata=metadata, mask_sha256=digest)


def moments():
    from setup_params import resolved_spatial_mapping
    from optics import resolve_forward
    setup = resolve_setup_selection()
    mask = load_c_lab_rabbit70_object_map(setup)["T"]
    mapping = resolved_spatial_mapping(setup)
    sigma = resolve_forward(setup, 1024).sigma_spdc_px
    def forward(value):
        obj = np.full(mask.shape, value, dtype=np.float32)
        return run_forward_case(setup, ref_from_T(obj), DeltaKCalibrationState(mode="theory"), grid_n=1024)["cap"]
    # At fixed gain N2 is affine in intensity reflectance, C12 linear in
    # amplitude. Evaluate both endpoints through the unchanged release model.
    clear, blocked = forward(1), forward(0)
    np.testing.assert_allclose(clear["N1"], blocked["N1"], atol=1e-12)
    np.testing.assert_allclose(blocked["C12"], 0, atol=1e-12)
    def evaluate(geometry):
        transfer = far_field_object_conditioned_transfer_from_spdc(
            mask, setup, mapping=geometry, sigma_camera_px_override=sigma)
        n2 = blocked["N2"] + (clear["N2"] - blocked["N2"]) * transfer["intensity_transfer"]
        return dict(N1=clear["N1"], N2=n2, C12=clear["C12"] * transfer["field"])
    # Archived index scale from corrected_joint_spdc_metrics.json. Only
    # the diagnostic comparison uses this scale, never the active model.
    archived = dict(mapping, object_to_camera_index_scale=-0.517711071939855)
    return clear, evaluate(mapping), evaluate(archived)


if __name__ == "__main__":
    clear, rabbit, october = moments()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "moments.npz", **{k+"_"+name:v for name,case in
                        [("clear",clear),("rabbit",rabbit),("october",october)] for k,v in case.items() if k in ("N1","N2","C12")})
