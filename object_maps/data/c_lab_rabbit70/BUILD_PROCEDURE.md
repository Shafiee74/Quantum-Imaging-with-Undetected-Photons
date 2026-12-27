# Rabbit70 physical mask — build and recovery procedure

## Physical definition

- Profile: `C_lab_rabbit70` / `config_c_lab_joint_spdc_rabbit70_v1`
- Object-plane size: **4.732 × 5.681 mm**
- Grid: 1024 × 1024 at 13 µm
- Raster support: 364 × 438 px, bbox columns 330–693, rows 293–730
- Pixel counts: 101762 ones, 946814 zeros
- Shape source: independent Y1 silhouette `evidence/taskY1_rabbit_ground_truth/data/frozen/mask_rabbit.npy`
- Scale rule: 70% of the largest isotropic physical scale whose predicted camera projection fits the signal 10%-peak support, with independent idler containment
- Signed geometrical magnification at Ms = Mi = 1: **−0.5225806451612903**

The Y1 caliper aperture 7.285 × 9.850 mm remains defined only by `configs/setup_config_c_lab_v1.yaml`.

## Frozen original file

October 28 metrics recorded:

- path: `object_maps/data/c_lab_rabbit70/mask_rabbit70.npy`
- SHA-256: `fe4f7dc50f0a9847a9f799f7e08b144e1d56bbcb3773659760194568675b8bc6`

The original uint8 file is available at `evidence/rabbit70/mask_rabbit70.npy`. Its recorded SHA-256 and pixel equality are checked by the loader.

## Recovered geometry-matched raster

The October 28 file `baseline_original_arrays.npz` contains key `mask_rabbit70`. That raster matches the recorded freeze geometry. Its float32 array SHA-256 is:

`6d7e20153d4aa7c9ff8098a363a3be2e06b23e3d7cc3f3fb0e16fea9c114762e`

The staged file `object_maps/data/c_lab_rabbit70/mask_rabbit70.npy` is a recovered serialization of that raster. It has identical pixels to the frozen original and a different dtype and file hash.

## Reproduce the staged mask

From a tree that contains the October 28 NPZ:

```text
python tools/recover_c_lab_rabbit70_mask.py --from-npz <path-to-baseline_original_arrays.npz>
```

Public reproduction without that NPZ:

```text
python tools/recover_c_lab_rabbit70_mask.py --verify-staged
```

The loader `object_maps/c_lab_rabbit70_object_map.py` checks shape, binary values, bbox, pixel count, and the float32 array hash before returning the mask.
