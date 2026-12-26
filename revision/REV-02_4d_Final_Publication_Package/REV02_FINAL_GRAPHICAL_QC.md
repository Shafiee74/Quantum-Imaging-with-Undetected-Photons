# REV02 final graphical QC

Time: 2026-12-23T08:35:16.292038+00:00

## Figure 6(b)
- [x] Exactly **2 rows × 4 columns** (simulation top, experimental bottom).
- [x] **No** radial-profile row; no overlays; no center markers; no colored borders; no figure suptitle.
- [x] Column labels: 0, 4.80, 7.16, 11.62 mm; row labels Simulation / Experimental.
- [x] Common FOV **4.992 mm** square (385 px), padding-free (`REV02_4d_CROP_BOUNDARIES.csv`) about REV-02.4b per-bin centroids; **1 mm** scale bars.

## Supplementary S_Axial
- [x] **Curves only** (no image tiles).
- [x] Normalization I/max(I); no background subtraction.
- [x] S_Axial_a: n=206 points, 0<=I_norm<=1 verified
- [x] S_Axial_b: n=192 points, 0<=I_norm<=1 verified
- [x] S_Axial_c: n=192 points, 0<=I_norm<=1 verified
- [x] S_Axial_d: n=192 points, 0<=I_norm<=1 verified

## Integrity
- [x] Source CSV SHA-256 unchanged (see integrity report).
- [x] No new automatic ring detection; no production edits.
- [x] All eight crops verified: no `numpy.pad` zero fill.
