# Figure provenance and reproducibility checks

Run from the repository root with the project dependencies. Diagnostic outputs are separate from publication references. No optical defaults or reference intensities were changed.

## REV12.6 Figure 5 reproduction

Use the following commands at the repository root. Outputs go to `public_outputs/figure5`.

```cmd
python tools/generate_c_lab_figure5a_manuscript.py --theory-only
python tools/generate_c_lab_figure5b_manuscript.py --theory-only
python tools/c_lab_figure5_publication.py --metrics-only --figure5a --figure5b-simulation-row --s-contrast-a
```

The first two commands compute new intensities for the registered C_lab_rabbit70 profile (2 mm, Mi = Ms = 1, zero path offset, I-minus). They check the 181 phase samples, four exact quadratures and four simulation crops against reproducibility/figure5. The third command redraws the publication plots from stored inputs. The measured images remain private. Figure 6 uses a dedicated no-object override with Mi = Ms = 1 (Table 1 and Table S2). The independent Y1 C_lab default retains Mi = 2.

Use the REV12.6 full contrast 0.4093499443 and four-position contrast 0.4087290382 for comparison with the updated package. The former half-scale reference (about 0.4083) differs. The comparison JSON reports historical_status separately. REV-03.4 scripts are historical and may overwrite the updated Fig 5a.pdf if run in place. Use a disposable checkout for those scripts.

The new float32 mask is pixel-identical to the frozen uint8 mask in evidence/rabbit70. Their file hashes differ. This establishes raster equality only.

## Figure 5 before REV12.6

The 4 November and release copies of the 5a and 5b manuscript generators and C_lab configuration agree after newline normalization. The 5a path reads cached I_minus_rabbit70. The 5b path selects C_lab and the original Y1 object. The public publication update plots archived harmonic coefficients. These paths do not establish that both panels used one object and relay. Neither the frozen Rabbit_Physical_Mask.npz nor the original Figure5a/5b_Final_Data.csv was located. There is no evidence dating their absence to a specific cleanup.

Run `python tools/check_figure5_relay.py`. Inspect public_outputs/relay_sensitivity.csv and simulated panels. Four phase quadratures at zero path offset use I_minus and the brightest 90% cumulative N1+N2 support (234498 pixels). The synthetic C_lab_Rabbit70_v1 mask in evidence/rabbit70 matches both baseline_original and corrected_joint_spdc mask arrays in rabbit70_fix_20261028. The source Y1 hash matches the included contour. Nominal size is 4.732 by 5.681 mm. The frozen raster spans 364 by 438 pixels at 13 micrometres, with the horizontal flip already applied. The October disk ROI had 278477 pixels. Its reported original-kernel visibility was 0.40934642. This does not establish the final panel inputs.

|Object|Mi|Signed magnification|Visibility|
|---|---:|---:|---:|
|Y1|2|-0.26129|0.291724|
|Y1|1|-0.52258|0.675655|
|October Rabbit70|2|-0.26129|0.121881|
|October Rabbit70|1|-0.52258|0.409350|

The last row gives 2.2473 times the experimental contrast. It differs from the archived 0.4083 even at three decimals. The earlier 437-row approximation gave 0.407800 and is superseded. No publication coefficient or physical default was adjusted. Confirm the experimental aperture, relay and final 5b run metadata independently.

Run `python tools/check_frame_drift.py`. In the clear 75 group the first five and last seven ROI means are 35993.05 and 20739.65. Retain all frames. The four-phase visibility is 0.30855 overall and 0.32030 using only the late 75 subset in place of that group. The 25 group also rises at the end. Within-group resampling cannot resolve systematic drift. Three files labeled pi/2 duplicate 75 pixels and internal timestamps. Check acquisition records before relabeling or counting independent repeats.

## Figure 6

The public 6a convention uses zero path offset. For 6b use the final I_plus convention. Earlier I_minus diagnostics are historical. The nonzero TIFF filename differences from 6.910 are 2.400, 3.580 and 5.812 mm. The reported labels are 4.80, 7.16 and 11.62 mm. The near doubling alone does not establish a mechanical-to-optical calibration.

Run `python tools/audit_axial_curvature.py PRIVATE_TIFF_DIRECTORY` locally. At radius 2.25 mm the quadratic phase estimates (simulation / measurement) were 0.519 / 0.270, 0.752 / 0.485 and 1.212 / 0.610. Measured-to-simulated ratios over radii 2 to 2.49 mm were 0.521–0.538, 0.642–0.646 and 0.503–0.508. No common correction has been applied. Verify the stage log and zero-frame selection. Do not report the hybrid count MAE as independent validation without blinded counts over matching fields.

## Crystal and remaining limits

C_lab double-blur uses 2 mm. The 10 mm single-blur default does not establish installed length. At mismatch 1090.551 per metre, sinc squared of half the mismatch times length is 0.66136 versus 0.01833 (unnormalized sinc). Confirm with a part record. Figure 3e reproduces under the reconstructed historical C/D convention of 84.3 C and half-scale port intensities. Disclose the exception to the 83.7 C production profiles in the caption and S4.5. See README for the separate production comparison. Experimental images remain private. Public plots from summaries do not constitute raw-data replication.

### Follow-up checks

Both November 4 and current forward runs show the same small C/D L2 residuals. All 20 plotted values reproduce exactly by subtracting archived transparent from step intensities and computing relative L2. Current C/D absolute intensities are approximately double the archived values under the revised combiner convention. This factor cancels in relative L2 and cannot explain the residuals.

The revised reports identify stage travel as 2.400, 3.580 and 5.812 mm. Feeding those values directly into the unchanged phase model gives 0.3031, 0.4004 and 0.6158 cycles/mm² at 2.25 mm radius, closer to experiment in each case. The published simulation uses doubled labels and the phase model also includes the round trip. Confirm the mechanical mapping before changing any panel. The published prediction systematically overestimates curvature.
