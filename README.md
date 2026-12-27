# Quantum Imaging with Undetected Photons — Final Upload Release `v3.4.2`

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

## Historical October diagnostic

From the repository root run these commands individually.

```
python tools/build_c_lab_rabbit70_assets.py
python tools/rabbit70_spatial_fix_validation.py
python tools/generate_rabbit70_opd0_figure5a.py
```

All files generated here are synthetic and go to public_outputs/rabbit70. The builder reconstructs the binary raster separately. The simulation verifies and uses the frozen NPY in evidence/rabbit70. The entry point is independent of the legacy NPZ loader and YAML. It does not register a global setup or replace the published panels.

The October diagnostic assumes one reflective interaction, unit relays, a 2 mm crystal and zero path offset. It uses the release model for clear and blocked moments and the October conditional transfer for amplitude and intensity separately. Figure 5a uses I-minus mode units before detector blur. Figure 5b shows simulated extrema on a common scale with the manuscript crop. Neither panel establishes the measured aperture or relay.

|Geometry|90% disk|Manuscript ROI|
|---|---:|---:|
|October index scale -0.517711071939855|0.409329|0.409329|
|Current unit-relay scale -0.5225806451612903|0.415080|0.415080|

The first row checks the archived October run. The second row drives the simulation plots. Neither reproduces the later archived contrast of 0.4083. The separate check_figure5_relay.py experiment uses the production transmission convention, so its value is not a Joint-SPDC result.

## Review status

See [resubmission checks](RESUBMISSION_AUDIT.md) before interpreting Figures 5 and 6. The earlier REV-03.4 curve uses archived coefficients. To run the current forward sensitivity and the frame analysis use `python tools/check_figure5_relay.py` and `python tools/check_frame_drift.py`.

## Public replay on a fresh checkout

Use Python 3.10 and Git. From the repository root in Windows CMD run

```cmd
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.frozen.txt
.venv\Scripts\python.exe reproduce_public.py
```

The runner exports the Git index to a new directory, checks the release hashes, then runs the public scripts there. The run path is recorded in `public_outputs/last_run.txt`. On Windows a long checkout path can place the run in the temporary directory. Save the results before disk cleanup. Each step has a log. See `results.json` for execution status and `csv_deltas.json` for changes to packaged revision tables. A completed step only confirms execution.

**Figure 3(e) and Table S5.** Run `python reproduce_public.py --paper-3e` to subtract the archived transparent detector maps from the step maps and calculate all 20 points before checking the pinned CSV. The output files are `public_outputs/grid/figure3e_from_intensities.csv` and the matching PDF. Run `python reproduce_public.py --s5` for fresh simulations at N = 240, 336, 480 and 576. The run verifies all 48 arrays against REV06, both error series and the original 0.002 criterion. Neither operation modifies the model or the references.

**Figure 3(e) forward simulation.** Run `python reproduce_public.py --grid`. The historical run checks every array and the numerical CSV against archived data. See `public_outputs/grid/comparison.json`. Suggested caption clarification for Fig. 3(e) and S4.5: “For the original grid study only, configurations C and D used 84.3 °C for both the crystal and nominal matching temperatures and half-scale port intensities. The production profiles and Table S5 retain their current settings.” These settings were reconstructed from the older profiles and numerical evidence. A 1e-15 guard in the historical contrast denominator affects only an auxiliary metric.

**Production diagnostic.** The same run saves `production_vs_archive.json` and `comparison.png`. To require production equality with the historical data, run `python reproduce_public.py --compare-production` (expected exit 3). Current C/D profiles use 83.7 °C and full double-pass intensities. The scale cancels from relative L2. The temperature accounts for the maximum plotted differences of 1.52215e-6 (C) and 6.61748e-7 (D).

- Figure 3(a-d) generates candidate panels. Figure 4 runs stages 1 and 2.2, checks all four response maps against archived simulation arrays, and uses the published magnification and ESF tables for rendering.
- Figure 5(a) runs the Rabbit70 forward model and compares derived statistics. Figure 5(b) camera panels and experimental image processing require private recordings.
- Figure 6(a) uses `python tools/public_figure6a.py --public` for the final frequency table and checks the simulated frequencies and center counts. The older historical comparison has a different target and remains approximate.
- Figure 6(b) uses `python tools/public_figure6b.py` for the four simulated intensity crops. The experimental panels, TIFF-based contrast, and raw frame analysis are outside this run.
- REV-06 and REV-07 run in the exported directory. Generated outputs do not overwrite the original release.


> **Release identifier:** `GitHub_Final_Release_v3.4.2` (manuscript technologies-4751031).  
> **Software release:** **3.4.2**

This folder is a publication-ready overlay of the computational files required to inspect, and where inputs allow, re-execute the revised numerical results of the QIUP manuscript and Supplementary Information.

It is intended for manual upload to the public computational repository. The original research scripts, numerical tables, and scientific equations in this package are unmodified copies of the execution versions used for the revision.

Computational reproducibility of these files is not independent experimental validation. The original experimental EMCCD recordings are not included and are not publicly available. Complete experimental reproducibility is not claimed.

## Purpose

The package supplies:

- the final revision scripts named in the Supplementary reproduction table;
- the local Python modules, configuration files, derived numerical tables, and verification reports those scripts read or write;
- the archived numerical evidence for Figure 5, Figure 6(a), Figure 6(b), REV-06 verification, and REV-07.4 near-field quadrature.

The package root is the computational root expected by the scripts (`Path(__file__).resolve().parents[2]` for most revision scripts; `parents[1]` for `rev03_4_publication_update.py`). Keep the directory layout unchanged.

## Relationship of the revision groups

| Revision | Role in the accepted revision sequence | What this package contains |
|---|---|---|
| REV-02 | Axial idler-lens displacement analysis for Figure 6(b) and Supplementary S_Axial. Corrected mechanical displacements, native-coordinate radial profiles, ring diagnostics, and an ideal scalar ASM/Gaussian benchmark. | REV-02.4b correction and ASM modules; REV-02.4d publication graphics and reports; `rev02_4_abcd_field.py` imported by the ASM module. |
| REV-03 | Figure 5(a) phase and contrast publication update, including the common phase-offset diagnostic. | REV-03.4 publication script, publication CSVs and figures; REV-03.3 derived ROI statistics and frame manifests. |
| REV-04 | Transverse Figure 6(a) frequency, morphology, local-contrast, and Config C / C_lab phase-law closure. | Final two-issue closure script, integration helpers, archived fringe-center records, simulated intensity NPZ, and frequency/contrast tables. |
| REV-06 | Independent numerical verification of visibility, low-gain approximation, fixed-detector convergence, and magnification reuse. | REV-06.3b execute and closure scripts; prior REV-06.2–3 arrays and CSVs; Bogoliubov reference; Figure 4 frozen magnification CSV. |
| REV-07.4 | Near-field spatial-transfer closure: independent quadrature and nearest-neighbor remapping versus the production kernel. | REV-07.4 execute, coefficient, and quadrature modules; independent kernel; quadrature CSVs, reports, and S_NF diagnostic plots. |

REV-01 supplies the operator-level Bogoliubov reference used by REV-06. REV-05 QPM materials are outside the scope of this revision-release overlay.

Accepted REV-01 to REV-08 scientific decisions are unchanged by this packaging step.

## Manuscript and Supplementary mapping

| Group | Manuscript / Supplementary items | Principal packaged evidence |
|---|---|---|
| REV-03.4 | Figure 5(a); Supplementary phase-origin / common-offset diagnostic (`S_Phase_Sensitivity`); Sections S5.2–S5.5 | `REV03_4_PUBLICATION_DATA.csv`, `REV03_4_PHASE_SENSITIVITY_DATA.csv`, `Fig 5a.pdf`, `S_Phase_Sensitivity.pdf` |
| REV-04 | Figure 6(a); Supplementary S5.6 and S6 transverse tables | `Figure6a_Data.csv`, accepted fringe-center CSVs, `Candidate_I_minus_display.npz`, `REV04_3_FINAL_FREQUENCY_COMPARISON.csv`, `REV04_3_FRINGE_MORPHOLOGY_AND_CONTRAST.csv` |
| REV-02 | Figure 6(b); Supplementary S_Axial (a–d); Section S6.5 axial discussion | `REV02_4b_RADIAL_PROFILES.csv`, ring/center CSVs, ASM verification CSV; **authoritative panel bundle:** `revision/REV-02_4d_Final_Publication_Package/final_publication_figure6b/` (`Figure6b_Final_Results.csv`, `Fig 6b.pdf`, `S_Axial_*.pdf`, δL₀=0 sim arrays) |
| REV-06.3b | Figure 3(c)–(e) verification context; Figure 4 magnification reuse; Supplementary S4 visibility / convergence tables | `REV06_3b_CORRECTED_VISIBILITY_RESULTS.csv`, `REV06_3b_CORRECTED_LOW_GAIN_RESULTS.csv`, prior convergence NPZ/CSVs, `FIGURE4_MAGNIFICATION_MEASUREMENT.csv` |
| REV-07.4 | Supplementary S3.3 near-field spatial-transfer verification | `REV07_4_INDEPENDENT_QUADRATURE_COMPARISON.csv`, `REV07_4_COMPLEX_RESPONSE_VALIDATION.csv`, width/defocus CSVs, `plots/S_NF_*.pdf` |

The Supplementary reproduction table also lists baseline `tools/...` figure scripts. Those baseline workflows remain part of the public computational repository. This overlay adds the revision scripts and the derived evidence they require.

## Python version and dependencies

The revision scripts were executed with CPython 3.12.

Install the packages listed in `requirements.txt`:

```text
numpy>=1.24
matplotlib>=3.7
scipy>=1.10
PyYAML>=6.0
Pillow>=9.0
torchvision>=0.15
ipykernel>=6.0
openpyxl>=3.1
tifffile>=2023.4
```

Experimental-image workflows (Figure 5 frame handling) import `tifffile` as listed above.

`torchvision`, `ipykernel`, and `openpyxl` are listed in the baseline requirements file. The revision scripts packaged here do not import them.

The `VERSION` file and `provenance.py` record **3.4.2**. The production hashes of `optics.py`, `setup_params.py`, and `qiup_digital_twin_full.py` match `configs/single_file_build_hashes.json` in this package.

## Required layout and input files

Run commands from this package root.

### Always required for import / numerical execution

- `optics.py`, `setup_params.py`, `simulate.py`, `latents.py`, `detector.py`, `provenance.py`
- `qiup_digital_twin_full.py`, `build_single_file.py`
- `configs/setup_config_c_lab_v1.yaml` and the architecture YAML files used by `setup_params.resolve_setup_selection`
- `camera/`, `tools/`, `benchmarks/`, `object_maps/`, `verification/`
- frozen rabbit-mask files under `evidence/taskY1_rabbit_ground_truth/data/frozen/` (needed if a forward object-map load is invoked)

### REV-02

Scripts:

- `revision/REV-02_4b_Targeted_Correction/rev02_4b_run_correction.py`
- `revision/REV-02_4b_Targeted_Correction/rev02_4b_bl_asm.py`
- `revision/REV-02_4d_Final_Publication_Package/rev02_4d_final_publication.py`

Derived inputs already packaged:

- `REV02_4b_RADIAL_PROFILES.csv`
- `REV02_4b_FRAME_CENTER_MANIFEST.csv`
- `REV02_4b_RING_METRICS.csv`
- ASM, ring, phase, and processing-sensitivity CSVs and reports

Unavailable experimental inputs:

- `exp data/lens drift/witout object/L drift/*.tif`

`rev02_4b_run_correction.py` and `rev02_4d_final_publication.py` both call `group_tiffs` on that directory. Without the original axial EMCCD frames, those two scripts cannot regenerate the experimental radial profiles or the publication panels from raw images. The derived CSVs and published graphics are included so the reported numbers and figures can be inspected.

**Figure 6(b) mechanical displacement (authoritative):** `delta_z_mm = [0, 4.800, 7.160, 11.620]` (`delta_z_um = [0, 4800, 7160, 11620]`). Forward simulations use `dz_um = delta_z_mm × 1000` once; the Michelson round trip is applied only via `pass_factor = 2` inside `idler_lens_misalignment_phase_map` (no additional ×2 on displacement). Reproduce panels with `rev02_4d_final_publication.py` / `rev02_4b_run_correction.py`; shared constants live in `tools/c_lab_figure6_lens_displacement_validation.py` (`AXIAL_DZ_MM`). See `FIGURE6B_DISPLACEMENT_CONVENTION.md`.

Optional hash-check files that are not required for the numerical tables:

- `revision/REV-01_3b_Figure3_Publication_Correction/_manuscript_extract/.../Fig 6b.pdf`

The correction script hashes that file only if it is present.

### REV-03

Script:

- `revision/REV-03_4_Figure5_Publication_Update/rev03_4_publication_update.py`

Required derived inputs, packaged:

- `revision/REV-03_3_Figure5_Final_Quantitative_Assessment/REV03_3_UPDATED_PHASE_STATISTICS.csv`
- `revision/REV-03_3_Figure5_Final_Quantitative_Assessment/REV03_3_PHASE_ORIGIN_SENSITIVITY.csv`
- `evidence/physics_team_feedback_release/20261021T063252Z/FIGURE5_FINAL_REPORT.json` (Figure 5(b) TIFF-list audit text only)

Unavailable experimental inputs:

- original Figure 5 mirror-drift EMCCD TIFFs under `exp data/mirror drift/`

REV-03.4 itself rebuilds Figure 5(a) from the derived ROI statistics. It does not re-read the TIFF stack. Recomputing those ROI statistics from the original frames is not possible from this public package.

### REV-04

Script:

- `revision/REV-04_3_Final_Production_Integration/rev04_final_two_issue_closure.py`

Local helpers packaged:

- `rev04_3_run_integration.py`
- `rev04_3b_run_corrections.py`
- `revision/REV-04_1_2_Transverse_Fringe_Scientific_Assessment/rev04_fringe_peak_spacing.py`

Required archived inputs, packaged:

- `Candidate_I_minus_display.npz`
- `Figure6a_Prominence_Sensitivity_20/Detected_Fringe_Centers.csv`
- `Figure6a_Experimental_Fringe_Center_Correction/Experimental_Fringe_Centers.csv`
- `Figure6a_Manuscript/Figure6a_Data.csv`
- REV-04.1 frequency-uncertainty and processing-sensitivity CSVs
- `backups/optics.py.pre_rev04_final_config_c_fix`

Unavailable experimental inputs:

- `exp data/lens drift/witout object/T drift/*.tif`

The archived simulated local-contrast calculation can use the NPZ and historical center CSVs. The experimental local-contrast branch of `local_contrast_archived()` loads the transverse TIFF means and therefore cannot be regenerated from this package.

Historical files recorded as unavailable in the original REV-04 reports, and still absent here:

- `tools/figure6a_integration_checks.py`
- `tools/figure6a_experimental_fringe_center_correction.py`
- `Figure6a_Final_Integration_Report.md`

The November-9 original Python sources were already documented as unrecovered. Figure 6(a) reproduction remains approximate, as stated in the Supplementary Information.

### REV-06

Scripts:

- `revision/REV-06_3b_Final_Scientific_Closure/rev06_3b_execute.py`
- `revision/REV-06_3b_Final_Scientific_Closure/rev06_3b_run_closure.py`

Required inputs, packaged:

- `revision/REV-01_2b_Final_Verification_Closure/reference_bogoliubov.py`
- `revision/REV-06_2_3_Final_Independent_Verification/arrays/REV06_convergence_detector_arrays.npz`
- `REV06_CONVERGENCE_RESULTS.csv`
- `REV06_SUCCESSIVE_GRID_DIFFERENCES.csv`
- `REV06_FINAL_ACCEPTANCE_CRITERIA.csv`
- `evidence/figure4_final_layout_verified/frozen_source/FIGURE4_MAGNIFICATION_MEASUREMENT.csv`
- `evidence/taskY5_figure3_final_corrections/data/figure3c_transmission_sweep.csv`

REV-06 is a numerical verification package. It does not read experimental EMCCD frames. Re-running `rev06_3b_execute.py` performs new forward-model calculations and can take a long time. `rev06_3b_run_closure.py` recomputes the corrected visibility tables and reuses the stored convergence arrays.

### REV-07.4

Script:

- `revision/REV-07_4_Final_Spatial_Transfer_Closure/rev07_4_execute.py`

Local / prior modules and inputs, packaged:

- `rev07_4_coefficients.py`
- `rev07_4_quadrature.py`
- `revision/REV-07_1_3_Near_Field_Spatial_Transfer_Assessment/rev07_independent_kernel.py`
- `REV07_PARAMETER_SENSITIVITY.csv`
- `evidence/figure4_final_layout_verified/frozen_source/FIGURE4_ESF_WIDTH_VERIFICATION.csv`

REV-07.4 is numerical. It does not read experimental EMCCD frames. Re-running it regenerates the quadrature comparison, width checks, and S_NF diagnostic plots.

## Execution order and commands

Inspect the packaged CSVs and reports before re-running any script. Several scripts overwrite their output tables, figures, and reports.

From the package root:

```text
python -m pip install -r requirements.txt
python -m pip install tifffile
```

Recommended inspection / re-execution order:

1. REV-06 numerical verification

```text
python revision/REV-06_3b_Final_Scientific_Closure/rev06_3b_execute.py
python revision/REV-06_3b_Final_Scientific_Closure/rev06_3b_run_closure.py
```

2. REV-07.4 near-field quadrature and nearest-neighbor remapping

```text
python revision/REV-07_4_Final_Spatial_Transfer_Closure/rev07_4_execute.py
```

3. Historical only, run in a disposable checkout. REV-03.4 Figure 5(a) publication update from derived CSVs

```text
python revision/REV-03_4_Figure5_Publication_Update/rev03_4_publication_update.py --replot-only
```

The default invocation without `--replot-only` rewrites the publication CSVs from the REV-03.3 statistics. `--replot-fig5a-only` redraws Figure 5(a) only.

4. REV-02 axial analysis

```text
python revision/REV-02_4b_Targeted_Correction/rev02_4b_run_correction.py
python revision/REV-02_4d_Final_Publication_Package/rev02_4d_final_publication.py
```

These two commands require the unpublished axial TIFF stack. The ASM helper `rev02_4b_bl_asm.py` is imported by the correction script; it is not a standalone publication driver.

5. REV-04 transverse closure

```text
python revision/REV-04_3_Final_Production_Integration/rev04_final_two_issue_closure.py
```

This command rebuilds `qiup_digital_twin_full.py`, runs the Config C / C_lab phase-law checks, and recomputes local contrast. The experimental local-contrast branch requires the unpublished transverse TIFF stack.

Do not treat a successful numerical re-run as experimental validation.

## Expected output files

The packaged copies of these files are the execution products already generated for the manuscript revision. Re-running a script regenerates the same class of outputs in the same folders.

### REV-02.4b

- `REV02_4b_RADIAL_PROFILES.csv`
- `REV02_4b_FRAME_CENTER_MANIFEST.csv`
- `REV02_4b_RING_METRICS.csv`
- `REV02_4b_RING_UNCERTAINTY.csv`
- `REV02_4b_PROCESSING_SENSITIVITY.csv`
- `REV02_4b_ASM_GAUSSIAN_VERIFICATION.csv`
- `REV02_4b_MOMENT_INVARIANCE.csv`
- `REV02_4b_CENTRAL_INTERFERENCE.csv`
- `REV02_4b_PHASE_DIAGNOSTICS.csv`
- analytical, phase, and consolidated reports
- `publication_candidate/Fig 6b.pdf`

### REV-02.4d

- `publication/Fig 6b.pdf` and `.png`
- `publication/S_Axial_a.pdf` … `S_Axial_d.pdf` and matching PNG files
- `REV02_4d_CROP_BOUNDARIES.csv`
- `REV02_FINAL_HYBRID_RING_REVIEW.csv`
- publication, graphical-QC, reviewer-evidence, and integrity reports

### REV-03.4

- `REV03_4_PUBLICATION_DATA.csv`
- `REV03_4_PHASE_SENSITIVITY_DATA.csv`
- `Fig 5a.pdf` / `Fig 5a.png`
- `S_Phase_Sensitivity.pdf` / `S_Phase_Sensitivity.png`
- `REV03_4_FINAL_CORRECTIONS_REPORT.md`

The packaged CSV SHA-256 values are:

- `REV03_4_PUBLICATION_DATA.csv` = `16445474d06bff4d5674c93c7c24bd1ceac96fc8758dc63b223402b490cbf963`
- `REV03_4_PHASE_SENSITIVITY_DATA.csv` = `409a3aaca51a132bd53b925aaba6842ef0cf255d60c05de4377eea33880b2f11`

### REV-04

- `REV04_3_FINAL_FREQUENCY_COMPARISON.csv`
- `REV04_3_FRINGE_MORPHOLOGY_AND_CONTRAST.csv`
- `REV04_3_EXPERIMENTAL_UNCERTAINTY.csv`
- `REV04_3_REGRESSION_TEST_RESULTS.csv`
- `REV04_3_ARCHIVED_CANDIDATE_IMAGE_DIFF.csv`
- integrity, reproducibility, and scientific-conclusion reports

### REV-06.3b

- `REV06_3b_CORRECTED_VISIBILITY_RESULTS.csv`
- `REV06_3b_CORRECTED_LOW_GAIN_RESULTS.csv`
- `REV06_3b_VISIBILITY_INPUT_PROVENANCE.csv`
- `REV06_3b_FINAL_ACCEPTANCE_CRITERIA.csv`
- convergence, magnification, integrity, and scientific-conclusion reports

### REV-07.4

- `REV07_4_CORRECTED_KERNEL_PARAMETERS.csv`
- `REV07_4_INDEPENDENT_QUADRATURE_COMPARISON.csv`
- `REV07_4_COMPLEX_RESPONSE_VALIDATION.csv`
- `REV07_4_WIDTH_CONVERGENCE.csv`
- `REV07_4_SPATIAL_WIDTH_METRICS.csv`
- `REV07_4_DEFOCUS_SPATIAL_TRANSFER.csv`
- `REV07_4_VERIFICATION_RESULTS.csv`
- `data/REV07_4_response_backing.npz`
- `plots/S_NF_a` … `S_NF_d` PDF/PNG and plot-data CSVs
- analytical, quadrature, reliability, defocus, integrity, and conclusion reports

`FILE_MANIFEST.csv` lists every packaged file. `SHA256SUMS.txt` records SHA-256 checksums.

## Files deliberately excluded

- Original raw EMCCD experimental recordings (`*.tif` / `*.tiff`), including lens-drift and mirror-drift stacks.
- Laboratory photographs, camera screenshots, and other private experimental media.
- Derived experimental mean/std image arrays from REV-03.3 (`*.npy` ROI maps reconstructed from unpublished frames).
- Annotated historical PNG/PDF products that display experimental fringe frames.
- `__pycache__` directories, bytecode, ZIP archives of revision outputs, and other temporary files.
- Manuscript and Supplementary source files. This package is computational only.
- Unrelated revision packages (REV-01 figure-generation trees, REV-05 QPM, intermediate REV-02.1–2.3 and REV-03.1–3.2 audits), except the specific modules and derived tables required by the final scripts.

Some packaged CSV manifests and JSON reports retain original TIFF file names, hashes, and historical local directory strings. Those strings document provenance. They are not a public copy of the recordings.

## Known limitations

1. Experimental image reprocessing is not publicly reproducible. Axial Figure 6(b) radial analysis, transverse Figure 6(a) experimental local contrast, and Figure 5 ROI extraction all depend on unpublished EMCCD frames.
2. Derived experimental tables are included so the reported numerical values can be checked. Those tables are analysis products, not a substitute for the original measurements.
3. Figure 6(a) historical reproduction is approximate. Pixel-identical recovery of the archived intensity distributions is not claimed.
4. REV-02 ASM/Gaussian verification is an ideal scalar propagation benchmark. It is not multimode QIUP experimental closure.
5. REV-06 verifies numerical visibility, low-gain approximation, grid behaviour, and magnification consistency. It does not resolve the experimental contrast deficits of Figures 5 and 6, and it is not experimental validation of architectures A–D.
6. REV-07.4 quadrature agreement is an implementation check of the adopted near-field Gaussian kernel with nearest-neighbor remapping. It does not establish equivalence to a full SPDC propagation model. The sinc-joint reference remains `INSUFFICIENT_EVIDENCE`.
7. Two historical Figure 6(a) helper scripts and the November-9 integration report remain unavailable, as already recorded in the REV-04 evidence notes.
8. Optional manuscript-extract PDF hash checks in REV-02.4b and REV-04.3 are skipped when those extract files are absent. The numerical CSVs do not depend on those PDFs.
9. Re-running the numerical scripts can take substantial time and will overwrite packaged outputs. Compare regenerated tables against `SHA256SUMS.txt` if a bitwise check is required.
10. This release does not claim complete experimental reproducibility, calibrated predictive validation of the laboratory instrument, or that every internal peer-review artifact is included.

## Integrity

From the package root, verify every listed checksum with:

```text
python -c "import hashlib, pathlib; bad=[];
[bad.append(rel) for line in pathlib.Path('SHA256SUMS.txt').read_text(encoding='utf-8').splitlines() if line.strip() for digest, rel in [line.split('  ',1)] if hashlib.sha256(pathlib.Path(rel).read_bytes()).hexdigest()!=digest];
print('checksum mismatches', len(bad));
[print(x) for x in bad]"
```

On Unix-like systems, `sha256sum -c SHA256SUMS.txt` can also be used. The checksum file uses `HASH  relative/path` with forward slashes and does not list `SHA256SUMS.txt` itself.

Original research scripts in the working computational tree were not modified while this package was assembled.
