# Reproduction Map (Table S6 and supplementary workflows)

Repository-relative paths. Run from repository root after `pip install -r requirements.txt` (or `requirements.frozen.txt` for pinned installs).

## Table S6 — principal figures

| Figure | Topic (manuscript) | Repository script or report | Inputs / protocol | Packaged evidence |
|--------|-------------------|-----------------------------|-------------------|-------------------|
| 3(a) | Photon-occupation verification | `tools/figure3a_manuscript_final.py` | Gain sweep via `verification/figure3a_gain/*` | `evidence/figure3a_manuscript_final/` or script output |
| 3(b) | QPM / temperature check | `tools/figure3b_manuscript_candidate.py` | Architecture YAML under `configs/setup_*.yaml` | Script output / benchmarks |
| 3(c)–(d) | Visibility / phase consistency | `tools/figure3c_manuscript_candidate.py`, `tools/figure3d_manuscript_candidate.py`, `revision/REV-06_3b_Final_Scientific_Closure/rev06_3b_execute.py` | Uniform-object operator benchmark | `revision/REV-06_3b_*` CSVs and arrays |
| 3(e) | Fixed-detector grid evidence | `tools/figure3e_fixed_detector_evidence.py`, `revision/REV-06_3b_Final_Scientific_Closure/rev06_3b_run_closure.py` | 48×48 detector grid references | REV-06.3b closure tables |
| 4 | Magnification / layout | `tools/figure4_final_layout_verified.py`, `rev06_3b_run_closure.py` (see REV-06 package) | Knife-edge / geometry configs | `evidence/figure4_final_layout_verified/`, `FIGURE4_MAGNIFICATION_MEASUREMENT.csv` |
| 5(a) | Phase scan / harmonic update | `tools/c_lab_figure5_final_article.py`, `revision/REV-03_4_Figure5_Publication_Update/rev03_4_publication_update.py` | Deduplicated frame manifest (no raw EMCCD in repo) | `revision/REV-03_3_Figure5_Final_Quantitative_Assessment/`, `revision/REV-03_4_*` |
| 5(b) | Representative panels | **Figure 5(b) analysis report** — `evidence/physics_team_feedback_release/20261021T063252Z/FIGURE5_FINAL_REPORT.json`; see `revision/REV-03_4_Figure5_Publication_Update/REV03_4_FINAL_CORRECTIONS_REPORT.md` | Selected frames / simulated states (derived only) | JSON report + publication figures |
| 6(a) | **Transverse** lens displacement | `tools/reproduce_figure6a.py`, `revision/REV-04_3_Final_Production_Integration/rev04_final_two_issue_closure.py` | Fringe-center records, `Figure6a_Data.csv`, phase-law check | `revision/REV-04_3_*`, historical fringe CSVs |
| 6(b) + S_Axial | **Axial** lens displacement | `revision/REV-02_4b_Targeted_Correction/rev02_4b_run_correction.py`, `revision/REV-02_4b_Targeted_Correction/rev02_4b_bl_asm.py`, `revision/REV-02_4d_Final_Publication_Package/rev02_4d_final_publication.py` | Mechanical δz = **{0, 4.800, 7.160, 11.620} mm**; **δL₀ = 0**; φ_ref = 0 | `revision/REV-02_4d_Final_Publication_Package/final_publication_figure6b/` |

Table S6 uses short script names for some revision entries; the authoritative paths are the `revision/REV-*` locations above.

## Revision packages (Table S6 cross-reference)

| Revision | Scripts (repository-relative) | Folder |
|----------|------------------------------|--------|
| REV-02.4b / 4d | `revision/REV-02_4b_Targeted_Correction/rev02_4b_run_correction.py`, `rev02_4b_bl_asm.py`; `revision/REV-02_4d_Final_Publication_Package/rev02_4d_final_publication.py` | `revision/REV-02_4b_*`, `revision/REV-02_4d_*` |
| REV-03.4 | `revision/REV-03_4_Figure5_Publication_Update/rev03_4_publication_update.py` | `revision/REV-03_4_*` |
| REV-04 | `revision/REV-04_3_Final_Production_Integration/rev04_final_two_issue_closure.py` | `revision/REV-04_3_*` |
| REV-06.3b | `revision/REV-06_3b_Final_Scientific_Closure/rev06_3b_execute.py`, `rev06_3b_run_closure.py` | `revision/REV-06_3b_*` |
| REV-07.4 | `revision/REV-07_4_Final_Spatial_Transfer_Closure/rev07_4_execute.py` | `revision/REV-07_4_*` |

## Supplementary sections (evidence)

| Section | Topic | Paths |
|---------|-------|-------|
| S4 / benchmarking | Forward model checks | `verification/`, `benchmarks/`, `tools/visibility/` |
| S5.6 | **Transverse** Figure 6(a) | `revision/REV-04_3_*`, `Figure6a_Data.csv` |
| S6.5 | **Axial** Figure 6(b) | `FIGURE6B_DISPLACEMENT_CONVENTION.md`, `revision/REV-02_4d_Final_Publication_Package/final_publication_figure6b/Figure6b_Final_Results.csv` |
| S6 experimental | Figure 5 statistics | `revision/REV-03_3_*`, `REV09_duplicate_frame_audit/` |
| Data availability | No raw EMCCD | README § Experimental data |

## Accepted publication metrics (do not re-run)

**Figure 5:** π/2 duplicate exclusion → 25 µm no-object **n = 8**, mean **~22,754 ADU** (`REV03_3_CORRECTED_FRAME_MANIFEST.csv`).

**Figure 6(b)**  Historical visual and automated counts have different or undocumented counting fields. The count comparison is withdrawn. See [the audit](RESUBMISSION_AUDIT.md).
