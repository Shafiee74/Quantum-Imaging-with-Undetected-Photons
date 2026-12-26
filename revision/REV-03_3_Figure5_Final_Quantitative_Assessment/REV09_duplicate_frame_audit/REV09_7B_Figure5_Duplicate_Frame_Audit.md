# REV-09.7-B — Figure 5 duplicate frame provenance (read-only)

**Scope:** Three duplicated no-object TIFFs at the nominal 25 µm (π/2 folder) condition. **Sources:** REV-03.1.2 frame manifest, REV-03.3 corrected manifest and phase statistics, REV-03.4 publication note, `rev03_3_run_assessment.py` pair list. **Workspace TIFF paths were not present on disk for re-hash in this audit**; identity is taken from archived manifests (same method as REV-03.3).

## 1. Files (π/2 copies vs 3π/2 hash-matched copies)

| π/2 path (mis-folder) | 3π/2 path (retained canonical copy) |
|----------------------|-------------------------------------|
| `Synthetic_3.4.2_22Oct/exp data/mirror drift/witout object/pi2/QIUP_Mon Sep 28 2026_12.44.48.tif` | `…/3pi2/QIUP_Mon Sep 28 2026_12.47.48.tif` |
| `…/pi2/QIUP_Mon Sep 28 2026_12.44.49.tif` | `…/3pi2/QIUP_Mon Sep 28 2026_12.47.49.tif` |
| `…/pi2/QIUP_Mon Sep 28 2026_12.44.50.tif` | `…/3pi2/QIUP_Mon Sep 28 2026_12.47.50.tif` |

Full hashes and ROI means: `REV09_7B_Frame_Provenance.csv`.

## 2. Duplicate identity

For each pair, **pixel-array SHA-256 and file SHA-256 match** between π/2 and 3π/2 paths; **ROI mean ADU is identical** per frame (frozen circular ROI center (227,209), radius 130 px — REV-03.3 provenance). REV-03.1.2 lists `duplicate_group_size = 2` for all three groups (`REV03_1_2_FRAME_MANIFEST.csv`). REV-03.3 explicitly cross-checks these six filenames in `rev03_3_run_assessment.py` (duplicate verification block).

## 3. Laboratory record for 3π/2 assignment

| Evidence type | Finding |
|---------------|---------|
| Formal acquisition / lab notebook in repository | **Not found.** `REV03_3_REVIEWER_EVIDENCE_MATRIX.md`: duplicate handling documents reassignment but **does not demonstrate independent acquisition proof** (“No acquisition log”). |
| Author-approved revision policy | **Found:** REV-03.3 **primary** frame policy excludes only the three π/2 filenames (`author_approved_exclude_pi2_duplicate`); canonical copies kept under `3pi2` (`T32_KEEP_NO` / `12.47.48`–`50` in `rev03_3_run_assessment.py`). `REV03_3_FINAL_SCIENTIFIC_DECISION.md` and executive summary adopt this as primary experimental policy. |
| Corroborating metadata | Embedded QIUP timestamps: mis-filed copies use **12:44:48–50** (π/2 block ends at **12:44:38**); matched copies use **12:47:48–50**, contiguous with other **3π/2** no-object frames (**12:47.51+**, **12:48.xx**). `REV03_4_FINAL_CORRECTIONS_REPORT.md` labels `12.44.48`–`12.44.50` as **author-reassigned** duplicates absent from Figure 5(b) panel TIFF lists. |

**Conclusion:** Pixel duplication and author-approved **3π/2 retention / π/2 exclusion** are supported by revision artifacts; a **standalone laboratory log** assigning phase is **not** in the repository (do not invent one).

## 4. Frame retention policy

| Phase folder | Manuscript (original lists) | Primary / conservative (revised) |
|--------------|----------------------------|----------------------------------|
| `pi2` @ 25 µm, no-object | All 11 listed frames **included** | Same 8 non-duplicate frames **included**; `12.44.48`–`50` **excluded** |
| `3pi2` @ 75 µm, no-object | `12.47.48`–`50` **included** | **Still included** (primary); conservative policy additionally drops them as duplicate **copies** only |

Files are **not deleted** from disk in revision work—only **analysis inclusion** changes.

## 5. π/2 no-object mean @ 25 µm (`REV03_3_UPDATED_PHASE_STATISTICS.csv`)

| Policy | n | mean ROI ADU |
|--------|---|----------------|
| Manuscript (original) | 11 | 25924.972 (~**25925**) |
| Primary / conservative (revised) | 8 | 22753.598 (~**22754**) |

Recomputed from `REV03_3_CORRECTED_FRAME_MANIFEST.csv` frame-level means: **exact match** to the table above.

## 6. ROI-mean ADU of the three reassigned (duplicate) frames

| File (π/2 name) | ROI mean ADU |
|---------------|----------------|
| `QIUP_Mon Sep 28 2026_12.44.48.tif` | 29578.686 |
| `QIUP_Mon Sep 28 2026_12.44.49.tif` | 31661.521 |
| `QIUP_Mon Sep 28 2026_12.44.50.tif` | 41905.703 |

Mean of the trio: **34381.97 ADU** (well above the eight retained π/2 frames; max retained **26449.587**).

## 7. Does duplicate removal alone explain the mean change?

**Yes.** Primary vs manuscript differs **only** by excluding these three filenames from the π/2 @ 25 µm group; ROI definition and per-frame intensities are unchanged (`roi_mean_intensity` identical between manuscript and primary rows in the manifest). Removing three high-outlier duplicate counts drops the mean by **~12%** (25925 → 22754) with **no** alternate preprocessing or ROI change between policies. Other phase groups are **unchanged** between manuscript and primary (REV-03.3 executive summary: contrast at 0 and π extrema unchanged).

---

## Completion summary (<150 words)

Three no-object TIFFs (`12.44.48`–`50` under `pi2`) duplicate `12.47.48`–`50` under `3pi2` by archived pixel and file SHA-256 and identical ROI means. REV-03.3 primary policy excludes only the π/2 copies and keeps the 3π/2 paths; author-approved reassignment is documented, but **no lab notebook** is in-repo. Original π/2 @ 25 µm: **n=11**, mean **25925 ADU**; revised: **n=8**, **22754 ADU**, reproduced exactly by dropping the three frames (means 29579, 31662, 41906 ADU). **Duplicate removal fully explains** the mean shift; ROI/preprocessing unchanged between manuscript and primary.