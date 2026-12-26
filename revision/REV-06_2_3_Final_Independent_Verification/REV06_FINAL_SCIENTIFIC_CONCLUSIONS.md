# Scientific conclusions

## Visibility (Figure 3c family)

- **Implementation equivalence:** |V_prod − V_ind| ≤ 1×10⁻⁶ for **all** mandatory T ∈ {0, 0.25, 1} on **A–D** (max |ΔV| ≲ 4×10⁻¹⁶ in CSV).
- **Moment parity (0D operator vs production means):** **PASS** A/C (far-field); **INSUFFICIENT_EVIDENCE** B/D (near-field spatial generation/collection enters `N1_mean` but is omitted from the spatially uniform operator chain). Documented limitation, not a visibility-implementation failure.
- **Low-gain approximation (operational tolerances only):** **FAIL** A/B at T=0.25 vs 0.05 tol; **PASS** C/D at T=0.25 and all families at T=1 (|ΔV| ≲ 1.2×10⁻⁵ vs 0.02). Two-crystal low-gain TC model is not a uniformly valid absolute surrogate at intermediate T.
- Scope: uniform 0D benchmark; not full spatial/spectral imaging validation.

## Convergence (Figure 3e extension)

- **N_ref = 576** completed (no fallback). FOV fixed at 768 µm, 48×48 @ 16 µm.
- **E_N vs N_ref at N=240:** max over profiles ≈ **1.02×10⁻⁴** (B); all **PASS** operational **0.002** criterion.
- Tail: N=480→576 successive differences reported in `REV06_SUCCESSIVE_GRID_DIFFERENCES.csv`; no zero-at-reference on comparative plots.

## Magnification (Figure 4c)

- **REUSE** frozen ESF metrology; **MAG-01** (1% historically informed) satisfied.

## Reviewer mapping

R1-C2, R2-C5, R3-MC2 + acceptance-criteria minor comments addressed via frozen criteria + new CSVs/plots. No production physics edits.