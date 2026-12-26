# REV02_4b phase interpretation

- **Source moments:** `N1`, `N2`, `|C12|`, and `arg(C12)` spatial arrays are **unchanged** with axial displacement (`REV02_4b_MOMENT_INVARIANCE.csv`). The reduced axial model acts through **idler seed phase** applied before interference (spatially modulated `Re(C12 e^{iφ})`), changing `I_±` maps without altering SPDC moments.
- **Global phase:** Stage readings do not calibrate absolute fringe origin. φ₀ sweep uses the full complex form `I(φ₀)=N1+N2+2 Re(C12 e^{i(φ_ref+φ₀)})` with production `φ_ref=0` at the combiner hook (DIAGNOSTIC_ONLY offsets).
- **Radial phase fit:** Insufficient reliably consecutive experimental fringes for robust `I(r)=A+D cos(a r²+φ₀)` at all δ — **NOT IDENTIFIABLE** as absolute calibration; rely on ring radii/spacing where QC passed.
- **δ=7.16 mm experiment:** Corrected centroid shows **relatively dark** central core vs annulus in `REV02_4b_CENTRAL_INTERFERENCE.csv`.

