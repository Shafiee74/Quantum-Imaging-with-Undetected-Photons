# REV-06.2–3 execution protocol (frozen)

Timestamp: 2026-12-24T14:12:18.158351+00:00

## Classification corrections (from REV-06.1)

1. Independent operator/analytical references = **independent numerical/physical-model verification**, not experimental validation.
2. Finer-grid forward model = **numerical convergence reference**, not independent physical model.
3. **REV-02.4b** Gaussian ABCD/ASM supersedes incomplete REV-02.4 propagation assessment for scalar propagation claims.
4. **REV-05 M1** QPM = unanchored theoretical calculation (not experimentally calibrated).

## Visibility (Figure 3c)

- Production: `simulate_forward` uniform object, `V_50_50` from moments (24 grid, nbar=0.01, seed=20260930).
- Independent: `reference_bogoliubov.py` operator moments + architecture-specific phase scan (no `V_sim(1)`).
- Mandatory T: (0.0, 0.25, 1.0).
- Implementation equivalence tolerance: 1e-06 (predeclared).

## Convergence (Figure 3e extension)

- Protocol mirrors `tools/figure3e_fixed_detector_evidence.py` (`Delta I` amplitude-step object).
- N grids: (240, 336, 480, 576); N_ref primary 576.
- Operational E_N tolerance: 0.002.

## Magnification

- Reuse frozen CSV; optional `independent_equations` image-free check only.
