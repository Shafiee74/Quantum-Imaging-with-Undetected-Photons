# Convergence verification (read-only, no new simulations)

Source: `revision/REV-06_2_3_Final_Independent_Verification/arrays/REV06_convergence_detector_arrays.npz`
Reference grid: **N_ref = 576**

## Detector contract
- Grid: 48×48, pitch 16.0 µm, FOV 768.0 µm
- Metric: `Delta I = I_step - I_clear` (unnormalized), area-weighted L2

## Recomputed E_N vs archived CSV

| profile | N | E_N (recomputed) | E_N (CSV) | |Δ| |
|---------|---|------------------|-----------|-----|
| A | 240 | 1.288715e-05 | 1.288715e-05 | 0.00e+00 (PASS) |
| A | 336 | 5.772441e-06 | 5.772441e-06 | 0.00e+00 (PASS) |
| A | 480 | 1.573099e-06 | 1.573099e-06 | 0.00e+00 (PASS) |
| B | 240 | 1.020238e-04 | 1.020238e-04 | 0.00e+00 (PASS) |
| B | 336 | 3.579287e-05 | 3.579287e-05 | 0.00e+00 (PASS) |
| B | 480 | 8.159595e-06 | 8.159595e-06 | 0.00e+00 (PASS) |
| C | 240 | 1.288031e-05 | 1.288031e-05 | 0.00e+00 (PASS) |
| C | 336 | 5.769089e-06 | 5.769089e-06 | 0.00e+00 (PASS) |
| C | 480 | 1.570925e-06 | 1.570925e-06 | 0.00e+00 (PASS) |
| D | 240 | 1.020218e-04 | 1.020218e-04 | 0.00e+00 (PASS) |
| D | 336 | 3.579181e-05 | 3.579181e-05 | 0.00e+00 (PASS) |
| D | 480 | 8.158650e-06 | 8.158650e-06 | 0.00e+00 (PASS) |

Maximum |recomputed − CSV| = **0.000e+00**.

## Successive grids (240→336→480→576)

See `REV06_SUCCESSIVE_GRID_DIFFERENCES.csv` (reused unchanged).

## Seed policy (SEED vs SEED+1)

Figure 3(e) protocol uses `SEED` for transparent and `SEED+1` for amplitude-step targets. 
With `detector_noise=False` and deterministic `quiet_state`, the stored maps satisfy 
`Delta I = I_step - I_clear` exactly; recomputed L2 metrics match archived CSV. 
No stochastic detector or EM noise is applied; any RNG stream offset does not alter 
the archived deterministic intensity fields used for convergence.

**NaN on N_ref rows:** reference self-comparison is excluded (not a PASS).

No continuum-extrapolation claim.