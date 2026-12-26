# REV-04.3 minimal production patch (applied)

## File: `optics.py`

1. `setup_selection_info` import for architecture gating.
2. `_single_crystal_far_field_lambda_s_transverse(setup)` → true for C/C_lab far field only.
3. In `idler_lens_misalignment_phase_map` far-field branch:
   - C/C_lab: `phi_ax` (with `pass_factor`) + `phi_tr = 4π(Δx x + Δy y)/(λ_s f_c)`; `phi_pass_applied=True`.
   - Other profiles: legacy combined map × `pass_factor`.

## Rebuild

```text
python build_single_file.py
python build_single_file.py --check
```

Pre-integration `optics.py` SHA-256: `3f61d00f23d9cbb309482a9be69f31b8310fa14093ac102c4b7adfd45dab0457`