# REV-03.3 reviewer evidence matrix

| Concern | Analysis | Finding | Demonstrates | Does not demonstrate | Limitation |
|---------|----------|---------|--------------|------------------------|------------|
| Unequal phase sampling | Matched C on mech. 4-pt vs full sim | ΔC_sampling small for rabbit; zero for no-object full=mech | Sampling mis-match is minor for submitted harmonics | Full explanation of exp gap | No calibrated absolute phase |
| Non-ideal 25 µm step | Ideal vs mech φ on sim | <0.001 contrast change (rabbit) | 25 µm step not main driver | Positioning/backlash errors | No independent encoder log |
| Phase origin unknown | Diagnostic Δφ sweep | Broad sim C ranges | Theoretical envelope for 4-pt contrast | Measured absolute φ | No offset fitted |
| Duplicate images | Author exclusion + conservative | π/2 mean −12%; C extrema unchanged | Duplicates identified; reassignment documented | Independent acquisition proof | No acquisition log |
| Reference interpretation | ROI stats on 2×10 ref frames | Phase-dependent signal levels | Ref ≠ dark/offset | Background for subtraction | Reference φ not documented |
| Dark unusable | Pixel stats | High saturation/noise | Authors' exclusion justified | Calibrated offset | No validated bias map |
| Equivalent background | B_eq from primary means | ~21k / ~19k ADU/pixel (manuscript selection) | Conditional bg-only hypothesis | Measured stray light | Not from ref mean alone |
| Modulation reduction | q_eq diagnostic | <1 required | Effective visibility loss scenario | Independent decoherence measure | Not fitted to model |
| Shape vs scale | Min–max 4-pt shape | π/2 arm diverges after duplicate fix | Phase-dependent distortions | Single-scale explanation | Descriptive normalization only |
| Mechanism identifiability | 4-point algebra | B and q trade-off | Non-uniqueness | Quantified loss breakdown | No multi-parameter fit |

See `REV03_3_FINAL_SCIENTIFIC_DECISION.md`.
