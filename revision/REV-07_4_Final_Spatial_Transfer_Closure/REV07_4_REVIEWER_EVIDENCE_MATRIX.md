# Reviewer evidence matrix (REV-07.4)

| Reviewer | Comment | Verified new evidence | Numerical highlight | Reused | Limitation | Main text | Supplement |
|----------|---------|----------------------|---------------------|--------|------------|-----------|------------|
| R1 | C3 NF correlations | CORRECTED_ANALYTICAL_REPORT + widths CSV | σ_cond=13.694 µm, σ_nf=σ_cond/|k| | REV-07.1–3 kernels | No sinc joint reference | Define planes & units | Table S widths |
| R1 | C4 edge vs propagation | DEFOCUS_MODEL + CSV | NF kernel: no Δz; optical ESF_WFHM vs ESF | REV-02 ASM scope | Not full NF propagation | State reduced model | Fig. S_NF_c |
| R2 | C4 comparability A–D | Coordinate mapping + Fig 4 reuse | M_near=Ms/Mu; Fig4 ESF frozen | Fig4 evidence | Cross-arch compare needs normalization | Clarify comparability | Fig4 context |
| R3 | MC3 Gaussian vs optics | PHYSICAL_APPROXIMATION_SCOPE | INSUFFICIENT_EVIDENCE sinc joint | Gaussian impl verified | No explicit propagation replacement | Limitations | Quadrature note |
| R3 | addl sensitivity | S_NF_d + REV07 CSV verify | w_p ±10% <0.02% σ; L ±10% ~±5% | REV-07 sensitivity | Diagnostic not uncertainty | — | Panel d |

**Q&A:** Implementation correct within Gaussian assumptions — **yes** (quadrature + parity). Physical equivalence to full SPDC — **not established**. Edge sharpness vs physical propagation distance in NF kernel — **no**; only downstream optical PSF sensitivity.
