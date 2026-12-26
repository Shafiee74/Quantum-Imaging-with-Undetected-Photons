# Figure 6(a) consistency completion

The production equation in `optics.py` was not edited. Its SHA-256 remains `bd89fe2e30eea3669bbd06afc2cd2d48b00c1a902ad1057c9dff295793e1fb43`.

## Reference law

`verification/config_c/transverse_lens` now uses

\[
\Phi_{\mathrm{tr}}=\frac{4\pi}{\lambda_s f_c}(\Delta x\,x+\Delta y\,y).
\]

`pass_factor` is not applied to that term. The axial Haidinger term is still \(p_{\mathrm{rt}}\) times \(\pi d\rho^2/(f_c^2\lambda_{\mathrm{eq}})\). The runner no longer rewrites `optics.py`.

`python -m verification.config_c.transverse_lens.runner` exited 0. For Config C at 0, 20, 30, 40, 60, and 180 µm, the maximum absolute phase difference versus production was 0. The nonzero cases matched the corrected law and did not match the old extra-\(f_u\) formula. Evidence is in `evidence/task17_transverse_lens/tables/theory_vs_simulation.csv`.

## Single-file bundle

`python build_single_file.py` regenerated `qiup_digital_twin_full.py` from the modular sources. `python build_single_file.py --check` then reported that the file matches a clean rebuild, 18922 lines.

Normalized SHA-256 from `configs/single_file_build_hashes.json`: `d5889f7c414d170f9492a51d75bdf0218e345e7367f0db9babdc8efefdb0f2b1`.

`python tools/figure6a_bundle_phase_parity.py` compared the bundle with `optics.py`. Every case had maximum absolute difference 0:

| Profile | Δx (µm) | Δz (µm) | Model |
|---|---:|---:|---|
| C | 40 | 0 | \(4\pi/(\lambda_s f_c)\) |
| C_lab | 40 | 0 | \(4\pi/(\lambda_s f_c)\) |
| C_lab | 0 | 80 | axial, identical |
| C_lab | 40 | 80 | mixed, identical |
| C_lab | 0 | 2400 | Figure 6(b) grid, identical |
| A | 40 | 0 | two-crystal \(\lambda_{\mathrm{eq}}\) prism |
| B | 40 | 0 | near field, `pass_factor` 1 |
| D | 40 | 0 | near field, `pass_factor` 2 |

## Figure 6(a) rerun

`python tools/reproduce_figure6a.py` exited 0. Plotted simulated frequencies were unchanged:

`0`, `0.3292181069958847`, `0.5849663644340449`, `0.7222824124232574`, `1.005530417295123`, `2.97000297000297` cycles/mm.

The same run confirmed the archived Config A, B, and D phase maps and the pure axial `C_lab` map at `Δz = 80 µm` were unchanged, and the zero-displacement image difference was 0. Figure 6(b), 5(a), and 5(b) file hashes were unchanged.

The rerun rewrote the PDF with a new document date and ID. After those fields are removed, the bytes match the approved PDF. The approved PDF was restored. Current hashes:

| File | SHA-256 |
|---|---|
| `article figures/Figure6a_Final.png` and `Figure6a.png` | `feeca8d882895415316ad9a9e5a87b83e9ecdb34841d1ff7d545bb110dcfd4e5` |
| `article figures/Figure6a_Final.pdf` and `Figure6a.pdf` | `cc43b7b61683cb57e2fd952528b8c590458501d7af4bff9f29a29552c316c6c0` |
| `article figures/Figure6b_Final.png` | `c3e93d01ee5db4bf62a71738e7a0f16754748d5dac203aefd4689ecf78ec4f04` |
| `article figures/Figure6b_Final.pdf` | `77b90f35c294a1526950436f35e8753718e6a92f53a4f14ec4b1ba32f4fe2342` |

## Modified files

| File | SHA-256 |
|---|---|
| `verification/config_c/transverse_lens/derivation.py` | `874c0ffe06bcf743a5231b292dc2b52a9b7458fc256c57d70ebbfa7e7a1044e7` |
| `verification/config_c/transverse_lens/reference.py` | `50e7a64053760524006ab23ae24303481201d9c47a0aac7ecb93154c06ef2e21` |
| `verification/config_c/transverse_lens/runner.py` | `f1c82eae519f792290211bb8784e53b5a5030fcf9fcfeaff63c3e440fad82cd8` |
| `validation/config_c/c2_validation/transverse.py` | `56389e4c25bb2965a23c0cea65753c15806f7b75fb36ddce6e1e1d4e1b11d793` |
| `validation/config_c/c2_transverse/ROLE.md` | `f07fd889c875f8e2a49a7036aa00892667bfc200f8c459a9e1d3ebf31e50372b` |
| `qiup_digital_twin_full.py` | `d5889f7c414d170f9492a51d75bdf0218e345e7367f0db9babdc8efefdb0f2b1` |
| `configs/single_file_build_hashes.json` | `bbea6d374c03314c65423fb672090d8c5714f25a8ac987ac2d204fa53ce42dbd` |

The manuscript equations were not edited.

## Checks not executed

`pytest` still cannot collect `tests/test_figure5_6_feedback.py` or `tests/test_publication_separate_panels.py` because `pymupdf` is not installed. The axial numerical comparison and the Config A, B, and D phase comparison were executed inside `tools/reproduce_figure6a.py` and `tools/figure6a_bundle_phase_parity.py`. `tests/test_generic_uniform_collection.py` was not rerun.
