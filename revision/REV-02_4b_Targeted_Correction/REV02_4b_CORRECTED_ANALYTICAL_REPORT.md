# REV02_4b corrected analytical phase report

## Parity and relative ABCD

Aligned round-trip (REV-02.3 verified):

\[
M_{\mathrm{rt}}(\delta)=P(a)\,L(f_i)\,P(2b)\,L(f_i)\,P(a),
\quad a=f_i+\delta,\; b=f_i-\delta.
\]

**At \(\delta=0\):** \(M_{\mathrm{rt}}(0)=-I\) (inversion on ray height).

**Relative map:**

\[
M_{\mathrm{rel}}(\delta)=M_{\mathrm{rt}}(\delta)\,M_{\mathrm{rt}}(0)^{-1}.
\]

Do **not** use \(\mathrm{diag}(-1,1)\) as a symplectic ABCD substitute for mirror parity; scalar unfolded paths use explicit geometry (ASM) or the full matrix above.

Factorization (\(\delta\neq 0\)):

\[
-M_{\mathrm{rt}}(\delta)=P(\delta)\,L\!\left(-\frac{f_i^2}{2\delta}\right)\,P(\delta).
\]

The two free-propagation legs \(P(\delta)\) in this factorization carry the diagonal momentum-space quadratic phase discussed below.

## Corrected momentum-transfer phase

For transverse wavevector \(q_i\) (paraxial, stated sign convention), the **diagonal momentum-transfer** contribution is:

\[
\phi_{\mathrm{ax}}(q_i) = -\frac{\delta\,q_i^2}{k_i},
\qquad k_i=2\pi/\lambda_i.
\]

(Not \(\delta q_i^2/(k_i f_i^2)\) — that form is dimensionally inconsistent for \(q_i\) in \(\mathrm{rad\,m^{-1}}\).)

Under \(q_i\approx -q_s\) and far-field mapping \(q_s \approx k_s\rho_s/f_c\) with \(k_s=2\pi/\lambda_s\):

\[
|\phi_{\mathrm{ax}}| \approx
\frac{2\pi\,\delta\,\rho_s^2}{\lambda_{\mathrm{eq}}\,f_c^2},
\qquad
\lambda_{\mathrm{eq}}=\frac{\lambda_s^2}{\lambda_i}.
\]

**Curvature units:** this magnitude is naturally expressed in **radians per \(\mathrm{m}^2\)** on \(\rho_s\). In **cycles per mm²**, divide by \(2\pi\) and multiply by \(10^6\) for \(\rho\) in mm.

Production reduced law (preserved, not proven exact for arbitrary apertures/multimode fields):

\[
d(\delta)=\frac{f_i^2\delta}{f_i^2+\delta^2},\qquad p_{\mathrm{rt}}=2,
\]

\[
\phi_{\mathrm{seed}}(\rho)=p_{\mathrm{rt}}\,
\frac{\pi\,d(\delta)\,\rho^2}{f_c^2\,\lambda_{\mathrm{eq}}}\;
\text{(rad on idler seed, signal camera coordinate \(\rho\)).}
\]

C_lab: \(\lambda_s=810.0\) nm, \(\lambda_i=1550.0\) nm, \(\lambda_{\mathrm{eq}}=423.2903\) nm, \(f_c=150.0\) mm, \(f_i=150.0\) mm.

## \(\delta\) vs \(d(\delta)\) (author displacements)

| \(\delta\) [mm] | \(d(\delta)\) [mm] | \((\delta-d)/\delta\) [%] |
|---|---|---|
| 4.800 | 4.795090 | 0.102 |
| 7.160 | 7.143723 | 0.227 |
| 11.620 | 11.550683 | 0.597 |

Maximum fractional difference over the experimental table is **below 0.6%** — using raw \(\delta\) as optical phase proxy slightly over-estimates curvature versus \(d(\delta)\).

## Scope limits

- Does **not** prove exact identity between the diagonal \(q\)-model and \(d(\delta)\) for finite-aperture or multimode QIUP fields.
- ASM Gaussian verification is **ideal scalar** propagation only (`REV02_4b_ASM_GAUSSIAN_VERIFICATION.csv`).

