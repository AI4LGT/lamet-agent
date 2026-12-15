<!-- lamet-agent formula note; kernel=quark_pdf_gi_gt_hybrid_nlo; arxiv=2204.08343; source=Chou and Chen, Phys. Rev. D 106, 014507 (2022); equations=Eqs. (31), (35); paper_used=true -->

# GI $\gamma_t$ hybrid-ratio NLO kernel

This is the unpolarized $\gamma_t$ coefficient for the hybrid-ratio scheme. The coefficient is the ratio-scheme result in Eq. (31) plus the hybrid Wilson-line term in Eq. (35) of arXiv:2204.08343. The paper also gives the same coefficient for a zero-skewness GPD as for the corresponding PDF. This implementation is therefore used for the zero-skewness nonsinglet/valence channel; it is not the singlet $\gamma_z$ coefficient of arXiv:2412.20461 and does not apply at finite skewness.

With $r=x/y$ the convolution ratio, $P_z$ the hadron momentum, $z_s$ the hybrid length, and $\mathrm{Si}(u)=\int_0^u\!dt\,\sin(t)/t$, the hybrid coefficient is

$$
C_{\gamma_t}^{\mathrm{hyb-r}}(r)
= C_{\gamma_t}^{\mathrm{ratio}}\!\left(r,\frac{\mu}{|y|P_z}\right)
+ \frac{3\alpha_s C_F}{4\pi}
\left[-\frac{1}{|1-r|}
+\frac{2\,\mathrm{Si}\!\left((1-r)|y|z_sP_z\right)}{\pi(1-r)}\right]_{+(1)}^{[-\infty,\infty]} .
$$

The ratio coefficient $C_{\gamma_t}^{\mathrm{ratio}}$ is the piecewise coefficient in Eq. (31), with plus prescriptions on $r<0$, $0<r<1$, and $r>1$. In the implementation, `C_ratio_gi` supplies that coefficient and `_hybrid_gi_delta(..., strength=1.5)` supplies the displayed Wilson-line term. `build_matching_matrix_column_plus` applies the plus subtraction on the full sampled grid, while `_pdf_density` supplies the $1/|y|$ convolution measure. The sampled-grid plus subtraction uses each column total over sampled off-diagonal points; it does not add the unsampled tail of the continuous domain. The matrix uses the leading-order interpolation matrix and the first-order inverse, $I-\alpha_s(\mu) C_F K/(2\pi)$, for quasi-to-light-cone matching. The kernel evaluates $\alpha_s(\mu)$ and multiplies the NLO matrix by $C_F/(2\pi)$. When `z_s` is given in fm and $P_z$ in GeV, the code converts their product to natural units using $\hbar c=0.1973269804\,\mathrm{GeV\,fm}$.

The cancellation between the ratio and hybrid pieces leaves the sine-integral contribution to the Wilson-line correction. No singlet quark-gluon mixing term is part of this nonsinglet $\gamma_t$ kernel.
