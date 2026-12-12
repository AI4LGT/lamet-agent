# GI gamma-t unpolarized quark GPD ratio-scheme NLO kernel

Kernel: `quark_gpd_gi_gt_ratio_nlo`.

This kernel reuses the regular two-variable NLO GPD coefficient and convolution
prescription in `quark_gpd_gi_gt_hybrid_nlo`. The hybrid-only finite conversion
is

\[
\delta C_{\rm hyb}(x,y)=\frac{\alpha_s C_F}{4\pi}
\frac{6\,\operatorname{Si}[(x-y)z_sP_z]}{\pi(x-y)}.
\]

Setting the switching distance to zero gives \(\operatorname{Si}(0)=0\), so the
remaining coefficient is the ratio-scheme regular coefficient. The resulting
matrix acts as `lightcone = matrix @ quasi` and carries no `zs_fm` parameter.

The implementation shares the divided-difference treatment, finite input
window, and ordered real/virtual regulator with the hybrid kernel. It requires
`epsilon2 <= hierarchy_ratio * min_i min(|x_i-xi|, |x_i+xi|)` and excludes output
points exactly at \(x=\pm\xi\). The finite integration window and sampled input
grid still require independent convergence checks before claiming full-line
accuracy. The regulator treatment follows [arXiv:2609.20545](https://arxiv.org/abs/2609.20545),
Eqs. (9)-(10); that paper supplies the ordered-limit prescription, not the
scheme conversion term above.
