<!-- lamet-agent formula note; kernel=quark_gpd_gi_gt_ri_mom_nlo -->

# RI'/MOM pslash matching at NLO

This kernel implements the one-loop matrix coefficient used by the RI'/MOM
`pslash` projector for the zero-skewness quark GI gamma-t GPD. It has fixed
order NLO support only. The input quasi distribution is related to the
light-cone distribution by `q_tilde = (I + C) q`; the default `inversion="inverse"`
applies `(I + C)^{-1}`, while `inversion="first_order"` applies `I - C`.

For full quasi-grid nodes `x_i` and source column `y=x_j`, define
`r_x=x_i/y`, `r_R=mu_R^2/pz_R^2`, and

```text
C_ij = alpha_s C_F/(2 pi) * (dy/|y|) *
       [f1_ps(r_x, y Pz/mu) - |y| Pz/pz_R * f2_ps(1+y Pz/pz_R (r_x-1), r_R)]
```

for `i != j`. The diagonal is `C_jj = -sum_{i != j} C_ij`, which implements
the discretized plus prescription and makes each full-grid column sum zero.
The matrix is formed on the complete quasi grid before selecting requested
output rows. `momentum_gev` and `scale_gev` are converted to lattice units as
`p a = p[GeV] a[fm] / (hbar c)[GeV fm]`; the RI scales `mu_R` and `pz_R` are
already specified in lattice units.

The implemented support is GPD skewness `xi=0`, the RI'/MOM `pslash` projector, `r_R-1 >= 1e-6`,
and fixed NLO. Use the full signed `u-d` input before any valence projection.
The uniform input grid must cover negative and positive x without a node at
`x=0`. The two sides contribute to the same column subtraction. The stage
sets the grids, boost, target scale and lattice spacing from the quasi data,
`lc_x_ls` and `mu`; these are not RI/MOM kernel overrides.
The default RI parameters are `alpha_s=0.4044`, `mu_R=1.95145938007`, and
`pz_R=pi/3` in lattice units.

The lower numerical bound keeps the evaluated closed form away from the
cancellation near the Euclidean subtraction boundary. See Eq. (35) in
[arXiv:1807.06566](https://arxiv.org/abs/1807.06566) for the counterterm.
