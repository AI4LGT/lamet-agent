The evidence describes a Backus-Gilbert reconstruction of quasi-GPDs f(x),
x in the given range, from renormalized coordinate-space matrix elements f(nu)
at Ioffe times nu = z * Pz, z = 0..zmax. For every candidate (zmax, xc_bg, rho)
it lists, for the analysed flavor:

- `median_sigma_<H|E>`: median statistical error of the reconstructed f(x);
- `median_shift_from_zmax_minus_1_<H|E>_sigma`: how much f(x) changes when the
  point at zmax is added, in units of the sample uncertainty of the change;
- `resolution_width`: width of the Backus-Gilbert resolution function at
  x-bar = 0.3 and 0.6 (smaller means sharper resolution);
- `signal_of_input_at_zmax`: |f(nu)|/sigma of the input at z = zmax, and z in fm;
- `values_vs_zmax`: f(x) at a few x for every zmax at the middle xc_bg and rho.

Choose one value of each of `zmax`, `xc_bg` and `rho` from `allowed`.

Judge the candidates in this order:

1. zmax: include the z range where the input still carries signal
   (|f|/sigma well above about 2 for H) and where the reconstruction has
   converged, i.e. adding the point at zmax shifts f(x) by much less than one
   sigma. Do not extend zmax into points that are consistent with zero or that
   only add noise, and keep in mind that the perturbative matching of the
   quasi-distribution is most reliable at short distances (z of order 1 fm or
   below).
2. rho: the regulator trades resolution (small rho, narrow resolution width)
   against statistical stability (large rho). Prefer the smallest rho whose
   statistical errors are not inflated relative to the larger rho values and
   whose result is stable against the neighbouring rho.
3. xc_bg: the integration support of the kernel must exceed the x range of
   interest. Prefer a value for which f(x) inside the x range is insensitive to
   the neighbouring xc_bg candidates.

Return the selected values and a short rationale citing the numbers you used.
