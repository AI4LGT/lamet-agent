# Nucleon GPD decomposition stage

`gpd_decomposition` computes coordinate-space H and E GPDs of the nucleon from
one standardized HDF5 file. It is a self-contained numerical stage; the model
is consulted only for the plateau cut `tau_cut`, and only when the manifest
omits it.

## Input file

Row `i` of every array belongs to configuration `conf_list[i]`:

```text
conf_list                                       (N,)
2pt_sink                                        (N, T)
case<c>/3pt/stout<s>/proj<p>/<gamma>/Pi=...     (N, tsep+1, n_z, 8)
case<c>/2pt_source/Pi=...                       (N, T)
```

Each `case<c>` group carries integer attributes `Pi` (source momentum) and
`Pf` (sink momentum). The eight 3pt columns are
`d_z+ (re, im), d_z- (re, im), u_z+ (re, im), u_z- (re, im)`.
Projectors `13, 4, 5, 6` and operators `g0..g3` must all be present, because the
decomposition uses all 16 matrix elements.

## Chain

1. Resample all configurations with one plan from the run metadata
   (`resample_mode`, `samples`, `bin_size`, `random_seed`); the same weights are
   applied to 3pt and both 2pt functions.
2. Form `u-d` and `u+d` for each Wilson-line direction `z+`, `z-`.
3. Ratio
   `R = C3 / C2f(t) * sqrt(|C2i(t-tau) C2f(tau) C2f(t) / (C2f(t-tau) C2i(tau) C2i(t))|)`
   with source `i`, sink `f` and `t = tsep`.
4. Optional (`i_phase_correction`, default false): multiply `proj4/g0`,
   `proj5/g0`, `proj13/g1`, `proj13/g2`, `proj13/g3` by `i` (the `oper` step of
   the reference `MEs.py`). The `phase_check` diagnostic tests whether a data
   set needs it.
5. Plateau: inverse-variance weighted average over
   `tau in [tau_cut, tsep - tau_cut]`, separately for real and imaginary parts,
   with weights from the sample standard deviation of each tau point.
6. Amplitudes: least squares `ME = CC @ A` per sample and z, with the 16x8
   kinematic matrix of the reference `non_zero.py` (physical units, Pf along z,
   `Q = Pf - Pi`).
7. Amplitude phase (`amplitude_phase`, default true; reference `phase.py`):
   `A -> conj(A) * exp(-i s z (Pf_z - Pi_z) pi / L)` with `s = +1` for `z+` and
   `-1` for `z-`. At zero skewness the exponential is one but the conjugation
   remains, flipping the sign of Im H and Im E.
8. Average equivalent kinematics (reference `A_ave.py`): every case must be the
   image of case 1 under `Pi_tran` (x reflection, x-y swap, rotation, and Pz
   reflection for cases 5-8; checked at run time). Directions are combined as
   `Re: (z+ + z-)/2`, `Im: (z+ - z-)/2`; cases with `Pf_z < 0` map
   `A1, A3, A5, A7 -> conj(A)` and `A2, A4, A6, A8 -> -conj(A)`; the cases are
   then averaged with equal weights.
9. H and E: the `standard` combination of the reference `HE.py` with the case-1
   kinematics, in lattice units.

## Plateau recommendation

`ask/ask_for_plateau_window` receives, for every candidate `tau_cut`:
the distribution of correlated chi2/dof of a constant fit over all significant
channels, the fraction with p < 0.05, the plateau shift to the next narrower
window in units of its own sample uncertainty, relative errors, representative
ratios versus tau and the resulting averaged H and E. The response schema restricts
`tau_cut` to the valid candidates; the rationale is stored in the job summary.

## Outputs

- `output.nc`: averaged H and E with dims `(gpd, flavor, z)`;
- `he_by_case.nc`: H and E of each case in the case-1 convention;
- `amplitudes_averaged.nc`, `amplitudes.nc` (every case and direction),
  `matrix_elements.nc`: intermediate results;
- `plateau_scan.json`, `plots/plateau.png`, `plots/H_E.png`;
- `summary.json` diagnostics include `case_consistency`, the correlated chi2/dof
  of the individual cases around their common H and E at each z. After the
  mapping all cases estimate the same functions, so values far above one point
  to a sign or phase-convention problem (or to channel-dependent excited-state
  contamination);
- `summary.json` diagnostics also include `phase_check`, a local-limit test of
  `i_phase_correction`: at z = 0 the amplitudes entering H and E are form factors
  and must be real. Their imaginary parts (z+ direction, before averaging) are
  compared with the uncertainties for both settings, and H and E at z = 0 are
  listed for comparison with the Dirac and Pauli form factors. At Q = (2, 0, 0)
  only eight channels have nonzero coefficients, so the decomposition itself is
  exactly determined and cannot reveal a wrong relative phase.
