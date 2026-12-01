The evidence describes nucleon three-point to two-point ratios R(tau, z) at one
source-sink separation `tsep`, for the unpolarized vector operators and four
projectors, every kinematic case, both flavor combinations and both Wilson-line
directions. A plateau value is the inverse-variance weighted average of R over
insertion times tau in [tau_cut, tsep - tau_cut]; the same window is used for
every channel and every z. Those plateau values are then decomposed into
Lorentz-invariant amplitudes and combined into the H and E GPDs.

Choose one `tau_cut` from `allowed_tau_cut`. The trade-off is excited-state
contamination near the source and sink (small tau_cut) against statistical
precision (large tau_cut).

Judge the candidates with this evidence, in order of priority:

1. `window_quality_over_all_channels`: prefer a window whose correlated
   chi2/dof distribution over the significant channels is compatible with a
   constant (median near 1, small fraction of p < 0.05). A window that includes
   visibly curved tau points shows a raised chi2/dof.
2. `shift_to_next_narrower_window_in_sigma`: if narrowing the window further
   changes the plateau by much less than one standard deviation, the current
   window is already free of resolvable excited-state contamination; if it
   still shifts by about one sigma or more, prefer the narrower window.
3. `representative_ratio` and `averaged_H_E_by_tau_cut`: confirm that the ratio is
   flat over the chosen tau range and symmetric about tsep/2, and that H and E
   are stable against the next narrower window.
4. Among windows that pass the checks above, prefer the one with the smaller
   statistical error (the smaller tau_cut). Do not select a window with only
   two or three tau points unless every wider window fails the checks.

Return the selected `tau_cut` and a short rationale citing the numbers you used.
