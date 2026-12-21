"""Stage-level large-distance and Fourier reporting."""

from __future__ import annotations

import json
from pathlib import Path

from lamet_agent.stages._reporting import (
    StageReportRecord,
    artifact_rows,
    describe_grid,
    figure_lines,
    format_value,
    kinematic_series_label,
    output_attrs,
    stage_overlay_lines,
    write_report,
)


def _variation_series_label(record: StageReportRecord) -> str | None:
    offset = record.params.get("tail_window_step_offset", 0)
    try:
        steps = int(offset)
    except (TypeError, ValueError):
        return None
    if steps == 0:
        return None
    return rf"$\Delta n_z={steps:+d}$"


def _combined_series_label(record: StageReportRecord) -> str:
    attrs = output_attrs(record)
    parts = [
        label
        for label in (
            kinematic_series_label(
                attrs,
                spacing_fm=getattr(getattr(record.output, "ensemble", None), "a_s", None),
                fallback="",
            ),
            _variation_series_label(record),
        )
        if label
    ]
    return ", ".join(parts) if parts else record.job_id


_TAIL_FORMULA = r"""
The fitted long-distance branch is used only away from the origin and is
connected to the measured/interpolated branch before the transform.
The total physical mass gap has default prior 0.5 +/- 0.3 GeV and is strictly
positive. Its exponential envelope automatically damps long-distance
oscillation amplitudes; it does not eliminate oscillatory phases or guarantee
pointwise monotonicity. No monotonic-range or matrix-element positivity filter
is required. The default minimum effective onset is 0.5 fm. GPD tail fits use
the configured `gpd_min_zmin_fm`. Candidate windows require
N_observations > N_parameters, followed by the Q/logGBF selection rule.

For the
selected observable/hadron channel, the GI/CG LA/NLA ansatz is

$$
h(z)=\left[A_2e^{i\phi_2\operatorname{sgn}z}
+\frac{A'_2e^{i\phi'_2\operatorname{sgn}z}}{|z|}\right]
e^{-(\Lambda+\Lambda_0)|z|/(\hbar c)},
$$

where the primed term is omitted at LA and $\Lambda_0$ is the authored
`Lambda0_gev` offset. The CG family divides the selected
base family by the fitted power $(|z|/1\,\mathrm{fm})^n$.  The algebraic
coordinate is therefore the numerical input coordinate in fm; only momentum
phases and the exponential decay use $\hbar c$.  The
channel-specific base structures are:

* pion valence PDF: the symmetry-reduced two-endpoint form;
* other pion PDF sectors: the three endpoint form;
* proton/nucleon PDF: the complex forward form above;
* DA: two ordered meson endpoints, with pion-only isospin constraints;
* GPD: the hadron-dependent non-forward endpoint structures.

For full nucleon GPDs the two midpoint frequencies are $\pm\Delta_z/2$.
When $\Delta_z=0$ they coincide: each of $H,E$ uses one complex coefficient
per order, $h(z>0)=(C_0+C_1/z)\exp[-(\Lambda+\Lambda_0)z/(\hbar c)]$,
with $C_1=0$ at LA. This shares the nucleon PDF tail form only.

For the real unpolarized pion valence GPD at $\xi=0$, the initial and final
longitudinal frequencies coincide. Each transfer has its own fitted amplitudes
and phase. This channel and the pion valence PDF use the same two-endpoint form

$$
h(z)=\left[A_2+2A_1\cos\left(\phi_1-\frac{P_z|z|}{\hbar c}\right)
 +\frac{1}{|z|}\left(A'_2+2A'_1\cos\left(\phi'_1-\frac{P_z|z|}{\hbar c}\right)\right)\right]
e^{-(\Lambda+\Lambda_0)|z|/(\hbar c)},
$$

with the CG power applied afterward. Other GPD tails use the endpoint structures
selected by the hadron and the paired-flow convention.  Thus the parameter
names are model- and observable-dependent; short-distance data are never
replaced by the asymptotic ansatz.

For a DA the two endpoint contributions retain the momentum phase explicitly,

$$
h_{\rm DA}(z)=\left[A_1e^{i(\phi_1-P_z|z|/(\hbar c))}+A_2e^{i\phi_2}
+\frac{A'_1e^{i(\phi'_1-P_z|z|/(\hbar c))}+A'_2e^{i\phi'_2}}{|z|}\right]
e^{-\Lambda|z|/(\hbar c)},
$$

Flavor classes remove the suppressed endpoint for light-heavy orderings. Only
pion light-light DA identifies the two endpoints;
kaon retains independent endpoint amplitudes and phases. If
`phase_transfer_da=true`, the input is first multiplied by
$e^{+izP_z/(2\hbar c)}$, projected onto the real midpoint-symmetric channel,
and rotated back; if false, the complex input is retained.

GPD phases use the initial momentum, final momentum, and their signed
difference for the endpoint factors in the paper; the selected endpoint
phase-transfer convention is then applied to the whole base family. The CG
power is a phenomenological algebraic-decay factor, not a claim that a CG
matrix element is physically identical to a GI matrix element. Here $z$ in
the formula's algebraic factors, input, and range tables is in fm.
""".strip()


_TRANSFORM_FORMULA = r"""
After the selected tail is connected to the measured matrix element, each
resample is transformed with

$$
\widetilde q(x,P_z)=N\sum_z w_z\,
e^{+i(x-x_{\rm shift})P_z z/(\hbar c)}h(z),
\qquad
N=\begin{cases}P_z/(2\pi\hbar c)&\texttt{pz\_over\_2pi},\\
1/(2\pi)&\texttt{one\_over\_2pi},\\1&\texttt{none}.
\end{cases}
$$

The default has phase sign $+1$ and $x_{\rm shift}=0$.  Uniform grids use the
full endpoint rectangle weights; nonuniform grids use trapezoidal weights.
Negative-$z$ completion and the final sector projection follow the target
observable, polarization, and GPD flow provenance.  Range selection is done
on center fits; its selected range is then fixed for all resamples and
LA/NLA-prior candidates.

For `smooth=linear`, the measured weight falls linearly from one at the
selected $z_{\min}$ to zero at $z_{\max}$.  For `smooth=none`, measured data
retain unit weight through the requested extent and the fitted tail is used
only beyond it (including a possible grid-rounded outer point).
""".strip()


def _json_attr(attrs: dict[str, object], name: str) -> object:
    value = attrs.get(name)
    if not isinstance(value, str):
        return value
    return json.loads(value)


def _candidate_records(record: StageReportRecord) -> list[dict[str, object]]:
    artifacts = set(record.summary.get("artifacts", []))
    relative = (
        "diagnostics/candidates.json"
        if "diagnostics/candidates.json" in artifacts
        else "diagnostics/fourier.json"
        if "diagnostics/fourier.json" in artifacts
        else None
    )
    if relative is None:
        raise ValueError(f"job '{record.job_id}' declares no Fourier candidate diagnostics")
    path = record.artifact_directory / relative
    if not path.is_file():
        raise FileNotFoundError(f"Fourier candidate diagnostics are missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if relative == "diagnostics/fourier.json":
        if not isinstance(value, dict):
            raise TypeError("Fourier diagnostics must contain one object")
        return [
            {
                "label": value.get("candidate_id"),
                "model_id": value.get("tail_model"),
                **value,
                "model_weight": 1.0,
                "selected": True,
            }
        ]
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise TypeError("Fourier candidates.json must contain a list of objects")
    return value


def _range_records(record: StageReportRecord) -> list[dict[str, object]]:
    path = record.artifact_directory / "diagnostics" / "ranges.json"
    if not path.is_file():
        return []
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise TypeError("Fourier ranges.json must contain a list of objects")
    return value


def write_stage_report(*, records: tuple[StageReportRecord, ...], artifact_directory: Path) -> Path:
    return write_report(artifact_directory, _report_lines(records, artifact_directory))


_PION_PAIR = (
    r"Per replica, $h=(h_{\xi}^{\rm mid}+h_{-\xi}^{\rm mid})/2$. "
    r"For a bar-at-origin source $h^{\rm mid}=e^{i(P_f^z-P_i^z)z/(2\hbar c)}h$; "
    r"midpoint inputs are already aligned."
)


def _report_lines(records: tuple[StageReportRecord, ...], artifact_directory: Path) -> list[str]:
    bg_records = tuple(record for record in records if record.params.get("method") == "backus_gilbert")
    if bg_records:
        ordinary_records = tuple(record for record in records if record.params.get("method") != "backus_gilbert")
        if ordinary_records:
            lines = _report_lines(ordinary_records, artifact_directory)
            lines.extend(["", "## Backus-Gilbert Jobs", ""])
        else:
            lines = ["# Fourier Transform Stage Report", ""]
        lines.extend(
            [
                "Backus-Gilbert jobs reconstruct directly from measured coordinate-space samples. The Ioffe phase is "
                "dimensionless, nu = Pz[GeV] z[fm] / hbarc; the input momentum and coordinate provenance are retained. "
                "BG already produces the quasi-distribution; it is not followed by a second Fourier transform or a "
                "tail extrapolation. Matching, when requested, is a separate downstream stage.",
                "For each target x, the implementation forms separate cosine and sine coefficients. For "
                "$K\\in\\{\\cos,\\sin\\}$, $u_i^K=\\int_0^{x_c}K(\\nu_i y)dy$, "
                "$M_{ij}^K(x_b)=\\int_0^{x_c}(y-x_b)^2K(\\nu_i y)K(\\nu_j y)dy$, and "
                "$a^K(x_b)=[M^K(x_b)+\\rho I]^{-1}u^K/[(u^K)^T[M^K(x_b)+\\rho I]^{-1}u^K]$. "
                "The coefficients are linearly interpolated on the implementation's $\\Delta x=0.01$ grid. "
                "The output is $q_{BG}(x)=\\frac12\\sum_i[a_i^{\\cos}(|x|)\\,\\mathrm{Re}h(z_i) "
                "+ s_x s_{\\rm im} a_i^{\\sin}(|x|)\\,\\mathrm{Im}h(z_i)]$, where "
                "$\\nu_i=P_z z_i/(\\hbar c)$, $s_{\\rm im}$ is `input_imag_sign`, and "
                "$s_x=+1$ for $x<0$ and $-1$ for $x\\ge0$.",
                "",
                "| job | $Q^2$ [GeV$^2$] | $\\xi$ | $a$ [fm] | method | $P_z$ [GeV] | "
                "$z_{\\max}$ requested / used [$a$] | $x_c$ | $\\rho$ | x points | z points | "
                "mean resolution spread | max resolution spread | `input_imag_sign` |",
                "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for record in bg_records:
            attrs = output_attrs(record)
            diagnostics = record.summary.get("diagnostics", {})
            is_gpd = str(attrs.get("target_observable", "")).lower() == "gpd"
            q2_value = -float(attrs["t_gev2"]) if is_gpd and attrs.get("t_gev2") is not None else None
            q2 = format_value(0.0 if q2_value == 0.0 else q2_value) if q2_value is not None else "n/a"
            xi = (
                "undefined"
                if is_gpd and attrs.get("momentum_gev") == 0.0
                else format_value(attrs.get("xi")) if is_gpd else "n/a"
            )
            lines.append(
                f"| `{record.job_id}` | {q2} | {xi} | {format_value(record.output.ensemble.a_s)} | "
                f"`{attrs.get('fourier_strategy')}` | "
                f"{format_value(attrs.get('momentum_gev'))} | "
                f"{format_value(diagnostics.get('zmax_lattice'))} / "
                f"{format_value(diagnostics.get('zmax_effective_lattice'))} | "
                f"{format_value(record.params.get('xc_bg'))} | {format_value(record.params.get('rho'))} | "
                f"{format_value(diagnostics.get('n_x'))} | "
                f"{format_value(diagnostics.get('n_z'))} | "
                f"{format_value(diagnostics.get('resolution_spread_mean'))} | "
                f"{format_value(diagnostics.get('resolution_spread_max'))} | {attrs.get('bg_input_imag_sign', 1)} |"
            )
        lines.extend(
            [
                "",
                "The sine term changes sign at zero. Plots show both branches separately; a difference "
                "between the nearest grid points does not establish a physical discontinuity. "
                "Interpolation at the support boundary can mix a computed coefficient row with the zero row "
                "from the Q200 reference and reduce the response. Resolution spreads summarize the sine channel "
                "at the computed nodes using the unregularized penalty moments and regularized coefficients.",
                "",
                "## Artifacts",
                "",
                "| job | artifact |",
                "|---|---|",
            ]
        )
        for record in bg_records:
            lines.extend(artifact_rows(record, artifact_directory))
        for record in bg_records:
            attrs = output_attrs(record)
            lines.extend(["", f"## `{record.job_id}`", ""])
            if attrs.get("phase_transfer_gpd"):
                lines.append(f"GPD phase: `{attrs['phase_transfer_gpd']}`. BG uses only measured nonnegative z.")
                if attrs.get("signed_z_completion") == "gpd_midpoint_average":
                    lines.append(_PION_PAIR)
            lines.extend(["", *figure_lines(record, artifact_directory)])
        return lines
    if any(record.params.get("strategy") == "tmd" for record in records):
        lines = [
            "# TMD Fourier Transform Stage Report",
            "",
            "The real centered wave function is transformed with x−1/2. The PDF projection is explicit: "
            "real_even keeps Re(h) cos, while hermitian keeps Re(h) cos + Im(h) sin with exp(−i xPz) and "
            "requires both fitted input channels. The PDF "
            "uses x and a linear taper. The longitudinal physical displacement includes the off-axis "
            "direction; the ensemble lattice spacing is unchanged. Each statistical replica is transformed "
            "without resampling. Flavor normalization is applied by matching. These direct/tapered "
            "transforms do not fit a mass gap and do not implement prior-damped tail extrapolation.",
            "",
            "| job | observable | bT [fm] | P [GeV] | method | projection | sector | samples |",
            "|---|---|---:|---:|---|---|---|---:|",
        ]
        for record in records:
            attrs = output_attrs(record)
            lines.append(
                f"| `{record.job_id}` | {attrs.get('observable')} | "
                f"{format_value(attrs.get('bT_fm'))} | {format_value(attrs.get('momentum_gev'))} | "
                f"{attrs.get('fourier_strategy')} | {attrs.get('fourier_projection', 'real_even')} | "
                f"{attrs.get('sector')} | {record.output.n_sample} |"
            )
        for record in records:
            lines.extend(["", f"## {record.job_id}", "", *figure_lines(record, artifact_directory)])
        lines.extend(["", "## Artifacts", "", "| job | artifact |", "|---|---|"])
        for record in records:
            lines.extend(artifact_rows(record, artifact_directory))
        return lines
    lines = [
        "# Fourier Transform Stage Report",
        "",
        "This stage fits the finite-distance tail and transforms every resample to a quasi-distribution.",
        "",
        "## Method",
        "",
        "### Large-Distance Extrapolation",
        "",
        _TAIL_FORMULA,
        "",
        "### Fourier Transform and Projection",
        "",
        _TRANSFORM_FORMULA,
        "",
        "The fitted sample_error_mode is recorded in each candidate diagnostic; "
        "variance uses diagonal weights and covariance retains correlations.",
        "",
        "## Job Summary",
        "",
        (
            "| job | target / polarization | momentum [GeV] | sector / source / output component | "
            "selected range [fm] | selected models | Q | chi2/dof | samples |"
        ),
        "|---|---:|---|---|---|---|---:|---:|---:|",
    ]
    for record in records:
        attrs = dict(output_attrs(record))
        channels = record.artifact_directory / "diagnostics/channels.json"
        rows = (json.loads(channels.read_text(encoding="utf-8"))
                if "diagnostics/channels.json" in record.summary.get("artifacts", ()) else [record.summary])
        for row in rows:
            diagnostics = row.get("diagnostics", {})
            channel = ", ".join(str(value) for value in row.get("coordinates", {}).values())
            lines.append(
                f"| `{record.job_id}` {channel} | `{attrs.get('target_observable', 'n/a')}` / "
                f"`{attrs.get('polarization', 'n/a')}` | {format_value(attrs.get('momentum_gev'))} | "
                f"`{attrs.get('sector', record.params['scheme_scan']['sector'])}` / "
                f"`{attrs.get('source_component', 'n/a')}` / `{attrs.get('output_component', 'n/a')}` | "
                f"{diagnostics.get('selected_range_label') if channel else format_value(_json_attr(attrs, 'selected_range'))} | "
                f"{format_value(diagnostics.get('selected_fit_model_labels'))} | "
                f"{format_value(diagnostics.get('selected_Q'))} | {format_value(diagnostics.get('selected_chi2_dof'))} | "
                f"{format_value(getattr(record.output, 'n_sample', None))} |"
            )
    is_gpd = any(str(output_attrs(record).get("target_observable", "")).lower() == "gpd" for record in records)
    gpd_overview_ylabel = {
        "real": "quasi GPD (real)" if is_gpd else r"$\mathrm{Re}\,\tilde q(x)$",
        "imag": "quasi GPD (imaginary)" if is_gpd else r"$\mathrm{Im}\,\tilde q(x)$",
    }
    lines.extend(
        [
            "",
            "## Stage Overview",
            "",
            *stage_overlay_lines(
                records, artifact_directory, coordinate="x", stem="fourier_overview", xlabel=r"$x$",
                ylabel=gpd_overview_ylabel, band=True, series_label=_combined_series_label,
                legend_below=True, separate_zero_transfer=True,
            ),
        ]
    )
    lines.extend(
        [
            "",
            "## Selection Policy",
            "",
            (
                "The range scan uses the first authored order and prior width. Runtime enumerates the authored "
                "model x zmin x zmax prefix up to `max_schemes`, keeps feasible center fits, and selects the "
                "largest-logGBF fit with Q >= `q_min`, falling back to the largest Q. If no center model reaches "
                "`q_min`, range recommendations continue until the job budget is exhausted; a numerically valid "
                "maximum-Q result is then published with an explicit fallback warning. With that interval fixed, "
                "every feasible authored LA/NLA and prior-width model is refitted. `model_average=false` publishes "
                "the single center-selected model and applies it to every resample; `model_average=true` uses "
                "normalized exp(logGBF) weights over all finite-logGBF candidates and adds no separate between-model "
                "variance. The candidate diagnostics below preserve both the selected result and the alternatives."
            ),
        ]
    )
    for record in records:
        params = record.params
        scan = params["scheme_scan"]
        attrs = dict(output_attrs(record))
        q2_value = -float(attrs["t_gev2"]) if attrs.get("t_gev2") is not None else None
        q2_text = format_value(0.0 if q2_value == 0.0 else q2_value) if q2_value is not None else "n/a"
        xi_text = "undefined" if attrs.get("momentum_gev") == 0.0 else format_value(attrs.get("xi"))
        diagnostics = record.summary.get("diagnostics", {})
        candidates = _candidate_records(record)
        ranges = _range_records(record)
        candidate_rows = [
            f"| `{candidate.get('label')}` | `{candidate.get('model_id')}` | "
            f"{format_value(candidate.get('z_min_fm'))} | {format_value(candidate.get('z_max_fm'))} | "
            f"`{candidate.get('order')}` | {format_value(candidate.get('prior_width'))} | "
            f"{format_value(candidate.get('Q'))} | {format_value(candidate.get('chi2_dof'))} | "
            f"{format_value(candidate.get('model_weight'))} | {format_value(candidate.get('selected'))} |"
            for candidate in candidates
        ]
        range_rows = [
            f"| `{item.get('model_id')}` | {format_value(item.get('z_min_fm'))} | "
            f"{format_value(item.get('z_max_fm'))} | {format_value(item.get('fit_success'))} | "
            f"{format_value(item.get('Q'))} | {format_value(item.get('chi2_dof'))} | "
            f"{format_value(item.get('logGBF'))} | {format_value(item.get('selected'))} | "
            f"{format_value(item.get('error'))} |"
            for item in ranges
        ]
        parameter_names = sorted(
            {name for candidate in candidates for name in dict(candidate.get("parameter_mean", {}))}
        )
        parameter_rows = []
        for candidate in candidates:
            means = dict(candidate.get("parameter_mean", {}))
            sdevs = dict(candidate.get("parameter_sdev", {}))
            for name in parameter_names:
                parameter_rows.append(
                    f"| `{candidate.get('label')}` | `{name}` | "
                    f"{format_value(means.get(name))} | {format_value(sdevs.get(name))} |"
                )
        fallback_notice = (
            [
                "",
                "ATTENTION: at least one GPD channel did not reach `q_min` on the authored ranges; "
                "see diagnostics/channels.json for the selected fit in each channel."
                if diagnostics.get("channel_count")
                else "ATTENTION: no center model passed `q_min` after the allowed recommendation attempts; "
                "the numerically valid maximum-Q result was published anyway.",
            ]
            if diagnostics.get("fallback_no_q_passing")
            else []
        )
        lines.extend(
            [
                "",
                f"## `{record.job_id}`",
                "",
                "### Selected Fit",
                "",
                *(["See the per-channel ranges above and the model weights in the candidate table below."]
                  if diagnostics.get("channel_count") else [
                      f"- Selected range: `{diagnostics.get('selected_range_label', 'n/a')}`",
                      f"- Selected models: {format_value(diagnostics.get('selected_fit_model_labels'))}",
                      f"- Model weights: {format_value(diagnostics.get('fit_model_weights'))}",
                  ]),
                *([f"- DA phase transfer: {format_value(attrs['phase_transfer_da'])}"]
                  if attrs.get("target_observable") == "da" else []),
                *fallback_notice,
                "",
                "### Result Context",
                "",
                "| quantity | value |",
                "|---|---|",
                f"| target observable | `{attrs.get('target_observable', 'n/a')}` |",
                f"| hadron / parton | `{attrs.get('hadron', 'n/a')}` / `{attrs.get('parton', 'n/a')}` |",
                f"| polarization / construction | `{attrs.get('polarization', 'n/a')}` / "
                f"`{attrs.get('gfix', 'n/a')}` |",
                f"| momentum | {format_value(attrs.get('momentum_gev'))} GeV |",
                f"| tail family | `{attrs.get('tail_family', 'n/a')}` |",
                "| algebraic coordinate / CG modifier | "
                f"`{attrs.get('power_coordinate_unit', 'n/a')}` / "
                f"`{attrs.get('cg_power_applied', 'n/a')}` |",
                *(
                    [
                        "| GPD initial/final/delta Pz [GeV] | "
                        f"{format_value(attrs.get('initial_momentum_gev'))} / "
                        f"{format_value(attrs.get('final_momentum_gev'))} / "
                        f"{format_value(attrs.get('delta_momentum_gev'))} |",
                        f"| GPD $Q^2=-t$ [GeV$^2$] | {q2_text} |",
                        f"| GPD $\\xi$ | {xi_text} |",
                        f"| GPD $t$ [GeV$^2$] | {format_value(attrs.get('t_gev2'))} |",
                        "| GPD phase transfer / completion | "
                        f"`{attrs.get('phase_transfer_gpd', 'n/a')}` / "
                        f"`{attrs.get('gpd_completion_mode', 'n/a')}` |",
                        *([r"| Pion midpoint average per replica | " + _PION_PAIR + r" $h(-z)=h(z)^*$. |"]
                          if attrs.get("signed_z_completion") == "gpd_midpoint_average" else []),
                        *([r"| Single midpoint flow | $h(-z)=h(z)^*$ for the even pion channel. "
                           r"Only measured $z>0$ constrain the tail; reflected points add no observations. |"]
                          if attrs.get("gpd_completion_mode") == "single_flow"
                          and attrs.get("hadron") == "pion" and attrs.get("phase_transfer_gpd") == "mid_at_0" else []),
                        "| GPD case coverage | "
                        f"`{attrs.get('gpd_case_coverage', 'n/a')}`; "
                        f"{attrs.get('gpd_case_count', 'n/a')} cases |",
                    ]
                    if str(attrs.get("target_observable", "")).lower() == "gpd"
                    else []
                ),
                f"| x grid | {describe_grid(record.output.coords['x'], symbol='x')} |",
                *(
                    [f"| GPD minimum tail onset [fm] | {format_value(params['gpd_min_zmin_fm'])} |"]
                    if "gpd_min_zmin_fm" in params else []
                ),
                f"| candidate $z_{{\\min}}$ [fm] | {format_value(params['zmin_fm'])} |",
                f"| candidate $z_{{\\max}}$ [fm] | {format_value(params['zmax_fm'])} |",
                f"| extension [fm] | {format_value(params['zmax_ext_fm'])} |",
                f"| smoothing | `{params['smooth']}` |",
                f"| orders | {format_value(scan['order'])} |",
                f"| Lambda0 [GeV] | {format_value(scan.get('Lambda0_gev', 0.0))} |",
                f"| tail-prior scales | {format_value(scan['posterior_prior_error_scale'])} |",
                f"| model average | {format_value(scan['model_average'])} |",
                f"| source / output component / output scale | `{attrs.get('source_component', 'n/a')}` / "
                f"`{attrs.get('output_component', 'n/a')}` / "
                f"{format_value(attrs.get('output_scale'))} |",
                f"| transform | `{attrs.get('fourier_convention', 'n/a')}`; "
                f"prefactor `{attrs.get('prefactor', 'n/a')}` |",
                f"| quadrature | `{attrs.get('quadrature', 'n/a')}` |",
                f"| range candidates | {format_value(diagnostics.get('range_candidate_count'))} |",
                f"| model candidates | {format_value(diagnostics.get('model_candidate_count'))} |",
                "",
                "### Candidate Diagnostics",
                "",
                "#### Range and Fit-model Candidates",
                "",
                "#### Range-selection fits",
                "",
                "| tail | zmin [fm] | zmax [fm] | success | Q | chi2/dof | logGBF | selected | failure |",
                "|---|---:|---:|---|---:|---:|---:|---|---|",
                *(range_rows or ["| n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |"]),
                "",
                "#### Fixed-range model fits",
                "",
                "| label | tail | zmin [fm] | zmax [fm] | order | prior scale | Q | chi2/dof | weight | selected |",
                "|---|---|---:|---:|---|---:|---:|---:|---:|---|",
                *(candidate_rows or ["| n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |"]),
                "",
                "#### Tail posterior parameters",
                "",
                "| candidate | parameter | mean | sdev across resamples |",
                "|---|---|---:|---:|",
                *(parameter_rows or ["| n/a | n/a | n/a | n/a |"]),
                "",
                "### Projection and Field Definitions",
                "",
                (
                    f"The output records sector `{attrs.get('sector', 'n/a')}`, source component "
                    f"`{attrs.get('source_component', 'n/a')}`, x-space output component "
                    f"`{attrs.get('output_component', 'n/a')}`, and multiplicative scale "
                    f"{format_value(attrs.get('output_scale'))}. Sector is authored in "
                    "`scheme_scan`; source component and scale are derived from the target, polarization, "
                    "and sector. For a non-full GPD, the signed-y transform is projected afterward "
                    "using the polarization relation. Full GPD skips this sector projection; "
                    "`output_component` records whether the real part or both components are returned."
                ),
                "",
                "| field | meaning |",
                "|---|---|",
                "| `selected_range` | Sample-average tail interval held fixed during all resample fits. |",
                (
                    "| `tail_family`, `power_coordinate_unit`, `cg_power_applied` | Paper formula selected from "
                    "observable/hadron/sector provenance and the common fm-coordinate algebraic modifier. |"
                ),
                (
                    "| `selected_models`, `model_weights` | LA/NLA/prior candidates retained by "
                    "selection or model averaging. |"
                ),
                (
                    "| `source_component`, `output_component`, `output_scale` | Matrix-element source channel, "
                    "x-space numerical component, and normalization selected by the Fourier conventions. |"
                ),
                (
                    "| `phase_transfer_da` | Whether the midpoint DA phase/symmetry projection "
                    "was applied before tail fitting. |"
                ),
                (
                    "| `phase_transfer_gpd`, `gpd_completion_mode` | GPD endpoint convention and "
                    "signed z from measurements, a single flow, paired flows, or projected H/E "
                    "at zero (Q200) or nonzero skewness. |"
                ),
                (
                    "| `zmax_ext_fm` | Maximum physical separation of the finite transform, "
                    "distinct from the fitted data interval. |"
                ),
                (
                    "| `Q`, `chi2/dof` | Fit p-value and normalized chi-square diagnostic; neither "
                    "is a Fourier-distribution uncertainty. |"
                ),
                "",
                "### Figures",
                "",
                *figure_lines(record, artifact_directory),
                "",
                "### Artifacts",
                "",
                "| job | artifact |",
                "|---|---|",
                *artifact_rows(record, artifact_directory),
            ]
        )
    return lines
