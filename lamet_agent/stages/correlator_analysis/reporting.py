"""Stage-level correlator-analysis reporting."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from lamet_agent.stages._priors import validate_prior_overrides
from lamet_agent.stages._reporting import (
    StageReportRecord,
    artifact_rows,
    describe_grid,
    format_value,
    output_attrs,
    stage_overlay_lines,
    write_report,
)


_BREIT_METHOD = r"""
The least-squares branch fixes its candidate grid on sample-average data and
then applies the selected model to every resample. For an ordinary forward
matrix element the independent raw two-point and raw three-point models are

$$
C_2(t)=\sum_n \frac{z_n^2}{2E_n}\left(e^{-E_nt}+e^{-E_n(L_t-t)}\right),
\qquad
C_3(t,\tau,z)=\sum_{m,n}
\frac{O_{mn}(z)z_mz_n}{(2E_m)(2E_n)}
e^{-E_m(t-\tau)}e^{-E_n\tau}.
$$

An explicit `3pt_over_2pt` scope instead uses $R=C_3/C_2$ as its likelihood;
raw `3pt` scopes use $C_3$ itself. Both paths retain ratio diagnostics.
The published Breit matrix element is $O_{00}(z)/(2E_0)$ for raw `3pt`,
`3pt_over_2pt`, and Feynman--Hellmann scopes.
Candidate quality is evaluated at the tool-selected tuning z values; the
chosen window and model are held fixed for the full-z sample fits.
""".strip()


_SELF_RATIO_METHOD = r"""
A `3pt_over_3pt` scope divides every three-point slice by the real $z=0$ slice, so
its likelihood is $R_{\rm self}(t,\tau,z)=C_3(t,\tau,z)/C_3(t,\tau,0)$ and no
two-point denominator enters. The local $z=0$ three-point function is real, so
the same real block $D_{mn}$, whose ground state is normalized to one, divides
both numerator components and the fitted $O_{00}(z)$ is the published
$h_B(z)/h_B(0)$. The $z=0$ coordinate is excluded from the fitted grid and
published as exactly one.
""".strip()


_NONBREIT_METHOD = r"""
For non-forward kinematics, separate initial and final spectra enter the
symmetrized ratio,

$$
R_{\rm NB}(t,\tau,z)=\frac{C_3^{f\leftarrow i}(t,\tau,z)}{C_2^f(t)}
\left[\frac{C_2^i(t-\tau)C_2^f(\tau)C_2^f(t)}
{C_2^f(t-\tau)C_2^i(\tau)C_2^i(t)}\right]^{1/2},
$$

and for raw `3pt` and `3pt_over_2pt` scopes

$$
h_{\rm NB}(z)=\operatorname{sign}(z_{0,i}z_{0,f})
\frac{O_{00}(z)}{2\sqrt{E_{0,i}E_{0,f}}}.
$$
""".strip()


_QDA_METHOD = r"""
The qDA fit uses periodic raw nonlocal and local two-point decompositions.
When a unique momentum- and resampling-compatible `two_point` input is selected,
it supplies the denominator and the published matrix element is $O_{00}/z_0$.
Otherwise the qDA $z=0$ slice supplies an independent local overlap $z'_0$ and
the published matrix element is $O_{00}/z'_0$. Raw `qda` scopes fit the raw
nonlocal correlator; explicit `wf_over_2pt` scopes fit the derived ratio. Both
paths retain ratio diagnostics. A `+` joins likelihoods in one correlated fit,
while successive list entries propagate widened posteriors.
The selected time window is applied to every production sample.
""".strip()


_GPD_PROJECTION_METHOD = r"""
The nucleon GPD path uses the shared NonBreit least-squares fit for the
two-point correlators and projected three-point ratios. For each replica,
case, flavor, direction and z, the fitted projected matrix elements satisfy
$\Pi_\alpha(z)=\sum_k C_{\alpha k}(P_i,P_f,m_N,z)A_k(z)$; explicit powers
of the Wilson-line coordinate enter both the channel matrix and the H/E
projection at that z. With $\bar P_z=(P_f^z+P_i^z)/2$, $\Delta=P_f-P_i$,
$\xi_z=-\Delta_z/(2\bar P_z)$ and $Q^2=|\boldsymbol\Delta|^2-(E_f-E_i)^2$,
the vector Lorentz-invariant projection (arXiv:2508.17998, Eqs. 34-35) is
$$H=A_1-2\xi_z A_3,\qquad E=-H+2A_5+2z\bar P_z A_6+2z\Delta_z A_8.$$
Products of momenta and distances use lattice units. At zero skewness this gives
$H=A_1$ and $E=-A_1+2A_5+2(z/a)(aP_z)A_6$. The requested H/E combinations
are formed only when they lie in the identifiable row space of the projected
coefficient matrix. The operator phase is applied before this
decomposition. The $z+$ lane uses $+z/a$ in the channel coefficients and the
$z-$ lane uses $-z/a$; after any configured amplitude phase, the $z-$ amplitude
is mapped to the $z+$ convention using Eq. (B22) of arXiv:2209.05373:
$$\bar A_k(z)=\tfrac12[A_k(+z)+s_k A_k(-z)^*],\qquad
s=(+,-,+,-,+,-,+,-).$$
In particular the $A_6$ term enters as a difference because its coefficient
is odd in $z$. This is equivalent to projecting H and E at each signed
separation before conjugate averaging. Negative boosts are mapped to the
positive-boost convention with the same PT signs on amplitudes and weights.
The descriptor's `plus` and `minus` labels are interpreted as signed spatial
Wilson-line displacements; the packed source file records these lane labels but
does not record whether the producer applied a prior sign, phase, or conjugation
map, so that upstream provenance remains unverified.
Equivalent cases are averaged only after their kinematics agree. The fit uses the manifest's common
candidate selection, time windows, state counts, priors and resampling plan;
candidate quality and rejected fits are listed below. This extraction does
not independently establish control of excited-state effects, and an
unidentifiable amplitude is not supplied by the decomposition. Before cases
are averaged, their source/sink momenta and dispersion-derived $Q^2$ and
longitudinal $\xi$ are checked for consistency. A separate $z=0$ phase
diagnostic compares the projected-amplitude imaginary part with and without
the configured $i$ correction. The nucleon dispersion relation built from
`nucleon_mass_lattice` supplies the energies in both the projection coefficients
and $t$; the general `t_energy_source` setting applies to non-forward fits
without this decomposition.
The alternative `standard` definition uses the Euclidean temporal current
(arXiv:2508.17998, Eqs. 32–33). Let $D=E_f-E_i$, $S=E_f+E_i$,
$r=2D/S$, $p=P_f^z$ and $B=A_6+rA_8$. Then
$$H_t=A_1+rA_3+\frac{m_N^2 D z}{S p}A_4+z(\Delta_z-E_fD/p)B,\qquad
E_t=-H_t+2A_5-\frac{m_N^2 z}{p}A_4+\frac{zE_f S}{p}B.$$
Only the nonzero local columns $A_1,A_3,A_5$ enter the phase diagnostic.
Here $P_f^\perp=0$; the final longitudinal momentum enters the spin sums,
while the Fourier boost is the average. With amplitude_phase enabled the
reference conversion is $A(z)\mapsto A(z)^* e^{-i\pi (z/a)\Delta n_z/L_s}$;
otherwise the supplied data must already use the midpoint convention.
""".strip()

_TMDWF_METHOD = r"""
The axial TMDWF fit uses independent authored SS and nonlocal time windows.
Its periodic spectral terms are $C_{SS}=\sum_n Z_n^2 D_n/(2E_n)$ and
$C_{SP}=\sum_n Z_n\Phi_n D_n/2$, so the published amplitude is
$\Phi_0=O_{00}/E_0$. Numerical conditioning multiplies SS by $s$ and SP by
$\sqrt{s}$, preserving this amplitude. Native longitudinal axial data are
rotated by $-i\exp(-i\mathbf P\cdot\mathbf z/2)$ when explicitly requested.
The zero-momentum reference instead fits one periodic exponential and publishes
its unnormalized amplitude; the later ratio stage performs the local division.
""".strip()

_FF_METHOD = r"""
Each of the four wall-source currents X/X, Y/Y, X5/X5, and Y5/Y5 is divided
samplewise by $\operatorname{Re}[C_{Z5}(t/2)+C_{X5}(t/2)]^2$ and fitted to
$f[1+c_1(e^{-\Delta E\tau}+e^{-\Delta E(t-\tau)})]/[1+c_2e^{-\Delta E t/2}]$.
The aligned fitted samples are averaged over the four currents, then multiplied
by $-6L_s^3/[(P^2+E^2)/(2P^2)]$. The authored energy is in GeV and momentum
is derived from the lattice geometry. Fit-quality diagnostics retain every
current separately.
""".strip()


_FH_METHOD = r"""
For a Feynman--Hellmann scope, the summed ratio and its finite-difference slope
are

$$S(t)=\sum_{\tau=\tau_c}^{t-\tau_c}R(t,\tau),\qquad
R_{\rm FH}(t)=\frac{S(t+\Delta t)-S(t)}{\Delta t}.$$
""".strip()



_LANCZOS_METHOD = r"""
The Lanczos branch constructs the transfer-matrix Krylov problem directly from
resampled correlator moments. Its iteration count is determined by the usable
time grid, while the requested state count controls the exported Ritz states or
diagnostic state matrix. Nested resampling and Cullum--Willoughby filtering are
performed before the median Lanczos result is published.
""".strip()


def _atom_name(scope: object) -> str:
    return {
        "2pt": "2pt spectrum",
        "3pt": "raw 3pt correlator",
        "qda": "raw qDA correlator",
        "3pt_over_2pt": "3pt ratio",
        "3pt_over_3pt": "3pt self ratio",
        "FH": "Feynman--Hellmann",
        "wf_over_2pt": "qDA nonlocal/local ratio",
        "2pt_spectrum": "2pt spectrum",
        "3pt_matrix": "3pt matrix element",
    }.get(str(scope), str(scope))


def _scope_name(scope: object) -> str:
    values = list(scope) if isinstance(scope, (list, tuple)) else [scope]
    stages = [" + ".join(_atom_name(atom) for atom in str(value).split("+")) for value in values]
    return " → ".join(stages)


def _method_name(method: object, scope: object) -> str:
    if str(method) == "lanczos":
        return f"Lanczos {_scope_name(scope)} extraction"
    return f"{_scope_name(scope)} fit"


def _candidate_for_record(record: StageReportRecord) -> Mapping[str, object] | None:
    diagnostics = record.summary.get("diagnostics", {})
    decisions = record.summary.get("decisions", {})
    candidates = diagnostics.get("candidates", []) if isinstance(diagnostics, Mapping) else []
    candidate_id = decisions.get("candidate_id") if isinstance(decisions, Mapping) else None
    if not isinstance(candidates, list):
        return None
    for candidate in candidates:
        if isinstance(candidate, Mapping) and candidate.get("candidate_id") == candidate_id:
            return candidate
    return None


def _candidate_scope(candidate: Mapping[str, object] | None, record: StageReportRecord) -> object:
    if candidate is not None and candidate.get("fit_scope") is not None:
        return candidate["fit_scope"]
    scopes = record.params.get("fit_scope", record.params.get("scope", []))
    if isinstance(scopes, (list, tuple)):
        return list(scopes) if scopes else ["n/a"]
    return [str(scopes)]


def _window_text(candidate: Mapping[str, object] | None) -> str:
    if candidate is None:
        return "window not recorded"
    window = candidate.get("window", {})
    if not isinstance(window, Mapping):
        return "window not recorded"
    details: list[str] = []
    state_windows = window.get("pt2_by_state")
    if isinstance(state_windows, Mapping):
        initial = state_windows.get("initial", {})
        final = state_windows.get("final", {})
        if isinstance(initial, Mapping) and initial.get("tmin") is not None and initial.get("tmax") is not None:
            details.append(f"initial 2pt [{initial['tmin']}, {initial['tmax']})")
        if isinstance(final, Mapping) and final.get("tmin") is not None and final.get("tmax") is not None:
            details.append(f"final 2pt [{final['tmin']}, {final['tmax']})")
    elif window.get("tmin") is not None and window.get("tmax") is not None:
        details.append(f"2pt window [{window['tmin']}, {window['tmax']})")
    tseps = candidate.get("tsep_values")
    if isinstance(tseps, (list, tuple)) and tseps:
        details.append("t_sep=" + ", ".join(str(value) for value in tseps))
    if window.get("tau_min") is not None:
        details.append(f"tau cut={window['tau_min']}")
    if candidate.get("nstate") is not None:
        details.append(_nstate_text(candidate["nstate"]))
    return "; ".join(details) or "window not recorded"


def _nstate_text(value: object) -> str:
    if isinstance(value, Mapping):
        return "states " + ", ".join(f"{stage}={count}" for stage, count in value.items())
    return f"{value} state" + ("" if str(value) == "1" else "s")


def _selected_fit_text(record: StageReportRecord) -> str:
    candidate = _candidate_for_record(record)
    decisions = record.summary.get("decisions", {})
    method = candidate.get("method") if candidate is not None else decisions.get("method")
    scope = _candidate_scope(candidate, record)
    description = _method_name(method, scope)
    if candidate is not None:
        return f"{description}; {_window_text(candidate)}"
    if str(method) == "lanczos":
        diagnostics = record.summary.get("diagnostics", {})
        inspection = diagnostics.get("inspection", {}) if isinstance(diagnostics, Mapping) else {}
        iterations = inspection.get("iterations") if isinstance(inspection, Mapping) else None
        states = record.params.get("nstate")
        if isinstance(states, (list, tuple)) and states:
            states = states[0]
        details = []
        if iterations is not None:
            details.append(f"{iterations} Krylov iterations")
        if states is not None:
            details.append(f"{states} exported state" + ("s" if str(states) != "1" else ""))
        return f"{description}; " + "; ".join(details) if details else description
    return description


def _method_lines(records: tuple[StageReportRecord, ...]) -> list[str]:
    lines = ["## Method", ""]
    lsq_records = [record for record in records if record.params.get("analysis_method") == "lsqfit"]
    forms = {str(record.params.get("fitting_form")) for record in lsq_records if record.params.get("fitting_form")}
    scopes = {
        atom for record in lsq_records for stage in record.params.get("fit_scope", []) for atom in str(stage).split("+")
    }
    if "Breit" in forms:
        lines.extend([_BREIT_METHOD, ""])
    if "NonBreit" in forms:
        lines.extend([_NONBREIT_METHOD, ""])
    if any(
        record.params.get("qda_output", "ratio") == "ratio"
        and set("+".join(record.params.get("fit_scope", [])).split("+")) & {"qda", "wf_over_2pt"}
        for record in lsq_records
    ):
        lines.extend([_QDA_METHOD, ""])
    if any(record.params.get("qda_output") in {"tmdwf", "amplitude"} for record in lsq_records):
        lines.extend([_TMDWF_METHOD, ""])
    if "ff" in scopes:
        lines.extend([_FF_METHOD, ""])
    if "FH" in scopes:
        lines.extend([_FH_METHOD, ""])
    if "3pt_over_3pt" in scopes:
        lines.extend([_SELF_RATIO_METHOD, ""])
    if lsq_records:
        lines.append(
            "Within each fit scope, `+` denotes one correlated joint likelihood and successive list entries "
            "denote chained posterior propagation."
        )
        lines.append("")
    if any(record.params.get("analysis_method") == "lanczos" for record in records):
        lines.extend([_LANCZOS_METHOD, ""])
    if any(record.summary.get("result") == "gpd_h_e" for record in records):
        polarizations = {output_attrs(r).get("polarization", "unpolarized") for r in records
                         if r.summary.get("result") == "gpd_h_e"}
        if "unpolarized" in polarizations:
            lines.extend([_GPD_PROJECTION_METHOD, ""])
        if polarizations - {"unpolarized"}:
            lines.extend([r"""
Each projected ratio $\Pi$ uses the NonBreit matrix element $h_{\rm NB}$
defined above, including the sign of the source and sink overlaps.
For each replica solve $\Pi=C F$ in the asymmetric frame $P_f^\perp=0$,
$\Delta=P_f-P_i$, $P=(P_f+P_i)/2$, $\xi_z=-\Delta_3/(2P_3)$.
With Euclidean $\gamma_5=\gamma_1\gamma_2\gamma_3\gamma_4$,
$S=m+E\gamma_4-i\mathbf p\cdot\boldsymbol\gamma$, the rows are
$C_{\nu k}=\mathrm{Tr}[\Gamma_\nu S_f B_k S_i]/(2\sqrt{E_f E_i(E_f+m)(E_i+m)})$,
$\Gamma_0=(1+\gamma_4)/4$, $\Gamma_k=\Gamma_0 i\gamma_5\gamma_k$.
These standard quasi form factors use complex projected ratios directly.
Average the signed-link estimates as $[F(z)+F(-z)^*]/2$ at fixed skewness;
this is not an average over exchanged momenta. Input is midpoint by default;
the optional reference conversion conjugates and applies $e^{-i\pi(z/a)\Delta n_z/L_s}$.
""".strip(), ""])
        if "helicity" in polarizations:
            lines.extend([r"Axial (arXiv:2008.10573, Eq. 3): "
                          r"$B=(\gamma_3\gamma_5,-i\Delta_3\gamma_5/(2m))$ for "
                          r"$(\widetilde H,\widetilde E)$. At $\Delta_3=0$ only $\widetilde H$ is observable.", ""])
        if "transversity" in polarizations:
            lines.extend([r"Tensor, $j=1,2$, $i\sigma_M^{3j}=\gamma_3\gamma_j$ (Euclidean gamma matrices): "
                          r"$B=(\gamma_3\gamma_j,i(\gamma_3\Delta_j-\gamma_j\Delta_3)/(2m),"
                          r"(P_3\Delta_j-P_j\Delta_3)/m^2,i(\gamma_3P_j-\gamma_jP_3)/m)$ for "
                          r"$(H_T,E_T,\widetilde H_T,\widetilde E_T)$.", ""])
    return lines


def _sample_quality_lines(records: tuple[StageReportRecord, ...], artifact_directory: Path) -> list[str]:
    """Plot selected-production per-sample chi2/dof distributions."""
    import numpy as np

    from lamet_agent.plotting import COLOR_CYCLE, configure_plot, histogram, save_figure, series_color, start_plot

    chi2_series: list[tuple[str, np.ndarray]] = []
    for record in records:
        quality = record.summary.get("diagnostics", {}).get("sample_fit_quality", {})
        values = np.asarray(quality.get("chi2_dof", []), dtype=float) if isinstance(quality, dict) else np.asarray([])
        values = values[np.isfinite(values)]
        if values.size:
            chi2_series.append((record.job_id, values))
    if not chi2_series:
        if any(record.params.get("analysis_method") == "lanczos" for record in records):
            return [
                "Lanczos production uses nested resampling and median aggregation rather than sample-wise "
                "nonlinear fit-quality diagnostics."
            ]
        return ["No successful production sample-fit quality diagnostics were available."]
    lines = [
        "Distributions include every finite result from the selected-window production sample fits, including fits "
        "with Q below the acceptance threshold. Numerical failures are omitted from the distributions and counted "
        "separately.",
        "",
    ]
    pooled_values = np.concatenate([values for _label, values in chi2_series])
    low = float(np.min(pooled_values))
    high = float(np.max(pooled_values))
    if high <= low:
        padding = 0.05 if low == 0.0 else abs(low) * 0.05
        low, high = max(0.0, low - padding), high + padding
    automatic = max(1, int(np.histogram_bin_edges(pooled_values, bins="auto").size - 1))
    bins = np.linspace(low, high, max(1, int(np.round(automatic * 1.5))) + 1)
    start_plot()
    for index, (label, values) in enumerate(chi2_series):
        histogram(
            values, bins, color=series_color(index), label=label, histtype="stepfilled", alpha=0.45, linewidth=0.8
        )
    histogram(pooled_values, bins, color=COLOR_CYCLE[3], label="All", histtype="step", linewidth=2.2)
    span = float(bins[-1] - bins[0])
    padding = 0.02 * span if span > 0 else 0.05
    configure_plot(
        xlabel=r"$\chi^2/\mathrm{d.o.f.}$",
        ylabel="Counts",
        xlim=(max(0.0, float(bins[0]) - padding), float(bins[-1]) + padding),
        legend=True,
    )
    chi2_pdf = artifact_directory / "plots" / "sample_fit_quality_chi2.pdf"
    chi2_svg = artifact_directory / "plots" / "sample_fit_quality_chi2.svg"
    save_figure(chi2_pdf, chi2_svg)
    lines.extend(
        [
            r"![Histogram of per-sample chi2/dof](plots/sample_fit_quality_chi2.svg)",
            "",
            "[Histogram of per-sample chi2/dof (PDF)](plots/sample_fit_quality_chi2.pdf)",
        ]
    )
    return lines


_Z_PLOT_PATTERN = re.compile(r"_z(?P<z>m?\d+(?:p\d+)?)_sample0_")


def _z_token_value(token: str) -> float:
    return float(token.replace("m", "-").replace("p", "."))


def _representative_figure_lines(record: StageReportRecord, stage_directory: Path) -> list[str]:
    """Render the result plot and plots for the first, middle, and last z values."""
    raw = record.summary.get("artifacts", [])
    if not isinstance(raw, list):
        raise TypeError(f"job '{record.job_id}' summary.artifacts must be a list")
    plot_paths: list[tuple[str, Path]] = []
    by_z: dict[float, list[tuple[str, Path]]] = {}
    for relative in raw:
        if not isinstance(relative, str) or not (relative.startswith("plots/") or "/plots/" in f"/{relative}"):
            continue
        path = (record.artifact_directory / relative).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"job '{record.job_id}' declared missing plot: {path}")
        match = _Z_PLOT_PATTERN.search(Path(relative).name)
        if match is None:
            plot_paths.append((relative, path))
        else:
            by_z.setdefault(_z_token_value(match.group("z")), []).append((relative, path))
    selected_z: list[float] = []
    z_values = sorted(by_z)
    for index in (0, len(z_values) // 2, len(z_values) - 1):
        if z_values and z_values[index] not in selected_z:
            selected_z.append(z_values[index])
    selected_paths = plot_paths + [item for z_value in selected_z for item in by_z[z_value]]
    if not selected_paths:
        return ["No plot artifacts were declared."]
    lines: list[str] = []
    for relative, path in selected_paths:
        link = path.relative_to(stage_directory.resolve()).as_posix()
        label = f"{record.job_id}: {Path(relative).stem}"
        lines.append(f"![{label}]({link})" if path.suffix.lower() == ".svg" else f"[{label}]({link})")
    if z_values and len(z_values) > len(selected_z):
        shown = ", ".join(format_value(value) for value in selected_z)
        lines.insert(0, f"Representative full-z fit plots are shown for z = {shown}.")
    return lines


def _ensemble_text(record: StageReportRecord) -> str:
    ensemble = getattr(record.output, "ensemble", None)
    if ensemble is not None and all(hasattr(ensemble, name) for name in ("series", "id", "a_s", "L_s", "L_t")):
        return (
            f"{ensemble.series} / {ensemble.id}; a_s={format_value(ensemble.a_s)} fm; "
            f"L_s={ensemble.L_s}, L_t={ensemble.L_t}"
        )
    return format_value(output_attrs(record).get("ensemble", ensemble))


def _lanczos_configuration_lines(record: StageReportRecord) -> list[str]:
    diagnostics = record.summary.get("diagnostics", {})
    inspection = diagnostics.get("inspection", {}) if isinstance(diagnostics, Mapping) else {}
    if not isinstance(inspection, Mapping):
        inspection = {}
    plan = inspection.get("sampling_plan", {})
    if not isinstance(plan, Mapping):
        plan = {}
    usage = inspection.get("point_usage", {})
    if not isinstance(usage, Mapping):
        usage = {}
    selected_tseps = plan.get("selected_tseps", [])
    tsep_text = ", ".join(format_value(value) for value in selected_tseps) if selected_tseps else "not recorded"
    used = usage.get("used_per_z", plan.get("used_point_count"))
    total = plan.get("total_point_count")
    discarded = usage.get("discarded_per_z", plan.get("discarded_point_count"))
    if used is not None and total is not None:
        point_text = f"{format_value(used)} of {format_value(total)} available three-point (t_sep, tau) points per z"
        if discarded is not None:
            point_text += f" retained; {format_value(discarded)} omitted"
    else:
        point_text = "point usage was not recorded"
    states = record.params.get("nstate")
    if isinstance(states, (list, tuple)) and states:
        states = states[0]
    return [
        f"- Scope: {_scope_name(record.params.get('scope'))}",
        f"- Krylov iterations: {format_value(inspection.get('iterations'))}",
        f"- Exported states: {format_value(states)}",
        f"- Source/sink separations: $t_{{\\mathrm{{sep}}}} = {tsep_text}$",
        f"- Starting time and step: $t_0 = {format_value(inspection.get('lanczos_t0'))}$, "
        f"$\\Delta t = {format_value(inspection.get('lanczos_time_step'))}$",
        f"- Point usage: {point_text}; the retained points form the complete Krylov square.",
    ]


def _selection_policy_lines(records: tuple[StageReportRecord, ...]) -> list[str]:
    has_lsqfit = any(record.params.get("analysis_method") == "lsqfit" for record in records)
    has_lanczos = any(record.params.get("analysis_method") == "lanczos" for record in records)
    lines = ["## Selection Policy", ""]
    if has_lsqfit:
        lines.append(
            "Candidate selection is performed on sample-average fits over the authored strategies, scopes, state "
            "counts, prior widths, and time windows. The selected window, strategy, and scope are then held fixed "
            "for the full-z production fits. `model_average=false` publishes that window's selected nstate/prior "
            "model. `model_average=true` refits every authored nstate and prior width on the same frozen dataset "
            "and forms per-resample, per-z normalized exp(logGBF) means over numerically valid models, without Q "
            "filtering; between-model spread of center values is recorded separately and is not mixed into the "
            "resampled samples. If recommendation retries are exhausted, the same deterministic selector is "
            "applied once across every retained numerical candidate; numerical failures remain counted in "
            "diagnostics."
        )
        variants: list[tuple[str, int, int, bool]] = []
        for record in records:
            if record.params.get("analysis_method") != "lsqfit":
                continue
            diagnostics = record.summary.get("diagnostics", {})
            candidates = diagnostics.get("candidates", []) if isinstance(diagnostics, Mapping) else []
            models = diagnostics.get("selected_models", []) if isinstance(diagnostics, Mapping) else []
            variants.append(
                (
                    record.job_id,
                    len(candidates) if isinstance(candidates, (list, tuple)) else 0,
                    len(models) if isinstance(models, (list, tuple)) else 0,
                    bool(record.params.get("model_average")),
                )
            )
        if variants:
            lines.append("")
            lines.append(
                "Authored variants: "
                + "; ".join(
                    f"`{job}` {candidates} candidate(s) and {models} model(s) in the average"
                    for job, candidates, models, _average in variants
                )
                + "."
            )
        if any(candidates <= 1 for _job, candidates, _models, _average in variants):
            lines.append("")
            lines.append(
                "A job with one authored candidate tests no fit range, state count, or prior width: its window, "
                "`nstate`, and `prior_width` are the manifest values, not selection outcomes."
            )
        if any(average and models <= 1 for _job, _candidates, models, average in variants):
            lines.append("")
            lines.append(
                "Where `model_average=true` but one model shares the selected dataset, the average is a no-op: the "
                "published result is that model with weight 1 and the between-model spread is undefined."
            )
    if has_lanczos:
        if has_lsqfit:
            lines.append("")
        lines.append(
            "Lanczos does not scan nonlinear fit candidates. Its effective moment grid is fixed by the usable "
            "two-point and three-point time coordinates; the requested state count controls the published output."
        )
    lines.append("")
    return lines


def _prior_control_lines(record: StageReportRecord) -> list[str]:
    """Expose authored priors and distinguish their scales from posterior transfers."""
    params = record.params
    mode = params.get("sample_prior_mode", "center_posterior")
    posterior_scale = params.get("posterior_prior_error_scale", 10.0)
    chain_scale = params.get("chained_prior_error_scale")
    if chain_scale is None:
        chain_scale = posterior_scale
    lines = [
        "",
        "### Prior Controls",
        "",
        f"- Candidate prior widths: {format_value(params.get('prior_width', [1.0]))}; "
        "each factor multiplies base/authored Gaussian standard deviations once.",
        f"- Replica prior mode: `{mode}`.",
    ]
    if mode == "center_posterior":
        lines.append(f"- Center-posterior replica width factor: {format_value(posterior_scale)}.")
    else:
        lines.append("- Replica fits reuse the base/authored priors; posterior replica widening is inactive.")
    scope = params.get("fit_scope", [])
    if len(scope) > 1:
        lines.append(
            f"- Chained posterior width factor: {format_value(chain_scale)}; "
            "preceding-stage posteriors replace shared parameters separately in each replica."
        )
    overrides = validate_prior_overrides(params.get("priors"))
    if overrides:
        lines.extend([
            "",
            "Authored overrides before width scaling and numerical conditioning. "
            "`log(...)` keys use logarithmic means and widths; direct spectrum `E` keys use lattice energies "
            "and `z` keys use raw overlap amplitudes.",
            "",
            "| parameter | mean | sdev |",
            "|---|---:|---:|",
            *[
                f"| `{name}` | {format_value(value['mean'])} | {format_value(value['sdev'])} |"
                for name, value in sorted(overrides.items())
            ],
        ])
    else:
        lines.append("- No per-parameter overrides; the model's default priors are used.")
    lines.extend([
        "",
        "Fit diagnostics record the effective priors after conditioning and chained transfers, "
        "including overrides inactive in lower-state candidates.",
    ])
    return lines


def _application_summary_lines(record: StageReportRecord) -> list[str]:
    diagnostics = record.summary.get("diagnostics", {})
    if record.params.get("fit_scope") == ["ff"]:
        rows = []
        threshold = float(record.params.get("q_min", 0.05))
        for fit in diagnostics.get("fits", []):
            samples = fit.get("sample_diagnostics", [])
            below = sum(sample["Q"] < threshold for sample in samples)
            rows.append(
                f"| {fit['current']} | {format_value(fit['Q'])} | {format_value(fit['chi2_dof'])} | "
                f"{below}/{len(samples)} | {format_value(fit['ff'])} | {format_value(fit['ff_sdev'])} |"
            )
        return [
            "### Four-current Application Fit Summary",
            "",
            "The job summary shows the smallest current Q and largest current chi2/dof. "
            "Every aligned fitted sample is retained in the four-current average.",
            "",
            "| current | center Q | center chi2/dof | sample Q < threshold | bare amplitude | center uncertainty |",
            "|---|---:|---:|---:|---:|---:|",
            *rows,
        ]
    application = diagnostics.get("selected_application_fit", {}) if isinstance(diagnostics, Mapping) else {}
    fits = application.get("fits", []) if isinstance(application, Mapping) else []
    quality = diagnostics.get("sample_fit_quality", {}) if isinstance(diagnostics, Mapping) else {}
    by_z = quality.get("by_z", {}) if isinstance(quality, Mapping) else {}
    gpd_fit = record.summary.get("result") == "gpd_h_e"
    q_threshold = float(record.params.get("q_min", 0.05))
    rows: list[str] = []
    for fit in fits:
        if not isinstance(fit, Mapping):
            continue
        z_value = fit.get("z")
        lane = fit.get("gpd_lane")
        if gpd_fit and not lane:
            lane = (
                f"case={fit.get('gpd_case')}, channel={fit.get('gpd_channel')}, "
                f"{fit.get('gpd_flavor')}, {fit.get('gpd_direction')}"
            )
        stats: object = {}
        if isinstance(by_z, Mapping):
            for z_key in (str(z_value), f"{float(z_value):g}" if z_value is not None else ""):
                key = f"{z_key} {lane}" if gpd_fit else z_key
                if key in by_z:
                    stats = by_z[key]
                    break
        if not isinstance(stats, Mapping):
            stats = {}
        attempted = stats.get("attempted_samples")
        q_bad = stats.get("q_below_threshold")
        low_q = f"{q_bad}/{attempted}" if q_bad is not None and attempted is not None else "n/a"
        rows.append(
            (f"| {lane} " if gpd_fit else "")
            + f"| {format_value(z_value)} | {format_value(fit.get('Q'))} | "
            f"{format_value(fit.get('chi2_dof'))} | {format_value(stats.get('median_chi2_dof'))} | "
            f"{low_q} | {format_value(stats.get('successful_samples'))} | "
            f"{format_value(stats.get('numerical_failures'))} | {format_value(fit.get('E0'))} | "
            f"{format_value(fit.get('E0_sdev'))} |"
        )
    if not rows:
        rows = [
            ("| not recorded " if gpd_fit else "")
            + "| not recorded | not recorded | not recorded | not recorded | "
            "not recorded | not recorded | not recorded | not recorded | not recorded |"
        ]
    sample_note = (
        f"Sample statistics use all production fits for the selected window; "
        f"Q values below {q_threshold:g} are retained and reported as low-quality samples."
    )
    lines = [
        "### Full-z Application Fit Summary",
        "",
        sample_note,
        "",
        ("| case and channel " if gpd_fit else "")
        + "| z | center Q | center chi2/dof | median sample chi2/dof | "
        "Q < threshold | successful samples | numerical failures | E0 | E0 sdev |",
        ("|---" if gpd_fit else "") + "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
    ]
    if isinstance(application, Mapping) and application.get("phase_diagnostics") is not None:
        phase = application["phase_diagnostics"]
        cases = application.get("case_kinematics", {})
        consistency = application.get("case_consistency", [])
        consistency_rows = [
            f"| {item['gpd']} | {item['flavor']} | {item['part']} | {format_value(item['z'])} | "
            f"{format_value(item['chi2'])}/{item['dof']} | {item['incompatible_null_modes']} |"
            for item in consistency if isinstance(item, Mapping)
        ]
        lines.extend([
            "",
            "### GPD Phase and Case Consistency",
            "",
            "The case check compares equivalent projections at 0 < z/a ≤ 8. "
            "Only vector channels use a separate z=0 diagnostic for the optional i-phase correction.",
            "",
            *([f"- Phase diagnostic: {format_value(phase)}"] if phase else []),
            f"- Per-case kinematics: {format_value(cases)}",
            f"- Case-consistency points: {len(consistency)}",
        ])
        if consistency_rows:
            lines.extend([
                "",
                "| GPD | flavor | component | z/a | chi2/dof | incompatible null modes |",
                "|---|---|---|---:|---:|---:|",
                *consistency_rows,
            ])
    return lines


def _artifact_summary_lines(record: StageReportRecord, stage_directory: Path) -> list[str]:
    """Validate declared artifacts while exposing only the key user-facing links."""
    artifact_rows(record, stage_directory)
    raw = record.summary.get("artifacts", [])
    links: list[str] = []
    for relative in raw:
        if relative not in {"output.nc", "diagnostics/candidates.json", "diagnostics/lanczos.json"}:
            continue
        path = (record.artifact_directory / relative).resolve()
        link = path.relative_to(stage_directory.resolve()).as_posix()
        links.append(f"[{relative}]({link})")
    link_text = ", ".join(links) if links else "the declared output and diagnostic files"
    return [
        f"This job exported {link_text}, together with the result and representative diagnostic figures.",
        "The complete artifact list remains in the job summary metadata; the links above identify the primary "
        "files for inspection.",
    ]


def _dispersion_model(x_design, parameters):
    """Evaluate E^2 = m^2 + k2 p^2 + k3 p^4 a^2 on the two-column design matrix."""
    return parameters["m2"] + parameters["k2"] * x_design[:, 0] + parameters["k3"] * x_design[:, 1]


_DISPERSION_N_PARAMS = 3


def _dispersion_lines(records: tuple[StageReportRecord, ...], artifact_directory: Path) -> list[str]:
    """Restore the physical-unit ensemble dispersion plot from aligned E0 samples."""
    import gvar as gv
    import lsqfit
    import numpy as np

    from lamet_agent.data import EnsembleData
    from lamet_agent.kernels.implementation import HBAR_C_GEV_FM
    from lamet_agent.stages._priors import merge_priors, prior_diagnostics
    from lamet_agent.plotting import configure_plot, errorband, errorline, line, save_figure, series_color, start_plot

    points = []
    for record in records:
        diagnostics = record.summary.get("diagnostics", {})
        energy = diagnostics.get("dispersion_energy", {}) if isinstance(diagnostics, dict) else {}
        attrs = output_attrs(record)
        momentum = attrs.get("momentum_gev")
        ensemble = getattr(record.output, "ensemble", None)
        samples = energy.get("E0_samples", []) if isinstance(energy, dict) else []
        if momentum is None or not samples:
            continue
        lattice_samples = np.asarray(samples, dtype=float)
        if lattice_samples.ndim != 1 or np.any(~np.isfinite(lattice_samples)):
            continue
        gev2_samples = (lattice_samples * HBAR_C_GEV_FM / float(ensemble.a_t)) ** 2
        mode = str(attrs.get("sample_error_mode", "covariance"))
        point_data = EnsembleData(
            ensemble,
            str(record.output.resample),
            [[value] for value in gev2_samples],
            ["point"],
            {"point": [0]},
        )
        points.append(
            {
                "job_id": record.job_id,
                "ensemble": str(ensemble.id),
                "ensemble_info": ensemble,
                "momentum2": float(momentum) ** 2,
                "samples": gev2_samples,
                "value": point_data.average(mode)[0],
                "mode": mode,
                "resample": str(record.output.resample),
                "resample_id": attrs.get("resample_id"),
                "priors": record.params.get("priors") or {},
            }
        )
    if len(points) < 2:
        return [
            "Fewer than two jobs carried compatible ground-state energy resamples and momentum, so no "
            "dispersion plot was generated."
        ]
    groups: dict[str, list[dict[str, object]]] = {}
    for point in points:
        groups.setdefault(str(point["ensemble"]), []).append(point)
    start_plot()
    maximum = max(float(point["momentum2"]) for point in points)
    p2_line = np.linspace(0.0, maximum * 1.05 if maximum > 0.0 else 1.0, 200)
    notes: list[str] = []
    for group_index, (label, group) in enumerate(sorted(groups.items())):
        group.sort(key=lambda point: (float(point["momentum2"]), str(point["job_id"])))
        color = series_color(group_index)
        p2 = np.asarray([float(point["momentum2"]) for point in group], dtype=float)
        signatures = {(point["resample"], point["resample_id"], len(point["samples"])) for point in group}
        compatible = len(group) >= 2 and len(signatures) == 1 and next(iter(signatures))[1] is not None
        if compatible:
            sample_matrix = np.column_stack([point["samples"] for point in group])
            ensemble = group[0]["ensemble_info"]
            combined = EnsembleData(
                ensemble,
                str(group[0]["resample"]),
                list(sample_matrix),
                ["point"],
                {"point": list(range(len(group)))},
            )
            values = combined.average(str(group[0]["mode"]))
        else:
            values = np.asarray([point["value"] for point in group], dtype=object)
        errorline(p2, values, color=color, label=label or "ensemble")
        if not compatible:
            notes.append(f"`{label}` did not have aligned resamples, so its fit band was omitted.")
            continue
        if len(group) <= _DISPERSION_N_PARAMS:
            notes.append(
                f"`{label}` has {len(group)} momenta and the dispersion model has "
                f"{_DISPERSION_N_PARAMS} parameters, so the fit band was omitted."
            )
            continue
        ensemble = group[0]["ensemble_info"]
        a2 = np.full_like(p2, (float(ensemble.a_s) / HBAR_C_GEV_FM) ** 2)
        design = np.column_stack([p2, p2**2 * a2])
        prior = gv.BufferDict(
            {
                "m2": gv.gvar(float(np.min(gv.mean(values))), 10.0),
                "k2": gv.gvar(1.0, 10.0),
                "k3": gv.gvar(0.0, 10.0),
            }
        )
        try:
            overrides = {}
            definitions = {}
            for point in group:
                for name, value in validate_prior_overrides(point["priors"]).items():
                    if name not in prior:
                        continue
                    if name in definitions and not np.allclose(
                        list(definitions[name].values()), list(value.values()), rtol=1e-12, atol=0.0
                    ):
                        raise ValueError(f"conflicting dispersion prior for {name!r} across jobs")
                    definitions[name] = value
                    overrides[name] = point["priors"][name]
            prior = merge_priors(prior, overrides)
            fit = lsqfit.nonlinear_fit(data=(design, values), fcn=_dispersion_model, prior=prior, maxit=2000)
        except (FloatingPointError, OverflowError, RuntimeError, ValueError) as exc:
            notes.append(f"`{label}` dispersion fit failed: {type(exc).__name__}: {exc}")
            continue
        notes.append(
            f"`{label}` dispersion effective priors: "
            + "; ".join(
                f"`{name}` = {value['mean']:g} ± {value['sdev']:g}"
                for name, value in prior_diagnostics(prior)["effective_priors"].items()
            )
            + "."
        )
        line_design = np.column_stack([p2_line, p2_line**2 * np.full_like(p2_line, float(np.mean(a2)))])
        errorband(p2_line, _dispersion_model(line_design, fit.p), color=color)
    line(p2_line, p2_line, color="0.65", label=r"$E^2=p^2$", linestyle="dashed")
    configure_plot(
        xlabel=r"$p^2\,[\mathrm{GeV}^2]$",
        ylabel=r"$E_0^2\,[\mathrm{GeV}^2]$",
        legend=True,
        legend_loc="upper left",
        title="Dispersion relation",
    )
    pdf = artifact_directory / "plots" / "dispersion_relation.pdf"
    svg = artifact_directory / "plots" / "dispersion_relation.svg"
    save_figure(pdf, svg)
    return [
        "![Ground-state dispersion relation](plots/dispersion_relation.svg)",
        "",
        "[Dispersion relation (PDF)](plots/dispersion_relation.pdf)",
        *(["", *notes] if notes else []),
    ]


def write_stage_report(*, records: tuple[StageReportRecord, ...], artifact_directory: Path) -> Path:
    scan_axis = next(
        (
            axis
            for axis in ("Q2", "Pz")
            if records and all(getattr(record.output, "dims", None) == [axis] for record in records)
        ),
        None,
    )
    lines = [
        "# Correlator Analysis Stage Report",
        "",
        (
            "This report summarizes the selected correlator fits of local z=0 matrix elements; "
            "the stage overview uses Q^2 for form factors and Pz for moments."
            if scan_axis is not None
            else "This report summarizes the selected correlator fits and their full-z production-sample results."
        ),
        "",
    ]
    lines.extend(_method_lines(records))
    has_gpd = any(str(output_attrs(record).get("target_observable", "")).lower() == "gpd" for record in records)
    has_lsqfit = any(record.params.get("analysis_method") == "lsqfit" for record in records)
    summary_header = (
        "| job | fit method | selected fit/configuration | prior width | center Q | center chi2/dof | samples |"
        if has_lsqfit
        else "| job | fit method | configuration | samples |"
    )
    summary_separator = "|---|---|---|---:|---:|---:|---:|" if has_lsqfit else "|---|---|---|---:|"
    lines.extend(
        [
            "## Job Summary",
            "",
            summary_header,
            summary_separator,
        ]
    )
    for record in records:
        summary = record.summary
        diagnostics = summary.get("diagnostics", {})
        output = record.output
        decisions = summary.get("decisions", {})
        candidate = _candidate_for_record(record)
        gpd_fit = summary.get("result") == "gpd_h_e"
        method = (
            decisions.get("method", record.params.get("analysis_method"))
            if isinstance(decisions, Mapping)
            else record.params.get("analysis_method")
        )
        scope = _candidate_scope(candidate, record)
        if has_lsqfit:
            center_q = candidate.get("min_Q") if gpd_fit and candidate else diagnostics.get("Q")
            center_chi2 = candidate.get("worst_chi2_dof") if gpd_fit and candidate else diagnostics.get("chi2_dof")
            lines.append(
                f"| `{record.job_id}` | {_method_name(method, scope)} | "
                f"{_selected_fit_text(record)} | "
                f"{format_value(candidate.get('prior_width') if isinstance(candidate, Mapping) else None)} | "
                f"{format_value(center_q)} | "
                f"{format_value(center_chi2)} | {format_value(getattr(output, 'n_sample', None))} |"
            )
        else:
            lines.append(
                f"| `{record.job_id}` | {_method_name(method, scope)} | "
                f"{_selected_fit_text(record)} | {format_value(getattr(output, 'n_sample', None))} |"
            )
    if any(record.summary.get("result") == "gpd_h_e" for record in records):
        lines.extend([
            "",
            "GPD center fit quality uses the minimum Q and largest chi2/dof across tuned channels and z.",
        ])
    lines.extend(
        [
            "",
            "## Stage Overview",
            "",
            *stage_overlay_lines(
                records,
                artifact_directory,
                coordinate=scan_axis or "z",
                stem="local_observable" if scan_axis is not None else "correlator_overview",
                xlabel=(
                    r"$Q^2\,[\mathrm{GeV}^2]$"
                    if scan_axis == "Q2"
                    else r"$P_z\,[\mathrm{GeV}]$"
                    if scan_axis == "Pz"
                    else r"$z~/~a$"
                ),
                ylabel="bare matrix element",
                legend_below=has_gpd,
                scale_gpd_z_by_spacing=scan_axis is None,
                separate_zero_transfer=scan_axis is None and has_gpd,
            ),
            "",
            "## Sample Fit Quality",
            "",
            *_sample_quality_lines(records, artifact_directory),
        ]
    )
    energies = [
        record.summary.get("diagnostics", {}).get("dispersion_energy")
        for record in records
        if isinstance(record.summary.get("diagnostics", {}), Mapping)
    ]
    if any(energies):
        lines.extend(
            [
                "",
                "## Dispersion Relation",
                "",
                "The stage compares fitted ground-state energies against momentum when at least two compatible jobs "
                "provide the required posterior provenance.",
                "",
                *_dispersion_lines(records, artifact_directory),
            ]
        )
    lines.extend(
        [
            "",
            *_selection_policy_lines(records),
        ]
    )
    for record in records:
        params = record.params
        summary = record.summary
        diagnostics = summary.get("diagnostics", {})
        gpd_fit = summary.get("result") == "gpd_h_e"
        attrs = output_attrs(record)
        candidate = _candidate_for_record(record)
        candidates = diagnostics.get("candidates", []) if isinstance(diagnostics, Mapping) else []
        decisions = summary.get("decisions", {})
        output_coordinate = "z" if "z" in record.output.dims else next(iter(record.output.coords))
        grid_symbol = "z/a" if params.get("analysis_method") == "lanczos" else output_coordinate
        output_grid = describe_grid(record.output.coords[output_coordinate], symbol=grid_symbol)
        selected_method = (
            candidate.get("method")
            if candidate
            else decisions.get("method", params.get("analysis_method"))
            if isinstance(decisions, Mapping)
            else params.get("analysis_method")
        )
        lines.extend(
            [
                "",
                f"## `{record.job_id}`",
                "",
                "### Selected Configuration" if params.get("analysis_method") == "lanczos" else "### Selected Fit",
                "",
                f"- Fit method: {_method_name(selected_method, _candidate_scope(candidate, record))}",
            ]
        )
        if params.get("analysis_method") == "lsqfit":
            lines.extend(_prior_control_lines(record))
            quality_columns = "min Q | worst chi2/dof" if gpd_fit else "Q | chi2/dof"
            lines.extend(
                [
                    "",
                    "### Candidate Diagnostics",
                    "",
                    "| selected | averaged | weight | fit method | 2pt window | t_sep | tau cut | states | "
                    f"prior | {quality_columns} | accepted | numerical failure |",
                    "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|",
                ]
            )
            for candidate in candidates:
                if not isinstance(candidate, Mapping):
                    continue
                window = candidate.get("window", {})
                if not isinstance(window, Mapping):
                    window = {}
                pt2_text = f"[{format_value(window.get('tmin'))}, {format_value(window.get('tmax'))})"
                if pair := window.get("pt2_by_state"):
                    pt2_text = (
                        f"initial [{pair['initial']['tmin']}, {pair['initial']['tmax']}) / "
                        f"final [{pair['final']['tmin']}, {pair['final']['tmax']})"
                    )
                tseps = candidate.get("tsep_values")
                tsep_text = ", ".join(str(value) for value in tseps) if isinstance(tseps, (list, tuple)) else "n/a"
                selected_marker = candidate.get("candidate_id") == summary.get("decisions", {}).get("candidate_id")
                candidate_method = _method_name(
                    candidate.get("method"),
                    candidate.get("fit_scope", _candidate_scope(None, record)),
                )
                q = candidate.get("min_Q") if gpd_fit else candidate.get("Q", candidate.get("min_Q"))
                chi2_dof = candidate.get("worst_chi2_dof") if gpd_fit else candidate.get(
                    "chi2_dof", candidate.get("worst_chi2_dof")
                )
                lines.append(
                    f"| {'yes' if selected_marker else ''} | "
                    f"{'yes' if candidate.get('averaged') else ''} | "
                    f"{format_value(candidate.get('model_weight'))} | {candidate_method} | "
                    f"{pt2_text} | {tsep_text} | "
                    f"{format_value(window.get('tau_min'))} | {format_value(candidate.get('nstate'))} | "
                    f"{format_value(candidate.get('prior_width'))} | "
                    f"{format_value(q)} | {format_value(chi2_dof)} | "
                    f"{format_value(candidate.get('quality_passed'))} | "
                    f"{format_value(candidate.get('numerical_failure'))} |"
                )
            mapped_candidates = [candidate for candidate in candidates if isinstance(candidate, Mapping)]
            if len(mapped_candidates) == 1:
                lines.extend(
                    [
                        "",
                        "Only one candidate was authored, so this table records the fixed configuration rather than a "
                        "comparison across windows, state counts, or prior widths.",
                    ]
                )
            if params.get("model_average") and len(summary.get("diagnostics", {}).get("selected_models", [])) <= 1:
                lines.extend(
                    [
                        "",
                        "`model_average=true`, but one model shares the selected dataset, so the model average is a "
                        "no-op and the published result is that single model with weight 1.",
                    ]
                )
            tune_rows = []
            for candidate in candidates:
                if not isinstance(candidate, Mapping):
                    continue
                tuning = candidate.get("tune_z_diagnostics", {})
                if not isinstance(tuning, dict):
                    continue
                for z_value, fit in tuning.items():
                    if not isinstance(fit, dict):
                        continue
                    if params.get("decompose_gpd") and fit:
                        lane, fit = min(fit.items(), key=lambda item: item[1]["Q"])
                        z_value = f"{z_value} (lowest Q: `{lane}`)"
                    candidate_method = _method_name(
                        candidate.get("method"),
                        candidate.get("fit_scope", _candidate_scope(None, record)),
                    )
                    tune_rows.append(
                        f"| {candidate_method} | "
                        f"{_window_text(candidate)} | {z_value} | {format_value(fit.get('Q'))} | "
                        f"{format_value(fit.get('chi2_dof'))} | {format_value(fit.get('logGBF'))} |"
                    )
            if params.get("fit_scope") != ["ff"]:
                lines.extend(
                    [
                        "",
                        "### Per-tuning-z Fit Summary",
                        "",
                        "| fit method | selected window | z | Q | chi2/dof | logGBF |",
                        "|---|---|---:|---:|---:|---:|",
                        *(tune_rows or ["| n/a | n/a | n/a | n/a | n/a | n/a |"]),
                    ]
                )
            lines.extend(["", *_application_summary_lines(record)])
            if diagnostics.get("fallback_no_q_passing"):
                lines.extend(
                    [
                        "",
                        "ATTENTION: no candidate passed `q_min` after the allowed attempts; "
                        "the deterministic best candidate was published anyway.",
                    ]
                )
        else:
            lines.extend(
                [
                    "",
                    *_lanczos_configuration_lines(record),
                ]
            )
        q2_value = -float(attrs["t_gev2"]) if attrs.get("t_gev2") is not None else None
        q2_text = format_value(0.0 if q2_value == 0.0 else q2_value) if q2_value is not None else "n/a"
        xi_text = "undefined" if attrs.get("xi") is None else format_value(attrs.get("xi"))
        gpd_context = []
        if str(attrs.get("target_observable", "")).lower() == "gpd":
            gpd_context = [
                f"- GPD transfer: $Q^2=-t={q2_text}$ GeV$^2$",
                f"- GPD skewness: $\\xi={xi_text}$",
            ]
            if attrs.get("he_definition") is not None:
                if attrs.get("source_momentum") is not None and attrs.get("sink_momentum") is not None:
                    gpd_context.append(
                        f"- Initial/final momentum (lattice units): `{attrs.get('source_momentum')}` / "
                        f"`{attrs.get('sink_momentum')}`"
                    )
                if attrs.get("transfer_momentum_gev") is not None:
                    gpd_context.append(
                        f"- Transfer momentum $\\mathbf{{Q}}$ (GeV): `{attrs.get('transfer_momentum_gev')}`"
                    )
                if attrs.get("gpd_case_momenta") is not None:
                    gpd_context.extend(
                        [
                            f"- Case momenta (lattice units): `{attrs.get('gpd_case_momenta')}`",
                            f"- Case coverage: `{attrs.get('gpd_case_coverage')}` "
                            f"({attrs.get('gpd_case_count')} selected cases)",
                        ]
                    )
                if attrs.get("he_definition") is not None and attrs.get("nucleon_mass_lattice") is not None:
                    gpd_context.append(
                        f"- GPD definition: `{attrs.get('he_definition')}`; nucleon mass: "
                        f"$m_N a={format_value(attrs.get('nucleon_mass_lattice'))}$"
                    )
                if attrs.get("i_phase_correction") is not None and attrs.get("amplitude_phase") is not None:
                    gpd_context.append(
                        f"- Phase switches: `i_phase_correction={bool(attrs.get('i_phase_correction'))}`, "
                        f"`amplitude_phase={bool(attrs.get('amplitude_phase'))}`"
                    )
                fit_line = (
                    f"- Matrix-element fit: `{attrs.get('method')}` "
                    f"({attrs.get('fitting_form')}) + `decompose_gpd`"
                )
                if attrs.get("gpd_fit_candidate") is not None:
                    fit_line += f"; candidate `{attrs.get('gpd_fit_candidate')}`"
                gpd_context.append(fit_line)
        lines.extend(
            [
                "",
                "### Result Context",
                "",
                f"- Ensemble: {_ensemble_text(record)}",
                f"- Momentum: {format_value(attrs.get('momentum_gev'))} GeV",
                f"- Lattice spacing: {format_value(record.output.ensemble.a_s)} fm",
                *gpd_context,
                f"- Output grid: {output_grid}",
                "",
                "### Figures",
                "",
                *_representative_figure_lines(record, artifact_directory),
                "",
                "### Artifacts",
                "",
                *_artifact_summary_lines(record, artifact_directory),
            ]
        )
    return write_report(artifact_directory, lines)
