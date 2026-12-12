"""Manifest contract for correlator analysis."""

from __future__ import annotations

import math
from typing import Literal

from lamet_agent.contract import (
    CheckContext,
    Depends,
    Issue,
    List,
    Provides,
    Recommends,
    Source,
    Value,
    stage_job_rules,
)
from lamet_agent.stages.correlator_analysis.ask import (
    pt2_windows as recommend_pt2_windows,
    pt3_windows as recommend_pt3_windows,
)
from lamet_agent.stages.correlator_analysis._scope import FIT_SCOPE_ATOMS, parse_fit_scope, valid_scope_stage


def _positive(value: int | float) -> bool:
    return math.isfinite(value) and value > 0


def _nonnegative(value: int) -> bool:
    return value >= 0


def _nonempty(value: list[object]) -> bool:
    return len(value) > 0


def _finite(value: int | float) -> bool:
    return math.isfinite(value)


def _unit_interval(value: int | float) -> bool:
    return math.isfinite(value) and 0 <= value <= 1


def _unique(value: list[object]) -> bool:
    return len(set(value)) == len(value)


def _nonempty_unique(value: list[object]) -> bool:
    return _nonempty(value) and _unique(value)


def _nonempty_string(value: str) -> bool:
    return bool(value)


def _json_path(value: str) -> bool:
    return value.lower().endswith(".json")


def _unique_record_ids(value: list[object]) -> bool:
    ids = [item.get("id") for item in value if isinstance(item, dict)]
    return len(ids) == len(value) and all(isinstance(item, str) and item for item in ids) and len(set(ids)) == len(ids)


def _valid_nstate_map(value: object) -> bool:
    if not isinstance(value, dict) or not value:
        return False
    for key, counts in value.items():
        if not isinstance(key, str) or key not in FIT_SCOPE_ATOMS:
            return False
        if not isinstance(counts, list) or not counts:
            return False
        if any(isinstance(count, bool) or not isinstance(count, int) or count < 1 for count in counts):
            return False
    return True


def _time_window(value: dict) -> bool:
    return (
        set(value) == {"tmin", "tmax"}
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value.values())
        and 0 <= value["tmin"] < value["tmax"]
    )


# ruff: disable[E501]
# fmt: off
PARAM_RULES = (
    Recommends("", "analysis_method", physics="Selects the primary correlator-analysis output: existing nonlinear least-squares or Lanczos, or the direct unpolarized nucleon GPD ratio-to-amplitude decomposition.", default="lsqfit"),
    Value("analysis_method", Literal["lsqfit", "lanczos", "gpd_decomposition"], physics="'lsqfit' fits authored correlator models; 'lanczos' extracts through the Lanczos algorithm; 'gpd_decomposition' is the Q200 unpolarized vector-current H/E ratio and plateau decomposition at xi=0, using packed or separated three_point records."),
    Recommends("gpd_decomposition", "tsep", default=10, physics="Source-sink separation for the direct ratio-plus-plateau estimator; the fit-based GPD path takes it from pt3_windows."),
    Depends("gpd_decomposition", "tsep", physics="The direct estimator's three-point tau grid must end at tsep."),
    Value("gpd_decomposition.tsep", int, physics="Positive source-sink separation in lattice units.", validator=_positive),
    Recommends("gpd_decomposition", "tau_cut", default=3, physics="Symmetric cut for the direct plateau estimator; the fit-based GPD path takes it from pt3_windows."),
    Depends("gpd_decomposition", "tau_cut", physics="A plateau window is required for the ratio average."),
    Value("gpd_decomposition.tau_cut", int, physics="Nonnegative plateau cut leaving at least two insertion times.", validator=_nonnegative),
    Recommends("gpd_decomposition", "decompose_gpd", default=None, physics="The direct and fit-based GPD paths share the same unpolarized H/E conventions and mass input; flat fields remain accepted for older manifests."),
    Value("gpd_decomposition.decompose_gpd", dict, physics="Shared unpolarized vector H/E options: nucleon_mass_lattice and optional flavors, i_phase_correction, amplitude_phase, and he_definition."),
    Recommends("gpd_decomposition", "nucleon_mass_lattice", default=None, physics="Legacy flat alias for decompose_gpd.nucleon_mass_lattice; retained for existing manifests."),
    Value("gpd_decomposition.nucleon_mass_lattice", (int, float, type(None)), physics="Legacy flat alias: positive nucleon mass in lattice units.", validator=lambda value: value is None or _positive(value)),
    Recommends("gpd_decomposition", "flavors", default=None, physics="Legacy flat alias for decompose_gpd.flavors; retained for existing manifests."),
    Value("gpd_decomposition.flavors", (list, type(None)), physics="Legacy flat alias: nonempty unique subset of u-d and u+d.", validator=lambda value: value is None or (bool(value) and len(set(value)) == len(value) and all(item in ("u-d", "u+d") for item in value))),
    Recommends("gpd_decomposition", "i_phase_correction", default=None, physics="Legacy flat alias for decompose_gpd.i_phase_correction; retained for existing manifests."),
    Value("gpd_decomposition.i_phase_correction", (bool, type(None)), physics="Legacy flat alias for the listed i phase correction."),
    Recommends("gpd_decomposition", "amplitude_phase", default=None, physics="Legacy flat alias for decompose_gpd.amplitude_phase; retained for existing manifests."),
    Value("gpd_decomposition.amplitude_phase", (bool, type(None)), physics="Legacy flat alias for the phase.py amplitude convention."),
    Recommends("gpd_decomposition", "he_definition", default=None, physics="Legacy flat alias for decompose_gpd.he_definition; retained for existing manifests."),
    Value("gpd_decomposition.he_definition", (str, type(None)), physics="Legacy flat alias: H/E combination convention.", validator=lambda value: value is None or value in ("lorentz_invariant", "standard")),
    Recommends("lsqfit", "qda_window", physics="An explicit independent source window is optional.", default=None),
    Recommends("lsqfit", "decompose_gpd", physics="Optionally decompose aligned unpolarized nucleon GPD projected matrix elements after the NonBreit joint fit; uses the same H/E option object as the direct estimator.", default=None),
    Value("lsqfit.decompose_gpd", dict, physics="Shared unpolarized vector H/E options: nucleon_mass_lattice and optional flavors, i_phase_correction, amplitude_phase, and he_definition."),
    Recommends("lsqfit", "qda_windows_by_z", physics="Optional static coordinate-specific source windows override qda_window for native TMD axial fits.", default={}),
    Recommends("lsqfit", "t_energy_source", physics="Energy convention used only to record the invariant momentum transfer for GPD and NonBreit outputs.", default="fit"),
    Value("lsqfit.t_energy_source", Literal["fit", "pion_dispersion"], physics="Use ground-state energies at the smallest fitted |z|, or the pion dispersion relation with the ensemble pion mass and the full initial and final three-momenta."),
    Recommends("lsqfit", "pt2_windows_by_state", physics="Optional explicit NonBreit fit candidates with separate initial- and final-state two-point windows; each list item is one paired candidate.", default=[]),
    Recommends("lsqfit", "qda_output", physics="The usual qDA amplitude convention remains the default.", default="ratio"),
    Recommends("lsqfit", "tmd_phase_rotation", physics="Raw axial TMDWF phases are opt-in.", default=False),
    Recommends("lsqfit", "ff_energy_gev", physics="Only the wall-current form factor needs a normalization energy.", default=None),
    Recommends("lsqfit", "priors", physics="Optional scalar Gaussian overrides use each model's named parameters before numerical conditioning.", default={}),
    Recommends("lsqfit", "sample_prior_mode", physics="Every correlator fit selects original priors or broadened center-posterior priors for replica fits.", default="center_posterior"),
    Recommends("lsqfit", "tune_z_values", physics="Authored tuning coordinates make the recommendation optional.", default=None),
    Recommends("lsqfit", "chained_prior_error_scale", physics="Independent width factor for transferring a preceding fit-stage posterior; omitted retains the legacy posterior_prior_error_scale fallback.", default=None),
    Value("lsqfit.chained_prior_error_scale", (int, float), physics="Scale applied only when transferring a preceding fit-stage posterior. Omitted uses posterior_prior_error_scale for backward compatibility.", validator=_positive),
    Value("lsqfit.qda_window", dict, physics="Optional independent nonlocal correlator time window, with inclusive tmin and exclusive tmax.", validator=_time_window),
    Value("lsqfit.qda_windows_by_z", dict, physics="Native TMD axial fits may map numeric z coordinate strings to {tmin,tmax} windows. Endpoints are inclusive/exclusive; unspecified z use qda_window or the two-point window. Every replica uses the same authored window."),
    Value("lsqfit.qda_output", Literal["ratio", "tmdwf", "amplitude"], physics="ratio retains the ordinary qDA convention; tmdwf publishes the physical axial matrix element O00/E0; amplitude fits an isolated zero-momentum periodic exponential."),
    Value("lsqfit.tmd_phase_rotation", bool, physics="Rotate the native longitudinal axial qTMDWF by -i exp(-i P dot z / 2) exactly once before fitting."),
    Value("lsqfit.ff_energy_gev", (int, float), physics="Pion energy in GeV in the two-current wall-source form-factor normalization.", validator=_positive),
    Value("lsqfit.priors", dict, physics="Partial parameter-name overrides, each a gvar string such as 1.0(0.3) with finite mean and positive finite sdev, in raw fit-parameter units. log(...) keys use logarithmic means and widths; direct spectrum uses lattice-unit E0,E1,... and raw overlaps z0,z1,... before energy transformation."),
    Value("lsqfit.sample_prior_mode", Literal["original", "center_posterior"], physics="original reuses the base/authored priors on every replica; center_posterior centers replica priors on the ensemble-center posterior and scales its widths by posterior_prior_error_scale. The covariance and paired resampling remain unchanged."),
    List("lsqfit.tune_z_values", "z", physics="Authored tuning separations bypass the initial LLM recommendation when fit windows are supplied.", validator=_nonempty_unique),
    Value("lsqfit.tune_z_values.z", (int, float), physics="A longitudinal lattice separation used to select the fit candidate.", validator=_finite),
    Provides("", "lsqfit", "analysis_method", physics="The least-squares branch owns spectral and matrix-element candidate fitting."),
    Provides("", "lanczos", "analysis_method", physics="The Lanczos algorithm owns Krylov analysis and nested resampling."),
    Provides("", "gpd_decomposition", "analysis_method", physics="The nucleon GPD ratio and H/E decomposition is an authored correlator-analysis method."),
    Depends("", "component", physics="The fit needs an explicit real, imaginary, or complex channel selection."),
    Depends("lsqfit", "fit_scope", physics="The fit scope selects the observable-specific data and model function used by the least-squares fit."),
    Depends("lsqfit", "nstate", physics="Each correlator atom in fit_scope needs its own candidate state-count list so joint or chained stages can assign different truncations to different correlators."),
    Depends("lanczos", "nstate", physics="Lanczos uses one authored exported Ritz-state count and infers its internal order."),
    List("lsqfit.fit_scope", "scope", physics="The ordered entries form chained fit stages; atoms joined with '+' inside one entry share a correlated joint likelihood.", validator=_nonempty),
    Value("lsqfit.fit_scope.scope", str, physics="Each list entry is one joint fit stage whose atoms are separated by '+'. List order denotes chained posterior propagation. Supported atoms are 2pt, 3pt, qda, FH, 3pt_over_2pt, 3pt_over_3pt, and wf_over_2pt; a 3pt_over_3pt scope uses the likelihood C3(z,Pz,t,tau)/C3(0,Pz,t,tau) and publishes h_B(z)/h_B(0).", validator=valid_scope_stage),
    Depends("lsqfit", "fitting_form", physics="The matrix-element model needs a forward or non-forward spectral decomposition selected by the kinematics."),
    Recommends("lsqfit", "prior_width", physics="A default prior scale is needed to set the uncertainty of underconstrained spectral and matrix-element parameters; the default is deliberately loose, and a self-ratio scope with no two-point block leaves the excited-state sector and the overall overlap scale weakly constrained.", default=[1.0]),
    Depends("lsqfit", "model_average", physics="At a fixed data window and fit-scope pipeline, false publishes the selected nstate/prior-width model; true forms per-resample, per-z logGBF-weighted means over those models."),
    Depends("lsqfit", "pt2_windows", physics="Two-point spectrum information needs candidate time windows chosen from the observed signal and uncertainty.", null_hook=recommend_pt2_windows),
    Depends("lsqfit", "pt3_windows", physics="Three-point, self-ratio, and Feynman-Hellmann observables need candidate source-sink and insertion-time windows.", null_hook=recommend_pt3_windows),
    Recommends("lsqfit", "svdcut", physics="Correlated fits need a relative covariance singular-value cutoff to suppress numerically unresolved directions.", default=1e-12),
    Recommends("lsqfit", "posterior_prior_error_scale", physics="Width factor for center_posterior replica priors, independent of prior_width. Chained transfers use this only when chained_prior_error_scale is omitted.", default=10.0),
    Depends("lsqfit", "q_min", physics="Candidate comparison needs a preferred fit-quality probability; after recommendation retries are exhausted, selection falls back across all retained numerical candidates."),
    Value("lsqfit.nstate", dict, physics="A mapping from each correlator atom in fit_scope to the positive state counts scanned for that correlator. Keys must be atoms such as 2pt, 3pt_over_2pt, or 3pt_over_3pt, never a joint '+' stage string.", validator=_valid_nstate_map),
    List("lanczos.nstate", "state_count", physics="Lanczos exports one authored Ritz-state count.", validator=_nonempty),
    List("lsqfit.prior_width", "width", physics="Multiple prior widths let the candidate scan test prior sensitivity.", validator=_nonempty),
    List("lsqfit.pt2_windows", "window", physics="Multiple two-point windows let the candidate scan test fit-range stability; the wall-current ff scope has no spectral two-point window."),
    Depends("lsqfit.pt2_windows.window", "tmin", physics="A two-point fit window requires a lower endpoint."),
    Value("lsqfit.pt2_windows.window.tmin", int, physics="The starting Euclidean lattice-time coordinate of the two-point correlator fit; it must be a nonnegative integer.", validator=_nonnegative),
    Depends("lsqfit.pt2_windows.window", "tmax", physics="A two-point fit window requires an upper endpoint."),
    Value("lsqfit.pt2_windows.window.tmax", int, physics="The exclusive ending Euclidean lattice-time coordinate of the two-point correlator fit; it must be a positive integer.", validator=_positive),
    List("lsqfit.pt2_windows_by_state", "pair", physics="Each candidate may use independent two-point fit windows for the initial and final momentum states."),
    Depends("lsqfit.pt2_windows_by_state.pair", "initial", physics="A NonBreit two-point window pair requires its initial-state fit window."),
    Value("lsqfit.pt2_windows_by_state.pair.initial", dict, physics="Initial-state two-point fit window {tmin,tmax}, with an exclusive upper endpoint.", validator=_time_window),
    Depends("lsqfit.pt2_windows_by_state.pair", "final", physics="A NonBreit two-point window pair requires its final-state fit window."),
    Value("lsqfit.pt2_windows_by_state.pair.final", dict, physics="Final-state two-point fit window {tmin,tmax}, with an exclusive upper endpoint.", validator=_time_window),
    List("lsqfit.pt3_windows", "window", physics="Multiple three-point windows let the candidate scan test insertion-range stability."),
    Depends("lsqfit.pt3_windows.window", "tsep_ls", physics="A three-point window requires the source-sink separations it uses."),
    List("lsqfit.pt3_windows.window.tsep_ls", "tsep", physics="A list is needed because one candidate window may cover several source-sink separations, which must be unique.", validator=_nonempty_unique),
    Value("lsqfit.pt3_windows.window.tsep_ls.tsep", int, physics="The Euclidean lattice-time separation between the source and sink of a three-point correlator; it must be a positive integer.", validator=_positive),
    Depends("lsqfit.pt3_windows.window", "tau_cut", physics="A three-point window requires an insertion-time cut."),
    Value("lsqfit.pt3_windows.window.tau_cut", int, physics="The number of Euclidean lattice-time slices excluded near each insertion endpoint; it must be a nonnegative integer.", validator=_nonnegative),
    Depends("lanczos", "scope", physics="The Lanczos algorithm needs to know whether to analyze a two-point spectrum or a three-point matrix element."),
    Recommends("lanczos", "inner_samples", physics="Each outer sample needs an inner bootstrap ensemble for CW filtering and median aggregation.", default=200),
    Recommends("lanczos", "precision", physics="Lanczos recurrence arithmetic needs an explicit numeric precision; zero selects the normal NumPy double-precision path.", default=0),
    Recommends("lanczos", "final_iteration", physics="The published three-point matrix uses the final Lanczos iteration; omitted values follow korr_dev and select the second-to-last usable iteration.", default=None),
    Value("component", Literal["re", "im", "both"], physics="'re' selects the real channel, 'im' the imaginary channel, and 'both' fits both channels."),
    Value("lanczos.nstate.state_count", int, physics="The number of exported Ritz states; it must be a positive integer.", validator=_positive),
    Value("lsqfit.prior_width.width", (int, float), physics="Positive factor applied exactly once to the sdev of every base or authored prior. It changes no means and does not additionally scale posterior-derived replica or chained priors.", validator=_positive),
    Value("lsqfit.model_average", bool, physics="false publishes the window-selected nstate/prior-width model; true forms per-resample, per-z normalized exp(logGBF-max(logGBF)) means over nstate and prior_width at that frozen window, strategy, and scope, without Q filtering. Between-model spread of center values is recorded separately and is not mixed into the resampled samples."),
    Value("lsqfit.fitting_form", Literal["Breit", "NonBreit"], physics="'Breit' is the equal-momentum forward decomposition; 'NonBreit' is the distinct source/sink momentum decomposition."),
    Value("lsqfit.svdcut", (int, float), physics="The relative covariance singular-value cutoff used to stabilize correlated fits; it must be finite and positive.", validator=_positive),
    Value("lsqfit.posterior_prior_error_scale", (int, float), physics="Finite positive factor for center_posterior replica prior widths. Also the legacy fallback when chained_prior_error_scale is omitted; prior_width never multiplies this factor.", validator=_positive),
    Value("lsqfit.q_min", (int, float), physics="The preferred fit-quality probability Q for acceptance; after recommendation retries are exhausted, a finite-Q candidate may be selected below it from all retained attempts.", validator=_unit_interval),
    Value("lanczos.scope", Literal["2pt_spectrum", "3pt_matrix"], physics="'2pt_spectrum' extracts a two-point spectrum; '3pt_matrix' extracts a three-point matrix element with the Lanczos algorithm."),
    Value("lanczos.inner_samples", int, physics="The number of inner bootstrap replicas used for each outer sample; it must be a positive integer.", validator=_positive),
    Value("lanczos.precision", int, physics="The number of decimal digits used for Lanczos recurrence arithmetic; it must be a nonnegative integer, with zero selecting NumPy double precision.", validator=_nonnegative),
    Value("lanczos.final_iteration", int, physics="The published three-point matrix iteration; it must be within the usable Lanczos iterations.", validator=_positive),
)

INPUT_RULES = (
    Depends("", "correlators", physics="Correlator analysis needs an explicit selection of descriptor records because one descriptor JSON can contain many correlators."),
    List("correlators", "correlator", physics="A list is needed to preserve the ordered set of correlator records used by one job.", validator=lambda value: _nonempty(value) and _unique_record_ids(value)),
    Depends("correlators.correlator", "json", physics="Each selected record needs the descriptor JSON that contains its data definition."),
    Depends("correlators.correlator", "id", physics="Each selected record needs the ID used to select one correlator definition from that descriptor."),
    Value("correlators.correlator.json", str, physics="The path to a project correlator descriptor JSON document; it must be a string ending in .json.", validator=_json_path),
    Value("correlators.correlator.id", str, physics="Descriptor record identifier. Q200 accepts packed channels or separate current/flavor/direction records with a projection axis. Selected records share one resample_group.", validator=_nonempty_string),
    Recommends("", "bootstrap_metadata", default=None, physics="Optional source of exact bootstrap draw indices and their ordered configuration IDs."),
    Source("bootstrap_metadata", physics="Optional metadata for exact bootstrap draws.", allow_job=False),
)
# fmt: on
# ruff: enable[E501]


def check_method_family(context: CheckContext) -> Issue | None:
    params = context.params
    method = params["analysis_method"]
    gpd = params.get("decompose_gpd")
    if method == "gpd_decomposition":
        tsep, tau_cut = params["tsep"], params["tau_cut"]
        if params.get("component") != "both":
            return Issue("component", "must be 'both'", "The Q200 H/E decomposition uses the complete complex projected matrix elements.")
        if tsep - 2 * tau_cut < 1:
            return Issue(
                "tau_cut",
                "leaves fewer than two insertion times",
                "The plateau includes tau_cut through tsep-tau_cut.",
            )
        if gpd is None and params.get("nucleon_mass_lattice") is None:
            return Issue("decompose_gpd", "is required", "Specify the shared unpolarized H/E conventions and nucleon mass.")
        if gpd is not None and any(
            params.get(key) is not None
            for key in ("nucleon_mass_lattice", "flavors", "i_phase_correction", "amplitude_phase", "he_definition")
        ):
            return Issue("decompose_gpd", "cannot be combined with legacy flat H/E fields", "Use the shared nested H/E options or the legacy flat fields, not both.")
    if method not in {"gpd_decomposition", "lsqfit"}:
        return None
    if method == "lsqfit":
        try:
            scope = parse_fit_scope(params["fit_scope"])
        except (TypeError, ValueError) as exc:
            return Issue(
                "fit_scope",
                str(exc),
                "The ordered scope pipeline must identify compatible joint and chained likelihoods.",
            )
        nstate = params.get("nstate")
        if isinstance(nstate, dict) and set(nstate) != scope.atom_set:
            return Issue(
                "nstate",
                "keys must match the correlator atoms in fit_scope",
                "Each atom such as 2pt or 3pt_over_2pt needs its own nstate list; joint stage strings are not keys.",
            )
    if gpd is not None:
        if not isinstance(gpd, dict):
            return Issue("decompose_gpd", "must be an object", "Specify the nucleon mass and optional H/E conventions.")
        flavors = gpd.get("flavors", ["u-d", "u+d"])
        mass = gpd.get("nucleon_mass_lattice")
        allowed = {"nucleon_mass_lattice", "flavors", "i_phase_correction", "amplitude_phase", "he_definition"}
        if (set(gpd) - allowed or type(mass) not in (int, float) or not _positive(mass)
                or not isinstance(flavors, list) or not flavors or not all(f in ("u-d", "u+d") for f in flavors)
                or len(set(flavors)) != len(flavors)
                or gpd.get("he_definition", "lorentz_invariant") not in ("lorentz_invariant", "standard")
                or any(type(gpd.get(key, False)) is not bool for key in ("i_phase_correction", "amplitude_phase"))):
            return Issue(
                "decompose_gpd", "contains invalid H/E options", "Provide a positive mass and valid phases and flavors."
            )
    if method == "gpd_decomposition":
        return None
    if gpd is not None:
        pt3 = params.get("pt3_windows") or []
        pt2 = params.get("pt2_windows") or []
        tseps = {int(tsep) for window in pt3 for tsep in window["tsep_ls"]}
        if (params.get("fitting_form") != "NonBreit" or scope.stages != (("2pt", "3pt_over_2pt"),)
                or set(nstate or {}) != {"2pt", "3pt_over_2pt"} or params.get("model_average")
                or params.get("component") != "both" or not pt2 or not pt3 or params.get("pt2_windows_by_state")
                or len(tseps) != 1 or any(len(window["tsep_ls"]) != 1 for window in pt3)):
            return Issue(
                "decompose_gpd", "requires same-tsep NonBreit joint 2pt+3pt_over_2pt candidates with both components",
                "Supply candidate state counts, prior widths, two-point windows and insertion cuts "
                "for one physical tsep.",
            )
    return None


def check_lsqfit_windows(context: CheckContext) -> Issue | None:
    if context.params["analysis_method"] != "lsqfit":
        return None
    lsqfit = context.params
    try:
        scope = parse_fit_scope(lsqfit["fit_scope"])
    except (TypeError, ValueError):
        return None
    if not scope.is_form_factor and lsqfit.get("pt2_windows") == []:
        return Issue(
            "pt2_windows", "must contain at least one window", "This scope fits a time-dependent two-point spectrum."
        )
    if (scope.needs_pt3_data or scope.is_form_factor) and not lsqfit.get("pt3_windows"):
        return Issue(
            "pt3_windows",
            "is required for three-point, self-ratio, and FH fit scopes",
            "The matrix-element fitter needs authored source-sink and insertion-time candidates.",
        )
    nonbreit_atoms = scope.atom_set & {"3pt", "3pt_over_2pt", "3pt_over_3pt"}
    if lsqfit["fitting_form"] == "NonBreit" and (
        not nonbreit_atoms or scope.atom_set - {"2pt", "3pt", "3pt_over_2pt", "3pt_over_3pt"}
    ):
        return Issue(
            "fit_scope",
            "NonBreit requires a raw 3pt, 3pt_over_2pt, or 3pt_over_3pt path and permits only an accompanying 2pt atom",
            "qDA and FH models currently use the forward spectral decomposition.",
        )
    for index, window in enumerate(lsqfit.get("pt2_windows") or []):
        if window["tmin"] >= window["tmax"]:
            return Issue(
                f"pt2_windows[{index}]",
                "must be an increasing nonnegative integer window",
                "Every two-point fit window contains physical lattice times.",
            )
    state_windows = lsqfit.get("pt2_windows_by_state") or []
    if state_windows and lsqfit["fitting_form"] != "NonBreit":
        return Issue(
            "pt2_windows_by_state",
            "is only available for NonBreit fits",
            "Independent initial- and final-state spectra are part of the non-forward kinematics.",
        )
    if state_windows and "2pt" not in scope.atom_set:
        return Issue(
            "pt2_windows_by_state",
            "requires a 2pt fit atom",
            "State-specific windows only select the initial and final two-point likelihood data.",
        )
    for index, window in enumerate(lsqfit.get("pt3_windows") or []):
        tseps = window["tsep_ls"]
        tau_cut = window["tau_cut"]
        if any(2 * tau_cut > value for value in tseps):
            return Issue(
                f"pt3_windows[{index}].tau_cut",
                "must leave at least one insertion point for every tsep",
                "The insertion cut cannot remove the complete three-point window.",
            )
    tau_cuts = [window["tau_cut"] for window in lsqfit.get("pt3_windows") or []]
    if len(set(tau_cuts)) != len(tau_cuts):
        return Issue(
            "pt3_windows",
            "tau_cut values must be unique",
            "The fit tool identifies each authored three-point window by its insertion cut.",
        )
    return None


def check_tmd_modes(context: CheckContext) -> Issue | None:
    params = context.params
    if params.get("analysis_method") != "lsqfit":
        return None
    try:
        scope = parse_fit_scope(params["fit_scope"])
    except (TypeError, ValueError):
        return None
    mode = params.get("qda_output", "ratio")
    from lamet_agent.stages.correlator_analysis._qda_windows import validate_qda_windows

    try:
        by_z = validate_qda_windows(params.get("qda_windows_by_z"))
    except ValueError as exc:
        return Issue("qda_windows_by_z", str(exc), "Each static override names one physical z coordinate.")
    if by_z and mode == "ratio":
        return Issue(
            "qda_windows_by_z", "requires an explicit TMD qda_output",
            "Coordinate-specific source windows currently apply to native axial TMD fits.",
        )
    if mode != "ratio" and not scope.is_qda:
        return Issue("qda_output", "requires a qda fit scope", "TMD axial amplitudes use nonlocal two-point data.")
    if mode == "tmdwf" and scope.stages != (("2pt", "qda"),) and scope.stages != (("qda", "2pt"),):
        return Issue("fit_scope", "tmdwf requires a joint 2pt+qda fit", "A shared overlap fixes the axial amplitude.")
    if mode == "amplitude" and (scope.stages != (("qda",),) or params["nstate"].get("qda") != [1]):
        return Issue(
            "fit_scope",
            "amplitude requires qda with nstate={qda:[1]}",
            "The p0 reference is a single periodic exponential.",
        )
    if scope.is_form_factor:
        if params.get("model_average"):
            return Issue(
                "model_average",
                "ff currently requires false",
                "The central wall-current extraction selects one authored model.",
            )
        if params.get("component") != "re" or params["nstate"].get("ff") not in ([1], [2]):
            return Issue(
                "nstate", "ff requires component=re and one state-count choice [1] or [2]", "The wall ratio is real."
            )
        if params.get("ff_energy_gev") is None:
            return Issue(
                "ff_energy_gev", "is required for ff", "The wall-source normalization requires the pion energy."
            )
        if any(t % 2 for w in params.get("pt3_windows", []) for t in w["tsep_ls"]):
            return Issue("pt3_windows", "ff requires even tsep", "The denominator is evaluated at t=tsep/2.")
    return None


def check_qda_scope(context: CheckContext) -> Issue | None:
    if context.params["analysis_method"] != "lsqfit":
        return None
    lsqfit = context.params
    try:
        scope = parse_fit_scope(lsqfit["fit_scope"])
    except (TypeError, ValueError):
        return None
    if not scope.is_qda:
        return None
    if lsqfit["fitting_form"] != "Breit":
        return Issue(
            "fitting_form",
            "must be 'Breit' for qDA fitting",
            "The implemented qDA correlator uses the forward spectral decomposition.",
        )
    if lsqfit.get("pt3_windows"):
        return Issue(
            "pt3_windows",
            "must be omitted for qDA fit scopes",
            "qDA fits consume only time-dependent local and nonlocal two-point correlators.",
        )
    return None


def check_lanczos_branch(context: CheckContext) -> Issue | None:
    if context.params.get("analysis_method") != "lanczos":
        return None
    if len(context.params.get("nstate", [])) != 1:
        return Issue(
            "nstate",
            "must contain exactly one exported Ritz-state count",
            "Lanczos orders states internally and exports one authored count.",
        )
    return None


def check_prior_controls(context: CheckContext) -> Issue | None:
    """Validate Gaussian definitions while allowing parameters unused by a candidate."""
    if context.params.get("analysis_method") != "lsqfit":
        return None
    from lamet_agent.stages._priors import validate_prior_overrides

    try:
        validate_prior_overrides(context.params.get("priors"))
    except ValueError as exc:
        return Issue("priors", str(exc), "Each model parameter needs a finite scalar mean and positive scalar width.")
    return None


JOB_RULES = stage_job_rules(PARAM_RULES, INPUT_RULES)

CHECKS = (
    check_method_family,
    check_lanczos_branch,
    check_lsqfit_windows,
    check_qda_scope,
    check_tmd_modes,
    check_prior_controls,
)
