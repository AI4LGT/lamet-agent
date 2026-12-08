"""Manifest contract for renormalization."""

from __future__ import annotations

import inspect
import math
import types
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

import numpy as np

from lamet_agent.contract import CheckContext, Depends, Issue, Provides, Recommends, Source, Value, stage_job_rules
from lamet_agent.kernels import load_renormalization_kernel
from lamet_agent.ui import warning
from lamet_agent.stages.renormalization import _zo_contract
from lamet_agent.stages._priors import valid_prior_overrides
from lamet_agent.stages.renormalization._wilson_factor import parse_wilson_priors


def _annotation_accepts(annotation: Any, value: Any) -> bool:
    """Return whether a JSON value matches one supported kernel annotation."""
    if annotation is Any:
        return True
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin in (Union, types.UnionType):
        return any(_annotation_accepts(candidate, value) for candidate in arguments)
    if origin is Literal:
        return any(type(value) is type(choice) and value == choice for choice in arguments)
    if annotation is np.ndarray:
        return isinstance(value, list) and all(
            isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
        )
    if annotation is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if annotation is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if annotation is str:
        return isinstance(value, str)
    if annotation is bool:
        return isinstance(value, bool)
    if annotation is type(None):
        return value is None
    if origin is list:
        return isinstance(value, list) and all(_annotation_accepts(arguments[0], item) for item in value)
    return False


def _kernel_parameter_issues(kernel: Any, values: dict[str, Any]) -> list[Issue]:
    """Validate authored renormalization kernel parameters against its signature."""
    physics = "Kernel parameters must match the selected renormalization kernel() signature."
    parameters = inspect.signature(kernel).parameters
    z_fm = parameters.get("z_fm")
    mu = parameters.get("mu")
    if (
        z_fm is None
        or z_fm.kind not in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
        or mu is None
        or mu.kind is inspect.Parameter.POSITIONAL_ONLY
        or any(
            parameter.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
            for parameter in parameters.values()
        )
    ):
        return [Issue("kernel_id", "kernel must explicitly accept z_fm and keyword mu", physics)]
    issues = [
        Issue("kernel_parameters.z_fm", "is supplied by input data and cannot be overridden", physics)
        for _name in values
        if _name == "z_fm"
    ]
    issues.extend(
        Issue(f"kernel_parameters.{name}", "is not accepted by the selected kernel signature", physics)
        for name in values
        if name not in parameters
    )
    issues.extend(
        Issue(f"kernel_parameters.{name}", "is required by the selected kernel signature", physics)
        for name, parameter in parameters.items()
        if name not in {"z_fm", "mu"} and parameter.default is inspect.Parameter.empty and name not in values
    )
    try:
        annotations = get_type_hints(kernel)
    except (NameError, TypeError) as exc:
        return [*issues, Issue("kernel_id", f"kernel annotations cannot be resolved: {exc}", physics)]
    for name, value in values.items():
        if name not in parameters or name == "z_fm":
            continue
        annotation = annotations.get(name, parameters[name].annotation)
        if annotation is inspect.Parameter.empty:
            issues.append(Issue(f"kernel_parameters.{name}", "has no type annotation", physics))
        elif not _annotation_accepts(annotation, value):
            expected = getattr(annotation, "__name__", str(annotation).replace("typing.", ""))
            issues.append(Issue(f"kernel_parameters.{name}", f"must match kernel annotation {expected}", physics))
    return issues


def _positive(value: int | float) -> bool:
    return math.isfinite(value) and value > 0


def _finite(value: int | float) -> bool:
    return math.isfinite(value)


def _positive_int(value: int) -> bool:
    return value > 0


def _nonnegative_finite(value: int | float) -> bool:
    return math.isfinite(value) and value >= 0


# ruff: disable[E501]
# fmt: off
PARAM_RULES = (
    Provides("", "wilson_loop", "strategy", physics="Fit and apply a fixed central Wilson-loop denominator."),
    Depends("wilson_loop", "type", physics="Fit a central factor or apply it to paired matrix elements."),
    Value("wilson_loop.type", Literal["fit", "apply"], physics="Wilson fit and application are separate jobs."),
    Provides("wilson_loop", "fit", "wilson_loop.type", physics="Fit the raw-configuration Wilson mean."),
    Provides("wilson_loop", "apply", "wilson_loop.type", physics="Average four fitted channels and divide by the Wilson factor."),
    Depends("wilson_loop.fit", "settings", physics="Explicit C32P23 geometry, fit window, priors, and ZO."),
    Value("wilson_loop.fit.settings", dict, physics="Wilson fit settings are validated together with their geometry."),

    Depends("", "strategy", physics="Renormalization factors are either supplied through an external denominator or extracted by fitting reference matrix elements in the self-renormalization workflow."),
    Value("strategy", Literal["external_denominator", "self_renormalization", "single_spacing_self_renormalization", "tmd_ratio", "wilson_loop", "tmd_zo"], physics="Selects external factors, multi-spacing or single-spacing self-renormalization, TMD ratios, Wilson-loop or residual GI TMD Z_O extraction."),
    Provides("", "external_denominator", "strategy", physics="External-denominator jobs apply a renormalization factor determined outside this workflow to the target matrix element."),
    Provides("", "self_renormalization", "strategy", physics="Self-renormalization jobs extract a reusable factor from reference matrix elements and apply it to target matrix elements."),
    Provides("", "tmd_ratio", "strategy", physics="TMD ratios retain the common local-current and zero-momentum reference uncertainties."),
    Depends("tmd_ratio", "operation", physics="normalize_wf divides a wavefunction by its local matrix element; reference forms the zero-momentum transverse reference; apply divides by that reference."),
    Value("tmd_ratio.operation", Literal["normalize_wf", "reference", "apply"], physics="The three operations implement the explicit TMD ratio chain."),
    Recommends("tmd_ratio", "projection", physics="Preserve both components unless the authored prescription projects the normalized ratio onto its real part.", default="preserve"),
    Value("tmd_ratio.projection", Literal["preserve", "real"], physics="real sets the imaginary part of the final ratio to zero sample by sample, retaining the real part and its propagated uncertainty."),
    Recommends("tmd_ratio", "type", physics="TMD ratios apply sample-wise algebra.", default="apply"),
    Value("tmd_ratio.type", Literal["apply"], physics="TMD ratio jobs do not fit renormalization factors."),
    Recommends("tmd_ratio", "scheme", physics="The Coulomb-gauge TMD reference defines the ratio scheme.", default="ratio"),
    Value("tmd_ratio.scheme", Literal["ratio"], physics="TMD reference normalization uses the ratio scheme."),
    Depends("", "normalization", physics="Selects whether matrix-element inputs are normalized at the origin z=0 before the renormalization prescription is applied."),
    Value("normalization", bool, physics="Origin normalization divides each sample by its own value at the unique z=0 point, setting that local normalization to one."),
    Depends("external_denominator", "scheme", physics="The external scheme determines how the supplied renormalization factor is interpreted across the short- and long-distance regions."),
    Recommends("external_denominator", "type", physics="External factors are not fitted in this stage, so external-denominator jobs use type='apply'.", default="apply"),
    Value("external_denominator.type", Literal["apply"], physics="External-denominator jobs apply an authored renormalization prescription rather than fitting one."),
    Value("external_denominator.scheme", Literal["ratio", "hybrid", "msbar", "ri_mom"], physics="The supplied factor represents the selected ratio, hybrid, MSbar, or RI/MOM renormalization prescription."),
    Provides("external_denominator", "ratio", "external_denominator.scheme", physics="External ratio jobs apply a supplied denominator to the target matrix element."),
    Provides("external_denominator", "ri_mom", "external_denominator.scheme", physics="RI/MOM multiplies the target by the external complex Z(z) table."),
    Recommends("external_denominator.ri_mom", "conjugate", physics="Conjugate the bare target before multiplying by the supplied complex Z(z).", default=True),
    Value("external_denominator.ri_mom.conjugate", bool, physics="RI/MOM application may conjugate the bare matrix element before multiplication by Z(z)."),
    Recommends("external_denominator.ri_mom", "projector", default="pslash", physics="Projector used for the supplied RI-prime/MOM subtraction."),
    Value("external_denominator.ri_mom.projector", Literal["pslash"], physics="Q200 uses the slash-p projector."),
    Depends("external_denominator.ri_mom", "mu_r_lattice", physics="RI-prime/MOM Euclidean subtraction scale in lattice units."),
    Value("external_denominator.ri_mom.mu_r_lattice", (float, int), validator=_positive, physics="Positive a times mu_R."),
    Depends("external_denominator.ri_mom", "pz_r_lattice", physics="RI-prime/MOM longitudinal subtraction momentum in lattice units."),
    Value("external_denominator.ri_mom.pz_r_lattice", (float, int), validator=_positive, physics="Positive a times p_R^z."),
    Recommends("external_denominator.ri_mom", "zmax_lattice", default=None, physics="Optional explicit upper limit for the Z-table application."),
    Value("external_denominator.ri_mom.zmax_lattice", int, validator=_positive, physics="Largest requested z/a covered by Z."),
    Provides("external_denominator", "hybrid", "external_denominator.scheme", physics="External hybrid renormalization separates perturbative short-distance treatment from predominantly nonperturbative long-distance mass subtraction."),
    Depends("external_denominator.hybrid", "zs_fm", physics="The switching distance marks the boundary between the short-range and long-range hybrid prescriptions."),
    Depends("external_denominator.hybrid", "m0_gev", physics="The long-distance hybrid correction includes an explicit renormalon-related linear mass contribution."),
    Depends("external_denominator.hybrid", "delta_m_gev", physics="The long-distance hybrid correction includes the linear-power-divergence mass contribution associated with the Wilson line."),
    Value("external_denominator.hybrid.zs_fm", (int, float), physics="The hybrid short/long-distance boundary is a finite positive physical distance in fm and must be represented on the z grid.", validator=_positive),
    Value("external_denominator.hybrid.m0_gev", (int, float), physics="Renormalon-related linear mass parameter for the long-distance hybrid correction, in GeV.", validator=_finite),
    Value("external_denominator.hybrid.delta_m_gev", (int, float), physics="Linear-power-divergence mass contribution for the long-distance hybrid correction, in GeV.", validator=_finite),
    Provides("external_denominator", "msbar", "external_denominator.scheme", physics="External MSbar jobs use a denominator determined in the MSbar prescription and record its perturbative scale."),
    Depends("external_denominator.msbar", "mu", physics="An externally determined MSbar factor must be associated with an explicit perturbative scale."),
    Value("external_denominator.msbar.mu", (int, float), physics="The external MSbar perturbative scale is finite and positive.", validator=_positive),
    Depends("self_renormalization", "scheme", physics="Self-renormalization selects ratio, hybrid, or MSbar for the fitted factor and its target application."),
    Recommends("self_renormalization", "type", physics="Self-renormalization uses type='fit' to extract a reusable factor from reference matrix elements and type='apply' to use it on target matrix elements.", default="apply"),
    Value("self_renormalization.type", Literal["fit", "apply"], physics="A self-renormalization job either extracts the factor from references or applies it to a target."),
    Provides("self_renormalization", "fit", "self_renormalization.type", physics="Fit jobs determine the reference operator's finite correction and reusable self-renormalization factor."),
    Provides("self_renormalization", "apply", "self_renormalization.type", physics="Apply jobs remap the reusable factor to the target operator using target-specific finite corrections."),
    Value("self_renormalization.scheme", Literal["ratio", "hybrid", "msbar"], physics="The self-renormalization scheme records whether the fitted factor is used for ratio, hybrid, or MSbar renormalization."),
    Depends("self_renormalization", "kernel_id", physics="Self-renormalization requires an explicit coordinate-space MSbar conversion kernel for short-distance matching and finite-term determination."),
    Value("self_renormalization.kernel_id", str, physics="The kernel id selects the operator- and channel-specific coordinate-space MSbar conversion formula, including its perturbative order."),
    Recommends("self_renormalization", "kernel_parameters", physics="Kernel parameters expose non-coordinate inputs of the selected conversion formula; coordinate z is supplied by the data and the stage scale may be explicitly overridden.", default={}),
    Value("self_renormalization.kernel_parameters", dict, physics="Kernel parameter overrides form the explicit mapping passed to the selected conversion formula."),
    Depends("self_renormalization", "mu", physics="Self-renormalization uses an explicit perturbative scale for short-distance matching and factor provenance."),
    Depends("self_renormalization", "LambdaQCD_gev", physics="Fit and apply use one QCD scale so the UV running and self-renormalization remapping share the same prescription."),
    Recommends("self_renormalization", "svdcut", physics="The covariance singular-value cutoff regularizes ill-conditioned directions in the correlated self-renormalization fit; the default is 1e-12.", default=1e-12),
    Recommends("self_renormalization", "z_coverage_policy", physics="Target coverage relative to the fitted factor is either required in full, restricted to the intersection, or extended only at the long-distance upper end.", default="extrapolate"),
    Recommends("self_renormalization.fit", "priors", physics="Optional named Gaussian overrides for g{z}, f1{z}, m0 and b; omitted parameters keep their existing defaults and unused names are ignored.", default={}),
    Value("self_renormalization.fit.priors", dict, physics="Each named prior is a gvar string such as 1.0(0.3), with a finite scalar mean and positive finite scalar sdev in the existing fit-parameter units.", validator=valid_prior_overrides),
    Depends("self_renormalization.fit", "d", physics="The reference fit uses the finite perturbative correction associated with the reference operator."),
    Depends("self_renormalization.apply", "d", physics="Application remaps the fitted factor with the target operator's finite perturbative correction, which may differ from the fit value."),
    Depends("self_renormalization.apply", "m0_gev", physics="Application remaps the fitted factor with the target operator's renormalon-related mass contribution."),
    Value("self_renormalization.mu", (int, float), physics="The perturbative matching scale is finite and positive.", validator=_positive),
    Value("self_renormalization.LambdaQCD_gev", (int, float), physics="Lambda_QCD is the finite positive QCD scale used by the common self-renormalization prescription.", validator=_positive),
    Value("self_renormalization.svdcut", (int, float), physics="The covariance singular-value cutoff used to stabilize the self-renormalization fit is finite and positive.", validator=_positive),
    Value("self_renormalization.z_coverage_policy", Literal["strict", "intersection", "extrapolate"], physics="Coverage is strict, limited to the target/factor intersection, or extrapolated only toward larger long-distance coordinates."),
    Value("self_renormalization.fit.d", (int, float), physics="The reference operator's finite perturbative correction coefficient is finite.", validator=_finite),
    Value("self_renormalization.apply.d", (int, float), physics="The target operator's finite perturbative correction coefficient is finite and may differ from the reference-fit value.", validator=_finite),
    Value("self_renormalization.apply.m0_gev", (int, float), physics="The target operator's renormalon-related mass parameter is finite and is used for factor remapping.", validator=_finite),
    Provides("self_renormalization", "hybrid", "self_renormalization.scheme", physics="Self-hybrid renormalization uses an external ratio at short distance and the reusable self-renormalization factor at long distance, with a transfer normalization enforcing continuity at the switch."),
    Depends("self_renormalization.hybrid", "zs_fm", physics="The switching distance marks the boundary between short-distance ratio treatment and long-distance self-renormalization."),
    Value("self_renormalization.hybrid.zs_fm", (int, float), physics="The self-hybrid switching distance is a finite positive physical distance in fm and must lie on the z grid.", validator=_positive),
)

_SINGLE = "single_spacing_self_renormalization"
_SINGLE_PHYSICS = "arXiv:2312.10829 fits a long-distance mass and a short-distance residual mass at one lattice spacing; their sum enters the collinear PDF/GPD hybrid ratio."
PARAM_RULES += (
    Provides("", _SINGLE, "strategy", physics=_SINGLE_PHYSICS),
    Depends(_SINGLE, "type", physics=_SINGLE_PHYSICS),
    Value(f"{_SINGLE}.type", Literal["fit", "apply"], physics=_SINGLE_PHYSICS),
    Recommends(_SINGLE, "scheme", default="hybrid", physics=_SINGLE_PHYSICS),
    Value(f"{_SINGLE}.scheme", Literal["hybrid"], physics=_SINGLE_PHYSICS),
    Provides(_SINGLE, "fit", f"{_SINGLE}.type", physics=_SINGLE_PHYSICS),
    Provides(_SINGLE, "apply", f"{_SINGLE}.type", physics=_SINGLE_PHYSICS),
    Depends(f"{_SINGLE}.fit", "kernel_id", physics="The zero-momentum PDF Wilson coefficient fixes the residual mass prescription."),
    Value(f"{_SINGLE}.fit.kernel_id", str, physics=_SINGLE_PHYSICS),
    Depends(f"{_SINGLE}.fit", "mu", physics=_SINGLE_PHYSICS),
    Value(f"{_SINGLE}.fit.mu", (int, float), validator=_positive, physics=_SINGLE_PHYSICS),
    Recommends(f"{_SINGLE}.fit", "kernel_parameters", default={}, physics=_SINGLE_PHYSICS),
    Value(f"{_SINGLE}.fit.kernel_parameters", dict, physics=_SINGLE_PHYSICS),
    Depends(f"{_SINGLE}.fit", "long_distance_window_fm", physics="Explicit two-endpoint window for fitting B exp(-delta_m z); the paper uses [0.54,1.53] fm."),
    Value(f"{_SINGLE}.fit.long_distance_window_fm", list, physics=_SINGLE_PHYSICS),
    Depends(f"{_SINGLE}.fit", "short_distance_points_fm", physics="Explicit positive OPE fit points select the residual mass. Interpolate the real reference matrix element, retaining replica covariance."),
    Value(f"{_SINGLE}.fit.short_distance_points_fm", list, physics=_SINGLE_PHYSICS),
    Recommends(f"{_SINGLE}.fit", "svdcut", default=1e-10, physics=_SINGLE_PHYSICS),
    Value(f"{_SINGLE}.fit.svdcut", (int, float), validator=lambda v: 0 < v < 1, physics=_SINGLE_PHYSICS),
    Recommends(f"{_SINGLE}.fit", "scan_centers_fm", default=[], physics="Diagnostic three-point mass scan; no automatic plateau selection."),
    Value(f"{_SINGLE}.fit.scan_centers_fm", list, physics=_SINGLE_PHYSICS),
    Recommends(f"{_SINGLE}.fit", "scan_half_width_fm", default=0.02, physics="Paper's local fit points are z-0.02, z, z+0.02 fm."),
    Value(f"{_SINGLE}.fit.scan_half_width_fm", (int, float), validator=_positive, physics=_SINGLE_PHYSICS),
    Depends(f"{_SINGLE}.apply", "zs_fm", physics=_SINGLE_PHYSICS),
    Value(f"{_SINGLE}.apply.zs_fm", (int, float), validator=_positive, physics=_SINGLE_PHYSICS),
)

INPUT_RULES = ()

JOB_CONDITIONAL_RULES = (
    Depends("wilson_loop.fit", "inputs", physics="Wilson fitting consumes raw configurations."),
    Depends("wilson_loop.fit.inputs", "raw", physics="Raw Wilson text or HDF5 input."),
    Source("wilson_loop.fit.inputs.raw", physics="Wilson measurements with explicit configuration and geometry axes."),
    Depends("wilson_loop.apply", "inputs", physics="Apply the fitted factor to paired channel outputs."),
    Depends("wilson_loop.apply.inputs", "targets", physics="Four gtg5/gzg5 x zdir0/zdir1 fit outputs."),
    Source("wilson_loop.apply.inputs.targets", allow_list=True, physics="Paired bootstrap channels averaged after fitting."),
    Depends("wilson_loop.apply.inputs", "denominator", physics="A fixed central Wilson denominator."),
    Source("wilson_loop.apply.inputs.denominator", physics="The preceding Wilson factor or an external NetCDF factor."),

    Depends("tmd_ratio", "inputs", physics="TMD normalization consumes explicit sample-bearing sources."),
    Depends("tmd_ratio.inputs", "target", physics="The matrix element being normalized is explicit."),
    Source("tmd_ratio.inputs.target", physics="The target is an earlier job or NetCDF artifact."),
    Provides("tmd_ratio", "normalize_wf", "tmd_ratio.operation", physics="Wavefunction normalization uses the local current at z=0."),
    Provides("tmd_ratio", "reference", "tmd_ratio.operation", physics="The zero-momentum reference uses two z=0 matrix elements."),
    Provides("tmd_ratio", "apply", "tmd_ratio.operation", physics="Reference application divides by the transverse reference."),
    Depends("tmd_ratio.normalize_wf", "inputs", physics="The local normalization source is explicit."),
    Depends("tmd_ratio.reference", "inputs", physics="The reference local normalization source is explicit."),
    Depends("tmd_ratio.apply", "inputs", physics="The ratio denominator source is explicit."),
    Depends("tmd_ratio.normalize_wf.inputs", "local", physics="The bT=0 local matrix element fixes the wavefunction normalization."),
    Source("tmd_ratio.normalize_wf.inputs.local", physics="The local current is an earlier job or NetCDF artifact."),
    Depends("tmd_ratio.reference.inputs", "local", physics="The bT=0, z=0 matrix element fixes the reference normalization."),
    Source("tmd_ratio.reference.inputs.local", physics="The local current is an earlier job or NetCDF artifact."),
    Depends("tmd_ratio.apply.inputs", "denominator", physics="The transverse reference is applied without resampling again."),
    Source("tmd_ratio.apply.inputs.denominator", physics="The reference is an earlier job or NetCDF artifact."),
    Depends("external_denominator", "inputs", physics="External renormalization applies the supplied denominator factor to one target matrix element."),
    Depends("external_denominator.inputs", "target", physics="The target is the bare matrix element selected for renormalization."),
    Depends("external_denominator.ratio", "inputs", physics="External ratio job inputs are explicit."),
    Depends("external_denominator.ratio.inputs", "denominator", physics="The external ratio denominator is explicit."),
    Depends("external_denominator.hybrid", "inputs", physics="External hybrid job inputs are explicit."),
    Depends("external_denominator.hybrid.inputs", "denominator", physics="The short-distance hybrid denominator is explicit."),
    Depends("external_denominator.msbar", "inputs", physics="External MSbar job inputs are explicit."),
    Depends("external_denominator.msbar.inputs", "denominator", physics="The external MSbar denominator is explicit."),
    Depends("external_denominator.ri_mom", "inputs", physics="External RI/MOM job inputs are explicit."),
    Depends("external_denominator.ri_mom.inputs", "z_factor", physics="The external RI/MOM Z(z) table is explicit."),
    Source("external_denominator.inputs.target", physics="The target comes from one prior job or external file source."),
    Source("external_denominator.ratio.inputs.denominator", physics="The external ratio denominator comes from one prior job, file, or nonzero constant.", allow_constant=True),
    Source("external_denominator.hybrid.inputs.denominator", physics="The external hybrid denominator comes from one prior job, file, or nonzero constant.", allow_constant=True),
    Source("external_denominator.msbar.inputs.denominator", physics="The external MSbar denominator comes from one prior job, file, or nonzero constant.", allow_constant=True),
    Source("external_denominator.ri_mom.inputs.z_factor", physics="The RI/MOM Z(z) table is an external text file.", allow_job=False),
    Depends("self_renormalization.fit", "inputs", physics="Self-renormalization fitting extracts a reusable factor from reference matrix elements at multiple lattice spacings."),
    Depends("self_renormalization.fit.inputs", "reference", physics="The reference matrix elements used to extract the factor must be explicit."),
    Source("self_renormalization.fit.inputs.reference", physics="The fit reference is one (a,z) source or an ordered source list at different lattice spacings sharing the physical z grid.", allow_list=True),
    Depends("self_renormalization.apply", "inputs", physics="Self-renormalization application combines one target matrix element with one fitted renormalization factor."),
    Depends("self_renormalization.apply.inputs", "target", physics="The target is the bare matrix element to be renormalized."),
    Depends("self_renormalization.apply.inputs", "zR", physics="zR is the fitted reusable self-renormalization factor applied to the target."),
    Source("self_renormalization.apply.inputs.target", physics="The target comes from one prior job or external file source."),
    Source("self_renormalization.apply.inputs.zR", physics="The reusable factor comes from one prior self-renormalization fit or external file source."),
    Provides("self_renormalization.apply", "hybrid", "self_renormalization.scheme", physics="Self-hybrid application combines short-distance external ratio renormalization with long-distance self-renormalization while preserving continuity at the switch."),
    Depends("self_renormalization.apply.hybrid.inputs", "denominator", physics="The short-distance denominator anchors the ratio branch and its continuity with the long-distance fitted factor."),
    Source("self_renormalization.apply.hybrid.inputs.denominator", physics="The short-distance denominator comes from one prior job or external file source."),
)
# fmt: on
# ruff: enable[E501]

JOB_CONDITIONAL_RULES += (
    Depends(f"{_SINGLE}.fit", "inputs", physics=_SINGLE_PHYSICS),
    Depends(f"{_SINGLE}.fit.inputs", "reference", physics=_SINGLE_PHYSICS),
    Source(
        f"{_SINGLE}.fit.inputs.reference",
        physics="One positive real zero-momentum gauge-invariant gamma-t PDF reference at one lattice spacing.",
    ),
    Depends(f"{_SINGLE}.apply", "inputs", physics=_SINGLE_PHYSICS),
    Depends(f"{_SINGLE}.apply.inputs", "target", physics=_SINGLE_PHYSICS),
    Depends(f"{_SINGLE}.apply.inputs", "denominator", physics=_SINGLE_PHYSICS),
    Depends(f"{_SINGLE}.apply.inputs", "masses", physics=_SINGLE_PHYSICS),
    Source(
        f"{_SINGLE}.apply.inputs.target", physics="A collinear unpolarized PDF or GPD with the same lattice operator."
    ),
    Source(f"{_SINGLE}.apply.inputs.denominator", physics="The zero-momentum reference used in the mass fit."),
    Source(f"{_SINGLE}.apply.inputs.masses", physics="Sample-bearing output of a single-spacing mass fit."),
)


def check_path(context: CheckContext) -> Issue | None:
    if context.params.get("strategy") in {"wilson_loop", "tmd_zo"}:
        return None
    physics = (
        "Only declared renormalization strategy, type, and scheme combinations define a valid numerical path; "
        "the renormalon-related mass term is extracted by fitting and supplied when applying the factor."
    )
    params = context.params
    strategy = params.get("strategy")
    job_type = params.get("type")
    if strategy == _SINGLE:
        if job_type == "fit" and params.get("normalization"):
            return Issue(
                "normalization",
                "must be false for the mass fit; constant reference normalization is fitted",
                _SINGLE_PHYSICS,
            )
        return None
    if strategy == "tmd_ratio" and params.get("normalization"):
        return Issue("normalization", "must be false for explicit TMD local-current normalization", physics)
    if strategy == "external_denominator" and params.get("scheme") == "ri_mom":
        mu_r, pz_r = params.get("mu_r_lattice"), params.get("pz_r_lattice")
        if isinstance(mu_r, (int, float)) and isinstance(pz_r, (int, float)) and pz_r > 0:
            ratio = mu_r / pz_r
            squared = ratio * ratio
            if not math.isfinite(squared) or squared - 1 < 1e-6:
                return Issue("mu_r_lattice", "requires finite r with r - 1 >= 1e-6", physics)
    if strategy == "external_denominator" and params.get("scheme") == "ri_mom" and params.get("normalization"):
        return Issue("normalization", "must be false for RI/MOM factor application", physics)
    if "conjugate" in params and (strategy != "external_denominator" or params.get("scheme") != "ri_mom"):
        return Issue("conjugate", "is valid only for external_denominator with scheme='ri_mom'", physics)
    if job_type == "fit" and strategy != "self_renormalization":
        return Issue("type", "fit is available only for self_renormalization", physics)
    if job_type == "fit" and "d" not in params:
        return Issue("d", "is required by a self-renormalization fit", physics)
    if job_type == "fit" and "m0_gev" in params:
        return Issue("m0_gev", "is fitted from the reference and must be omitted", physics)
    return None


def check_hybrid(context: CheckContext) -> Issue | None:
    params = context.params
    inputs = context.inputs
    physics = (
        "Hybrid renormalization separates short- and long-distance treatments at an explicit switching distance; "
        "the external branch also requires its mass-subtraction parameters and coordinate-dependent denominator."
    )
    if params.get("strategy") == _SINGLE and params.get("type") == "fit":
        return None
    if params.get("scheme") == "hybrid":
        missing = ["zs_fm"] if "zs_fm" not in params else []
        if missing:
            return Issue("zs_fm", "is required by scheme='hybrid'", physics)
        if params.get("strategy") == "external_denominator" and "denominator" not in inputs:
            return Issue("inputs.denominator", "is required for hybrid external renormalization", physics)
        if params.get("strategy") == "external_denominator":
            missing = [key for key in ("m0_gev", "delta_m_gev") if key not in params]
            if missing:
                return Issue(missing[0], "is required for hybrid external renormalization", physics)
        elif "delta_m_gev" in params:
            return Issue("delta_m_gev", "delta_m_gev is an external-denominator hybrid parameter", physics)
    return None


def check_inputs(context: CheckContext) -> Issue | None:
    if context.params.get("strategy") in {"wilson_loop", "tmd_zo"}:
        return None
    physics = (
        "The strategy, job type, and scheme determine whether target, denominator, reference, and fitted factor roles "
        "are physically required; no additional input roles are meaningful."
    )
    params = context.params
    strategy = params.get("strategy")
    scheme = params.get("scheme")
    job_type = params.get("type")
    expected = (
        {"target", "denominator", "masses"}
        if strategy == _SINGLE and job_type == "apply"
        else {"target", "denominator" if params.get("operation") == "apply" else "local"}
        if strategy == "tmd_ratio"
        else {"target", "z_factor"}
        if strategy == "external_denominator" and scheme == "ri_mom"
        else {"target", "denominator"}
        if strategy == "external_denominator"
        else {"reference"}
        if job_type == "fit"
        else {"target", "denominator", "zR"}
        if scheme == "hybrid"
        else {"target", "zR"}
    )
    active = set(context.inputs)
    if active != expected:
        return Issue(
            "inputs",
            f"must provide exactly {sorted(expected)}; missing={sorted(expected - active)}, "
            f"unexpected={sorted(active - expected)}",
            physics,
        )
    for role in active:
        source = context.inputs[role]
        values = source if isinstance(source, list) else [source]
        if not values or any(
            not isinstance(value, str)
            and not (isinstance(value, dict) and set(value) == {"file"} and isinstance(value["file"], str))
            and not (
                role == "denominator"
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                and float(value) != 0.0
            )
            for value in values
        ):
            return Issue(f"inputs.{role}", "contains an invalid job, file, list, or constant source", physics)
    if params.get("strategy") == "external_denominator":
        if params.get("scheme") == "hybrid" and not isinstance(context.inputs.get("denominator"), (str, dict)):
            return Issue("inputs.denominator", "hybrid requires a coordinate-dependent source", physics)
        if "zs_fm" in params and params.get("scheme") != "hybrid":
            return Issue("zs_fm", "is valid only for hybrid application", physics)
        if any(key in params for key in ("m0_gev", "delta_m_gev")) and params.get("scheme") != "hybrid":
            return Issue("m0_gev", "m0_gev and delta_m_gev are valid only for hybrid application", physics)
    return None


def check_kernel(context: CheckContext) -> list[Issue] | Issue | None:
    params = context.params
    if params.get("strategy") not in {"self_renormalization", _SINGLE}:
        return None
    kernel_id = params.get("kernel_id")
    if not isinstance(kernel_id, str):
        return None
    physics = (
        "Self-renormalization matches the selected operator's short-distance behavior to an explicit coordinate-space "
        "MSbar kernel; its signature and authored overrides must be consistent."
    )
    try:
        kernel = load_renormalization_kernel(kernel_id)
    except (ImportError, OSError, TypeError, ValueError) as exc:
        return Issue("kernel_id", str(exc), physics)
    values = params.get("kernel_parameters")
    if not isinstance(values, dict):
        return None
    issues = _kernel_parameter_issues(kernel, values)
    overridden = sorted({"mu"}.intersection(values))
    if not issues and overridden:
        warning(f"renormalization kernel_parameters overrides stage context: {overridden}")
    return issues


def _check_scale(context: CheckContext) -> Issue | None:
    if context.params.get("strategy") in {"wilson_loop", "tmd_zo"}:
        return None
    params = context.params
    if params.get("strategy") == _SINGLE:
        return None  # The fit declares mu; application inherits its exact prescription.
    scheme = params.get("scheme")
    strategy = params.get("strategy")
    is_fit = params.get("type") == "fit"
    requires = is_fit or strategy == "self_renormalization" or scheme == "msbar"
    if requires and "mu" not in params:
        return Issue(
            "mu",
            "is required for this renormalization path",
            "Scale-dependent renormalization paths require a positive perturbative scale; "
            "pure external ratio division does not.",
        )
    if (is_fit or strategy == "self_renormalization") and "LambdaQCD_gev" not in params:
        return Issue(
            "LambdaQCD_gev",
            "is required for self-renormalization fitting and application",
            "The reusable zR fit and its target remap must use one shared QCD scale so their UV running and finite "
            "remapping remain in the same prescription.",
        )
    return None


def check_wilson(context: CheckContext) -> list[Issue]:
    """Validate the fixed-central C32P23 Wilson prescription before executing a job."""
    params = context.params
    if params.get("strategy") != "wilson_loop":
        return []
    physics = "Preserve paired bootstrap samples and divide by one fitted central Wilson denominator."
    issues = []

    def require(ok, path, message):
        if not ok:
            issues.append(Issue(path, message, physics))

    def number(value, positive=False):
        return type(value) in (int, float) and math.isfinite(value) and (not positive or value > 0)

    meta = context.manifest["metadata"]
    require(meta["target_observable"] in {"tmdwf", "tmd"}, "strategy", "requires target_observable=tmdwf")
    require(meta["resample_mode"] == "bootstrap" and meta["bin_size"] == 1,
            "strategy", "requires paired bootstrap samples and bin_size=1")
    require(params.get("normalization") is False, "normalization", "Wilson application must not normalize at z=0")
    fit = params.get("type") == "fit"
    roles = {"raw"} if fit else {"targets", "denominator"}
    require(set(context.inputs) == roles, "inputs", f"requires exactly {sorted(roles)}")
    if not fit:
        require(isinstance(context.inputs.get("targets"), list) and len(context.inputs["targets"]) == 4,
                "inputs.targets", "requires four source/direction fits")
        return issues
    cfg = params.get("settings", {})
    fields = {"b", "a_fm", "L", "ZO", "fit_start", "fit_stop", "priors", "svdcut"}
    if not isinstance(cfg, dict):
        return [*issues, Issue("settings", "must be an object", physics)]
    require(set(cfg) == fields, "settings", f"requires exactly {sorted(fields)}")
    if set(cfg) != fields:
        return issues
    for field in ("a_fm", "ZO", "svdcut"):
        require(number(cfg[field], True), f"settings.{field}", "must be finite and positive")
    require(type(cfg["b"]) is int and 1 <= cfg["b"] <= 10, "settings.b", "supported range is 1..10")
    valid = all(type(cfg[k]) is int for k in ("fit_start", "fit_stop", "L"))
    require(valid and 0 <= cfg["fit_start"] < cfg["fit_stop"] <= 26 and cfg["L"] >= 0,
            "settings.fit_start", "requires an ordered window in 0..26 and nonnegative L")
    try:
        parse_wilson_priors(cfg["priors"])
    except ValueError as exc:
        issues.append(Issue("settings.priors", str(exc), physics))
    return issues


def check_single_spacing(context: CheckContext) -> list[Issue]:
    params = context.params
    if params.get("strategy") != _SINGLE:
        return []
    issues = []
    if params.get("type") == "fit":
        for name, minimum in (("long_distance_window_fm", 2), ("short_distance_points_fm", 3), ("scan_centers_fm", 0)):
            values = params.get(name)
            if not isinstance(values, list):
                continue
            valid = (
                len(values) >= minimum
                and all(type(v) in (int, float) and _positive(v) for v in values)
                and all(a < b for a, b in zip(values, values[1:]))
            )
            if name == "long_distance_window_fm":
                valid = valid and len(values) == 2
            if not valid:
                issues.append(Issue(name, "requires strictly increasing finite positive coordinates", _SINGLE_PHYSICS))
        kernel = params.get("kernel_id", "")
        if isinstance(kernel, str) and not kernel.startswith("z_msbar_pdf_"):
            issues.append(
                Issue("kernel_id", "requires a zero-momentum unpolarized PDF Wilson coefficient", _SINGLE_PHYSICS)
            )
        options = params.get("kernel_parameters", {})
        if isinstance(options, dict) and {"mu", "z_fm"}.intersection(options):
            issues.append(Issue("kernel_parameters", "must not override mu or z_fm", _SINGLE_PHYSICS))
    return issues


PARAM_RULES += _zo_contract.PARAM_RULES
JOB_CONDITIONAL_RULES += _zo_contract.INPUT_RULES
JOB_RULES = stage_job_rules(PARAM_RULES, INPUT_RULES, JOB_CONDITIONAL_RULES)

CHECKS = (
    _zo_contract.check,
    check_wilson,
    check_path,
    check_hybrid,
    check_inputs,
    check_kernel,
    _check_scale,
    check_single_spacing,
)
