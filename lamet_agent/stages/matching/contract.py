"""Manifest contract for matching."""

from __future__ import annotations

import inspect
import math
import re
import types
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

import numpy as np

from lamet_agent.contract import (
    CheckContext,
    Depends,
    Issue,
    List,
    Provides,
    Recommends,
    Source,
    Suggests,
    Value,
    stage_job_rules,
)


_DATA_KERNEL_ARGUMENTS = frozenset({"x_out", "x_in"})
_CONTEXT_KERNEL_ARGUMENTS = frozenset({"momentum_gev", "scale_gev", "zs_fm"})


def _positive(value: int | float) -> bool:
    return math.isfinite(value) and value > 0


def _increasing(values: list[object]) -> bool:
    return all(
        isinstance(left, (int, float)) and isinstance(right, (int, float)) and right > left
        for left, right in zip(values, values[1:])
    )


def _valid_lc_x_ls(value: object) -> bool:
    if isinstance(value, list):
        return bool(value) and _increasing(value)
    if not isinstance(value, dict) or set(value) != {"start", "stop"}:
        return False
    start, stop = value["start"], value["stop"]
    return (
        all(
            isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item)
            for item in (start, stop)
        )
        and start < stop
    )


def _valid_kernel_id(value: object) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value))


def _safe_systematics_id(value: str) -> bool:
    return bool(re.fullmatch(r"[a-z][a-z0-9_]*", value))


def _valid_mu_factor(value: int | float) -> bool:
    return _positive(value) and not math.isclose(float(value), 1.0, rel_tol=0.0, abs_tol=1e-15)


def _annotation_accepts(annotation: Any, value: Any) -> bool:
    """Return whether one JSON value matches a supported kernel annotation."""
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
    if annotation is str:
        return isinstance(value, str)
    if annotation is bool:
        return isinstance(value, bool)
    if annotation is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if annotation is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if annotation is list:
        return isinstance(value, list)
    if annotation is dict:
        return isinstance(value, dict)
    if annotation is type(None):
        return value is None
    if origin is list:
        return isinstance(value, list) and all(_annotation_accepts(arguments[0], item) for item in value)
    if origin is dict:
        return (
            isinstance(value, dict)
            and all(isinstance(key, str) for key in value)
            and all(_annotation_accepts(arguments[1], item) for item in value.values())
        )
    return False


def _kernel_parameter_issues(kernel: Any, values: dict[str, Any]) -> list[Issue]:
    """Validate authored parameters directly against one kernel signature."""
    physics = "Kernel parameters must match the selected kernel() signature; stage-owned arguments are implicit."
    signature = inspect.signature(kernel)
    parameters = list(signature.parameters.values())
    if (
        len(parameters) < 4
        or [parameter.name for parameter in parameters[:4]] != ["x_out", "x_in", "momentum_gev", "scale_gev"]
        or any(parameter.kind is not inspect.Parameter.KEYWORD_ONLY for parameter in parameters[2:])
        or any(
            parameter.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
            for parameter in parameters
        )
    ):
        return [
            Issue(
                "kernel_id",
                "kernel must have signature kernel(x_out, x_in, *, momentum_gev, scale_gev, ...)",
                physics,
            )
        ]

    configurable = {
        parameter.name: parameter for parameter in parameters if parameter.name not in _DATA_KERNEL_ARGUMENTS
    }
    issues = [
        Issue(
            f"kernel_parameters.{name}",
            "is supplied by input/output data and cannot be overridden",
            physics,
        )
        for name in values
        if name in _DATA_KERNEL_ARGUMENTS
    ]
    issues.extend(
        Issue(
            f"kernel_parameters.{name}",
            "is not accepted by the selected kernel signature",
            physics,
        )
        for name in values
        if name not in configurable and name not in _DATA_KERNEL_ARGUMENTS
    )
    issues.extend(
        Issue(
            f"kernel_parameters.{name}",
            "is required by the selected kernel signature",
            physics,
        )
        for name, parameter in configurable.items()
        if parameter.default is inspect.Parameter.empty and name not in _CONTEXT_KERNEL_ARGUMENTS and name not in values
    )
    try:
        annotations = get_type_hints(kernel)
    except (NameError, TypeError) as exc:
        return [*issues, Issue("kernel_id", f"kernel annotations cannot be resolved: {exc}", physics)]
    for name, value in values.items():
        if name not in configurable:
            continue
        annotation = annotations.get(name, configurable[name].annotation)
        if annotation is inspect.Parameter.empty:
            issues.append(Issue(f"kernel_parameters.{name}", "has no type annotation in the kernel signature", physics))
        elif not _annotation_accepts(annotation, value):
            expected = getattr(annotation, "__name__", str(annotation).replace("typing.", ""))
            issues.append(
                Issue(
                    f"kernel_parameters.{name}",
                    f"must match kernel annotation {expected}",
                    physics,
                )
            )
    return issues


# ruff: disable[E501]
# fmt: off
PARAM_RULES = (
    Depends("", "order", physics="The perturbative order remains explicit in the manifest and is encoded in the runtime-derived kernel filename."),
    Value("order", Literal["nlo", "nnlo", "nll"], physics="NLO kernels and the NNLO GI gamma-t hybrid nonsinglet quark PDF kernel are available."),
    Recommends("", "resummation", physics="Matching uses the selected fixed order unless an explicit resummation is selected.", default=""),
    Value("resummation", Literal["", "rgr", "lrr", "rgr_lrr", "rgr_tr", "rgr_lrr_tr"], physics="Empty selects fixed order; rgr selects evolution, lrr leading-renormalon resummation. GI gamma-t hybrid nonsinglet PDF supports rgr_lrr at NLO/NNLO and rgr_tr/rgr_lrr_tr at NLO/NNLO with independent matching. TR rejects spectator scales below mu_min_gev."),
    Depends("", "mu", physics="The matching scale is the MS-bar scale of the published light-cone distribution in GeV, conventionally 2 GeV, and enters every coefficient function through the logarithm ln(4 y^2 Pz^2 / mu^2)."),
    Depends("", "lc_x_ls", physics="A list is the exact light-cone output grid; a start/stop mapping instead keeps the quasi-grid points inside the closed window, and never interpolates."),
    Recommends("", "kernel_parameters", physics="Kernel-specific controls are explicit and are validated against the selected kernel signature; every kernel accepts eps, the regulator keeping plus-prescription denominators finite, and nlo_rgr_* kernels add kappa and mu_min_gev, which build row x at mu0=2*kappa*abs(x)*Pz for general nonsinglets and zero every row with mu0 below mu_min_gev, so together they impose the cutoff x_min=mu_min_gev/(2*kappa*Pz) and keep mu0 above the Landau pole.", default={}),
    Value("mu", (int, float), physics="The matching scale is finite and positive, and must stay far enough above LambdaQCD for a perturbative coupling to exist.", validator=_positive),
    Value("lc_x_ls", (list, dict), physics="The light-cone grid is increasing or has finite start/stop bounds.", validator=_valid_lc_x_ls),
    Value("kernel_parameters", dict, physics="Kernel parameters are an explicit mapping."),
)

INPUT_RULES = (
    Depends("", "quasi", physics="Matching consumes exactly one quasi distribution, whose attrs supply renormalization_scheme, hybrid zs_fm, momentum Pz, source/output component provenance, and the tokens the kernel filename must reproduce; Unpolarized nonsinglet RGR accepts re, im or both source components without a suffix; legacy polarized RGR uses re/im suffixes."),
    Source("quasi", physics="The quasi input is one prior job or external file source."),
)

SYSTEMATICS_RULES = (
    Recommends("", "defaults", physics="Matching systematics defaults are optional.", default={}),
    Recommends("", "variants", physics="Matching systematic variants are optional.", default=[]),
    Value("defaults", dict, physics="Matching systematics defaults form an object."),
    List("variants", "variant", physics="Matching systematic variants preserve authored order."),
    Suggests("", "defaults", "variants.variant", physics="Systematics defaults fill each matching variant."),
    Depends("variants.variant", "id", physics="Every matching variation has one safe label, which becomes the suffix of every generated job id."),
    Depends("variants.variant", "mu_factor", physics="Every matching variation multiplies the central mu by one noncentral factor, conventionally sqrt(2) and 1/sqrt(2), and the generated jobs become the lamet_scale component of the systematics budget."),
    Value("variants.variant.id", str, physics="Matching variation labels are safe identifiers.", validator=_safe_systematics_id),
    Value("variants.variant.mu_factor", (int, float), physics="Matching scale multipliers are finite, positive, and not one.", validator=_valid_mu_factor),
)
# fmt: on
# ruff: enable[E501]


def check_x_output(context: CheckContext) -> Issue | None:
    window = context.params.get("lc_x_ls")
    if isinstance(window, dict) and window["start"] >= window["stop"]:
        return Issue("lc_x_ls", "must have start smaller than stop", "The matching interval must be ordered.")
    return None


PARAM_RULES += (
    Recommends("", "observable", default="collinear",
               physics="Collinear matching retains filename-selected kernels; TMD matching is multiplicative."),
    Value("observable", Literal["collinear", "tmdwf", "tmdpdf"],
          physics="TMD modes require the CS kernel and intrinsic soft function from soft analysis."),
    Provides("", "tmdwf", "observable", physics="The TMDWF uses quark and antiquark hard coefficients."),
    Provides("", "tmdpdf", "observable", physics="The TMDPDF uses the squared quark hard coefficient."),
    Recommends("tmdwf", "p_ref_gev", default=4.30, physics="Reference momentum sets both WF rapidity scales."),
    Value("tmdwf.p_ref_gev", (int, float), physics="Finite positive reference momentum in GeV.",
          validator=_positive),
    Recommends("tmdpdf", "zeta_gev2", default=4.0, physics="Target PDF rapidity scale in GeV squared."),
    Value("tmdpdf.zeta_gev2", (int, float), physics="Finite positive rapidity scale.", validator=_positive),
    *tuple(rule for branch, default_flavor in (("tmdwf", 1.0), ("tmdpdf", 2.0)) for rule in (
        Recommends(branch, "infrared_policy", default="error",
                   physics="NLL rejects pole crossings by default; reproduction prescriptions must be explicit."),
        Value(f"{branch}.infrared_policy", Literal["error", "freeze", "reference_quad"],
              physics="The coefficient prescription must match both soft inputs."),
        Recommends(branch, "freeze_scale_gev", default=None, physics="An explicit scale is needed only for freezing."),
        Value(f"{branch}.freeze_scale_gev", (int, float),
              physics="Positive scale required only with infrared_policy=freeze.", validator=_positive),
        Recommends(branch, "alpha_s", default=0.293,
                   physics="Explicit alpha_s(mu), consistent with both soft inputs and anchoring NLL running."),
        Value(f"{branch}.alpha_s", (int, float), physics="Finite positive fixed coupling.", validator=_positive),
        Recommends(branch, "flavor_factor", default=default_flavor,
                   physics="Explicit normalization; the pion PDF converts (u-d)/2 to u-d using factor two."),
        Value(f"{branch}.flavor_factor", (int, float), physics="Finite positive flavor normalization.",
              validator=_positive),
    )),
)

TMD_INPUT_RULES = tuple(rule for branch in ("tmdwf", "tmdpdf") for rule in (
    Depends(branch, "inputs", physics="TMD matching combines the quasi distribution with both soft results."),
    Depends(f"{branch}.inputs", "cs_kernel", physics="CS kernel sets rapidity evolution."),
    Source(f"{branch}.inputs.cs_kernel", physics="CS output with matching scale, scheme and replica lineage."),
    Depends(f"{branch}.inputs", "intrinsic_soft", physics="Intrinsic soft function completes TMD factorization."),
    Source(f"{branch}.inputs.intrinsic_soft", physics="Intrinsic-soft output on the same bT grid and scheme."),
))


def check_tmd(context: CheckContext):
    if context.params.get("observable") not in {"tmdwf", "tmdpdf"}:
        if context.params.get("order") == "nll":
            return Issue("order", "order='nll' is available only for TMD matching",
                         "Collinear matching retains its existing kernel interface.")
        return None
    physics = "CG TMD matching supports fixed-order NLO and NLL with consistent explicit coefficient controls."
    if context.params.get("order") not in {"nlo", "nll"} or context.params.get("resummation", ""):
        return Issue("order", "TMD matching requires order='nlo' or 'nll' and empty resummation", physics)
    from lamet_agent.kernels.tmd.coefficients import validate_settings
    try:
        validate_settings(**{name: context.params[name] for name in (
            "order", "mu", "alpha_s", "infrared_policy", "freeze_scale_gev") if name in context.params})
    except ValueError as exc:
        return Issue("infrared_policy", str(exc), physics)
    if context.params.get("kernel_parameters", {}):
        return Issue("kernel_parameters", "TMD controls are alpha_s, p_ref_gev/zeta_gev2 and flavor_factor", physics)
    if set(context.inputs) != {"quasi", "cs_kernel", "intrinsic_soft"}:
        return Issue("inputs", "TMD matching requires exactly quasi, cs_kernel, intrinsic_soft", physics)
    return None


PARAM_RULES += (
    Recommends("", "method", default="kernel",
               physics="kernel uses the framework's filename-selected kernels; ri_mom uses RI/MOM matrix matching "
               "(RM_match.py) with an explicit matching matrix."),
    Value("method", Literal["kernel", "ri_mom"], physics="Selects the matching implementation."),
    Provides("", "ri_mom", "method",
             physics="RI/MOM matrix matching: q~ = (I + C) q on a uniform x grid without x = 0."),
    Depends("ri_mom", "alpha_s", physics="Strong coupling used in the one-loop kernel (RM_match.py: 0.4044)."),
    Value("ri_mom.alpha_s", (int, float), physics="Finite positive coupling.", validator=_positive),
    Depends("ri_mom", "lattice_spacing_fm",
            physics="Lattice spacing converting the matching scale mu (GeV) to lattice units, mu a / (hbar c); "
            "mu and its systematic variations therefore enter the RI/MOM kernel."),
    Value("ri_mom.lattice_spacing_fm", (int, float), physics="Finite positive spacing in fm.", validator=_positive),
    Depends("ri_mom", "mu_r_lattice", physics="RI/MOM scale mu_R in lattice units (RM_match.py: 1.95145938007)."),
    Value("ri_mom.mu_r_lattice", (int, float), physics="Finite positive scale.", validator=_positive),
    Depends("ri_mom", "pz_r_lattice", physics="RI/MOM momentum p_R^z in lattice units (RM_match.py: pi/3)."),
    Value("ri_mom.pz_r_lattice", (int, float), physics="Finite positive momentum.", validator=_positive),
    Recommends("ri_mom", "pz_lattice", default=None,
               physics="Hadron momentum Pz in lattice units; by default taken from the quasi input attributes."),
    Value("ri_mom.pz_lattice", (int, float), physics="Finite positive momentum.", validator=_positive),
    Recommends("ri_mom", "inversion", default="inverse",
               physics="inverse solves q~ = (I + C) q for q; first_order uses q = (I - C) q~."),
    Value("ri_mom.inversion", Literal["inverse", "first_order"], physics="How the matching matrix is applied."),
)

PARAM_RULES += (
    Recommends("ri_mom", "compare_reference", default=False,
               physics="Match the backus_gilbert reconstruction made with its reference_choice and compare it with "
               "the reference light-cone distribution (input 'reference')."),
    Value("ri_mom.compare_reference", bool, physics="Switch for the light-cone comparison."),
    Recommends("ri_mom", "reference_group", default="lightcone",
               physics="Group of the reference file holding <gpd>/zmax<n>/{x, value, error} (build_reference.py)."),
    Value("ri_mom.reference_group", str, physics="HDF5 group name; empty for the file root."),
)
INPUT_RULES += (
    Recommends("", "reference", default=None, physics="Optional reference light-cone distributions (HDF5)."),
    Value("reference", (str, dict), physics="External-file object of the reference results."),
    Source("reference", physics="An external HDF5 file.", allow_job=False),
)

PARAM_RULES += (
    Recommends("ri_mom", "reference_zmax", default=9,
               physics="Which reference light-cone curve the result is compared with: <group>/<gpd>/zmax<n>; 9 is "
               "the published choice of arXiv:2209.05373."),
    Value("ri_mom.reference_zmax", int, physics="Positive integer z/a present in the reference file.",
          validator=_positive),
)

JOB_RULES = stage_job_rules(PARAM_RULES, INPUT_RULES, TMD_INPUT_RULES)
def check_ri_mom_order(context: CheckContext):
    """RI/MOM matrix matching implements the one-loop kernel only."""
    if context.params.get("method") != "ri_mom":
        return None
    if context.params.get("order") != "nlo" or context.params.get("resummation", ""):
        return Issue("order", "RI/MOM matrix matching implements order='nlo' with empty resummation only",
                     "The RI'/MOM kernel of ri_mom.py is the one-loop kernel; other orders would silently reuse it.")
    return None


CHECKS = (check_x_output, check_tmd, check_ri_mom_order)


def check_systematics(context: CheckContext) -> Issue | None:
    labels = [variant["id"] for variant in context.params["variants"]]
    if len(set(labels)) != len(labels):
        return Issue("variants", "ids must be unique", "Every variation creates one job suffix.")
    return None


SYSTEMATICS_CHECKS = (check_systematics,)
