"""Contracts for GI momentum pairs and measured CG soft functions."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from lamet_agent.contract import (
    CheckContext, Depends, Issue, Provides, Recommends, Source, Value, _scope_rules, stage_job_rules,
)
from lamet_agent.kernels.tmd.coefficients import validate_settings as validate_coefficient_settings
from lamet_agent.stages._priors import valid_prior_overrides, validate_prior_overrides
from lamet_agent.stages.soft_analysis.physics import valid_slope_prior


def _positive(value: float) -> bool:
    return not isinstance(value, bool) and math.isfinite(value) and value > 0


def _coupling(value: float) -> bool:
    return not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _window(value: dict | list) -> bool:
    if isinstance(value, list):
        if len(value) != 2:
            return False
        value = dict(zip(("start", "stop"), value))
    return (
        set(value) == {"start", "stop"}
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value.values())
        and 0 < value["start"] < value["stop"] < 1
    )


def _pairs(value: list) -> bool:
    return bool(value) and all(
        isinstance(pair, list) and len(pair) == 2 and all(type(p) is int and p > 0 for p in pair)
        and pair[0] != pair[1] for pair in value
    ) and len({tuple(sorted(pair)) for pair in value}) == len(value)


TMD_COMMON_RULES = (
    Recommends("", "order", default="nlo", physics="Fixed-order NLO or NLL with an infrared prescription."),
    Value("order", Literal["nlo", "nll"], physics="NLL resums the hard and Sudakov coefficients."),
    Recommends("", "infrared_policy", default="error", physics="NLL rejects pole crossings by default."),
    Value("infrared_policy", Literal["error", "freeze", "reference_quad"],
          physics="freeze floors the running scale; reference_quad records historical pole-crossing warnings."),
    Recommends("", "freeze_scale_gev", default=None, physics="An explicit scale is needed only for freezing."),
    Value("freeze_scale_gev", (int, float), physics="Positive scale required only for freeze.", validator=_positive),
    Recommends("", "mu", default=2.0, physics="Renormalization scale in GeV."),
    Value("mu", (int, float), physics="The perturbative scale is finite and positive.", validator=_positive),
    Recommends("", "alpha_s", default=0.293, physics="alpha_s(mu), fixed for NLO and anchoring NLL running."),
    Value("alpha_s", (int, float), physics="Fixed coupling is finite and positive.", validator=_positive),
)

GI_RULES = (
    Recommends("", "kernel_id", default="tmdwf_gi_unlo", physics="Use the GI uNLO hard matching coefficient."),
    Value("kernel_id", Literal["tmdwf_gi_unlo"], physics="GI quasi-TMDWF hard coefficient."),
    Depends("", "mu", physics="Matching scale in GeV."),
    Value("mu", (int, float), physics="Positive matching scale.", validator=_positive),
    Depends("", "alpha_s", physics="Explicit coupling at mu; no automatic running."),
    Value("alpha_s", (int, float), physics="Nonnegative finite coupling.", validator=_coupling),
    Depends("", "sign", physics="Wilson-line orientation, independent of the source operator."),
    Value("sign", Literal[-1, 1], physics="Select the plus or minus hard coefficient."),
    Depends("", "x_window", physics="Keep a common interior x grid without interpolation."),
    Value("x_window", (dict, list), physics="Require 0 < start < stop < 1.", validator=_window),
    Recommends("", "convention", default="author", physics="Use the author-confirmed sqrt(pi) Meijer-G factor."),
    Value("convention", Literal["author", "printed"], physics="Printed is for formula comparison only."),
    Recommends("", "logarithm", default="expanded", physics="Expand the hard logarithm to one loop."),
    Value("logarithm", Literal["expanded", "principal"], physics="Principal reproduces the supplied Mathematica logs."),
    Recommends("", "dps", default=30, physics="Local mpmath precision for the hard coefficient."),
    Value("dps", int, physics="At least 20 decimal digits.", validator=lambda value: value >= 20),
    Recommends(
        "", "min_magnitude", default=1e-14, physics="Reject singular or numerically vanishing sample amplitudes."
    ),
    Value(
        "min_magnitude", (int, float), physics="Positive amplitude floor; no samples are dropped.", validator=_positive
    ),
)

GROUP_RULES = (
    Depends("", "momentum_pairs", physics="Specify the ordered lattice momentum indices used in each ratio."),
    Value("momentum_pairs", list, validator=_pairs, physics="Unique pairs of distinct positive indices."),
    Recommends("", "estimator", default="equal_weight",
               physics="Reduce the paired x-dependent curves by an arithmetic mean or a correlated power fit."),
    Value("estimator", Literal["equal_weight", "pca_power"],
          physics="The power fit estimates the common infinite-momentum intercept at each b."),
    Recommends("", "pca_variance_fraction", default=None,
               physics="Optional PCA threshold used when a grouped job selects the power estimator."),
    Provides("", "pca_power", "estimator", physics="Leading finite-momentum power correction."),
    Recommends("pca_power", "pca_variance_fraction", default=0.99,
               physics="Retain principal covariance modes up to the specified cumulative variance fraction."),
    Value("pca_variance_fraction", (int, float),
          validator=lambda value: not isinstance(value, bool) and 0 < value <= 1,
          physics="The cumulative variance fraction must lie in (0, 1]."),
    Recommends("", "priors", default=None,
               physics="Optional named Gaussian prior for the power correction slope A(x,bT), in GeV²."),
    Value("priors", dict, validator=lambda value: value.keys() <= {"A"} and valid_prior_overrides(value),
          physics='Use a named Gaussian in the fit-stage format, e.g. {"A": "0.0 +- 1.0"}.'),
    Recommends("", "slope_prior", default=None,
               physics="Optional fixed Gaussian prior on A(x,bT) for the grouped PCA power fit."),
    Value("slope_prior", dict, validator=valid_slope_prior,
          physics="Set finite mean_gev2 and positive finite sigma_gev2, common to real and imaginary slopes."),
)

PARAM_RULES = (
    Recommends("", "type", default="pair", physics="Choose a pair, CS kernel or intrinsic soft function."),
    Value("type", Literal["pair", "cs_kernel", "intrinsic_soft"], physics="Select the soft estimator."),
    Provides("", "pair", "type", physics="One momentum ratio at fixed transverse separation."),
    Provides("", "cs_kernel", "type", physics="Estimate the kernel from matched momentum-pair curves at each b."),
    *_scope_rules("pair", GI_RULES),
    Provides("cs_kernel", "tmdwf", "$.metadata.target_observable", physics="GI grouped momentum-pair estimator."),
    *_scope_rules("cs_kernel.tmdwf", GI_RULES + GROUP_RULES),
    Provides("cs_kernel", "tmd", "$.metadata.target_observable", physics="Measured CG quasi-wave functions."),
    *_scope_rules("cs_kernel.tmd", TMD_COMMON_RULES),
    Recommends("cs_kernel.tmd", "momentum_pairs", default=[[8, 9], [9, 10]], physics="Increasing momentum pairs."),
    Value("cs_kernel.tmd.momentum_pairs", list, validator=_pairs, physics="Distinct positive momentum indices."),
    Recommends("cs_kernel.tmd", "x_window", default=[0.34, 0.66], physics="Average central x points."),
    Value("cs_kernel.tmd.x_window", list, validator=_window, physics="An interval inside (0,1)."),
    Provides("", "intrinsic_soft", "type", physics="Divide the form factor by a reduced-WF double integral."),
    *_scope_rules("intrinsic_soft", TMD_COMMON_RULES),
    Recommends("intrinsic_soft", "evolution_cs", default="physical",
               physics="physical uses the hard-corrected CS kernel; quasi_ratio uses the uncorrected reference ratio."),
    Value("intrinsic_soft.evolution_cs", Literal["physical", "quasi_ratio"],
          physics="The uncorrected ratio is reconstructed from the same CS replicas and saved hard correction."),
    Recommends("intrinsic_soft", "sudakov_momentum", default="form_factor",
               physics="Use the FF momentum in HF, or the source WF momentum for reference reproduction."),
    Value("intrinsic_soft.sudakov_momentum", Literal["form_factor", "quasi"],
          physics="This scale is independent of the FF target momentum used by rapidity evolution."),
    Recommends("intrinsic_soft", "integration_cut", default=0.05,
               physics="Both momentum fractions are integrated between cut and 1-cut."),
    Value("intrinsic_soft.integration_cut", (int, float), physics="Cut excludes endpoint singularities.",
          validator=lambda v: np.isfinite(v) and 0 < v < 0.5),
    Recommends("intrinsic_soft", "endpoint_region", default=[0.3, 0.7],
               physics="Measured reduced WF is retained inside; fitted powers supply endpoints."),
    Value("intrinsic_soft.endpoint_region", list, physics="Central interval is inside (0,1).", validator=_window),
    Recommends("intrinsic_soft", "endpoint_fit_windows", default=[[0.3, 0.45], [0.55, 0.7]],
               physics="Fit c[x(1-x)]^n to the two shoulders of the reduced wave function."),
    Value("intrinsic_soft.endpoint_fit_windows", list, physics="Nonempty list of intervals inside (0,1).",
          validator=lambda v: bool(v) and all(isinstance(w, list) and _window(w) for w in v)),
    Recommends("intrinsic_soft", "endpoint_fit_points_per_window", default=None,
               physics="Omission preserves the native quasi grid for endpoint fits."),
    Value("intrinsic_soft.endpoint_fit_points_per_window", int,
          physics="Cubic interpolation of raw quasi replicas to this many shoulder points before reduction.",
          validator=lambda v: v >= 4),
    Recommends("intrinsic_soft", "endpoint_central_points", default=None,
               physics="Omission preserves the native central interpolation grid."),
    Value("intrinsic_soft.endpoint_central_points", int,
          physics="Optional cubic central interpolation grid evaluated before hard-factor division and evolution.",
          validator=lambda v: v >= 4),
    Recommends("intrinsic_soft", "endpoint_covariance", default="full",
               physics="reference_cs_diagonal changes only the fit metric; full uses the replica covariance."),
    Value("intrinsic_soft.endpoint_covariance", Literal["full", "reference_cs_diagonal"],
          physics="The reference metric retains quasi covariance but treats CS uncertainty as independent between x; "
                  "true shared replicas still determine the propagated result."),
    Recommends("intrinsic_soft", "priors", default={},
               physics="Optional scalar Gaussian priors use gvar strings, as in the other fit stages. "
                       "An empty mapping preserves the unregularized endpoint fit."),
    Value("intrinsic_soft.priors", dict,
          physics="Named c and log(n) priors for c[x(1-x)]^n, in physical amplitude and natural-log exponent "
                  "units before numerical conditioning; the same priors apply to every replica."),
    Recommends("intrinsic_soft", "quadrature_order", default=24,
               physics="Gauss-Legendre nodes per interval, doubled for a convergence check."),
    Value("intrinsic_soft.quadrature_order", int, physics="At least eight nodes per interval.",
          validator=lambda v: v >= 8),
    Recommends("intrinsic_soft", "quadrature_rtol", default=0.005,
               physics="Maximum relative change for every replica when quadrature order doubles."),
    Value("intrinsic_soft.quadrature_rtol", (int, float), physics="Finite positive convergence tolerance.",
          validator=_positive),
)

JOB_INPUTS = (
    Depends("intrinsic_soft.inputs", "quasi", physics="Measured quasi wave functions."),
    Source("intrinsic_soft.inputs.quasi", allow_list=True, physics="Fourier outputs at selected momenta."),
    Depends("intrinsic_soft", "inputs", physics="Intrinsic-soft extraction also consumes FF and CS kernel."),
    Depends("intrinsic_soft.inputs", "form_factor", physics="Normalized form factors at each bT."),
    Source("intrinsic_soft.inputs.form_factor", allow_list=True,
           physics="FF correlator outputs carrying momentum and bT coordinates."),
    Depends("intrinsic_soft.inputs", "cs_kernel", physics="Rapidity evolution aligns qWF and FF momenta."),
    Source("intrinsic_soft.inputs.cs_kernel", physics="Prior CS-kernel job or compatible NetCDF artifact."),

    Depends("pair", "inputs", physics="Use explicit numerator and denominator sources."),
    Depends("pair.inputs", "quasi1", physics="Fourier output at the numerator momentum."),
    Source("pair.inputs.quasi1", physics="One prior job id or external NetCDF file."),
    Depends("pair.inputs", "quasi2", physics="Fourier output at the denominator momentum."),
    Source("pair.inputs.quasi2", physics="One prior job id or external NetCDF file with paired bootstrap samples."),
    Depends("cs_kernel", "inputs", physics="Group quasi distributions by b and lattice momentum index."),
    Depends("cs_kernel.inputs", "quasi", physics="All selected quasi wave functions."),
    Source("cs_kernel.inputs.quasi", allow_list=True, physics="Prior jobs or NetCDF files for the selected momenta."),
)

INPUT_RULES = ()
JOB_RULES = stage_job_rules(PARAM_RULES, INPUT_RULES, JOB_INPUTS, allow_empty=True)


def check_power_pairs(context: CheckContext) -> Issue | None:
    params = context.params
    if params.get("type", "pair") != "cs_kernel":
        for key in ("pca_variance_fraction", "priors", "slope_prior", "estimator"):
            if key in params:
                return Issue(key, "requires a grouped cs_kernel job", "A single pair gives a finite-momentum curve.")
    if "priors" in params and "slope_prior" in params:
        return Issue("priors", "specify the slope prior only once", "Both fields configure the same A(x,bT).")
    if (
        params.get("estimator") == "pca_power"
        and isinstance(params.get("momentum_pairs"), list)
        and len(params["momentum_pairs"]) < 2
    ):
        return Issue(
            "momentum_pairs",
            "pca_power requires at least two distinct momentum pairs",
            "Separating an intercept from a power correction requires different pair kinematics.",
        )
    return None


def check_settings(context: CheckContext):
    params = context.params
    if params.get("type", "pair") == "pair":
        return check_power_pairs(context)
    if params["type"] == "cs_kernel":
        target = context.manifest["metadata"]["target_observable"]
        if target == "tmdwf":
            return check_power_pairs(context)
        if target != "tmd":
            return Issue("type", "cs_kernel requires a tmd or tmdwf target", "The target selects the CS estimator.")
    try:
        validate_coefficient_settings(**{name: params[name] for name in (
            "order", "mu", "alpha_s", "infrared_policy", "freeze_scale_gev") if name in params})
    except ValueError as exc:
        return Issue("infrared_policy", str(exc), "Coefficients require a valid infrared prescription.")
    try:
        validate_prior_overrides(params.get("priors"))
    except ValueError as exc:
        return Issue("priors", str(exc), "Gaussian endpoint priors must name the physical model parameters.")
    required = {"quasi"} if params.get("type") == "cs_kernel" else {"quasi", "form_factor", "cs_kernel"}
    if set(context.inputs) != required:
        return Issue("inputs", f"must provide exactly {sorted(required)}", "Inputs define the physical DAG.")
    if params.get("type") == "cs_kernel":
        pairs = params.get("momentum_pairs", [])
        if (not pairs or any(not isinstance(p, list) or len(p) != 2 or
                             any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in p) or
                             p[0] >= p[1] for p in pairs)):
            return Issue("momentum_pairs", "must contain increasing pairs of positive integer indices",
                         "Each CS ratio needs distinct momenta.")
        if len({tuple(p) for p in pairs}) != len(pairs):
            return Issue("momentum_pairs", "must not repeat a pair", "Duplicate pairs change the average.")
    elif "endpoint_region" in params and "integration_cut" in params:
        low, high = params["endpoint_region"]
        cut = params["integration_cut"]
        if not cut < low < high < 1 - cut:
            return Issue("endpoint_region", "must lie inside the integration bounds",
                         "The integral has two endpoint branches and one measured central branch.")
    return None


CHECKS = (check_settings,)
