"""Renormalization equations kept local to the renormalization stage."""

from __future__ import annotations

import math
import hashlib
import json
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import gvar as gv
import numpy as np

from lamet_agent.data import EnsembleData, align_sample_lineage, merge_sample_lineage
from lamet_agent.kernels.implementation import HBAR_C_GEV_FM
from lamet_agent.parallel import nonlinear_fit
from lamet_agent.stages._priors import merge_priors, prior_diagnostics


@dataclass(frozen=True)
class _FactorFitResult:
    factor: EnsembleData
    plot_data: dict[str, Any]
    fit_quality: dict[str, dict[str, Any]]


def load_data(value: Any) -> EnsembleData:
    """Load one explicit sample-bearing NetCDF source."""
    if isinstance(value, EnsembleData):
        return value
    if isinstance(value, Path):
        if value.suffix.lower() != ".nc":
            raise ValueError(f"renormalization input must be a .nc artifact: {value}")
        return EnsembleData.from_netcdf(value)
    raise TypeError("renormalization input is neither EnsembleData nor a NetCDF Path")


def physical_z_coordinates(data: EnsembleData) -> EnsembleData:
    """Convert a lattice-unit ``z`` coordinate to fm exactly once."""
    if "z" not in data.dims:
        return data
    attrs = data.attrs
    coord_unit = attrs.get("coord_unit")
    if coord_unit is None:
        coord_unit = attrs.get("input_coord_unit")
    if coord_unit not in {"fm", "lattice"}:
        raise ValueError("renormalization input requires coord_unit='fm' or 'lattice'")
    if coord_unit == "fm":
        return data
    spacing = float(attrs.get("bz_step_fm", data.ensemble.a_s))
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("the physical longitudinal displacement step must be positive")
    coords = data.coords
    coords["z"] = [float(value) * float(spacing) for value in coords["z"]]
    attrs.update({"coord_unit": "fm", "input_coord_unit": "lattice"})
    converted = data.copy()
    converted.array = converted.array.assign_coords(z=coords["z"])
    converted.array.attrs.update(attrs)
    return converted


def divide_by_constant(target: EnsembleData, denominator: float) -> EnsembleData:
    """Apply ``h_R(z)=h_target(z)/C`` sample by sample."""
    if not math.isfinite(denominator) or denominator == 0:
        raise ValueError("constant denominator must be finite and nonzero")
    values = [sample / denominator for sample in target.values]
    attrs = target.attrs
    attrs["denominator_kind"] = "constant"
    return EnsembleData(
        target.ensemble,
        target.resample,
        values,
        target.dims,
        target.coords,
        attrs=attrs,
        name="renormalized_matrix_element",
    )


def ratio(target: EnsembleData, denominator: EnsembleData) -> EnsembleData:
    """Apply the pointwise complex ratio on the complete physical grid."""
    if target.attrs.get("resample_lineage") or denominator.attrs.get("resample_lineage"):
        lineage = merge_sample_lineage(target, denominator)
        result = target.div(denominator).copy()
        result.array.attrs.update(lineage)
        return result
    if (
        target.attrs.get("resample_id")
        and denominator.attrs.get("resample_id")
        and target.attrs["resample_id"] != denominator.attrs["resample_id"]
    ):
        raise ValueError("target and denominator use different resample_id plans")
    if target.resample != denominator.resample or target.n_sample != denominator.n_sample:
        raise ValueError("target and denominator must use the same resampling mode and sample count")
    return target.div(denominator).copy()


def tmd_ratio(
    target: EnsembleData, denominator: EnsembleData, *, operation: str, projection: str = "preserve"
) -> EnsembleData:
    """Normalize fixed replicas, optionally projecting the resulting ratio onto its real part."""
    if operation not in {"normalize_wf", "reference", "apply"}:
        raise ValueError("unknown TMD ratio operation")
    if projection not in {"preserve", "real"}:
        raise ValueError("TMD ratio projection must be preserve or real")
    target = physical_z_coordinates(target)
    denominator = physical_z_coordinates(denominator)
    if operation in {"normalize_wf", "reference"}:
        momenta = []
        for role, data in (("target", target), ("local", denominator)):
            if data.attrs.get("observable") != "tmdwf":
                raise ValueError(f"TMD {operation} requires attrs.observable='tmdwf' on the {role} input")
            momentum = data.attrs.get("momentum_gev")
            if isinstance(momentum, bool) or not isinstance(momentum, Real) or not np.isfinite(momentum):
                raise ValueError(f"TMD {operation} requires finite numeric momentum_gev on the {role} input")
            momenta.append(float(momentum))
        if operation == "normalize_wf":
            if any(momentum <= 0 for momentum in momenta) or not np.isclose(
                momenta[0], momenta[1], rtol=1e-12, atol=1e-12
            ):
                raise ValueError("TMD wavefunction and local current require the same positive momentum")
        elif any(not np.isclose(momentum, 0.0, rtol=0.0, atol=1e-12) for momentum in momenta):
            raise ValueError("the TMD reference requires zero momentum on both target and local inputs")
        if "z" in denominator.dims:
            origins = [z for z in denominator.coords["z"] if np.isclose(z, 0.0, rtol=0.0, atol=1e-12)]
            if len(origins) != 1:
                raise ValueError("the local current requires exactly one z=0 coordinate")
            denominator = denominator.at("z", origins[0])
        if denominator.dims:
            raise ValueError("the local-current normalization must be scalar at fixed bT")
        if not np.isclose(float(denominator.attrs.get("bT_fm", 0.0)), 0.0, atol=1e-12):
            raise ValueError("the local-current normalization requires bT=0")
        # The centered pion's local axial matrix element is real. Retain its
        # replica fluctuations, but do not rotate the nonlocal WF by the local
        # imaginary noise when both components were fitted jointly.
        denominator = denominator.real
    if operation == "reference":
        origins = [z for z in target.coords.get("z", []) if np.isclose(z, 0.0, rtol=0.0, atol=1e-12)]
        if len(origins) != 1:
            raise ValueError("the TMD reference requires exactly one z=0 coordinate")
        target = target.at("z", origins[0])
        target = target.real
    if operation == "apply" and denominator.dims == ["bT"]:
        b = float(target.attrs["bT_fm"])
        coordinates = [value for value in denominator.coords["bT"] if np.isclose(value, b, atol=1e-12)]
        if len(coordinates) != 1:
            raise ValueError("TMD reference does not cover the target transverse displacement")
        denominator = denominator.at("bT", coordinates[0])
    if operation == "apply" and denominator.dims:
        raise ValueError("the TMD ratio denominator must be scalar at fixed bT")
    if operation == "apply" and "bT_fm" in denominator.attrs and "bT_fm" in target.attrs:
        if not np.isclose(float(denominator.attrs["bT_fm"]), float(target.attrs["bT_fm"]), atol=1e-12):
            raise ValueError("the TMD reference and target must have the same transverse displacement")
    if not np.all(np.isfinite(denominator.values)) or np.any(np.abs(denominator.values) == 0):
        raise ValueError("TMD ratio denominator contains a nonfinite or zero sample")
    target, denominator = align_sample_lineage(target, denominator)
    lineage = merge_sample_lineage(target, denominator)
    result = target.div(denominator)
    if not np.all(np.isfinite(result.values)):
        raise ValueError("TMD ratio produced nonfinite samples")
    if projection == "real":
        # The packet's WF prescription discards Im only after the complex
        # ratio. Preserve its complex storage with an exactly zero Im channel;
        # the real samples and their full normalization covariance are intact.
        result.array.data = result.values.real.astype(result.values.dtype)
        result.array.attrs["output_component"] = "re"
    result.array.attrs.update({
        **lineage, "renormalization_scheme": "ratio", "strategy": "tmd_ratio",
        "operation": operation, "coord_unit": "fm", "renormalization_projection": projection,
        "minimum_denominator_absolute": float(np.min(np.abs(denominator.values))),
        "units": json.dumps({"values": "dimensionless", **{dim: "fm" for dim in result.dims}}),
    })
    if operation in {"normalize_wf", "reference"}:
        result.array.attrs["local_normalization_component"] = "re"
    result.array.name = "tmd_reference" if operation == "reference" else "renormalized_matrix_element"
    return result


def normalize_at_origin(data: EnsembleData) -> EnsembleData:
    """Divide each stored sample by its own value at the unique ``z=0`` point."""
    if "z" not in data.dims:
        raise ValueError("origin normalization requires a z=0 coordinate")
    matches = [value for value in data.coords["z"] if abs(float(value)) <= 1e-12]
    if len(matches) != 1:
        raise ValueError("origin normalization requires one unique z=0 coordinate")
    origin = data.at("z", matches[0])
    result = data.div(origin)
    attrs = result.attrs
    attrs["normalized_at_origin"] = 1
    return EnsembleData(
        result.ensemble,
        result.resample,
        [np.asarray(sample) for sample in result.values],
        result.dims,
        result.coords,
        attrs=attrs,
        name=result.name,
    )


def hybrid_ratio(
    target: EnsembleData, denominator: EnsembleData, *, zs_fm: float, delta_m_gev: float, m0_gev: float = 0.0
) -> EnsembleData:
    """Use a short ratio and a continuous long-distance denominator anchor.

    The exponent is dimensionless because ``z`` is in fm and ``delta_m`` is in
    GeV. Above the nearest switching coordinate the fixed denominator value is
    multiplied by ``exp((delta_m+m0)(|z|-z_s)/(hbar*c))``.  The
    authored switch must be present on the coordinate grid exactly.
    """
    if "z" not in target.dims:
        raise ValueError("hybrid renormalization requires a z dimension")
    fixed_denominator = denominator.attrs.get("uncertainty_mode") == "fixed"
    if fixed_denominator:
        denominator_reference = np.mean(np.asarray(denominator.values), axis=0)
        reference_data = EnsembleData(
            denominator.ensemble,
            "raw",
            [denominator_reference],
            denominator.dims,
            denominator.coords,
            attrs=denominator.attrs,
            name=denominator.name,
        )
        denominator_reference = np.asarray(target.aligned_ref_array(reference_data).mean("resample").values)
        if not np.all(np.isfinite(denominator_reference)) or np.any(np.abs(denominator_reference) == 0):
            raise ValueError("fixed hybrid denominator contains a nonfinite or zero aligned value")
        denominator_samples = [denominator_reference] * target.n_sample
        base = EnsembleData(
            target.ensemble,
            target.resample,
            [np.asarray(sample) / denominator_reference for sample in target.values],
            target.dims,
            target.coords,
            attrs={**target.attrs, "external_denominator_uncertainty": "fixed_central"},
            name=target.name,
        )
    else:
        base = ratio(target, denominator)
        denominator_samples = denominator.values
    z = np.asarray(base.coords["z"], dtype=float)
    switch = float(zs_fm)
    positive = np.flatnonzero(np.isclose(z, switch, rtol=0.0, atol=1e-12))
    negative = np.flatnonzero(np.isclose(z, -switch, rtol=0.0, atol=1e-12))
    if len(positive) != 1 or (np.any(z < -switch) and len(negative) != 1):
        raise ValueError("hybrid switch requires exact signed z coordinates on every long-distance branch")
    z_axis = target.dims.index("z")
    short_mask = np.abs(z) <= switch + 1e-12
    exponent = np.exp((float(delta_m_gev) + float(m0_gev)) * (np.abs(z) - switch) / HBAR_C_GEV_FM)
    shape = [1] * len(target.dims)
    shape[z_axis] = len(z)
    long_weight = exponent.reshape(shape)
    values = []
    for target_sample, denominator_sample, short_sample in zip(target.values, denominator_samples, base.values):
        positive_anchor = np.take(denominator_sample, int(positive[0]), axis=z_axis)
        positive_long = target_sample / np.expand_dims(positive_anchor, axis=z_axis)
        if len(negative) == 1:
            negative_anchor = np.take(denominator_sample, int(negative[0]), axis=z_axis)
            negative_long = target_sample / np.expand_dims(negative_anchor, axis=z_axis)
            long = np.where((z < 0).reshape(shape), negative_long, positive_long)
        else:
            long = positive_long
        values.append(np.where(short_mask.reshape(shape), short_sample, long * long_weight))
    attrs = base.attrs
    attrs.update(
        {
            "zs_fm": switch,
            "delta_m_gev": float(delta_m_gev),
            "m0_gev": float(m0_gev),
            "strategy": "hybrid",
            "hybrid_switch_coord_fm": switch,
        }
    )
    return EnsembleData(
        base.ensemble, base.resample, values, base.dims, base.coords, attrs=attrs, name="renormalized_matrix_element"
    )


def _perturbative_log(a_fm: float, *, lambda_qcd_gev: float, scale_gev: float, d: float, n_f: int) -> float:
    """Evaluate the locked one-loop finite term in ``log M(z,a)``."""
    a_lambda = float(a_fm) * float(lambda_qcd_gev) / HBAR_C_GEV_FM
    if a_lambda <= 0 or scale_gev <= lambda_qcd_gev:
        raise ValueError("self-renormalization requires a*Lambda>0 and scale>Lambda")
    log_a_lambda = math.log(a_lambda)
    log_inverse = math.log(1.0 / a_lambda)
    log_scale_ratio = math.log(float(scale_gev) / float(lambda_qcd_gev))
    b0 = 11.0 - 2.0 * int(n_f) / 3.0
    if b0 <= 0 or log_inverse <= 0 or log_scale_ratio <= 0 or 1.0 + float(d) / log_a_lambda <= 0:
        raise ValueError("self-renormalization logarithms are outside their physical domain")
    c_f = 4.0 / 3.0
    return (3.0 * c_f / b0) * math.log(log_inverse / log_scale_ratio) + math.log(1.0 + float(d) / log_a_lambda)


def zmsbar_log(
    kernel: Callable[..., Any],
    z_fm: np.ndarray,
    *,
    scale_gev: float,
    kernel_parameters: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Evaluate one selected coordinate-space conversion kernel as ``log Z_MSbar``."""
    if not math.isfinite(float(scale_gev)) or float(scale_gev) <= 0:
        raise ValueError("scale_gev must be finite and positive")
    z = np.asarray(z_fm, dtype=float)
    nonzero = np.abs(z) > 1e-14
    conversion = np.ones_like(z)
    arguments = {"z_fm": z[nonzero], "mu": float(scale_gev), **dict(kernel_parameters or {})}
    evaluated = np.asarray(kernel(**arguments), dtype=float)
    try:
        evaluated = np.broadcast_to(evaluated, z[nonzero].shape)
    except ValueError as exc:
        raise ValueError("renormalization kernel output does not match the physical z grid") from exc
    if np.any(~np.isfinite(evaluated)) or np.any(evaluated <= 0):
        raise ValueError("renormalization kernel returned an invalid nonpositive conversion factor")
    conversion[nonzero] = evaluated
    return np.log(conversion)


def log_m(
    z_fm: np.ndarray,
    a_fm: float,
    *,
    m0_gev: float = 0.0,
    delta_m_gev: float = 0.0,
    k: float | None = None,
    lambda_qcd_gev: float = 0.1,
    d: float = 0.0,
    n_f: int = 3,
    scale_gev: float = 2.0,
) -> np.ndarray:
    """Evaluate the locked self-renormalization logarithmic model.

    With the full constants, ``log M`` is
    ``k*z/(a*log(a*Lambda)) + g(z) + f(z)*a + perturbative(a)``;
    this helper evaluates the known divergence and finite terms.  The legacy
    ``m0_gev``/``delta_m_gev`` form remains an explicit small equation used by
    hybrid continuity diagnostics.
    """
    z = np.asarray(z_fm, dtype=float)
    if not np.all(np.isfinite(z)) or not math.isfinite(float(a_fm)) or float(a_fm) <= 0:
        raise ValueError("z and lattice spacing must be finite, with a>0")
    if k is None:
        return float(m0_gev) * z / HBAR_C_GEV_FM + float(delta_m_gev) * float(a_fm) / HBAR_C_GEV_FM
    a_lambda = float(a_fm) * float(lambda_qcd_gev) / HBAR_C_GEV_FM
    if a_lambda <= 0:
        raise ValueError("a*Lambda must be positive")
    divergence = float(k) * (z / float(a_fm)) / math.log(a_lambda)
    return divergence + _perturbative_log(
        float(a_fm), lambda_qcd_gev=float(lambda_qcd_gev), scale_gev=float(scale_gev), d=float(d), n_f=int(n_f)
    )


def _fit_factor_result(
    reference: EnsembleData | Sequence[EnsembleData],
    *,
    short_distance_max_fm: float,
    k: float,
    lambda_qcd_gev: float,
    d: float,
    n_f: int,
    scale_gev: float,
    zms_kernel: Callable[..., Any],
    kernel_id: str,
    svdcut: float,
    priors: Mapping[str, Any] | None = None,
    kernel_parameters: Mapping[str, Any] | None = None,
    short_distance_min_fm: float = 0.0,
    lattice_spacing_range_fm: tuple[float, float] | None = None,
    sample_error_mode: str = "covariance",
) -> _FactorFitResult:
    """Fit the reference workflow's correlated mean self-renormalization factor."""
    if isinstance(reference, EnsembleData) and reference.dims == ["a", "z"]:
        source = reference
        spacings = [float(value) for value in source.coords["a"]]
        z = np.asarray(source.coords["z"], dtype=float)
        values = np.asarray(source.values)
    else:
        references = [reference] if isinstance(reference, EnsembleData) else list(reference)
        if len(references) < 2 or any(item.dims != ["z"] for item in references):
            raise ValueError("self-renormalization requires an (a,z) source or at least two z sources")
        source = references[0]
        spacings = [float(item.ensemble.a_s) for item in references]
        z = np.asarray(source.coords["z"], dtype=float)
        if any(not np.allclose(item.coords["z"], z, rtol=0.0, atol=1e-12) for item in references[1:]):
            raise ValueError("self-renormalization references must share one z grid")
        values = np.stack([np.asarray(item.values) for item in references], axis=1)
    if (
        values.ndim != 3
        or values.shape[1:] != (len(spacings), len(z))
        or np.any(~np.isfinite(values))
        or np.any(values == 0)
    ):
        raise ValueError("self-renormalization reference values must be finite, nonzero (sample,a,z) data")
    if lattice_spacing_range_fm is not None and any(
        value < lattice_spacing_range_fm[0] - 1e-12 or value > lattice_spacing_range_fm[1] + 1e-12 for value in spacings
    ):
        raise ValueError("reference lattice spacings are outside the authored fit range")
    log_data = EnsembleData(
        None,
        source.resample,
        [np.log(np.abs(sample)) for sample in values],
        ["a", "z"],
        {"a": spacings, "z": z.tolist()},
    )
    prior = gv.BufferDict()
    for coordinate in z:
        prior[f"g{coordinate}"] = gv.gvar(0.0, 20.0)
        prior[f"f1{coordinate}"] = gv.gvar(0.0, 5.0)
    prior = merge_priors(prior, priors)
    fit_x = {"z": [], "a": []}
    for spacing in spacings:
        for coordinate in z:
            fit_x["z"].append(float(coordinate))
            fit_x["a"].append(float(spacing))
    fit_data = EnsembleData(
        None,
        source.resample,
        [np.asarray(sample).reshape(-1) for sample in log_data.values],
        ["point"],
        {"point": list(range(len(fit_x["z"])))},
    )

    def model(x, parameters):
        return [
            log_m(
                np.asarray([coordinate]),
                spacing,
                k=k,
                lambda_qcd_gev=lambda_qcd_gev,
                d=d,
                n_f=n_f,
                scale_gev=scale_gev,
            )[0]
            + parameters[f"g{coordinate}"]
            + parameters[f"f1{coordinate}"] * spacing / HBAR_C_GEV_FM
            for coordinate, spacing in zip(x["z"], x["a"])
        ]

    fit = nonlinear_fit(
        data=(fit_x, fit_data),
        prior=prior,
        fcn=model,
        mode="center",
        maxit=10000,
        svdcut=svdcut,
    )
    short = (z >= short_distance_min_fm - 1e-12) & (z <= short_distance_max_fm + 1e-12)
    if np.count_nonzero(short) < 3:
        raise ValueError("short-distance range must contain at least three coordinates")
    short_z = z[short]
    short_g = np.asarray([fit.p[f"g{coordinate}"] for coordinate in z], dtype=object)[short]
    short_g_data = EnsembleData(
        None,
        "gvar",
        short_g,
        ["z"],
        {"z": short_z.tolist()},
    )
    zms = zmsbar_log(
        zms_kernel,
        short_z,
        scale_gev=scale_gev,
        kernel_parameters=kernel_parameters,
    )
    m0_prior = gv.BufferDict()
    m0_prior["m0"] = gv.gvar(0.0, 20.0)
    m0_prior["b"] = gv.gvar(0.0, 100.0)
    m0_prior = merge_priors(m0_prior, priors)
    m0_fit = nonlinear_fit(
        data=(short_z, short_g_data),
        prior=m0_prior,
        fcn=lambda coordinates, parameters: zms + parameters["m0"] * coordinates + parameters["b"],
        mode="center",
        maxit=10000,
        svdcut=svdcut,
    )
    m0 = m0_fit.p["m0"]
    g_parameters = np.asarray([fit.p[f"g{coordinate}"] for coordinate in z], dtype=object)
    finite = np.asarray([fit.p[f"f1{coordinate}"] for coordinate in z], dtype=object)
    factor_gvar = np.empty((len(spacings), len(z)), dtype=object)
    for spacing_index, spacing in enumerate(spacings):
        known = log_m(
            z,
            spacing,
            k=k,
            lambda_qcd_gev=lambda_qcd_gev,
            d=d,
            n_f=n_f,
            scale_gev=scale_gev,
        )
        factor_gvar[spacing_index] = gv.exp(known + finite * spacing / HBAR_C_GEV_FM + m0 * z)
    factor = np.asarray(gv.mean(factor_gvar), dtype=float)
    source_ids = [
        str(source.attrs.get("resample_id", source.ensemble.id if source.ensemble is not None else "reference"))
    ]
    attrs = dict(source.attrs)
    attrs.update(
        {
            "operation": "fit_factor",
            "type": "fit",
            "renormalization_scheme": "msbar",
            "strategy": "self_renormalization",
            "short_distance_min_fm": float(short_distance_min_fm),
            "short_distance_max_fm": float(short_distance_max_fm),
            "formula": "reference_correlated_mean_self_renormalization",
            "source_resample_ids": json.dumps(source_ids),
            "resample_id": hashlib.sha256(
                json.dumps(
                    {
                        "source_resample_ids": source_ids,
                        "spacings": spacings,
                        "short_distance_min_fm": float(short_distance_min_fm),
                        "short_distance_max_fm": float(short_distance_max_fm),
                        "k": float(k),
                        "lambda_qcd_gev": float(lambda_qcd_gev),
                        "d": float(d),
                        "n_f": int(n_f),
                        "scale_gev": float(scale_gev),
                        "kernel_id": kernel_id,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
            "k": float(k),
            "lambda_qcd_gev": float(lambda_qcd_gev),
            "d": float(d),
            "n_f": int(n_f),
            "scale_gev": float(scale_gev),
            "kernel_id": kernel_id,
            "kernel_parameters": json.dumps(dict(kernel_parameters or {}), sort_keys=True),
            "m0_gev": float(gv.mean(m0)),
            "m0_convention": "reference_inverse_fm",
            "units": '{"values":"dimensionless","a":"fm","z":"fm"}',
        }
    )
    factor_data = EnsembleData(
        None,
        source.resample,
        [factor],
        ["a", "z"],
        {"a": spacings, "z": z.tolist()},
        attrs=attrs,
        name="renormalization_factor",
    )
    lnm = log_data.average(sample_error_mode)
    m_r = gv.exp(g_parameters - m0 * z)
    zmsbar = np.full(len(z), np.nan, dtype=float)
    finite_z = np.abs(z) > 1e-12
    if np.any(finite_z):
        zmsbar[finite_z] = np.exp(zmsbar_log(zms_kernel, np.abs(z[finite_z]), scale_gev=scale_gev))
    m_r_ratio_mean = np.full(len(z), np.nan, dtype=float)
    m_r_ratio_sdev = np.full(len(z), np.nan, dtype=float)
    if np.any(finite_z):
        ratio_values = m_r[finite_z] / zmsbar[finite_z]
        m_r_ratio_mean[finite_z] = np.asarray(gv.mean(ratio_values), dtype=float)
        m_r_ratio_sdev[finite_z] = np.asarray(gv.sdev(ratio_values), dtype=float)
    m_over_zr = gv.exp(lnm) / factor_gvar
    plot_data = {
        "kind": "fit",
        "z_fm": z.tolist(),
        "a_fm": [float(value) for value in spacings],
        "inverse_a_gev": (HBAR_C_GEV_FM / np.asarray(spacings, dtype=float)).tolist(),
        "lnm_mean": np.asarray(gv.mean(lnm), dtype=float).tolist(),
        "lnm_sdev": np.asarray(gv.sdev(lnm), dtype=float).tolist(),
        "factor_mean": factor.tolist(),
        "factor_sdev": np.asarray(gv.sdev(factor_gvar), dtype=float).tolist(),
        "g_mean": np.asarray(gv.mean(g_parameters), dtype=float).tolist(),
        "g_sdev": np.asarray(gv.sdev(g_parameters), dtype=float).tolist(),
        "f1_mean": np.asarray(gv.mean(finite), dtype=float).tolist(),
        "f1_sdev": np.asarray(gv.sdev(finite), dtype=float).tolist(),
        "m0_mean": float(gv.mean(m0)),
        "m0_sdev": float(gv.sdev(m0)),
        "mR_mean": np.asarray(gv.mean(m_r), dtype=float).tolist(),
        "mR_sdev": np.asarray(gv.sdev(m_r), dtype=float).tolist(),
        "zmsbar": [float(value) if np.isfinite(value) else None for value in zmsbar],
        "mR_over_zmsbar_mean": [float(value) if np.isfinite(value) else None for value in m_r_ratio_mean],
        "mR_over_zmsbar_sdev": [float(value) if np.isfinite(value) else None for value in m_r_ratio_sdev],
        "m_over_zR_mean": np.asarray(gv.mean(m_over_zr), dtype=float).tolist(),
        "m_over_zR_sdev": np.asarray(gv.sdev(m_over_zr), dtype=float).tolist(),
    }
    fit_quality = {
        "reference": {
            **prior_diagnostics(prior, priors),
            "chi2": float(fit.chi2),
            "dof": float(fit.dof),
            "chi2_dof": float(fit.chi2 / fit.dof) if fit.dof else float("nan"),
            "Q": float(fit.Q),
            "logGBF": float(fit.logGBF),
        },
        "m0_matching": {
            **prior_diagnostics(m0_prior, priors),
            "chi2": float(m0_fit.chi2),
            "dof": float(m0_fit.dof),
            "chi2_dof": float(m0_fit.chi2 / m0_fit.dof) if m0_fit.dof else float("nan"),
            "Q": float(m0_fit.Q),
            "logGBF": float(m0_fit.logGBF),
        },
    }
    return _FactorFitResult(factor=factor_data, plot_data=plot_data, fit_quality=fit_quality)


def fit_factor(
    reference: EnsembleData | Sequence[EnsembleData],
    *,
    short_distance_max_fm: float,
    k: float,
    lambda_qcd_gev: float,
    d: float,
    n_f: int,
    scale_gev: float,
    zms_kernel: Callable[..., Any],
    kernel_id: str,
    svdcut: float,
    priors: Mapping[str, Any] | None = None,
    short_distance_min_fm: float = 0.0,
    lattice_spacing_range_fm: tuple[float, float] | None = None,
    sample_error_mode: str = "covariance",
) -> EnsembleData:
    """Fit and return the reusable factor while keeping diagnostics internal."""
    return _fit_factor_result(
        reference,
        short_distance_max_fm=short_distance_max_fm,
        k=k,
        lambda_qcd_gev=lambda_qcd_gev,
        d=d,
        n_f=n_f,
        scale_gev=scale_gev,
        zms_kernel=zms_kernel,
        kernel_id=kernel_id,
        svdcut=svdcut,
        priors=priors,
        short_distance_min_fm=short_distance_min_fm,
        lattice_spacing_range_fm=lattice_spacing_range_fm,
        sample_error_mode=sample_error_mode,
    ).factor
