"""Load the selected kernel and inspect its explicit callable contract."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from typing import Any

from lamet_agent.agent import ToolContext
from lamet_agent.kernels import load_kernel, load_kernel_document, matching_kernel_id
from lamet_agent.stages.matching.contract import _kernel_parameter_issues
from lamet_agent.stages.matching.physics import inspect_callable, load_data, select_output_component


def _context_kernel_parameters(data: Any, kernel_id: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Bind skewness from upstream data while preserving valid explicit input."""
    resolved = dict(parameters)
    target = str(data.attrs.get("target_observable", "")).lower()
    xi = data.attrs.get("xi")
    has_xi = isinstance(xi, (int, float)) and not isinstance(xi, bool) and math.isfinite(float(xi))
    if kernel_id == "quark_gpd_gi_gt_ri_mom_nlo":
        if resolved.pop("skewness", 0.0) != 0.0 or not has_xi or xi != 0:
            raise ValueError("RI/MOM pslash matching requires xi=0")
        if data.attrs.get("ri_mom_projector") != "pslash":
            raise ValueError("RI/MOM matching requires ri_mom_projector=pslash on the quasi input")
        for key in ("mu_r_lattice", "pz_r_lattice"):
            value = data.attrs.get(key)
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"RI/MOM quasi input needs a finite positive {key}")
            if key in resolved and not math.isclose(resolved[key], value, rel_tol=1e-10):
                raise ValueError(f"{key} conflicts with the RI/MOM subtraction point of the quasi input")
            resolved[key] = float(value)
    elif kernel_id.startswith("quark_gpd_"):
        explicit = resolved.get("skewness")
        if has_xi:
            if explicit is not None and (
                not isinstance(explicit, (int, float))
                or isinstance(explicit, bool)
                or not math.isfinite(float(explicit))
            ):
                raise ValueError("kernel_parameters.skewness must be a finite number")
            if explicit is not None:
                if not math.isclose(float(explicit), float(xi), rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError("kernel_parameters.skewness conflicts with the upstream xi attr")
            resolved["skewness"] = float(xi)
        elif explicit is None:
            raise ValueError("GPD matching requires a finite xi attr or explicit kernel_parameters.skewness")
        elif not isinstance(explicit, (int, float)) or isinstance(explicit, bool) or not math.isfinite(float(explicit)):
            raise ValueError("kernel_parameters.skewness must be a finite number")
    elif (
        target == "gpd"
        and kernel_id.startswith("quark_pdf_")
        and has_xi
        and math.isclose(float(xi), 0.0, rel_tol=0.0, abs_tol=1e-14)
    ):
        explicit = resolved.get("skewness")
        if explicit is not None:
            if (
                not isinstance(explicit, (int, float))
                or isinstance(explicit, bool)
                or not math.isfinite(float(explicit))
            ):
                raise ValueError("kernel_parameters.skewness must be a finite number")
            if not math.isclose(float(explicit), float(xi), rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("kernel_parameters.skewness conflicts with the upstream xi attr")
        for name in ("skewness", "epsilon2", "hierarchy_ratio"):
            resolved.pop(name, None)
    return resolved


def _one(value):
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError("matching accepts one quasi source")
        return value[0]
    return value


def run(context: ToolContext) -> dict[str, object]:
    """Load one kernel module and store its input/output grid summary."""
    data = load_data(_one(context.inputs["quasi"]))
    source_component = str(data.attrs.get("source_component", "")).strip().lower()
    if source_component not in {"re", "im", "both"}:
        raise ValueError("quasi input requires source_component='re', 'im', or 'both'")
    data = select_output_component(data)
    momentum = data.attrs.get("momentum_gev")
    if (
        not isinstance(momentum, (int, float))
        or isinstance(momentum, bool)
        or not math.isfinite(float(momentum))
        or not float(momentum) > 0
    ):
        raise ValueError("quasi input requires a finite positive momentum_gev")
    if "x" not in data.dims or len(data.coords["x"]) < 1:
        raise ValueError("quasi input requires a nonempty x coordinate")
    expected_scheme = context.params.get("expected_input_scheme")
    actual_scheme = str(data.attrs.get("renormalization_scheme", "")).strip().lower()
    if expected_scheme is not None and actual_scheme != expected_scheme:
        raise ValueError(f"expected {expected_scheme} quasi input; got {actual_scheme or 'missing scheme'}")
    root = context.state.get("kernel_root")
    kernel_id = matching_kernel_id(
        data.attrs,
        order=str(context.params.get("order", "nlo")),
        resummation=str(context.params.get("resummation", "")),
    )
    if str(data.attrs.get("target_observable", "")).strip().lower() == "gpd" and (
        kernel_id == "quark_gpd_gi_gt_ri_mom_nlo" or kernel_id.startswith("quark_pdf_gi_gt_hybrid_")
    ):
        flavor_channel = list(data.coords["flavor"]) if "flavor" in data.dims else []
        nonsinglet_channel = flavor_channel == ["u-d"] or (
            not flavor_channel and data.attrs.get("gpd_flavor") == "u-d"
        )
        valence_projection = (
            not flavor_channel
            and data.attrs.get("sector") == "valence"
            and data.attrs.get("gpd_projection_mode") == "post_ft_signed_y"
        )
        if not nonsinglet_channel and not valence_projection:
            raise ValueError(
                "zero-skew GI gamma-t GPD scalar matching requires an upstream valence projection or flavor='u-d'"
            )
    context.params["kernel_id"] = kernel_id
    scheme = str(data.attrs["renormalization_scheme"]).strip().lower()
    kernel = load_kernel(kernel_id, root=root)
    kernel_signature = inspect.signature(kernel)
    kernel_parameters = kernel_signature.parameters
    parameter_values = dict(context.params["kernel_parameters"])
    if "zs_fm" in parameter_values:
        raise ValueError("kernel_parameters.zs_fm is supplied by upstream renormalization attrs")
    parameter_values = _context_kernel_parameters(data, kernel_id, parameter_values)
    if parameter_values != context.params["kernel_parameters"]:
        context.params["kernel_parameters"] = parameter_values
    kernel_uses_zs = "zs_fm" in kernel_parameters
    scheme_uses_zs = scheme == "hybrid"
    if kernel_uses_zs != scheme_uses_zs:
        expected = "include" if scheme_uses_zs else "omit"
        raise ValueError(f"kernel '{kernel_id}' must {expected} zs_fm for scheme {scheme!r}")
    if scheme_uses_zs:
        switch = data.attrs.get("zs_fm")
        if (
            not isinstance(switch, (int, float))
            or isinstance(switch, bool)
            or not math.isfinite(float(switch))
            or switch <= 0
        ):
            raise ValueError("hybrid quasi input requires a finite positive zs_fm attr")
        parameter_values["zs_fm"] = float(switch)
    if "lattice_spacing_fm" in kernel_parameters:
        parameter_values["lattice_spacing_fm"] = float(data.ensemble.a_s)
    issues = _kernel_parameter_issues(kernel, parameter_values)
    if issues:
        raise ValueError("; ".join(f"{issue.path}: {issue.message}" for issue in issues))
    parameter_names, required = inspect_callable(kernel, parameter_values=parameter_values)
    document = load_kernel_document(kernel_id, root=root)
    context.state["kernel"] = kernel
    context.state["quasi"] = data
    context.state["kernel_inspection"] = {
        "kernel_id": kernel_id,
        "scheme": scheme,
        "parameters": parameter_names,
        "required": required,
        "x_count": len(data.coords.get("x", [])),
        "dims": data.dims,
        "momentum_gev": float(momentum),
        "source_component": source_component,
        "output_component": data.attrs["output_component"],
        "document": document,
    }
    return {
        "summary": f"loaded kernel {kernel_id}",
        "metrics": {key: value for key, value in context.state["kernel_inspection"].items() if key != "document"},
        "state_keys": ["kernel", "quasi", "kernel_inspection"],
        "artifacts": [],
    }
