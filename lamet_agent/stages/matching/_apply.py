"""Apply the inspected kernel matrix and publish the matched distribution."""

from __future__ import annotations

import json

import gvar
import numpy as np

from lamet_agent.agent import ToolContext
from lamet_agent.data import EnsembleData
from lamet_agent.stages._reporting import grid_segments, kinematic_series_label
from lamet_agent.plotting import (
    configure_plot,
    errorband,
    hline,
    save_figure,
    series_color,
    start_plot,
)
from lamet_agent.stages.matching.physics import apply_matrix, is_even_about_zero, select_output_component


def _one(value):
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError("matching accepts one quasi source")
        return value[0]
    return value


def _nonnegative_x(values: EnsembleData, x_values: list[float]) -> tuple[EnsembleData, list[float]]:
    selected = [value for value in x_values if float(value) >= -1e-12]
    if not selected:
        raise RuntimeError("matching plot has no nonnegative x coordinates")
    return values.at("x", selected), selected


def run(context: ToolContext) -> dict[str, object]:
    """Build one matching matrix, apply it sample-wise, and finish."""
    kernel = context.state.get("kernel")
    data = context.state.get("quasi")
    if kernel is None or data is None:
        raise RuntimeError("inspect_kernel must run before apply_matching")
    x_in = list(data.coords["x"])
    lc_x_ls = context.params["lc_x_ls"]
    x_out = (
        list(lc_x_ls)
        if isinstance(lc_x_ls, list)
        else [value for value in x_in if float(lc_x_ls["start"]) <= float(value) <= float(lc_x_ls["stop"])]
    )
    if isinstance(lc_x_ls, dict):
        if not x_out:
            raise ValueError("lc_x_ls selects no quasi-grid points")
    momentum = data.attrs.get("momentum_gev")
    if not isinstance(momentum, (int, float)) or isinstance(momentum, bool):
        raise ValueError("quasi input requires momentum_gev")
    kernel_parameters = dict(context.params["kernel_parameters"])
    kernel_arguments = {
        "x_out": np.asarray(x_out, dtype=float),
        "x_in": np.asarray(x_in, dtype=float),
        "momentum_gev": float(momentum),
        "scale_gev": float(context.params["mu"]),
    }
    scheme = str(data.attrs["renormalization_scheme"]).strip().lower()
    if scheme == "hybrid":
        kernel_arguments["zs_fm"] = float(data.attrs["zs_fm"])
    kernel_arguments.update(kernel_parameters)
    if "lattice_spacing_fm" in context.state.get("kernel_inspection", {}).get("parameters", []):
        kernel_arguments["lattice_spacing_fm"] = float(data.ensemble.a_s)
    matrix = kernel(**kernel_arguments)
    matrix = np.asarray(matrix)
    if matrix.shape != (len(x_out), len(x_in)) or not np.all(np.isfinite(matrix)):
        raise ValueError("kernel returned an invalid matching matrix shape or value")
    result = apply_matrix(data, matrix, x_out)
    attrs = dict(result.attrs)
    for legacy_key in ("component", "matching_component", "resummation_part"):
        attrs.pop(legacy_key, None)
    attrs.update(
        {
            "kernel_id": context.params["kernel_id"],
            "order": context.params.get("order", "nlo"),
            "resummation": context.params.get("resummation", ""),
            "mu": float(context.params["mu"]),
            "kernel_parameters": json.dumps(context.params["kernel_parameters"], sort_keys=True),
            "units": json.dumps(
                {
                    **{
                        key: value
                        for key, value in json.loads(attrs.get("units", "{}")).items()
                        if key in {"values", *result.dims}
                    },
                    "values": "dimensionless",
                    "x": "dimensionless",
                }
            ),
        }
    )
    if scheme == "ri_mom":
        attrs.update(
            {
                "input_renormalization_scheme": "ri_mom",
                "output_renormalization_scheme": "msbar",
                "renormalization_scheme": "msbar",
                "ri_mom_projector": "pslash",
                "ri_mom_xi": 0.0,
                "lattice_spacing_fm": float(kernel_arguments["lattice_spacing_fm"]),
            }
        )
    result = EnsembleData(
        result.ensemble,
        result.resample,
        [sample for sample in result.values],
        result.dims,
        result.coords,
        attrs=attrs,
        name=result.name,
    )
    context.state["matching_result"] = {"data": result, "matrix": matrix, "x_in": x_in, "x_out": x_out}
    result.to_netcdf(context.artifact_directory / "output.nc")
    diagnostics = {
        "kernel_id": context.params["kernel_id"],
        "order": context.params.get("order", "nlo"),
        "resummation": context.params.get("resummation", ""),
        "source_component": data.attrs["source_component"],
        "output_component": data.attrs["output_component"],
        "matrix_shape": list(matrix.shape),
        "x_in_count": len(x_in),
        "x_out_count": len(x_out),
        "kernel_parameters": kernel_parameters,
    }
    (context.artifact_directory / "diagnostics").mkdir(exist_ok=True)
    (context.artifact_directory / "diagnostics" / "matching.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    plot_min = np.inf
    plot_max = -np.inf
    plotted_x: list[float] = []
    sample_error_mode = str(context.manifest["metadata"]["sample_error_mode"])
    kinematic_label = kinematic_series_label(
        data.attrs,
        spacing_fm=getattr(data.ensemble, "a_s", None),
        fallback=context.job_id,
    )
    quasi_label = f"quasi, {kinematic_label}"
    base_series = (
        (data, x_in, quasi_label),
        (result, x_out, f"light-cone, {kinematic_label}"),
    )
    if len(data.dims) == 1 and is_even_about_zero(data):
        base_series = tuple((*_nonnegative_x(values, list(x_values)), label) for values, x_values, label in base_series)
    series = []
    start_plot()
    hline(0.0, color="black")
    for base_index, (values, x_values, label) in enumerate(base_series):
        selected = select_output_component(values)
        if selected.attrs["output_component"] == "both" and np.iscomplexobj(selected.values):
            series.extend(
                (
                    (selected.real, x_values, f"{label}, Re", series_color(2 * base_index)),
                    (selected.imag, x_values, f"{label}, Im", series_color(2 * base_index + 1)),
                )
            )
        else:
            series.append((selected, x_values, label, series_color(base_index)))
    plot_series_index = 0
    for values, x_values, label, _ in series:
        average = values.average(sample_error_mode)
        plotted_x.extend(float(value) for value in np.asarray(x_values, dtype=float))
        x_axis = values.dims.index("x")
        average = np.moveaxis(np.asarray(average, dtype=object), x_axis, -1)
        if average.ndim == 1:
            components = [((), average)]
        else:
            components = [(index, average[index]) for index in np.ndindex(average.shape[:-1])]
        non_x_dims = [dim for dim in values.dims if dim != "x"]
        for index, component in components:
            suffix = ", ".join(
                f"{dim}={values.coords[dim][coordinate_index]}" for dim, coordinate_index in zip(non_x_dims, index)
            )
            component_label = f"{label}, {suffix}" if suffix else label
            color = series_color(plot_series_index)
            plot_series_index += 1
            center = np.asarray(gvar.mean(component), dtype=float)
            error = np.asarray(gvar.sdev(component), dtype=float)
            plot_min = min(plot_min, float(np.min(center - error)))
            plot_max = max(plot_max, float(np.max(center + error)))
            for segment_index, indices in enumerate(grid_segments(x_values)):
                errorband(
                    np.asarray(x_values)[indices],
                    component[indices],
                    color=color,
                    label=component_label if segment_index == 0 else None,
                )
    configure_plot(
        xlabel=r"$x$",
        ylabel="distribution",
        xlim=(float(np.min(plotted_x)) - 0.01, float(np.max(plotted_x)) + 0.01),
        ylim=(plot_min - 0.2, plot_max + 1.0),
        legend=True,
    )
    plot_pdf = context.artifact_directory / "plots" / "result.pdf"
    plot_svg = context.artifact_directory / "plots" / "result.svg"
    save_figure(plot_pdf, plot_svg)
    summary = {
        "stage_id": context.stage_id,
        "job_id": context.job_id,
        "result": "matched_distribution",
        "decisions": {
            "kernel_id": context.params["kernel_id"],
            "scheme": scheme,
            "order": context.params.get("order", "nlo"),
            "resummation": context.params.get("resummation", ""),
            "mu": context.params["mu"],
        },
        "diagnostics": diagnostics,
        "artifacts": ["output.nc", "diagnostics/matching.json", "plots/result.pdf", "plots/result.svg"],
    }
    context.finish(result, summary)
    return {
        "summary": "published matched distribution",
        "metrics": diagnostics,
        "state_keys": [],
        "artifacts": summary["artifacts"],
    }
