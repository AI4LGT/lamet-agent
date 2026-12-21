"""Apply the inspected kernel matrix and publish the matched distribution."""

from __future__ import annotations

import json
from pathlib import Path

import gvar
import numpy as np

from lamet_agent.agent import ToolContext
from lamet_agent.data import EnsembleData
from lamet_agent.stages._reporting import GPD_LABELS, grid_segments, kinematic_series_label
from lamet_agent.plotting import (
    configure_plot,
    errorband,
    errorline,
    hline,
    save_figure,
    series_color,
    start_plot,
)
from lamet_agent.stages.matching.physics import apply_matrix, is_even_about_zero, select_output_component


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
    scheme = context.state.get("kernel_inspection", {}).get("scheme")
    if scheme is None:
        scheme = str(data.attrs["renormalization_scheme"]).strip().lower()
    parameter_values = context.state.get("kernel_parameter_values")
    if parameter_values is None:
        parameter_values = kernel_parameters
        if scheme == "hybrid":
            parameter_values = {"zs_fm": float(data.attrs["zs_fm"]), **parameter_values}
    kernel_arguments.update(parameter_values)
    matrix = kernel(**kernel_arguments)
    matrix = np.asarray(matrix)
    if matrix.shape != (len(x_out), len(x_in)) or not np.all(np.isfinite(matrix)):
        raise ValueError("kernel returned an invalid matching matrix shape or value")
    result = apply_matrix(data, matrix, x_out)
    if not np.isfinite(result.values).all():
        raise ValueError("nonfinite matched samples")
    attrs = dict(result.attrs)
    for legacy_key in ("component", "matching_component", "resummation_part"):
        attrs.pop(legacy_key, None)
    attrs.update(
        {
            "kernel_id": context.params["kernel_id"],
            "order": context.params.get("order", "nlo"),
            "resummation": context.params.get("resummation", ""),
            "mu": float(context.params["mu"]),
            "coord_unit": "dimensionless",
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
                "target_scale_gev": float(context.params["mu"]),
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
    result.array = result.array.assign_coords(resample=data.array.coords["resample"])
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
    write_result_plot(
        data,
        result,
        context.artifact_directory / "plots",
        sample_error_mode=str(context.manifest["metadata"]["sample_error_mode"]),
        job_id=context.job_id,
        x_limits=(
            (float(lc_x_ls["start"]), float(lc_x_ls["stop"]))
            if isinstance(lc_x_ls, dict)
            else (float(min(x_out)), float(max(x_out)))
        ),
    )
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


def write_result_plot(
    quasi: EnsembleData,
    matched: EnsembleData,
    plot_directory: Path,
    *,
    sample_error_mode: str,
    job_id: str,
    x_limits: tuple[float, float],
) -> None:
    """Plot the quasi input and matched result, with a compact legend for multichannel data."""
    plot_min = np.inf
    plot_max = -np.inf
    kinematic_label = kinematic_series_label(
        quasi.attrs,
        spacing_fm=getattr(quasi.ensemble, "a_s", None),
        fallback=job_id,
    )
    is_gpd = str(quasi.attrs.get("target_observable", matched.attrs.get("target_observable", ""))).lower() == "gpd"
    compact_labels = len(quasi.dims) > 1 or is_gpd
    quasi_label = "Quasi" if compact_labels else f"quasi, {kinematic_label}"
    matched_label = "Light-cone" if compact_labels else f"light-cone, {kinematic_label}"
    plot_x_min, plot_x_max = x_limits
    matched_x = list(matched.coords["x"])
    if plot_x_min < 0.0 <= matched_x[-1] and not compact_labels and is_even_about_zero(quasi):
        matched_x = [value for value in matched_x if value >= 0.0]
        matched = matched.at("x", matched_x)
        plot_x_min = 0.0
    quasi_plot_x = [
        value for value in quasi.coords["x"] if plot_x_min - 1e-12 <= float(value) <= plot_x_max + 1e-12
    ]
    base_series = []
    if quasi_plot_x:
        base_series.append((quasi.at("x", quasi_plot_x), quasi_plot_x, quasi_label))
    base_series.append((matched, matched_x, matched_label))
    series = []
    start_plot()
    hline(0.0, color="black")
    for values, x_values, label in base_series:
        selected = select_output_component(values)
        if selected.attrs["output_component"] == "both" and np.iscomplexobj(selected.values):
            series.extend(
                (
                    (selected.real, x_values, f"{label}, Re"),
                    (selected.imag, x_values, f"{label}, Im"),
                )
            )
        else:
            series.append((selected, x_values, label))
    plot_series_index = 0
    for values, x_values, label in series:
        average = values.average(sample_error_mode)
        x_axis = values.dims.index("x")
        average = np.moveaxis(np.asarray(average, dtype=object), x_axis, -1)
        if average.ndim == 1:
            components = [((), average)]
        else:
            components = [(index, average[index]) for index in np.ndindex(average.shape[:-1])]
        non_x_dims = [dim for dim in values.dims if dim != "x"]
        for index, component in components:
            labels = []
            for dim, i in zip(non_x_dims, index):
                value = values.coords[dim][i]
                labels.append(GPD_LABELS.get(value, f"gpd={value}") if dim == "gpd" else f"{dim}={value}")
            suffix = ", ".join(labels)
            component_label = f"{label}, {suffix}" if suffix else label
            color = series_color(plot_series_index)
            plot_series_index += 1
            center = np.asarray(gvar.mean(component), dtype=float)
            error = np.asarray(gvar.sdev(component), dtype=float)
            plot_min = min(plot_min, float(np.min(center - error)))
            plot_max = max(plot_max, float(np.max(center + error)))
            for segment_index, indices in enumerate(grid_segments(x_values)):
                draw = errorline if len(indices) == 1 else errorband
                draw(
                    np.asarray(x_values)[indices],
                    component[indices],
                    color=color,
                    label=component_label if segment_index == 0 else None,
                )
    if plot_x_min == plot_x_max:
        plot_x_min -= 0.01
        plot_x_max += 0.01
    configure_plot(
        xlabel=r"$x$",
        ylabel="GPD distribution" if is_gpd else "distribution",
        xlim=(plot_x_min, plot_x_max),
        ylim=(plot_min - 0.2, plot_max + 1.0),
        legend=True,
        legend_below=compact_labels,
        title=kinematic_label if compact_labels else None,
    )
    save_figure(plot_directory / "result.pdf", plot_directory / "result.svg")
