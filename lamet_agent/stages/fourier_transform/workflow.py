"""Deterministic Fourier scan with bounded tail-range recommendations."""

from __future__ import annotations

import math
import json
from dataclasses import replace
from typing import Any

import numpy as np

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.data import EnsembleData
from lamet_agent.parallel import FitNumericalError
from lamet_agent.ui import warning
from lamet_agent.stages._kinematics import _longitudinal_skewness
from lamet_agent.stages._reporting import kinematic_series_label
from lamet_agent.stages.fourier_transform._inspection import (
    _momentum_vector,
    _rephase_measured_gpd,
    run as inspect,
)
from lamet_agent.stages.fourier_transform._scan import attempt, publish
from lamet_agent.stages.fourier_transform.ask import revise
from lamet_agent.stages.fourier_transform.physics import backus_gilbert_transform, bind_sample_error_mode, load_data


def _attempts(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    records = {}
    fields = (
        "z_min_fm",
        "z_max_fm",
        "order",
        "prior_width",
        "model_id",
        "smoothing_method",
        "smoothing_width_fm",
    )
    quality = (
        "Q",
        "chi2",
        "dof",
        "chi2_dof",
        "logGBF",
        "fit_success",
        "error",
        "n_observations",
        "n_parameters",
        "data_dof",
        "sample_error_mode",
        "mass_gap_prior_gev",
        "mass_gap_lower_bound_gev",
    )
    candidates = [*result.get("range_candidates", []), *result.get("model_candidates", [])]
    for index, candidate in enumerate(candidates, start=1):
        label = str(candidate.get("label", candidate.get("model_id", f"fourier_{index:03d}")))
        key = label if label not in records else f"{label}_{index:03d}"
        records[key] = {
            "parameters": {name: candidate[name] for name in fields if name in candidate},
            **{name: candidate[name] for name in quality if name in candidate},
        }
    return records


def _selected_quality(result: dict[str, Any]) -> float | None:
    candidate = result.get("selected_candidate")
    if not isinstance(candidate, dict) or candidate.get("error") is not None or candidate.get("Q") is None:
        return None
    try:
        quality = float(candidate["Q"])
    except (TypeError, ValueError):
        return None
    return quality if math.isfinite(quality) else None


def _run_gpd_tail_channels(context: ToolContext, source: EnsembleData) -> None:
    channel_dims = [dim for dim in source.dims if dim != "z"]
    channel_shape = tuple(len(source.coords[dim]) for dim in channel_dims)
    outputs = []
    summaries = []
    candidate_rows = []
    range_rows = []
    artifacts = ["output.nc", "diagnostics/channels.json", "diagnostics/candidates.json", "diagnostics/ranges.json"]
    for channel_index, indexes in enumerate(np.ndindex(channel_shape)):
        series = source
        coordinates = {dim: source.coords[dim][index] for dim, index in zip(channel_dims, indexes)}
        for dim, coord in coordinates.items():
            series = series.at(dim, coord)
        if "gpd" in coordinates:
            series.array.attrs["gpd_component"] = coordinates["gpd"]
        if "flavor" in coordinates:
            series.array.attrs["gpd_flavor"] = coordinates["flavor"]
        relative = f"channels/channel_{channel_index:02d}"
        directory = context.artifact_directory / relative
        directory.mkdir(parents=True, exist_ok=False)
        label = ", ".join(f"{dim}={coord}" for dim, coord in coordinates.items())
        child = replace(
            context,
            artifact_directory=directory,
            state={**context.state, "fourier_input": series, "fourier_channel_label": label},
        )
        publish(child, attempt(child))
        outputs.append(child.output)
        summaries.append({"coordinates": coordinates, **child.summary})
        artifacts.extend(f"{relative}/{path}" for path in child.summary["artifacts"])
        child_diagnostics = directory / "diagnostics"
        for row in json.loads((child_diagnostics / "candidates.json").read_text(encoding="utf-8")):
            candidate_rows.append({**row, "label": f"{label}: {row['label']}"})
        for row in json.loads((child_diagnostics / "ranges.json").read_text(encoding="utf-8")):
            range_rows.append({**row, "model_id": f"{label}: {row['model_id']}"})

    first = outputs[0]
    x = first.coords["x"]
    if any(item.coords["x"] != x for item in outputs):
        raise ValueError("GPD tail channels must publish the same x grid")
    values = np.stack([item.values for item in outputs], axis=1).reshape(source.n_sample, *channel_shape, len(x))
    attrs = dict(first.attrs)
    if any(item.attrs.get("selected_range") != attrs.get("selected_range") for item in outputs):
        attrs.pop("selected_range", None)
    output = EnsembleData(
        first.ensemble, first.resample, list(values), [*channel_dims, "x"],
        {**{dim: source.coords[dim] for dim in channel_dims}, "x": x}, attrs=attrs, name=first.name,
    )
    output.array = output.array.assign_coords(resample=source.array.coords["resample"])
    output.to_netcdf(context.artifact_directory / "output.nc")
    diagnostics = context.artifact_directory / "diagnostics"
    diagnostics.mkdir(exist_ok=True)
    for name, rows in (("channels", summaries), ("candidates", candidate_rows), ("ranges", range_rows)):
        (diagnostics / f"{name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    selected = [row for row in candidate_rows if row["selected"]]
    context.finish(output, {
        "stage_id": context.stage_id, "job_id": context.job_id, "result": "quasi_distribution",
        "decisions": {"method": "asymptotic_analysis", "momentum_gev": output.attrs["momentum_gev"]},
        "diagnostics": {
            "channel_count": len(outputs), "x_count": len(x), "sample_count": output.n_sample,
            "selected_Q": min(item["diagnostics"]["selected_Q"] for item in summaries),
            "selected_fit_model_labels": [row["label"] for row in selected],
            "range_candidate_count": len(range_rows), "model_candidate_count": len(candidate_rows),
        },
        "artifacts": artifacts,
    })


def run(context: ToolContext, session: LlmSession) -> None:
    """Try the authored ranges, then at most the configured number of revisions."""
    if context.params.get("method", "asymptotic_analysis") == "backus_gilbert":
        data = bind_sample_error_mode(load_data(context.inputs["input"]), context.manifest["metadata"])
        if str(context.manifest["metadata"]["target_observable"]).lower() == "gpd":
            source_momentum = _momentum_vector(data, "source_momentum")
            sink_momentum = _momentum_vector(data, "sink_momentum")
            initial_pz = float(source_momentum[2] * data.ensemble.k_s)
            final_pz = float(sink_momentum[2] * data.ensemble.k_s)
            if initial_pz == final_pz:
                # Q200 records the longitudinal boost using the original analysis units.
                initial_pz = final_pz = float(data.attrs.get("Pz_gev", initial_pz))
            average_pz = 0.5 * (initial_pz + final_pz)
            data.array.attrs.update(
                {
                    "momentum_gev": average_pz,
                    "Pz_gev": average_pz,
                    "initial_momentum_gev": initial_pz,
                    "final_momentum_gev": final_pz,
                    "delta_momentum_gev": final_pz - initial_pz,
                    "xi": _longitudinal_skewness(initial_pz, final_pz),
                }
            )
            source_phase = str(data.attrs.get("phase_transfer_gpd", "barpsi_at_0"))
            target_phase = str(context.params.get("phase_transfer_gpd", source_phase))
            if target_phase != source_phase:
                data = _rephase_measured_gpd(
                    data,
                    target_phase=target_phase,
                    delta_momentum_gev=final_pz - initial_pz,
                )
            if "gpd" in data.dims and context.params["gpd_component"] != "all":
                data = data.at("gpd", context.params["gpd_component"])
                data.array.attrs["gpd_component"] = context.params["gpd_component"]
            if "flavor" in data.dims and context.params["gpd_flavor"] != "all":
                data = data.at("flavor", context.params["gpd_flavor"])
                data.array.attrs["gpd_flavor"] = context.params["gpd_flavor"]
            data.array.attrs["gpd_ft_semantics"] = "positive_z_backus_gilbert"
            data.array.attrs["phase_transfer_gpd"] = target_phase
        grid = context.params["quasi_y_ls"]
        x = (
            [float(v) for v in np.linspace(float(grid["start"]), float(grid["stop"]), int(grid["num"]))]
            if isinstance(grid, dict)
            else [float(v) for v in grid]
        )
        if data.attrs.get("renormalization_scheme") == "ri_mom":
            steps = np.diff(x)
            if (len(x) < 2 or np.any(np.abs(x) < 1e-12)
                    or not np.allclose(steps, steps[0], rtol=1e-6, atol=0.0)):
                raise ValueError("RI/MOM BG requires a uniform quasi_y_ls grid without x=0")
        output, diagnostics = backus_gilbert_transform(
            data,
            x,
            zmax=int(context.params["zmax"]),
            xc=float(context.params.get("xc_bg", 3.0)),
            rho=float(context.params.get("rho", 0.001)),
            input_imag_sign=int(context.params.get("input_imag_sign", 1)),
        )
        diagnostics["phase_convention"] = output.attrs["bg_phase"]
        if str(context.manifest["metadata"]["target_observable"]).lower() == "gpd":
            diagnostics["phase_transfer_gpd"] = str(output.attrs.get("phase_transfer_gpd", "barpsi_at_0"))
        directory = context.artifact_directory
        output.to_netcdf(directory / "output.nc")
        (directory / "diagnostics").mkdir(exist_ok=True)
        (directory / "diagnostics" / "backus_gilbert.json").write_text(json.dumps(diagnostics, indent=2))
        from lamet_agent.plotting import configure_plot, errorband, save_figure, series_color, start_plot

        sample_error_mode = str(context.manifest["metadata"]["sample_error_mode"])
        plot_values = np.moveaxis(
            np.asarray(output.average(sample_error_mode), dtype=object),
            output.dims.index("x"),
            -1,
        )
        plot_dimensions = [dimension for dimension in output.dims if dimension != "x"]
        is_gpd = str(output.attrs.get("target_observable", "")).lower() == "gpd"
        kinematic_label = kinematic_series_label(
            output.attrs,
            spacing_fm=getattr(output.ensemble, "a_s", None),
            fallback=context.job_id,
        )
        source_label = {
            "re": r"from $\mathrm{Re}\,h$",
            "im": r"from $\mathrm{Im}\,h$",
            "both": r"from $\mathrm{Re}\,h$ and $\mathrm{Im}\,h$",
        }.get(str(output.attrs.get("source_component", "both")), "from matrix element")
        start_plot()
        for series_index, index in enumerate(np.ndindex(plot_values.shape[:-1])):
            channel_label = ", ".join(
                f"{dimension}={output.coords[dimension][coordinate_index]}"
                for dimension, coordinate_index in zip(plot_dimensions, index)
            )
            label = ", ".join(
                value for value in (
                    "BG", source_label, channel_label,
                    kinematic_label if not (is_gpd and plot_dimensions) else "",
                )
                if value
            )
            errorband(
                output.coords["x"],
                plot_values[index],
                color=series_color(series_index),
                label=label,
            )
        configure_plot(
            xlabel=r"$x$",
            ylabel=(
                "quasi-GPD" if is_gpd else r"$\widetilde q_{\mathrm{BG}}(x)$"
            ),
            legend=True,
            legend_below=bool(plot_dimensions),
            title=kinematic_label if plot_dimensions else None,
        )
        save_figure(directory / "plots" / "output_xdep.pdf")
        context.finish(
            output,
            {
                "stage_id": context.stage_id,
                "job_id": context.job_id,
                "result": "quasi_distribution",
                "decisions": {
                    "method": "backus_gilbert",
                    "momentum_gev": output.attrs["momentum_gev"],
                    "zmax_lattice": output.attrs["bg_zmax_lattice"],
                    "zmax_effective_lattice": output.attrs["bg_zmax_effective_lattice"],
                    "bg_xc": output.attrs["bg_xc"],
                    "bg_rho": output.attrs["bg_rho"],
                },
                "diagnostics": diagnostics,
                "artifacts": ["output.nc", "diagnostics/backus_gilbert.json", "plots/output_xdep.pdf"],
            },
        )
        return
    if context.params.get("strategy") == "tmd":
        from ._tmd import run as run_tmd

        run_tmd(context)
        return
    inspect(context)
    source = context.state.get("fourier_input")
    if (isinstance(source, EnsembleData) and source.dims != ["z"]
            and str(context.manifest["metadata"].get("target_observable", "")).lower() == "gpd"):
        _run_gpd_tail_channels(context, source)
        return
    q_min = float(context.params["scheme_scan"]["q_min"])
    revision_limit = max(session.max_recommendation_calls - 1, 0)
    revision_count = 0
    history = []
    best_result: dict[str, Any] | None = None
    best_quality: float | None = None
    best_parameters: tuple[list[Any], list[Any]] | None = None
    while True:
        try:
            result = attempt(context)
            attempts = _attempts(result)
        except (FitNumericalError, ValueError) as exc:
            result = None
            attempts = {
                f"attempt_{len(history) + 1:02d}": {
                    "parameters": {
                        "zmin_fm": list(context.params["zmin_fm"]),
                        "zmax_fm": list(context.params["zmax_fm"]),
                    },
                    "numerical_failure": True,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            }
        history.append(attempts)
        quality = None
        if result is not None:
            quality = _selected_quality(result)
            if quality is not None and (best_quality is None or quality > best_quality):
                best_result = result
                best_quality = quality
                best_parameters = (list(context.params["zmin_fm"]), list(context.params["zmax_fm"]))
        if result is not None and quality is not None and quality >= q_min:
            context.state["fourier_parameter_attempts"] = history
            context.state["fallback_no_q_passing"] = False
            publish(context, result)
            return
        if revision_count >= revision_limit:
            context.state["fourier_parameter_attempts"] = history
            if best_result is None:
                raise FitNumericalError(
                    "no Fourier scan produced a publishable numerical result after the allowed attempts"
                )
            if best_parameters is None:
                raise RuntimeError("a retained Fourier result must include its effective range parameters")
            context.params["zmin_fm"], context.params["zmax_fm"] = best_parameters
            context.state["fallback_no_q_passing"] = True
            warning(
                "all Fourier candidates remain below "
                f"q_min={q_min} after the allowed attempts; continuing with the best available scan."
            )
            publish(context, best_result)
            return
        suggestion = revise(context, session, attempts)
        revision_count += 1
        context.params["zmin_fm"] = list(suggestion["zmin_fm"])
        context.params["zmax_fm"] = list(suggestion["zmax_fm"])
        inspect(context)


__all__ = ["run"]
