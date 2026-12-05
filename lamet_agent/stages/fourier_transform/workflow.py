"""Deterministic Fourier scan with bounded tail-range recommendations."""

from __future__ import annotations

import math
import json
from typing import Any

import numpy as np

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.parallel import FitNumericalError
from lamet_agent.ui import warning
from lamet_agent.stages.fourier_transform._inspection import run as inspect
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


def run(context: ToolContext, session: LlmSession) -> None:
    """Try the authored ranges, then at most the configured number of revisions."""
    if context.params.get("method", "asymptotic_analysis") == "backus_gilbert":
        data = bind_sample_error_mode(load_data(context.inputs["input"]), context.manifest["metadata"])
        if str(context.manifest["metadata"]["target_observable"]).lower() == "gpd":
            if "gpd" in data.dims and context.params["gpd_component"] != "all":
                data = data.at("gpd", context.params["gpd_component"])
                data.array.attrs["gpd_component"] = context.params["gpd_component"]
            if "flavor" in data.dims and context.params["gpd_flavor"] != "all":
                data = data.at("flavor", context.params["gpd_flavor"])
                data.array.attrs["gpd_flavor"] = context.params["gpd_flavor"]
            data.array.attrs["gpd_ft_semantics"] = "pr_q200_positive_z_backus_gilbert_reference"
        grid = context.params["quasi_y_ls"]
        x = (
            [float(v) for v in np.linspace(float(grid["start"]), float(grid["stop"]), int(grid["num"]))]
            if isinstance(grid, dict)
            else [float(v) for v in grid]
        )
        output, diagnostics = backus_gilbert_transform(
            data,
            x,
            zmax=int(context.params["zmax"]),
            xc=float(context.params.get("xc_bg", 3.0)),
            rho=float(context.params.get("rho", 0.001)),
            input_imag_sign=int(context.params.get("input_imag_sign", 1)),
        )
        diagnostics["phase_convention"] = output.attrs["bg_phase"]
        directory = context.artifact_directory
        output.to_netcdf(directory / "output.nc")
        (directory / "diagnostics").mkdir(exist_ok=True)
        (directory / "diagnostics" / "backus_gilbert.json").write_text(json.dumps(diagnostics, indent=2))
        from lamet_agent.plotting import configure_plot, errorband, save_figure, series_color, start_plot

        sample_error_mode = str(context.manifest["metadata"]["sample_error_mode"])
        plot_values = np.moveaxis(
            np.asarray(output.real.average(sample_error_mode), dtype=object),
            output.dims.index("x"),
            -1,
        )
        plot_dimensions = [dimension for dimension in output.dims if dimension != "x"]
        start_plot()
        for series_index, index in enumerate(np.ndindex(plot_values.shape[:-1])):
            label = ", ".join(
                f"{dimension}={output.coords[dimension][coordinate_index]}"
                for dimension, coordinate_index in zip(plot_dimensions, index)
            )
            errorband(
                output.coords["x"],
                plot_values[index],
                color=series_color(series_index),
                label=label or str(output.name or context.job_id),
            )
        configure_plot(xlabel=r"$x$", ylabel="BG quasi-distribution", legend=True)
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
