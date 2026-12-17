"""Run the complete native LA/NLA Fourier candidate scan."""

from __future__ import annotations

import json
import math

import numpy as np

from lamet_agent.agent import ToolContext
from lamet_agent.data import EnsembleData
from lamet_agent.kernels.implementation import HBAR_C_GEV_FM
from lamet_agent.parallel import FitNumericalError
from lamet_agent.plotting import (
    configure_plot,
    errorband,
    save_figure,
    series_color,
    start_plot,
    vline,
)
from lamet_agent.stages._reporting import kinematic_series_label
from lamet_agent.stages.fourier_transform.physics import scan_fourier_transform
from lamet_agent.stages.fourier_transform._inspection import effective_zmin_fm


def attempt(context: ToolContext) -> dict[str, object]:
    """Evaluate the complete effective range × scheme scan without publishing."""
    if "tail_inspection" not in context.state:
        raise RuntimeError("inspect_long_distance must run before run_fourier_scan")
    scheme_scan = context.params["scheme_scan"]
    conventions = context.state.get("fourier_conventions")
    if not isinstance(conventions, dict):
        raise RuntimeError("inspect_long_distance did not derive Fourier conventions")
    scan = {
        "orders": scheme_scan["order"],
        "sector": scheme_scan["sector"],
        "lambda0_gev": scheme_scan["Lambda0_gev"],
        "prior_widths": scheme_scan["posterior_prior_error_scale"],
        "model_average": scheme_scan["model_average"],
        "max_schemes": scheme_scan["max_schemes"],
        "source_component": conventions["source_component"],
        "output_scale": conventions["output_scale"],
        "q_min": scheme_scan["q_min"],
    }
    source = context.state.get("fourier_input")
    if not isinstance(source, EnsembleData):
        raise RuntimeError("inspect_long_distance did not retain an EnsembleData input")
    grid = context.params["quasi_y_ls"]
    if isinstance(grid, dict):
        grid = np.linspace(float(grid["start"]), float(grid["stop"]), int(grid["num"])).tolist()
    target = str(context.manifest["metadata"]["target_observable"]).lower()
    is_da = target == "da"
    is_gpd = target == "gpd"
    da = context.params if is_da else None
    if target == "tmdwf":
        if context.params.get("tmdwf_profile") != "pion_da_components":
            raise ValueError("TMDWF requires an explicit native tail profile")
        # Each prepared input is a real even midpoint amplitude rotated to the
        # endpoint convention. The native DA equations apply to that projection.
        da = {"phase_transfer_da": False, "psi1_flavor_class": "light", "psi2_flavor_class": "light"}
    requested_grid = list(grid)
    result = scan_fourier_transform(
        source,
        grid,
        transform=conventions["transform"],
        tail={
            "models": conventions["tail_models"],
            "z_min_fm": effective_zmin_fm(context, context.state["tail_inspection"]["z_grid_step_fm"]),
            "z_max_fm": context.params["zmax_fm"],
            "extent_fm": context.params["zmax_ext_fm"],
            "smoothing_method": context.params["smooth"],
        },
        scan=scan,
        priors=context.params.get("priors"),
        observable="DA" if target == "tmdwf" else target.upper(),
        phase_transfer_da=da["phase_transfer_da"] if da is not None else False,
        psi1_flavor_class=da["psi1_flavor_class"] if da is not None else "heavy",
        psi2_flavor_class=da["psi2_flavor_class"] if da is not None else "heavy",
        gpd_projection_grid=requested_grid if is_gpd else None,
        gpd_polarization=str(source.attrs.get("polarization", "unpolarized")) if is_gpd else None,
        workers=context.workers,
        show_progress=bool(context.state.get("show_job_progress", False)),
        _parallel=context._parallel,
    )
    return result


def publish(context: ToolContext, result: dict[str, object]) -> dict[str, object]:
    """Publish one already accepted deterministic scan result."""
    selected_candidate = result.get("selected_candidate")
    if not isinstance(selected_candidate, dict):
        raise FitNumericalError("Fourier scan did not select a model candidate")
    if selected_candidate.get("error") is not None:
        raise FitNumericalError("selected Fourier model candidate is not numerically valid")
    try:
        selected_q = float(selected_candidate["Q"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FitNumericalError("selected Fourier model candidate has no usable Q") from exc
    if not math.isfinite(selected_q):
        raise FitNumericalError("selected Fourier model candidate has no usable Q")
    conventions = context.state["fourier_conventions"]
    source = context.state["fourier_input"]
    scan = {"source_component": conventions["source_component"]}
    scanned = result["data"]
    output_attrs = dict(scanned.attrs)
    output_attrs.update(
        {
            "target_observable": context.manifest["metadata"]["target_observable"],
            "parton": conventions["parton"],
            "gfix": conventions["gfix"],
        }
    )
    output = EnsembleData(
        scanned.ensemble,
        scanned.resample,
        [np.asarray(sample) for sample in scanned.values],
        scanned.dims,
        scanned.coords,
        attrs=output_attrs,
        name="quasi_distribution",
    )
    real_projection = context.inputs.get("real_projection")
    if real_projection is not None and (
        context.manifest["metadata"]["target_observable"] != "tmdwf" or context.params.get("tmdwf_projection") != "imag"
    ):
        raise ValueError("real_projection requires the paired TMDWF imaginary Fourier job")
    component_file = "projection_imag.nc" if real_projection is not None else "output.nc"
    output.to_netcdf(context.artifact_directory / component_file)
    selected_range = result["selected_range"]
    selected_range_label = f"zmin_{selected_range['z_min_fm']:g}_zmax_{selected_range['z_max_fm']:g}".replace(".", "p")
    model_labels = [candidate["label"] for candidate in result["model_candidates"]]
    fallback_no_q_passing = selected_q < float(context.params["scheme_scan"]["q_min"])
    context.state["fallback_no_q_passing"] = fallback_no_q_passing
    diagnostics = {
        "selected_range_label": selected_range_label,
        "fit_model_labels": model_labels,
        "fit_model_weights": result["weights"],
        "selected_fit_model_labels": result["selected_labels"],
        "selected_Q": selected_q,
        "selected_chi2": selected_candidate["chi2"],
        "selected_dof": selected_candidate["dof"],
        "selected_chi2_dof": selected_candidate["chi2_dof"],
        "selected_logGBF": selected_candidate["logGBF"],
        "tail_family": output.attrs.get("tail_family"),
        "power_coordinate_unit": output.attrs.get("power_coordinate_unit"),
        "cg_power_applied": output.attrs.get("cg_power_applied"),
        "range_candidate_count": len(result["range_candidates"]),
        "model_candidate_count": len(result["model_candidates"]),
        "sample_count": output.n_sample,
        "x_count": len(output.coords["x"]),
        "workers": result["workers"],
        "fallback_no_q_passing": fallback_no_q_passing,
    }
    model_weights = dict(zip(model_labels, result["weights"]))
    selected_labels = set(result["selected_labels"])
    candidate_table = [
        {
            key: candidate[key]
            for key in (
                "label",
                "model_id",
                "tail_family",
                "power_coordinate_unit",
                "cg_power_applied",
                "z_min_fm",
                "z_max_fm",
                "order",
                "prior_width",
                "effective_priors",
                "inactive_prior_overrides",
                "prior_convention",
                "base_fit_priors",
                "fit_priors",
                "smoothing_method",
                "smoothing_width_fm",
                "parameter_mean",
                "parameter_sdev",
                "chi2",
                "sample_error_mode", "mass_gap_prior_gev",
                "mass_gap_lower_bound_gev",
                "n_observations",
                "n_parameters",
                "data_dof",
                "dof",
                "chi2_dof",
                "Q",
                "logGBF",
                "n_failed_samples",
                "sample_failures",
            )
            if key in candidate
        }
        | {"selected": candidate["label"] in selected_labels, "model_weight": model_weights[candidate["label"]]}
        for candidate in result["model_candidates"]
    ]
    range_table = [
        {
            key: candidate[key]
            for key in (
                "model_id",
                "tail_family",
                "power_coordinate_unit",
                "cg_power_applied",
                "z_min_fm",
                "z_max_fm",
                "order",
                "prior_width",
                "effective_priors",
                "inactive_prior_overrides",
                "prior_convention",
                "base_fit_priors",
                "fit_priors",
                "fit_success",
                "fit_parameters",
                "chi2",
                "sample_error_mode", "mass_gap_prior_gev",
                "mass_gap_lower_bound_gev",
                "n_observations",
                "n_parameters",
                "data_dof",
                "dof",
                "chi2_dof",
                "Q",
                "logGBF",
                "error",
            )
            if key in candidate
        }
        | {
            "selected": candidate["model_id"] == selected_range["model_id"]
            and float(candidate["z_min_fm"]) == float(selected_range["z_min_fm"])
            and float(candidate["z_max_fm"]) == float(selected_range["z_max_fm"])
        }
        for candidate in result["range_candidates"]
    ]
    (context.artifact_directory / "diagnostics").mkdir(exist_ok=True)
    (context.artifact_directory / "diagnostics" / "candidates.json").write_text(
        json.dumps(candidate_table, indent=2), encoding="utf-8"
    )
    (context.artifact_directory / "diagnostics" / "ranges.json").write_text(
        json.dumps(range_table, indent=2), encoding="utf-8"
    )
    source_component = str(scan["source_component"])
    is_gpd = str(output.attrs.get("target_observable", "")).lower() == "gpd"
    tail_components = (
        (("real", "output_re.pdf"), ("imag", "output_im.pdf"))
        if not is_gpd or source_component == "both"
        else (("real", "output_re.pdf"),)
        if source_component == "re"
        else (("imag", "output_im.pdf"),)
    )
    artifacts = [
        "output.nc",
        "diagnostics/candidates.json",
        "diagnostics/ranges.json",
        "output_xdep.pdf",
        *(filename for _, filename in tail_components),
    ]
    sample_error_mode = str(context.manifest["metadata"]["sample_error_mode"])
    source_attrs = {
        **source.attrs,
        "target_observable": source.attrs.get(
            "target_observable", context.manifest["metadata"]["target_observable"]
        ),
    }
    kinematic_label = kinematic_series_label(
        source_attrs,
        spacing_fm=getattr(source.ensemble, "a_s", None),
        fallback=context.job_id,
    )
    gpd_component = output.attrs.get("gpd_component")
    gpd_flavor = output.attrs.get("gpd_flavor")
    gpd_ylabel = (
        rf"$\widetilde {gpd_component}^{{{gpd_flavor}}}(x)$"
        if gpd_component is not None and gpd_flavor is not None
        else rf"$\widetilde {gpd_component}(x)$"
        if gpd_component is not None
        else r"$\widetilde H_\pi(x)$"
        if str(output.attrs.get("hadron", "")).lower() in {"pion", "pi"}
        else "quasi GPD"
    )
    channel_label = str(context.state.get("fourier_channel_label", ""))
    plot_title = ", ".join(value for value in (kinematic_label, channel_label) if value)
    if output.attrs["output_component"] == "re":
        source_label = {
            "re": r"from $\mathrm{Re}\,h$",
            "im": r"from $\mathrm{Im}\,h$",
            "both": r"from $\mathrm{Re}\,h$ and $\mathrm{Im}\,h$",
        }[source_component]
        if not is_gpd:
            source_label = f"{source_label}, {kinematic_label}"
        component_series = (("real", source_label, 1 if source_component == "im" else 0),)
    elif is_gpd:
        component_series = (("real", "Re", 0), ("imag", "Im", 1))
    else:
        component_series = (("real", f"Re, {kinematic_label}", 0), ("imag", f"Im, {kinematic_label}", 1))
    start_plot()
    for data_component, label, color_index in component_series:
        errorband(
            output.coords["x"],
            getattr(output, data_component).average(sample_error_mode),
            color=series_color(color_index),
            label=label,
        )
    configure_plot(
        xlabel=r"$x$",
        ylabel=gpd_ylabel if is_gpd else r"$\tilde q(x)$",
        legend=True,
        legend_below=is_gpd,
        title=plot_title if is_gpd else None,
    )
    save_figure(context.artifact_directory / "output_xdep.pdf")
    extended = selected_candidate["extended"]
    if context.manifest["metadata"]["target_observable"] == "tmdwf":
        extended.to_netcdf(context.artifact_directory / "extended.nc")
        artifacts.append("extended.nc")
    z_min_fm = float(selected_range["z_min_fm"])
    z_max_fm = float(selected_range["z_max_fm"])
    extension_z = np.asarray(extended.coords["z"], dtype=float)
    extension_coords = extension_z[extension_z >= z_min_fm - 1e-12].tolist()
    if not extension_coords:
        raise RuntimeError("selected Fourier extension does not reach z_min_fm")
    extension_segment = extended.at("z", extension_coords)
    input_z = np.asarray(source.coords["z"], dtype=float)
    input_coords = input_z[input_z >= -1e-12].tolist()
    if not input_coords:
        raise RuntimeError("Fourier input has no nonnegative z coordinates")
    input_segment = source.at("z", input_coords)
    ioffe_time_scale = float(source.attrs["momentum_gev"]) / HBAR_C_GEV_FM
    input_lambda = np.asarray(input_segment.coords["z"], dtype=float) * ioffe_time_scale
    extension_lambda = np.asarray(extension_segment.coords["z"], dtype=float) * ioffe_time_scale
    lambda_min = z_min_fm * ioffe_time_scale
    lambda_max = z_max_fm * ioffe_time_scale
    for component, filename in tail_components:
        start_plot()
        errorband(
            input_lambda,
            getattr(input_segment, component).average(sample_error_mode),
            color=series_color(0),
            label="input" if is_gpd else f"input, {kinematic_label}",
        )
        errorband(
            extension_lambda,
            getattr(extension_segment, component).average(sample_error_mode),
            color=series_color(1),
            label="extrapolation" if is_gpd else f"extrapolation, {kinematic_label}",
        )
        vline(lambda_min, color="black", linestyle="dashed")
        vline(lambda_max, color="black", linestyle="dashed")
        configure_plot(
            xlabel=r"$\lambda=zP^z/(\hbar c)$" if is_gpd else r"$\lambda = zP^z$",
            ylabel=r"Re $h(\lambda)$" if component == "real" else r"Im $h(\lambda)$",
            legend=True,
            legend_below=is_gpd,
            title=plot_title if is_gpd else None,
        )
        save_figure(context.artifact_directory / filename)
    summary = {
        "stage_id": context.stage_id,
        "job_id": context.job_id,
        "result": "quasi_distribution",
        "decisions": {
            "selected_range_label": selected_range_label,
            "fit_model_labels": result["selected_labels"],
            "fallback_no_q_passing": fallback_no_q_passing,
        },
        "diagnostics": diagnostics,
        "artifacts": artifacts,
    }
    if real_projection is not None:
        from lamet_agent.stages.fourier_transform.physics import combine_tmdwf_transforms

        output = combine_tmdwf_transforms(real_projection, output)
        output.to_netcdf(context.artifact_directory / "output.nc")
        artifacts.append("projection_imag.nc")
        summary["result"] = "quasi_tmdwf"
    context.finish(output, summary)
    return {
        "summary": "published scanned quasi distribution",
        "metrics": diagnostics,
        "state_keys": [],
        "artifacts": artifacts,
    }


def run(context: ToolContext) -> dict[str, object]:
    """Evaluate and publish one scan without parameter re-suggestion."""
    return publish(context, attempt(context))


__all__ = ["attempt", "publish", "run"]
