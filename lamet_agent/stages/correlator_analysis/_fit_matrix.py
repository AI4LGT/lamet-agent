"""Tune the complete authored spectral-model grid on sample averages."""

from __future__ import annotations

import json
from itertools import product

from lamet_agent.agent import ToolContext
from lamet_agent.parallel import FitNumericalError
from lamet_agent.stages.correlator_analysis.physics import (
    fit_matrix_element_samples,
)
from lamet_agent.stages.correlator_analysis._scope import nstate_combinations, parse_fit_scope
from lamet_agent.stages.correlator_analysis._selection import (
    select_tuned_candidate,
)
from lamet_agent.stages.correlator_analysis._gpd_input import gpd_three_points, gpd_two_points
from lamet_agent.stages.correlator_analysis import physics


def run(context: ToolContext, *, tune_z_values: list[float]) -> dict[str, object]:
    """Evaluate every authored ordinary matrix-element candidate."""
    settings = context.params
    correlators = context.state.get("correlators")
    if not isinstance(correlators, dict):
        raise RuntimeError("correlator inspection must run before ordinary matrix-element tuning")
    three_points = [value for value in correlators.values() if value.attrs.get("correlator_type") == "three_point"]
    gpd_lanes = []
    if settings.get("decompose_gpd") is not None:
        if any(str(value.attrs.get("gfix", "gi")).lower() != "gi" for value in three_points):
            raise ValueError("GPD H/E decomposition requires gauge-invariant correlators")
        polarization = str(three_points[0].attrs.get("polarization", "unpolarized")).lower()
        if any(str(value.attrs.get("polarization", "unpolarized")).lower() != polarization for value in three_points):
            raise ValueError("GPD H/E decomposition requires one polarization per job")
        if any(str(value.attrs.get("kernel_operator") or "gt").lower() != physics.GPD_OPERATORS.get(polarization)
               for value in three_points):
            raise ValueError("GPD H/E decomposition requires the corresponding vector, axial or tensor current")
        if (
            str(context.manifest["metadata"].get("parton", "quark")).lower() != "quark"
            or any(
                value.attrs.get("parton") is not None and str(value.attrs["parton"]).lower() != "quark"
                for value in three_points
            )
        ):
            raise ValueError("GPD H/E decomposition supports only quark inputs")
        two_points = [value for value in correlators.values() if value.attrs.get("correlator_type") == "two_point"]
        cases = sorted({int(value.attrs["gpd_case"]) for value in three_points})
        anchor_records = [value for value in three_points if int(value.attrs["gpd_case"]) == cases[0]]
        anchor_source, anchor_sink = (
            tuple(json.loads(anchor_records[0].attrs[key])) for key in ("source_momentum", "sink_momentum")
        )
        if anchor_sink[2] <= 0 or anchor_source[2] + anchor_sink[2] <= 0:
            raise ValueError("Q200 GPD decomposition requires positive reference sink and average longitudinal momenta")
        for case in cases:
            records = [value for value in three_points if int(value.attrs["gpd_case"]) == case]
            template = records[0]
            source, sink = (tuple(json.loads(template.attrs[key])) for key in ("source_momentum", "sink_momentum"))
            if (sink[:2] != (0, 0) or abs(sink[2]) != anchor_sink[2]
                    or source[2] * anchor_sink[2] != sink[2] * anchor_source[2]
                    or sum(value * value for value in source[:2]) != sum(value * value for value in anchor_source[:2])):
                raise ValueError(f"case {case} is outside the validated Q200 or nonzero-skewness asymmetric-frame orbit")
            initial, final = gpd_two_points(two_points, case, source, sink)
            z_coords = list(template.coords["z"])
            for (channel, flavor, direction), three in gpd_three_points(records, z_coords).items():
                if physics.FLAVORS[flavor] not in settings["decompose_gpd"].get("flavors", physics.FLAVORS):
                    continue
                gpd_lanes.append(
                    (case, channel, flavor, direction, {"initial": initial, "final": final, "three": three})
                )
        three_point = gpd_lanes[0][4]["three"]
        if any(lane[4]["three"].coords["z"] != three_point.coords["z"]
               or lane[4]["three"].coords["tsep"] != three_point.coords["tsep"] for lane in gpd_lanes):
            raise ValueError("GPD cases must share one z and tsep grid")
    else:
        if len(three_points) != 1:
            raise ValueError("matrix-element model fitting requires exactly one selected three-point correlator")
        three_point = three_points[0]
    available_tseps = {int(value) for value in three_point.coords["tsep"]}
    if not tune_z_values or len(set(tune_z_values)) != len(tune_z_values):
        raise ValueError("tune_z_values must be a nonempty unique list")
    tune_z_values = [float(value) for value in tune_z_values]
    available_z = [float(value) for value in three_point.coords["z"]]
    if any(not any(abs(value - available) <= 1e-12 for available in available_z) for value in tune_z_values):
        raise ValueError("every tune_z_values entry must name an available z coordinate")
    correlator_rescale = context.state.get("correlator_rescale")
    if not isinstance(correlator_rescale, float):
        raise RuntimeError("inspect_correlators must determine correlator_rescale before spectral fitting")
    sample_error_mode = str(context.manifest["metadata"]["sample_error_mode"])
    component = {
        "re": "real",
        "im": "imag",
        "both": "both",
    }[context.params["component"]]
    candidates: list[dict[str, object]] = []
    fit_scope = list(settings["fit_scope"])
    state_windows = settings.get("pt2_windows_non_forward") or [
        {"initial": window, "final": window} for window in settings.get("pt2_windows", [])
    ]
    authored = sorted(
        product(
            nstate_combinations(context.params["nstate"], fit_scope),
            settings["prior_width"],
            state_windows,
            settings["pt3_windows"],
        ),
        key=lambda item: (
            tuple(int(item[0][atom]) for atom in parse_fit_scope(fit_scope).atoms),
            float(item[1]),
            int(item[2]["initial"]["tmin"]),
            int(item[2]["initial"]["tmax"]),
            int(item[2]["final"]["tmin"]),
            int(item[2]["final"]["tmax"]),
            tuple(int(value) for value in item[3]["tsep_ls"]),
            int(item[3]["tau_cut"]),
        ),
    )
    for (
        nstate,
        prior_width,
        pt2_window,
        pt3_window,
    ) in authored:
        tseps = [int(value) for value in pt3_window["tsep_ls"]]
        if not set(tseps).issubset(available_tseps):
            raise ValueError("an authored three-point window is not covered by the input")
        candidate_id = f"matrix_{len(candidates) + 1:03d}"
        metadata = {
            "id": candidate_id,
            "method": "lsqfit",
            "fit_scope": fit_scope,
            "observable": "matrix_element",
            "window": {
                **pt2_window["initial"],
                **({"pt2_by_state": pt2_window} if settings.get("pt2_windows_non_forward") else {}),
                "tau_min": int(pt3_window["tau_cut"]),
            },
            "tsep_values": tseps,
            "nstate": dict(nstate),
            "prior_width": float(prior_width),
            "component": context.params["component"],
            "correlator_rescale": correlator_rescale,
        }
        per_z: dict[str, dict[str, object]] = {}
        failures: dict[str, str] = {}
        all_fits = []
        for tune_z in tune_z_values:
            lanes = gpd_lanes or [(None, None, None, None, correlators)]
            lane_fits = {}
            for case, channel, flavor, direction, lane_correlators in lanes:
                try:
                    data, fit = fit_matrix_element_samples(
                        lane_correlators,
                        fitting_form=str(settings["fitting_form"]),
                        fit_scope=fit_scope,
                        components=component,
                        tmin=int(pt2_window["initial"]["tmin"]),
                        tmax=int(pt2_window["initial"]["tmax"]),
                        pt2_windows_non_forward=pt2_window,
                        target_observable=context.manifest["metadata"].get("target_observable"),
                        tsep_values=tseps,
                        tau_min=int(pt3_window["tau_cut"]),
                        n_states=dict(nstate),
                        prior_width=float(prior_width),
                        correlator_rescale=correlator_rescale,
                        svdcut=float(settings["svdcut"]),
                        posterior_prior_error_scale=float(settings["posterior_prior_error_scale"]),
                        chained_prior_error_scale=settings.get("chained_prior_error_scale"),
                        priors=settings.get("priors"),
                        sample_prior_mode=settings.get("sample_prior_mode", "center_posterior"),
                        sample_error_mode=sample_error_mode,
                        workers=context.workers,
                        tune_z=tune_z,
                        fit_samples=False,
                        _parallel=context._parallel,
                    )
                except FitNumericalError as exc:
                    failure_key = (
                        f"{case}:{channel}:{flavor}:{direction}:{tune_z}"
                        if gpd_lanes else str(tune_z)
                    )
                    failures[failure_key] = str(exc)
                    continue
                lane_id = f"{case}:{channel}:{flavor}:{direction}"
                lane_fits[lane_id] = fit
                all_fits.append(fit)
            if gpd_lanes:
                per_z[str(tune_z)] = lane_fits
            elif lane_fits:
                per_z[str(tune_z)] = next(iter(lane_fits.values()))
        primary = per_z.get(str(tune_z_values[0]))
        primary = next(iter(primary.values())) if gpd_lanes and primary else primary
        min_q = min((float(fit["Q"]) for fit in all_fits), default=None)
        worst_chi2_dof = max((float(fit["chi2_dof"]) for fit in all_fits), default=None)
        min_n_data = min((int(fit["n_data"]) for fit in all_fits), default=0)
        max_n_params = max((int(fit["n_params"]) for fit in all_fits), default=0)
        candidate = {
            **metadata,
            "tune_z_values": tune_z_values,
            "tune_z_diagnostics": per_z,
            "feasible_at_all_tune_z": not failures and len(all_fits) == len(lanes) * len(tune_z_values),
            "failure_reasons": failures,
            "numerical_failure": bool(failures),
            "min_Q": min_q,
            "worst_chi2_dof": worst_chi2_dof,
            "n_data": min_n_data,
            "n_params": max_n_params,
        }
        if primary is not None:
            candidate.update(primary)
            candidate.update({
                "min_Q": min_q,
                "worst_chi2_dof": worst_chi2_dof,
                "max_chi2_dof": worst_chi2_dof,
                "n_data": min_n_data,
                "n_params": max_n_params,
                "quality_passed": min_q is not None and min_q >= float(settings["q_min"]),
            })
        else:
            candidate["quality_passed"] = False
        candidates.append(candidate)
    context.state["matrix_element_candidates"] = candidates
    try:
        recommended, fallback = select_tuned_candidate(
            candidates,
            q_min=float(settings["q_min"]),
        )
    except ValueError as exc:
        raise FitNumericalError("no ordinary matrix-fit candidate is feasible across tune_z_values") from exc
    return {
        "summary": (f"tuned {len(candidates)} authored matrix-element candidates; recommended {recommended['id']}"),
        "metrics": {
            "candidate_count": len(candidates),
            "tune_z_values": tune_z_values,
            "recommended_candidate_id": recommended["id"],
            "fallback_no_q_passing": fallback,
        },
        "state_keys": ["matrix_element_candidates"],
        "artifacts": [],
    }
