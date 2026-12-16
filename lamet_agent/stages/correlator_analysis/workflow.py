"""Correlator workflow with isolated typed fit-parameter recommendations."""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.data import EnsembleData
from lamet_agent.parallel import FitNumericalError
from lamet_agent.ui import warning
from lamet_agent.stages.correlator_analysis._fit_matrix import run as fit_matrix
from lamet_agent.stages.correlator_analysis._fit_qda import run as fit_qda
from lamet_agent.stages.correlator_analysis._fit_spectrum import run as fit_spectrum
from lamet_agent.stages.correlator_analysis._inspection import run as inspect
from lamet_agent.stages.correlator_analysis._lanczos import run as run_lanczos
from lamet_agent.stages.correlator_analysis._lanczos_inspection import run as inspect_lanczos
from lamet_agent.stages.correlator_analysis._publish import run as publish
from lamet_agent.stages.correlator_analysis._selection import select_spectrum_candidate, select_tuned_candidate
from lamet_agent.stages.correlator_analysis._scope import parse_fit_scope
from lamet_agent.stages.correlator_analysis.physics import fit_matrix_element_samples
from lamet_agent.stages.correlator_analysis.ask import initial, revise


def _candidate_attempts(context: ToolContext) -> dict[str, dict[str, Any]]:
    """Map every attempted authored combination to compact fit-quality diagnostics."""
    attempts = {}
    parameter_fields = (
        "method",
        "fit_scope",
        "window",
        "tsep_values",
        "nstate",
        "prior_width",
        "tune_z_values",
    )
    quality_fields = (
        "Q",
        "chi2",
        "dof",
        "chi2_dof",
        "min_Q",
        "worst_chi2_dof",
        "quality_passed",
        "numerical_failure",
        "feasible_at_all_tune_z",
        "failure_reasons",
    )
    for candidate in context.state.get("matrix_element_candidates", []):
        candidate_id = str(candidate["id"])
        attempt = {
            "parameters": {name: candidate[name] for name in parameter_fields if name in candidate},
            **{name: candidate[name] for name in quality_fields if name in candidate},
        }
        per_z = candidate.get("tune_z_diagnostics")
        if isinstance(per_z, dict):
            attempt["by_tune_z"] = {}
            for z_value, fits in per_z.items():
                if fits and all(isinstance(fit, dict) for fit in fits.values()):
                    attempt["by_tune_z"][str(z_value)] = {
                        "lane_count": len(fits),
                        "min_Q": min(float(fit["Q"]) for fit in fits.values()),
                        "worst_chi2_dof": max(float(fit["chi2_dof"]) for fit in fits.values()),
                    }
                else:
                    attempt["by_tune_z"][str(z_value)] = {
                        name: fits[name]
                        for name in ("Q", "chi2", "dof", "chi2_dof", "logGBF")
                        if isinstance(fits, dict) and name in fits
                    }
        attempts[candidate_id] = attempt
    return attempts


def _spectrum_parameters(suggestion: dict[str, Any]) -> dict[str, Any]:
    return {
        name: suggestion[name]
        for name in ("tmin", "tmax", "n_states", "prior_means", "prior_widths", "prior_width")
        if name in suggestion
    }


def _apply_spectrum_suggestion(context: ToolContext, suggestion: dict[str, Any]) -> None:
    context.params["pt2_windows"] = (
        list(suggestion["pt2_windows"])
        if "candidates" in suggestion
        else [{"tmin": int(suggestion["tmin"]), "tmax": int(suggestion["tmax"])}]
    )


def _can_revise(session: LlmSession, context: ToolContext) -> bool:
    authored_initial = any(
        item.get("attempt") == "initial" and item.get("source") == "manifest"
        for item in context.state.get("fit_parameter_provenance", [])
    )
    # An authored initial choice consumes the initial-attempt slot, without
    # pretending that an LLM call was made. Only the explicit retry budget remains.
    budget = session.max_recommendation_calls - int(authored_initial)
    return session.recommendation_calls < budget


def _apply_matrix_suggestion(context: ToolContext, *, qda: bool, suggestion: dict[str, Any]) -> list[Any]:
    context.params["pt2_windows"] = list(suggestion["pt2_windows"])
    if not qda:
        context.params["pt3_windows"] = list(suggestion["pt3_windows"])
    context.params["tune_z_values"] = list(suggestion["tune_z_values"])
    return list(context.params["tune_z_values"])


def run(context: ToolContext, session: LlmSession) -> None:
    """Scan authored candidates, then revise until quality passes or the job budget is spent."""
    if context.params["analysis_method"] == "lanczos":
        inspect_lanczos(context)
        run_lanczos(context)
        return

    inspect(context)
    correlators = context.state.get("correlators", {})
    three_points = [value for value in correlators.values() if value.attrs.get("correlator_type") == "three_point"]
    target = str(context.manifest.get("metadata", {}).get("target_observable", "")).lower()
    if context.params["analysis_method"] == "lsqfit" and target in {"ff", "moment"}:
        two_points = [value for value in correlators.values() if value.attrs.get("correlator_type") == "two_point"]
        pt2 = context.params["pt2_windows"][0]
        pt3 = context.params["pt3_windows"][0]
        fit_scope = list(context.params["fit_scope"])
        n_states = {atom: int(counts[0]) for atom, counts in context.params["nstate"].items()}
        component = {"re": "real", "im": "imag", "both": "both"}[context.params["component"]]
        points = []
        for three_point in three_points:
            attrs = three_point.attrs
            source = json.loads(attrs["source_momentum"])
            sink = json.loads(attrs["sink_momentum"])
            initial_2pt = next(value for value in two_points if json.loads(value.attrs["sink_momentum"]) == source)
            final_2pt = next(value for value in two_points if json.loads(value.attrs["sink_momentum"]) == sink)
            selected = {"initial": initial_2pt, "three": three_point}
            if final_2pt is not initial_2pt:
                selected["final"] = final_2pt
            fitted, diagnostics = fit_matrix_element_samples(
                selected,
                fitting_form="Breit" if source == sink else "NonBreit",
                fit_scope=fit_scope,
                components=component,
                tmin=int(pt2["tmin"]),
                tmax=int(pt2["tmax"]),
                tsep_values=[int(value) for value in pt3["tsep_ls"]],
                tau_min=int(pt3["tau_cut"]),
                n_states=n_states,
                prior_width=float(context.params["prior_width"][0]),
                correlator_rescale=float(context.state["correlator_rescale"]),
                svdcut=float(context.params["svdcut"]),
                posterior_prior_error_scale=float(context.params["posterior_prior_error_scale"]),
                sample_error_mode=str(context.manifest["metadata"]["sample_error_mode"]),
                workers=context.workers,
                fit_samples=True,
                _parallel=context._parallel,
            )
            k_s = fitted.ensemble.k_s
            p_i = k_s * np.asarray(source, dtype=float)
            p_f = k_s * np.asarray(sink, dtype=float)
            if target == "ff":
                m_pi = fitted.ensemble.m_pi
                e_i = np.sqrt(m_pi**2 + p_i @ p_i)
                e_f = np.sqrt(m_pi**2 + p_f @ p_f)
                x = max(float((p_f - p_i) @ (p_f - p_i) - (e_f - e_i) ** 2), 0.0)
            else:
                x = float(p_f[2])
            points.append((x, fitted, diagnostics))
        axis = "Q2" if target == "ff" else "Pz"
        points.sort(key=lambda item: item[0])
        values = np.column_stack([np.asarray(point[1].real.values)[:, 0] for point in points])
        output = EnsembleData(
            points[0][1].ensemble,
            points[0][1].resample,
            [row for row in values],
            [axis],
            {axis: [float(point[0]) for point in points]},
            attrs=dict(points[0][1].attrs),
            name="bare_matrix_element",
        )
        output.to_netcdf(context.artifact_directory / "output.nc")
        context.state["correlator_result"] = output
        context.finish(
            output,
            {
                "stage_id": context.stage_id,
                "job_id": context.job_id,
                "result": "bare_matrix_element",
                "decisions": {"method": "scan", "fit_scope": fit_scope},
                "diagnostics": {
                    "points": [
                        {"x": float(x), "Q": _diagnostics.get("min_Q"), "chi2_dof": _diagnostics.get("max_chi2_dof")}
                        for x, item, _diagnostics in points
                    ],
                },
                "artifacts": ["output.nc"],
            },
        )
        return
    scope = parse_fit_scope(context.params["fit_scope"])
    if scope.is_form_factor:
        from ._fit_ff import run as fit_form_factor

        fit_form_factor(context)
        return
    suggestion = initial(context, session)
    if scope.is_spectrum:
        _apply_spectrum_suggestion(context, suggestion)
        q_min = float(context.params["q_min"])
        last_error: Exception | None = None
        while True:
            authored = "candidates" in suggestion
            candidates = (
                suggestion["candidates"]
                if authored
                else [{**suggestion, "prior_width": width} for width in context.params.get("prior_width", [1.0])]
            )
            previous = {}
            for index, candidate in enumerate(candidates):
                try:
                    observation = fit_spectrum(context, **_spectrum_parameters(candidate))
                except (FitNumericalError, ValueError) as exc:
                    if authored and not isinstance(exc, FitNumericalError):
                        raise
                    last_error = exc
                    previous[f"spectrum_{index + 1:03d}"] = {
                        "parameters": candidate,
                        "numerical_failure": True,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                else:
                    previous[f"spectrum_{index + 1:03d}"] = {
                        "parameters": candidate,
                        **dict(observation["metrics"]),
                    }
            try:
                _selected, fallback = select_spectrum_candidate(
                    list(context.state.get("spectrum_candidates", [])), q_min=q_min
                )
            except ValueError:
                fallback = True
            if not fallback or not _can_revise(session, context):
                break
            suggestion = revise(context, session, previous)
            _apply_spectrum_suggestion(context, suggestion)
        try:
            selected, final_low_quality = select_spectrum_candidate(
                list(context.state.get("spectrum_candidates", [])), q_min=q_min
            )
        except ValueError as exc:
            raise FitNumericalError(
                "no spectrum fit produced a publishable finite-Q result after the allowed attempts"
            ) from (last_error or exc)
        candidate_id = str(selected["id"])
        window = dict(selected["window"])
        context.params["pt2_windows"] = [{"tmin": int(window["tmin"]), "tmax": int(window["tmax"])}]
    else:
        fit = fit_qda if scope.is_qda else fit_matrix
        qda = scope.is_qda
        q_min = float(context.params["q_min"])
        tune_z_values = list(suggestion["tune_z_values"])
        context.params["tune_z_values"] = list(tune_z_values)
        attempts: list[tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]] = []
        last_error = None
        while True:
            try:
                fit(context, tune_z_values=tune_z_values)
            except (FitNumericalError, ValueError) as exc:
                last_error = exc
            else:
                candidates = list(context.state.get("matrix_element_candidates", []))
                try:
                    selected, fallback = select_tuned_candidate(candidates, q_min=q_min)
                except ValueError as exc:
                    last_error = exc
                else:
                    copied = copy.deepcopy(candidates)
                    copied_selected = next(candidate for candidate in copied if candidate["id"] == selected["id"])
                    parameters = {
                        "pt2_windows": copy.deepcopy(context.params["pt2_windows"]),
                        "tune_z_values": copy.deepcopy(context.params["tune_z_values"]),
                    }
                    if not qda:
                        parameters["pt3_windows"] = copy.deepcopy(context.params["pt3_windows"])
                    attempts.append((copied_selected, copied, parameters))
                    if not fallback:
                        final_low_quality = False
                        chosen = attempts[-1]
                        break
            if not _can_revise(session, context):
                if not attempts:
                    raise FitNumericalError(
                        "no correlator fit produced a publishable finite-Q result after the allowed attempts"
                    ) from last_error
                retained_candidates = []
                for attempt_number, (_representative, candidates, _parameters) in enumerate(attempts, start=1):
                    for candidate in candidates:
                        if len(attempts) > 1:
                            candidate["id"] = f"attempt_{attempt_number:03d}_{candidate['id']}"
                        retained_candidates.append(candidate)
                selected, _fallback = select_tuned_candidate(retained_candidates, q_min=q_min)
                parameters = next(
                    parameters
                    for _representative, candidates, parameters in attempts
                    if any(candidate is selected for candidate in candidates)
                )
                chosen = (selected, retained_candidates, parameters)
                final_low_quality = True
                break
            suggestion = revise(context, session, _candidate_attempts(context))
            tune_z_values = _apply_matrix_suggestion(context, qda=qda, suggestion=suggestion)
        selected, candidates, parameters = chosen
        context.state["matrix_element_candidates"] = candidates
        context.params.update(parameters)
        candidate_id = str(selected["id"])
    context.state["fallback_no_q_passing"] = final_low_quality
    if final_low_quality:
        warning(
            "all correlator fit candidates remain below "
            f"q_min={context.params['q_min']} after the allowed attempts; continuing with {candidate_id}."
        )
    publish(context, candidate_id=candidate_id)


__all__ = ["run"]
