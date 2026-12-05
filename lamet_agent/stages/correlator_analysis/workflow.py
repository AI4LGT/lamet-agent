"""Correlator workflow with isolated typed fit-parameter recommendations."""

from __future__ import annotations

import copy
import json
from typing import Any

import gvar as gv
import numpy as np

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.data import EnsembleData, sample_covariance, sample_sdev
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
from lamet_agent.stages.correlator_analysis import physics
from lamet_agent.stages.correlator_analysis.physics import fit_matrix_element_samples
from lamet_agent.stages.correlator_analysis.ask import initial, revise
from lamet_agent.stages.correlator_analysis._input import ensure_correlators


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
            attempt["by_tune_z"] = {
                str(z_value): {
                    name: fit[name]
                    for name in ("Q", "chi2", "dof", "chi2_dof", "logGBF")
                    if isinstance(fit, dict) and name in fit
                }
                for z_value, fit in per_z.items()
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

    if context.params["analysis_method"] == "gpd_decomposition":
        data = ensure_correlators(context)
        three = [item for item in data.values() if item.attrs.get("correlator_type") == "three_point"]
        two = [item for item in data.values() if item.attrs.get("correlator_type") == "two_point"]
        reference = three[0]
        cases = sorted({int(item.attrs["gpd_case"]) for item in three})
        tau_cut, tsep = int(context.params["tau_cut"]), int(context.params["tsep"])
        lattice_spacing_fm = float(three[0].ensemble.a_s)
        spatial_extent = int(three[0].ensemble.L_s)
        tau = physics.plateau_window(tsep, tau_cut)
        flavors = [str(value) for value in context.params.get("flavors", physics.FLAVORS)]
        flavor_indices = [physics.FLAVORS.index(value) for value in flavors]
        source_momenta, sink_momenta, kinematics, matrix_elements, unphased_matrix_elements = {}, {}, {}, [], []
        reference_z_coords = None
        for case in cases:
            case_records = [item for item in three if int(item.attrs["gpd_case"]) == case]
            by_channel = {}
            for item in case_records:
                key = (int(item.attrs["projector"]), str(item.attrs["gamma"]))
                by_channel[key] = item
            source = tuple(json.loads(by_channel[physics.CHANNELS[0]].attrs["source_momentum"]))
            sink = tuple(json.loads(by_channel[physics.CHANNELS[0]].attrs["sink_momentum"]))
            reference = by_channel[physics.CHANNELS[0]]
            if reference_z_coords is None:
                reference_z_coords = list(reference.coords["z"])
            source_momenta[case], sink_momenta[case] = source, sink
            source_matches = [
                item
                for item in two
                if tuple(json.loads(item.attrs["sink_momentum"])) == source
                and tuple(json.loads(item.attrs["source_momentum"])) == source
            ]
            sink_matches = [
                item
                for item in two
                if tuple(json.loads(item.attrs["sink_momentum"])) == sink
                and tuple(json.loads(item.attrs["source_momentum"])) == sink
            ]
            source_2pt, sink_2pt = source_matches[0], sink_matches[0]
            raw = np.stack([np.asarray(by_channel[key].values) for key in physics.CHANNELS], axis=1)
            complex_3pt = physics.flavor_combinations(raw)[:, :, flavor_indices]
            factor = physics.ratio_factor(np.asarray(source_2pt.values), np.asarray(sink_2pt.values), tsep)
            ratios = complex_3pt * factor[:, None, None, None, :, None]
            plateau_values = physics.plateau_average(ratios, tau, str(context.manifest["metadata"]["resample_mode"]))
            unphased_channel_last = np.moveaxis(plateau_values, 1, -1)
            if context.params.get("i_phase_correction", False):
                plateau_values = physics.apply_i_phase(plateau_values, channel_axis=1)
            channel_last = np.moveaxis(plateau_values, 1, -1)
            kin = physics.kinematics_gev(
                source,
                sink[2],
                lattice_spacing_fm=lattice_spacing_fm,
                spatial_extent=spatial_extent,
                nucleon_mass_lattice=float(context.params["nucleon_mass_lattice"]),
            )
            kinematics[case] = kin
            coefficients = physics.coefficient_matrix(kin)
            matrix_elements.append(physics.decompose(channel_last, coefficients))
            unphased_matrix_elements.append(unphased_channel_last)
        amps = np.stack(matrix_elements, axis=1)
        z_lattice = np.asarray(reference_z_coords, dtype=float)
        z0_index = int(np.flatnonzero(np.isclose(z_lattice, 0.0, rtol=0.0, atol=1e-12))[0])
        case_consistency_z = np.flatnonzero((z_lattice > 0) & (z_lattice <= 8))
        phased_cases = []
        for case_index, case in enumerate(cases):
            current = amps[:, case_index]
            if context.params.get("amplitude_phase", True):
                q3 = sink_momenta[case][2] - source_momenta[case][2]
                current = physics.reference_amplitude_phase(
                    current, q3=q3, spatial_extent=spatial_extent, z_lattice=z_lattice
                )
            phased_cases.append(physics.to_reference_convention(current, sink_momenta[case][2]))
        amplitudes = np.stack(phased_cases, axis=1)
        amps_average = amplitudes.mean(axis=1)
        h_coeff, e_coeff = physics.he_coefficients(
            source_momenta[1],
            sink_momenta[1][2],
            spatial_extent=spatial_extent,
            nucleon_mass_lattice=float(context.params["nucleon_mass_lattice"]),
            definition=str(context.params.get("he_definition", "lorentz_invariant")),
        )
        he = np.stack([amps_average @ h_coeff, amps_average @ e_coeff], axis=1)
        he_by_case = np.stack([amplitudes @ h_coeff, amplitudes @ e_coeff], axis=1)
        phase_applied = bool(context.params.get("i_phase_correction", False))
        phase_diagnostics = {}
        for apply_i_phase in (False, True):
            phase_amplitudes = []
            for case_index, unphased in enumerate(unphased_matrix_elements):
                if apply_i_phase:
                    unphased = physics.apply_i_phase(unphased, channel_axis=-1)
                coefficients = physics.coefficient_matrix(kinematics[cases[case_index]])
                phase_amplitudes.append(physics.decompose(unphased, coefficients))
            phase_amplitudes = np.stack(phase_amplitudes, axis=1)
            local = phase_amplitudes[:, :, :, :, z0_index, :][..., list(physics.H_E_AMPLITUDES)]
            sigma = sample_sdev(local.imag, str(context.manifest["metadata"]["resample_mode"]))
            pull = np.abs(local.imag.mean(axis=0)) / np.where(sigma > 0, sigma, np.inf)
            phase_diagnostics["with_i_phase" if apply_i_phase else "without_i_phase"] = {
                "fraction_amplitude_imag_above_3_sigma": float(np.mean(pull > 3.0)),
            }
        case_chi2_dof = []
        for gpd_index in range(2):
            for flavor_index in range(len(flavors)):
                for part in ("real", "imag"):
                    values = getattr(
                        np.take(he_by_case[:, gpd_index, :, flavor_index, :], case_consistency_z, axis=-1), part
                    )
                    for z_index in range(values.shape[-1]):
                        replicas = values[:, :, z_index]
                        covariance = sample_covariance(replicas, str(context.manifest["metadata"]["resample_mode"]))
                        inverse = np.linalg.pinv(covariance, hermitian=True)
                        ones = np.ones(len(cases))
                        center = replicas.mean(axis=0)
                        norm = ones @ inverse @ ones
                        common = (ones @ inverse @ center) / norm if norm > 0 else center.mean()
                        residual = center - common
                        case_chi2_dof.append(float(residual @ inverse @ residual) / (len(cases) - 1))
        base = three[0]
        z_fm = z_lattice * lattice_spacing_fm
        attrs = {
            **base.attrs,
            "quantity": "case- and direction-averaged H and E GPDs",
            "target_observable": "gpd",
            "observable": "gpd",
            "parton": str(context.manifest["metadata"].get("parton", "quark")),
            "source_component": "both",
            "output_component": "both",
            "lattice_spacing_fm": lattice_spacing_fm,
            "z_unit": "fm",
            "coord_unit": "fm",
            "Pz_gev": float(kinematics[1]["P3"]),
            "xi": float(physics.skewness(source_momenta[1], sink_momenta[1][2])),
            "initial_momentum": json.dumps(list(source_momenta[1])),
            "final_momentum": json.dumps(list(sink_momenta[1])),
            "initial_momentum_gev": float(source_momenta[1][2] * base.ensemble.k_s),
            "final_momentum_gev": float(sink_momenta[1][2] * base.ensemble.k_s),
            "momentum_gev": float(kinematics[1]["P3"]),
            "phase_momentum_source": "ensemble_discrete_momentum",
            "phase_transfer_gpd": "barpsi_at_0",
            "phase_convention": "phase.py amplitude phase and A_ave.py direction/case average",
            "he_definition": str(context.params.get("he_definition", "lorentz_invariant")),
            "configuration_ids": json.dumps(context.state.get("correlator_configuration_ids", [])),
            "resample_group": str(context.state.get("correlator_resample_group", "")),
            "sample_error_mode": str(context.manifest["metadata"]["sample_error_mode"]),
            "units": json.dumps(
                {"values": "dimensionless", "gpd": "dimensionless", "flavor": "dimensionless", "z": "fm"}
            ),
        }
        output = EnsembleData(
            base.ensemble,
            base.resample,
            list(he),
            ["gpd", "flavor", "z"],
            {"gpd": ["H", "E"], "flavor": flavors, "z": z_fm.tolist()},
            attrs=attrs,
            name="gpd_h_e",
        )
        output.to_netcdf(context.artifact_directory / "output.nc")
        error_mode = str(context.manifest["metadata"]["sample_error_mode"])
        center_real = np.asarray(output.real.average(error_mode), dtype=object)
        center_imag = np.asarray(output.imag.average(error_mode), dtype=object)
        summary_values = {}
        for gpd_index, gpd in enumerate(("H", "E")):
            for flavor_index, flavor in enumerate(flavors):
                value_re = center_real[gpd_index, flavor_index, z0_index]
                value_im = center_imag[gpd_index, flavor_index, z0_index]
                summary_values[f"{gpd}_{flavor}_z0_re_mean"] = float(gv.mean(value_re))
                summary_values[f"{gpd}_{flavor}_z0_re_sdev"] = float(gv.sdev(value_re))
                summary_values[f"{gpd}_{flavor}_z0_im_mean"] = float(gv.mean(value_im))
                summary_values[f"{gpd}_{flavor}_z0_im_sdev"] = float(gv.sdev(value_im))
        from lamet_agent.plotting import configure_plot, errorline, save_figure, series_color, start_plot

        plot_artifacts = []
        for component, center in (("real", center_real), ("imag", center_imag)):
            start_plot()
            series_index = 0
            for gpd_index, gpd in enumerate(output.coords["gpd"]):
                for flavor_index, flavor in enumerate(output.coords["flavor"]):
                    errorline(
                        output.coords["z"],
                        center[gpd_index, flavor_index],
                        color=series_color(series_index),
                        label=f"{gpd}, {flavor}",
                    )
                    series_index += 1
            configure_plot(
                xlabel=r"$z\,[\mathrm{fm}]$",
                ylabel=f"{component.capitalize()} GPD matrix element",
                legend=True,
            )
            stem = f"gpd_decomposition_{component}"
            save_figure(
                context.artifact_directory / "plots" / f"{stem}.pdf",
                context.artifact_directory / "plots" / f"{stem}.svg",
            )
            plot_artifacts.extend((f"plots/{stem}.pdf", f"plots/{stem}.svg"))
        context.state["correlator_result"] = output
        context.finish(
            output,
            {
                "stage_id": context.stage_id,
                "job_id": context.job_id,
                "result": "gpd_h_e",
                "decisions": {
                    "method": "gpd_decomposition",
                    "tsep": tsep,
                    "tau_cut": tau_cut,
                    "plateau_tau": [int(tau[0]), int(tau[-1])],
                },
                "diagnostics": {
                    **summary_values,
                    "amplitude_rank_min": int(min(
                        np.linalg.matrix_rank(physics.coefficient_matrix(value)) for value in kinematics.values()
                    )),
                    "plateau_tau_min": int(tau[0]),
                    "plateau_tau_max": int(tau[-1]),
                    "phase_correction_applied": phase_applied,
                    "phase_check_current_fraction_amplitude_imag_above_3_sigma": phase_diagnostics[
                        "with_i_phase" if phase_applied else "without_i_phase"
                    ]["fraction_amplitude_imag_above_3_sigma"],
                    "phase_check_other_fraction_amplitude_imag_above_3_sigma": phase_diagnostics[
                        "without_i_phase" if phase_applied else "with_i_phase"
                    ]["fraction_amplitude_imag_above_3_sigma"],
                    "case_consistency_max_chi2_dof": max(case_chi2_dof, default=0.0),
                    "case_consistency_mean_chi2_dof": float(np.mean(case_chi2_dof)) if case_chi2_dof else 0.0,
                    "phase_check_computed": True,
                    "case_consistency_computed": True,
                    "phase_correction": bool(context.params.get("i_phase_correction", False)),
                    "sample_error_mode": context.manifest["metadata"]["sample_error_mode"],
                },
                "artifacts": ["output.nc", *plot_artifacts],
            },
        )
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
