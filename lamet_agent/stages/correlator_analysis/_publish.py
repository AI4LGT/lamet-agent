"""Publish a selected correlator candidate as the stage terminal result."""

from __future__ import annotations

import json
import numpy as np

from lamet_agent.agent import ToolContext
from lamet_agent.data import EnsembleData, sample_sdev
from lamet_agent.kernels.implementation import HBAR_C_GEV_FM
from lamet_agent.parallel import FitNumericalError
from lamet_agent.plotting import configure_plot, errorline, save_figure, start_plot
from lamet_agent.stages._reporting import kinematic_series_label
from lamet_agent.ui import log
from lamet_agent.stages.correlator_analysis._diagnostics import write_fit_artifacts
from lamet_agent.stages.correlator_analysis.physics import (
    fit_matrix_element_samples,
    fit_qda_samples,
)
from lamet_agent.stages.correlator_analysis._scope import nstate_combinations, nstate_key, parse_fit_scope
from lamet_agent.stages.correlator_analysis._model_average import combine_matrix_samples
from lamet_agent.stages.correlator_analysis._selection import (
    models_on_dataset,
    select_spectrum_candidate,
    select_tuned_candidate,
)
from lamet_agent.stages.correlator_analysis._gpd_input import gpd_three_points, gpd_two_points
from lamet_agent.stages.correlator_analysis import physics


def _longitudinal_skewness(initial_pz: float, final_pz: float, *, required: bool) -> float | None:
    denominator = float(final_pz) + float(initial_pz)
    if denominator == 0.0:
        if required:
            raise ValueError("GPD skewness xi is undefined when final_pz + initial_pz is zero")
        return None
    xi = (float(initial_pz) - float(final_pz)) / denominator
    if not np.isfinite(xi):
        raise ValueError("longitudinal skewness xi must be finite")
    return xi


def _json_ready(value: object) -> object:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _apply_qda_candidate(
    context: ToolContext,
    candidate: dict[str, object],
    *,
    settings: dict[str, object],
    correlators: dict[str, object],
) -> tuple[EnsembleData, None, dict[str, object]]:
    log(f"Running: full qDA sample fits for matrix candidate {candidate['id']}...")
    data, application_fit = fit_qda_samples(
        correlators,
        fit_scope=list(settings["fit_scope"]),
        components={"re": "real", "im": "imag", "both": "both"}[str(context.params["component"])],
        tmin=int(candidate["window"]["tmin"]),
        tmax=int(candidate["window"]["tmax"]),
        n_states=candidate["nstate"],
        prior_width=float(candidate["prior_width"]),
        svdcut=float(settings["svdcut"]),
        posterior_prior_error_scale=float(settings["posterior_prior_error_scale"]),
        priors=settings.get("priors"),
        sample_prior_mode=settings.get("sample_prior_mode", "center_posterior"),
        chained_prior_error_scale=settings.get("chained_prior_error_scale"),
        qda_window=settings.get("qda_window"),
        qda_windows_by_z=settings.get("qda_windows_by_z"),
        qda_output=settings.get("qda_output", "ratio"),
        tmd_phase_rotation=settings.get("tmd_phase_rotation", False),
        sample_error_mode=str(context.manifest["metadata"]["sample_error_mode"]),
        workers=context.workers,
        fit_samples=True,
        show_progress=bool(context.state.get("show_job_progress", False)),
        _parallel=context._parallel,
    )
    if data is None:
        raise RuntimeError("full qDA fitting produced no sample values")
    data.array.attrs.update(
        {
            "observable": data.attrs.get("observable", "matrix_element"),
            "prior_width": float(candidate["prior_width"]),
            "units": '{"values":"dimensionless","z":"lattice"}',
        }
    )
    return data, None, application_fit


def _apply_ordinary_candidate(
    context: ToolContext,
    candidate: dict[str, object],
    *,
    settings: dict[str, object],
    correlators: dict[str, object],
) -> tuple[EnsembleData, dict[str, object] | None, dict[str, object]]:
    gpd_settings = settings.get("decompose_gpd")
    application_kwargs = {
        "fitting_form": str(settings["fitting_form"]),
        "fit_scope": list(candidate["fit_scope"]),
        "components": {"re": "real", "im": "imag", "both": "both"}[str(context.params["component"])],
        "tmin": int(candidate["window"]["tmin"]),
        "tmax": int(candidate["window"]["tmax"]),
        "pt2_windows_non_forward": candidate["window"].get("pt2_by_state"),
        "target_observable": context.manifest["metadata"].get("target_observable"),
        "tsep_values": [int(value) for value in candidate["tsep_values"]],
        "tau_min": int(candidate["window"]["tau_min"]),
        "n_states": candidate["nstate"],
        "prior_width": float(candidate["prior_width"]),
        "correlator_rescale": float(candidate["correlator_rescale"]),
        "svdcut": float(settings["svdcut"]),
        "posterior_prior_error_scale": float(settings["posterior_prior_error_scale"]),
        "chained_prior_error_scale": settings.get("chained_prior_error_scale"),
        "priors": settings.get("priors"),
        "sample_prior_mode": settings.get("sample_prior_mode", "center_posterior"),
        "sample_error_mode": str(context.manifest["metadata"]["sample_error_mode"]),
        "workers": context.workers,
        "show_progress": gpd_settings is None and bool(context.state.get("show_job_progress", False)),
        "_parallel": context._parallel,
    }
    if gpd_settings is not None:
        three_points = [value for value in correlators.values() if value.attrs.get("correlator_type") == "three_point"]
        two_points = [value for value in correlators.values() if value.attrs.get("correlator_type") == "two_point"]
        cases = sorted({int(value.attrs["gpd_case"]) for value in three_points})
        flavors = list(gpd_settings.get("flavors", physics.FLAVORS))
        z_lattice = np.asarray(three_points[0].coords["z"], dtype=float)
        z_fm = z_lattice * float(three_points[0].ensemble.a_s)
        z0_index = int(np.flatnonzero(np.isclose(z_lattice, 0.0, rtol=0.0, atol=1e-12))[0])
        resample_template = three_points[0]
        for record in three_points[1:]:
            if (any(record.attrs.get(key) != resample_template.attrs.get(key) for key in (
                "resample_id", "resample_group", "replica_frame_id", "resample_lineage", "configuration_ids"
            )) or not np.array_equal(record.array.coords["resample"], resample_template.array.coords["resample"])):
                raise ValueError("GPD cases must share one configuration and resampling identity")
        source_momenta, sink_momenta, kinematics, he_by_case = {}, {}, {}, {}
        fitted_amplitudes_by_case = {}
        unphased_case_values, coefficients_by_case = {}, {}
        preflight_fits, application_fits, sample_failures = [], [], []
        reference_t, reference_xi = None, None
        for case in cases:
            records = [value for value in three_points if int(value.attrs["gpd_case"]) == case]
            template = records[0]
            source, sink = (tuple(json.loads(template.attrs[key])) for key in ("source_momentum", "sink_momentum"))
            source_momenta[case], sink_momenta[case] = source, sink
            initial, final = gpd_two_points(two_points, case, source, sink)
            lanes = gpd_three_points(records, list(template.coords["z"]))
            case_values = np.empty(
                (template.n_sample, len(flavors), len(physics.DIRECTIONS), len(z_lattice), len(physics.CHANNELS)),
                dtype=complex,
            )
            for (channel, flavor, direction), three in lanes.items():
                if physics.FLAVORS[flavor] not in flavors:
                    continue
                correlators_by_lane = {"initial": initial, "final": final, "three": three}
                log(
                    f"Preflighting GPD matrix candidate {candidate['id']} "
                    f"case={case} channel={channel} flavor={flavor} direction={direction}..."
                )
                _, preflight_fit = fit_matrix_element_samples(
                    correlators_by_lane, **application_kwargs, tune_z=None, fit_samples=False
                )
                log(
                    f"Running GPD sample fits candidate {candidate['id']} "
                    f"case={case} channel={channel} flavor={flavor} direction={direction}..."
                )
                fitted, application_fit = fit_matrix_element_samples(correlators_by_lane, **application_kwargs)
                flavor_index = flavors.index(physics.FLAVORS[flavor])
                case_values[:, flavor_index, direction, :, channel] = fitted.values
                for fit in preflight_fit["fits"]:
                    preflight_fits.append({**fit, "gpd_case": case, "gpd_channel": channel,
                                           "gpd_flavor": physics.FLAVORS[flavor],
                                           "gpd_direction": physics.DIRECTIONS[direction], "sample0_plot": None})
                for fit in application_fit["fits"]:
                    application_fits.append({**fit, "gpd_case": case, "gpd_channel": channel,
                                             "gpd_flavor": physics.FLAVORS[flavor],
                                             "gpd_direction": physics.DIRECTIONS[direction], "sample0_plot": None})
                sample_failures.extend({**failure, "gpd_case": case, "gpd_channel": channel,
                                        "gpd_flavor": physics.FLAVORS[flavor],
                                        "gpd_direction": physics.DIRECTIONS[direction]}
                                       for failure in application_fit["sample_failures"])
            unphased_case_values[case] = case_values.copy()
            if bool(gpd_settings.get("i_phase_correction", False)):
                case_values = physics.apply_i_phase(case_values, channel_axis=-1)
            lattice_spacing_fm = float(template.ensemble.a_s)
            kin = physics.kinematics_gev(
                source, sink[2], lattice_spacing_fm=lattice_spacing_fm,
                spatial_extent=int(template.ensemble.L_s),
                nucleon_mass_lattice=float(gpd_settings["nucleon_mass_lattice"]),
            )
            kinematics[case] = kin
            case_t = (kin["Ef"] - kin["Ei"]) ** 2 - sum(kin[key] ** 2 for key in ("Qx", "Qy", "Qz"))
            case_xi = physics.skewness(source, sink[2])
            if case == cases[0]:
                reference_t, reference_xi = case_t, case_xi
            elif not np.isclose(case_t, reference_t, rtol=1e-10, atol=1e-12) or not np.isclose(
                case_xi, reference_xi, rtol=0.0, atol=1e-12
            ):
                raise ValueError(f"case {case} has Q^2 or xi inconsistent with reference case {cases[0]}")
            coefficients_by_case[case], weights_by_z = [], []
            for z_index, z_value in enumerate(z_lattice):
                coefficients = np.stack([
                    physics.coefficient_matrix(kin, direction_sign * float(z_value))
                    for direction_sign in (1.0, -1.0)
                ])
                coefficients_by_case[case].append(coefficients)
                h_coeff, e_coeff = physics.he_coefficients(
                    source, sink[2], z_lattice=float(z_value),
                    spatial_extent=int(template.ensemble.L_s),
                    nucleon_mass_lattice=float(gpd_settings["nucleon_mass_lattice"]),
                    definition=str(gpd_settings.get("he_definition", "lorentz_invariant")),
                )
                weights = np.stack([h_coeff, e_coeff])
                if sink[2] < 0:
                    weights *= np.where(np.arange(8) % 2 == 0, 1.0, -1.0)
                for direction, direction_coefficients in enumerate(coefficients):
                    identifiable, rank = physics.identifiable_combinations(direction_coefficients, weights)
                    if not identifiable.all():
                        names = ", ".join(name for name, valid in zip(("H", "E"), identifiable) if not valid)
                        raise ValueError(
                            f"case {case}, direction={physics.DIRECTIONS[direction]}, z/a={z_value:g} "
                            f"cannot identify {names} (rank {rank})"
                        )
                weights_by_z.append(weights)
            weights_by_z = np.asarray(weights_by_z)
            amplitudes = np.stack([
                np.stack([
                    physics.decompose(
                        case_values[:, :, direction, z_index, :],
                        coefficients_by_case[case][z_index][direction],
                    )
                    for direction in range(len(physics.DIRECTIONS))
                ], axis=2)
                for z_index in range(len(z_lattice))
            ], axis=-2)
            fitted_amplitudes_by_case[case] = amplitudes
            if bool(gpd_settings.get("amplitude_phase", True)):
                amplitudes = physics.reference_amplitude_phase(
                    amplitudes,
                    z_lattice=z_lattice,
                    q3=sink[2] - source[2],
                    spatial_extent=int(template.ensemble.L_s),
                )
            amplitudes = physics.to_reference_convention(amplitudes, sink[2])
            he_by_case[case] = np.stack([
                np.stack([amplitudes[:, :, z_index, :] @ weights_by_z[z_index, 0],
                          amplitudes[:, :, z_index, :] @ weights_by_z[z_index, 1]], axis=1)
                for z_index in range(len(z_lattice))
            ], axis=-1)
        phase_diagnostics = {}
        for apply_i_phase in (False, True):
            phase_amplitudes = []
            for case in cases:
                if apply_i_phase == bool(gpd_settings.get("i_phase_correction", False)):
                    phase_amplitudes.append(fitted_amplitudes_by_case[case])
                else:
                    projected = unphased_case_values[case]
                    if apply_i_phase:
                        projected = physics.apply_i_phase(projected, channel_axis=-1)
                    phase_amplitudes.append(np.stack([
                        np.stack([
                            physics.decompose(
                                projected[:, :, direction, z_index, :],
                                coefficients_by_case[case][z_index][direction],
                            )
                            for direction in range(len(physics.DIRECTIONS))
                        ], axis=2)
                        for z_index in range(len(z_lattice))
                    ], axis=-2))
            local = np.stack(phase_amplitudes, axis=1)[:, :, :, :, z0_index, :][
                ..., list(physics.H_E_AMPLITUDES)
            ]
            sigma = sample_sdev(local.imag, str(context.manifest["metadata"]["resample_mode"]))
            pull = np.abs(local.imag.mean(axis=0)) / np.where(sigma > 0, sigma, np.inf)
            phase_diagnostics["with_i_phase" if apply_i_phase else "without_i_phase"] = {
                "fraction_amplitude_imag_above_3_sigma": float(np.mean(pull > 3.0)),
            }
        case_values_by_kinematic = np.stack([he_by_case[case] for case in cases], axis=1)
        case_consistency_z = np.flatnonzero((z_lattice > 0) & (z_lattice <= 8))
        case_consistency = []
        if len(cases) > 1:
            for gpd_index, gpd in enumerate(("H", "E")):
                for flavor_index, flavor in enumerate(flavors):
                    for part in ("real", "imag"):
                        values = getattr(
                            np.take(case_values_by_kinematic[:, :, gpd_index, flavor_index, :],
                                    case_consistency_z, axis=-1), part
                        )
                        for z_index, z_value in enumerate(z_lattice[case_consistency_z]):
                            chi2, dof, incompatible = physics.constant_quality(
                                values[:, :, z_index], str(context.manifest["metadata"]["resample_mode"])
                            )
                            case_consistency.append({
                                "gpd": gpd, "flavor": flavor, "part": part, "z": float(z_value),
                                "chi2": chi2, "dof": dof, "incompatible_null_modes": incompatible,
                            })
        he = case_values_by_kinematic.mean(axis=1)
        base = three_points[0]
        anchor = kinematics[cases[0]]
        attrs = {
            **base.attrs,
            "configuration_ids": json.dumps(context.state.get("correlator_configuration_ids", [])),
            "resample_group": str(context.state.get("correlator_resample_group", base.attrs.get("resample_group", ""))),
            "resample_id": base.attrs.get("resample_id", ""),
            "replica_frame_id": base.attrs.get("replica_frame_id", ""),
            "resample_lineage": base.attrs.get("resample_lineage", "{}"),
            "resample_mode": str(context.manifest["metadata"]["resample_mode"]),
            "quantity": "selected-case and direction-averaged H and E GPDs",
            "target_observable": "gpd",
            "observable": "gpd",
            "polarization": "unpolarized",
            "source_momentum": json.dumps(source_momenta[cases[0]]),
            "sink_momentum": json.dumps(sink_momenta[cases[0]]),
            "initial_momentum": json.dumps(source_momenta[cases[0]]),
            "final_momentum": json.dumps(sink_momenta[cases[0]]),
            "source_component": "both",
            "output_component": "both",
            "lattice_spacing_fm": lattice_spacing_fm,
            "z_unit": "fm",
            "coord_unit": "fm",
            "phase_convention": "Q200 PT z-direction symmetrization and selected-case averaging",
            "Pz_gev": float(anchor["P3"]),
            "momentum_gev": float(anchor["P3"]),
            "initial_energy_gev": float(anchor["Ei"]),
            "final_energy_gev": float(anchor["Ef"]),
            "transfer_momentum_gev": json.dumps([float(anchor[key]) for key in ("Qx", "Qy", "Qz")]),
            "xi": float(reference_xi),
            "t_gev2": float(reference_t),
            "Q2_gev2": float(-reference_t),
            "t_energy_source": "nucleon_dispersion",
            "gpd_case_momenta": json.dumps([
                {"case": case, "source": source_momenta[case], "sink": sink_momenta[case]} for case in cases
            ]),
            "gpd_case_count": len(cases),
            "gpd_case_ids": json.dumps(cases),
            "gpd_case_coverage": (
                "full_q200_orbit" if sorted(map(int, cases)) == list(range(1, 9)) else "selected_q200_subset"
            ),
            "he_definition": str(gpd_settings.get("he_definition", "lorentz_invariant")),
            "nucleon_mass_lattice": float(gpd_settings["nucleon_mass_lattice"]),
            "i_phase_correction": int(bool(gpd_settings.get("i_phase_correction", False))),
            "amplitude_phase": int(bool(gpd_settings.get("amplitude_phase", True))),
            "method": "lsqfit",
            "fitting_form": str(settings["fitting_form"]),
            "fit_scope": json.dumps(candidate["fit_scope"]),
            "gpd_fit_candidate": str(candidate["id"]),
            "sample_error_mode": application_kwargs["sample_error_mode"],
        }
        output = EnsembleData(
            base.ensemble, base.resample, list(he), ["gpd", "flavor", "z"],
            {"gpd": ["H", "E"], "flavor": flavors, "z": z_fm.tolist()},
            attrs=attrs, name="gpd_h_e",
        )
        output.array = output.array.assign_coords(resample=base.array.coords["resample"])
        return output, {"fits": preflight_fits}, {
            "fits": application_fits,
            "sample_failures": sample_failures,
            "n_failed_samples": len(sample_failures),
            "gpd_case_count": len(cases),
            "phase_diagnostics": phase_diagnostics,
            "case_consistency": case_consistency,
            "case_kinematics": {
                str(case): {
                    "source_momentum": source_momenta[case],
                    "sink_momentum": sink_momenta[case],
                    "Q2_gev2": float(-((kinematics[case]["Ef"] - kinematics[case]["Ei"]) ** 2
                                      - sum(kinematics[case][key] ** 2 for key in ("Qx", "Qy", "Qz")))),
                    "transfer_momentum_gev": [float(kinematics[case][key]) for key in ("Qx", "Qy", "Qz")],
                    "xi": float(physics.skewness(source_momenta[case], sink_momenta[case][2])),
                }
                for case in cases
            },
            "gpd_lane_count": len({
                (fit["gpd_case"], fit["gpd_channel"], fit["gpd_flavor"], fit["gpd_direction"])
                for fit in application_fits
            }),
        }
    log(f"Preflighting matrix candidate {candidate['id']} on the full z grid...")
    preflight_data, preflight_fit = fit_matrix_element_samples(
        correlators,
        **application_kwargs,
        tune_z=None,
        fit_samples=False,
    )
    if preflight_data is not None:
        raise RuntimeError("full-grid center preflight unexpectedly produced sample data")
    log(f"Running: full sample fits for matrix candidate {candidate['id']}...")
    data, application_fit = fit_matrix_element_samples(correlators, **application_kwargs)
    return data, preflight_fit, application_fit


def _usable_average_models(candidates: list[dict[str, object]], selected: dict[str, object]) -> list[dict[str, object]]:
    siblings = [
        candidate
        for candidate in models_on_dataset(candidates, selected)
        if not candidate.get("numerical_failure", False) and candidate.get("error") is None
    ]
    return siblings or [selected]


def run(context: ToolContext, *, candidate_id: str) -> dict[str, object]:
    """Select one candidate, write ``output.nc``, and finish the job."""
    lsqfit = context.params if context.params["analysis_method"] == "lsqfit" else None
    if not isinstance(lsqfit, dict):
        raise ValueError("publish_correlator_result is only available for lsqfit jobs")
    scope = parse_fit_scope(lsqfit["fit_scope"])
    candidates = [*context.state.get("spectrum_candidates", []), *context.state.get("matrix_element_candidates", [])]
    if scope.needs_pt3_data:
        state_windows = lsqfit.get("pt2_windows_non_forward") or [
            {"initial": window, "final": window} for window in lsqfit.get("pt2_windows", [])
        ]
        expected = {
            (
                pt2["initial"]["tmin"],
                pt2["initial"]["tmax"],
                pt2["final"]["tmin"],
                pt2["final"]["tmax"],
                int(pt3["tau_cut"]),
                tuple(int(value) for value in pt3["tsep_ls"]),
                nstate_key(nstate),
                float(width),
            )
            for pt2 in state_windows
            for pt3 in lsqfit["pt3_windows"]
            for nstate in nstate_combinations(context.params["nstate"], lsqfit["fit_scope"])
            for width in lsqfit["prior_width"]
        }
        observed = {
            (
                window["tmin"],
                window["tmax"],
                window.get("pt2_by_state", {}).get("final", window)["tmin"],
                window.get("pt2_by_state", {}).get("final", window)["tmax"],
                window["tau_min"],
                tuple(int(value) for value in candidate.get("tsep_values", [])),
                nstate_key(candidate["nstate"]) if candidate.get("nstate") is not None else None,
                candidate.get("prior_width"),
            )
            for candidate in candidates
            if candidate.get("observable") == "matrix_element"
            for window in [candidate["window"]]
        }
        missing = sorted(expected - observed)
        if missing:
            raise ValueError(
                f"all authored matrix-fit candidates must be evaluated before publishing; missing {missing[:3]}"
            )
    if scope.is_qda:
        expected_qda = {
            (
                nstate_key(nstate),
                float(width),
                int(window["tmin"]),
                int(window["tmax"]),
            )
            for nstate in nstate_combinations(context.params["nstate"], lsqfit["fit_scope"])
            for width in lsqfit["prior_width"]
            for window in lsqfit["pt2_windows"]
        }
        observed_qda = {
            (
                nstate_key(candidate["nstate"])
                if candidate.get("nstate") is not None
                else nstate_key(nstate_combinations(context.params["nstate"], lsqfit["fit_scope"])[0]),
                float(candidate.get("prior_width", lsqfit["prior_width"][0])),
                int(candidate["window"]["tmin"]),
                int(candidate["window"]["tmax"]),
            )
            for candidate in candidates
            if candidate.get("observable") == "matrix_element"
        }
        missing_qda = sorted(expected_qda - observed_qda)
        if missing_qda:
            raise ValueError(
                f"all authored qDA candidates must be evaluated before publishing; missing {missing_qda[:3]}"
            )
    by_id = {candidate["id"]: candidate for candidate in candidates}
    if candidate_id not in by_id:
        raise ValueError("candidate_id must name an existing candidate")
    matrix_candidates = [candidate for candidate in candidates if candidate.get("observable") == "matrix_element"]
    if matrix_candidates:
        deterministic, fallback = select_tuned_candidate(
            matrix_candidates,
            q_min=float(lsqfit["q_min"]),
        )
        selection_rule = f"robust_rule(min_Q_then_worst_chi2_dof, fallback_no_q_passing={fallback})"
    else:
        deterministic, fallback = select_spectrum_candidate(candidates, q_min=float(lsqfit["q_min"]))
        selection_rule = "highest_quality_then_lowest_chi2_dof_then_id"
    if candidate_id != deterministic["id"]:
        raise ValueError(f"candidate_id must be the deterministic best acceptable candidate '{deterministic['id']}'")
    selected = deterministic
    application_rejections: list[dict[str, object]] = []
    correlators = context.state.get("correlators")
    settings = lsqfit
    model_average = bool(lsqfit.get("model_average"))
    targets = _usable_average_models(candidates, selected) if model_average else [selected]
    artifact_source = selected
    combined_result: dict[str, object] | None = None
    needs_application = selected.get("observable") == "matrix_element"
    if needs_application:
        missing_data = any(not isinstance(candidate.get("data"), EnsembleData) for candidate in targets)
        if missing_data:
            if not isinstance(correlators, dict):
                raise RuntimeError("inspect_correlators must run before publishing a matrix-element model")
        for candidate in targets:
            if isinstance(candidate.get("data"), EnsembleData):
                continue
            try:
                if scope.is_qda:
                    data, preflight_fit, application_fit = _apply_qda_candidate(
                        context, candidate, settings=settings, correlators=correlators
                    )
                else:
                    data, preflight_fit, application_fit = _apply_ordinary_candidate(
                        context, candidate, settings=settings, correlators=correlators
                    )
            except FitNumericalError as exc:
                error = str(exc)
                candidate.update({"quality_passed": False, "numerical_failure": True, "error": error})
                application_rejections.append({"candidate_id": str(candidate["id"]), "error": error})
                if not model_average:
                    raise FitNumericalError(
                        f"selected candidate {candidate['id']} failed full-grid application: {error}"
                    ) from exc
                continue
            if not model_average and application_fit is not None and int(application_fit.get("n_failed_samples", 0)):
                error = f"{application_fit['n_failed_samples']} sample fit(s) failed numerically"
                candidate.update(
                    {
                        "quality_passed": False,
                        "numerical_failure": True,
                        "error": error,
                        "application_fit": application_fit,
                    }
                )
                application_rejections.append({"candidate_id": str(candidate["id"]), "error": error})
                raise FitNumericalError(f"selected candidate {candidate['id']} failed full-grid application: {error}")
            if not isinstance(data, EnsembleData) or application_fit is None:
                raise RuntimeError("full-grid matrix-element fitting produced no sample result")
            candidate["data"] = data
            candidate["preflight_fit"] = preflight_fit
            candidate["application_fit"] = application_fit
    applied = [candidate for candidate in targets if isinstance(candidate.get("data"), EnsembleData)]
    data = selected.get("data")
    if model_average and len(applied) > 1:
        try:
            combined_result = combine_matrix_samples(applied)
        except ValueError:
            combined_result = None
        if combined_result is not None:
            data = combined_result["data"]
            artifact_source = combined_result["primary_model"]
            selected = artifact_source
    elif not isinstance(data, EnsembleData) and applied:
        selected = applied[0]
        artifact_source = selected
        data = selected["data"]
    if combined_result is None and isinstance(data, EnsembleData):
        data.array.attrs["model_average"] = "true" if model_average else "false"
        data.array.attrs["selected_models"] = json.dumps([str(selected["id"])])
        data.array.attrs["model_weights"] = json.dumps([1.0])
    candidate_id = str(selected["id"])
    if not isinstance(data, EnsembleData):
        if model_average and needs_application:
            raise FitNumericalError("all averaged models failed full-grid application")
        raise TypeError("selected candidate has no EnsembleData result")
    weight_by_id = {str(selected["id"]): 1.0}
    averaged_ids = [str(selected["id"])]
    mean_weights: list[float] = [1.0]
    if combined_result is not None:
        mean_weights = [float(weight) for weight in combined_result["mean_weights"]]
        weight_by_id = {str(candidate["id"]): float(weight) for candidate, weight in zip(applied, mean_weights)}
        averaged_ids = [str(value) for value in combined_result["selected_models"]]
        primary_quality = combined_result["center_quality"][int(combined_result["primary_index"])]
        for key in ("Q", "chi2_dof", "logGBF"):
            if primary_quality.get(key) is not None:
                selected[key] = primary_quality[key]
    context.state["correlator_result"] = data
    target_observable = str(context.manifest["metadata"].get("target_observable", "")).lower()
    if target_observable:
        data.array.attrs["target_observable"] = target_observable
    fitting_form = str(settings["fitting_form"])
    data.array.attrs["fitting_form"] = fitting_form
    data.array.attrs["fitting_component"] = str(context.params["component"])
    has_nonforward_kinematics = target_observable == "gpd" or fitting_form.lower() == "nonbreit"
    if has_nonforward_kinematics:
        source_momentum = np.asarray(json.loads(data.attrs["source_momentum"]), dtype=float)
        sink_momentum = np.asarray(json.loads(data.attrs["sink_momentum"]), dtype=float)
        initial_pz = float(source_momentum[2] * data.ensemble.k_s)
        final_pz = float(sink_momentum[2] * data.ensemble.k_s)
        zero_momentum_reference = initial_pz == 0.0 and final_pz == 0.0
        xi = _longitudinal_skewness(
            initial_pz,
            final_pz,
            required=target_observable == "gpd" and not zero_momentum_reference,
        )
        if xi is not None:
            data.array.attrs["xi"] = xi
        if settings.get("decompose_gpd") is None:
            fits = selected.get("application_fit", {}).get("fits", [])
            energy_fits = [fit for fit in fits if fit.get("E0_i") is not None and fit.get("E0_f") is not None]
            source = settings.get("t_energy_source", "fit")
            if source == "pion_dispersion":
                if str(data.attrs.get("hadron", "")).lower() != "pion":
                    raise ValueError("pion_dispersion requires a pion matrix element")
                mpi, ks = float(data.ensemble.m_pi), float(data.ensemble.k_s)
                initial_energy = np.sqrt(mpi**2 + (ks * np.linalg.norm(source_momentum))**2)
                final_energy = np.sqrt(mpi**2 + (ks * np.linalg.norm(sink_momentum))**2)
            elif energy_fits:
                reference = min(energy_fits, key=lambda fit: (abs(float(fit["z"])), float(fit["z"])))
                energy_scale = HBAR_C_GEV_FM / float(data.ensemble.a_t)
                initial_energy = float(reference["E0_i"]) * energy_scale
                final_energy = float(reference["E0_f"]) * energy_scale
            if source == "pion_dispersion" or energy_fits:
                delta = sink_momentum - source_momentum
                delta_spatial_sq = float(data.ensemble.k_s)**2 * np.dot(delta, delta)
                data.array.attrs["t_energy_source"] = source
                data.array.attrs["initial_energy_gev"] = initial_energy
                data.array.attrs["final_energy_gev"] = final_energy
                data.array.attrs["t_gev2"] = (final_energy - initial_energy)**2 - delta_spatial_sq
            elif np.array_equal(source_momentum, sink_momentum):
                data.array.attrs["t_gev2"] = 0.0
    kinematic_label = kinematic_series_label(
        data.attrs,
        spacing_fm=getattr(data.ensemble, "a_s", None),
        fallback=context.job_id,
    )
    if target_observable == "tmd":
        data.array.attrs["output_component"] = str(context.params["component"])
    data.to_netcdf(context.artifact_directory / "output.nc")
    candidate_table = [
        {
            "candidate_id": candidate["id"],
            "method": candidate.get("method"),
            "fit_scope": candidate.get("fit_scope"),
            "window": candidate.get("window"),
            "tsep_values": candidate.get("tsep_values"),
            "nstate": candidate.get("nstate"),
            "prior_width": candidate.get("prior_width"),
            "correlator_rescale": candidate.get("correlator_rescale"),
            "quality_passed": candidate.get("quality_passed", True),
            "numerical_failure": candidate.get("numerical_failure", False),
            "model_weight": weight_by_id.get(str(candidate["id"]), 0.0),
            "averaged": str(candidate["id"]) in averaged_ids,
            **{
                key: candidate[key]
                for key in (
                    "effective_priors",
                    "fit_priors",
                    "inactive_prior_overrides",
                    "sample_prior_mode",
                    "error",
                    "failure_reasons",
                    "feasible_at_all_tune_z",
                    "tune_z_values",
                    "tune_z_diagnostics",
                    "n_failed_samples",
                    "n_data",
                    "n_params",
                    "chi2",
                    "dof",
                    "chi2_dof",
                    "Q",
                    "min_Q",
                    "worst_chi2_dof",
                    "max_chi2_dof",
                    "logGBF",
                    "aic",
                )
                if key in candidate
            },
        }
        for candidate in sorted(candidates, key=lambda item: str(item["id"]))
    ]
    fit_artifacts: list[str] = []
    sample_fit_quality: dict[str, object] = {}
    dispersion_energy: dict[str, object] = {}
    application_fit = artifact_source.get("application_fit")
    if isinstance(application_fit, dict):
        fit_result = write_fit_artifacts(
            job_id=context.job_id,
            selected=artifact_source,
            candidates=candidates,
            preflight_fit=artifact_source.get("preflight_fit"),
            application_fit=application_fit,
            application_rejections=application_rejections,
            artifact_directory=context.artifact_directory,
            component=str(context.params["component"]),
            q_min=float(settings["q_min"]),
            kinematic_label=kinematic_label,
            model_average=model_average,
            fit_model_weights=mean_weights,
            averaged_ids=averaged_ids,
        )
        fit_artifacts = list(fit_result.artifacts)
        sample_fit_quality = fit_result.sample_fit_quality
        dispersion_energy = fit_result.dispersion_energy
        artifact_source["application_fit"] = fit_result.application_fit
        if artifact_source is selected:
            selected["application_fit"] = fit_result.application_fit
    fallback_no_q_passing = bool(context.state.get("fallback_no_q_passing", fallback))
    diagnostics = {
        "candidate_id": candidate_id,
        "method": selected.get("method"),
        "selection_rule": selection_rule,
        "fallback_no_q_passing": fallback_no_q_passing,
        "model_average": model_average,
        "selected_models": averaged_ids,
        "fit_model_weights": mean_weights,
        "real_sys_sdev": combined_result.get("real_sys_sdev") if combined_result else None,
        "imag_sys_sdev": combined_result.get("imag_sys_sdev") if combined_result else None,
        "recommended_defaults": context.state.get("recommended_defaults", {}),
        "correlator_scale_inspection": context.state.get("correlator_scale_inspection", {}),
        "selected_preflight_fit": artifact_source.get("preflight_fit"),
        "selected_application_fit": artifact_source.get("application_fit"),
        "candidates": candidate_table,
        "sample_fit_quality": sample_fit_quality,
        "dispersion_energy": dispersion_energy,
        **{key: selected[key] for key in ("chi2", "dof", "chi2_dof", "Q", "aic") if key in selected},
    }
    (context.artifact_directory / "diagnostics").mkdir(exist_ok=True)
    (context.artifact_directory / "diagnostics" / "candidates.json").write_text(
        json.dumps(_json_ready(diagnostics), indent=2), encoding="utf-8"
    )
    plot_artifact = selected.get("plot_artifact")
    additional_plot_artifacts = []
    if plot_artifact is None:
        sample_error_mode = str(context.manifest["metadata"]["sample_error_mode"])
        if settings.get("decompose_gpd") is not None:
            z_over_a = np.asarray(data.coords["z"], dtype=float) / float(data.ensemble.a_s)
            gpd_label = (
                f"$Q^2={float(data.attrs['Q2_gev2']):.3g}\\,\\mathrm{{GeV}}^2$, "
                f"$\\xi={float(data.attrs['xi']):.3g}$, "
                f"$a={float(data.ensemble.a_s):.3g}\\,\\mathrm{{fm}}$"
            )
            components = {
                "re": ("real",),
                "im": ("imag",),
                "both": ("real", "imag"),
            }[str(context.params["component"])]
            for part in components:
                center = np.asarray(getattr(data, part).average(sample_error_mode), dtype=object)
                start_plot()
                for gpd_index, gpd in enumerate(data.coords["gpd"]):
                    for flavor_index, flavor in enumerate(data.coords["flavor"]):
                        errorline(
                            z_over_a,
                            center[gpd_index, flavor_index],
                            label=f"{gpd}, {flavor}, {gpd_label}",
                        )
                configure_plot(
                    xlabel=r"$z/a$",
                    ylabel=f"GPD H/E ({part})",
                    legend=True,
                    legend_below=True,
                )
                save_figure(context.artifact_directory / "plots" / f"result_{part}.pdf")
                if part != components[0]:
                    additional_plot_artifacts.append(f"plots/result_{part}.pdf")
            plot_artifact = f"plots/result_{components[0]}.pdf"
        else:
            plot_dim = "z" if "z" in data.dims else "state" if "state" in data.dims else data.dims[0]
            plot_samples = np.asarray(data.real.values if np.iscomplexobj(data.values) else data.values)
            plot_axis = data.array.dims.index(plot_dim)
            plot_samples = (
                np.moveaxis(plot_samples, plot_axis, 1)
                .reshape(data.n_sample, len(data.coords[plot_dim]), -1)
                .mean(axis=2)
            )
            plot_data = EnsembleData(
                data.ensemble,
                data.resample,
                list(plot_samples),
                [plot_dim],
                {plot_dim: data.coords[plot_dim]},
                attrs=data.attrs,
            )
            start_plot()
            errorline(
                data.coords[plot_dim],
                plot_data.average(sample_error_mode),
                label=kinematic_label,
            )
            xlabel = r"$z~/~a$" if plot_dim == "z" else plot_dim
            configure_plot(
                xlabel=xlabel,
                ylabel=str(data.name or "result").replace("_", " "),
                legend=has_nonforward_kinematics or target_observable in {"pdf", "da"},
                legend_below=target_observable == "gpd",
            )
            save_figure(context.artifact_directory / "plots" / "result.pdf")
            plot_artifact = "plots/result.pdf"
    artifacts = (
        ["output.nc", "diagnostics/candidates.json"] + ([plot_artifact] if plot_artifact else [])
        + additional_plot_artifacts + fit_artifacts
    )
    summary = {
        "stage_id": context.stage_id,
        "job_id": context.job_id,
        "result": str(data.name or "correlator_result"),
        "decisions": {
            "candidate_id": candidate_id,
            "method": selected.get("method"),
            "fit_scope": selected.get("fit_scope"),
            "model_average": model_average,
            "fallback_no_q_passing": fallback_no_q_passing,
        },
        "diagnostics": diagnostics,
        "artifacts": artifacts,
    }
    context.finish(data, summary)
    return {
        "summary": f"published {data.name or 'correlator result'}",
        "metrics": diagnostics,
        "state_keys": [],
        "artifacts": summary["artifacts"],
    }
