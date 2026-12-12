"""Correlator workflow with isolated typed fit-parameter recommendations."""

from __future__ import annotations

import copy
import json
from itertools import product
from typing import Any

import gvar as gv
import numpy as np

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.data import EnsembleData, sample_sdev
from lamet_agent.parallel import FitNumericalError
from scipy.stats import chi2 as chi2_distribution

from lamet_agent.ui import warning
from lamet_agent.stages.correlator_analysis._fit_matrix import run as fit_matrix
from lamet_agent.stages.correlator_analysis._fit_qda import run as fit_qda
from lamet_agent.stages.correlator_analysis._fit_spectrum import run as fit_spectrum
from lamet_agent.stages.correlator_analysis._inspection import run as inspect
from lamet_agent.stages.correlator_analysis._lanczos import run as run_lanczos
from lamet_agent.stages.correlator_analysis._lanczos_inspection import run as inspect_lanczos
from lamet_agent.stages.correlator_analysis._publish import run as publish
from lamet_agent.stages.correlator_analysis._selection import select_spectrum_candidate, select_tuned_candidate
from lamet_agent.stages.correlator_analysis._scope import nstate_combinations, parse_fit_scope
from lamet_agent.stages.correlator_analysis import physics
from lamet_agent.stages.correlator_analysis.physics import fit_matrix_element_samples
from lamet_agent.stages.correlator_analysis.ask import initial, revise
from lamet_agent.stages.correlator_analysis._gpd_input import (
    decomposition_settings,
    fit_projected_gpd,
    gpd_three_points,
    gpd_two_points,
)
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


def quality_diagnostics(prefix: str, results: list) -> dict[str, int | float | None]:
    compatible = [(chi2, dof) for chi2, dof, _ in results if chi2 is not None]
    reduced = [chi2 / dof for chi2, dof in compatible if dof > 0]
    return {
        f"{prefix}_comparisons": len(results),
        f"{prefix}_incompatible_null_modes": sum(incompatible for _, _, incompatible in results),
        f"{prefix}_zero_dof": sum(dof == 0 for _, dof, _ in results),
        f"{prefix}_max_effective_dof": max((dof for _, dof, _ in results), default=0),
        f"{prefix}_median_chi2_dof": float(np.median(reduced)) if reduced else None,
        f"{prefix}_p_below_0p05": sum(bool(chi2_distribution.sf(chi2, dof) < 0.05) for chi2, dof in compatible),
    }


def run(context: ToolContext, session: LlmSession) -> None:
    """Scan authored candidates, then revise until quality passes or the job budget is spent."""
    if context.params["analysis_method"] == "lanczos":
        inspect_lanczos(context)
        run_lanczos(context)
        return

    gpd_settings = decomposition_settings(context.params)
    if gpd_settings is not None:
        joint_fit = context.params["analysis_method"] == "lsqfit"
        data = ensure_correlators(context)
        three = [item for item in data.values() if item.attrs.get("correlator_type") == "three_point"]
        two = [item for item in data.values() if item.attrs.get("correlator_type") == "two_point"]
        if not three:
            raise ValueError("Q200 requires three-point inputs")
        if any(str(item.attrs.get("gfix", "gi")).lower() != "gi" for item in three):
            raise ValueError("Q200 requires gauge-invariant correlators")
        if any(str(item.attrs.get("polarization", "unpolarized")).lower() != "unpolarized" for item in three):
            raise ValueError("Q200 H/E decomposition supports only unpolarized vector GPD inputs")
        if any(
            item.attrs.get("kernel_operator") is not None
            and str(item.attrs["kernel_operator"]).lower() != "gt"
            for item in three
        ):
            raise ValueError("Q200 H/E decomposition supports only the gamma-t operator")
        if (str(context.manifest["metadata"].get("parton", "quark")).lower() != "quark"
                or any(item.attrs.get("parton") is not None and str(item.attrs["parton"]).lower() != "quark"
                       for item in three)):
            raise ValueError("Q200 H/E decomposition supports only quark GPDs")
        cases = sorted({int(item.attrs["gpd_case"]) for item in three})
        kinematic_keys = ("source_momentum", "sink_momentum")
        anchor = next(item for item in three if int(item.attrs["gpd_case"]) == cases[0])
        anchor_source, anchor_sink = (tuple(json.loads(anchor.attrs[key])) for key in kinematic_keys)
        if anchor_source[2] != anchor_sink[2] or anchor_sink[2] <= 0:
            raise ValueError("Q200 decomposition requires a positive-boost first case with xi=0")
        if joint_fit:
            candidate_specs = list(product(
                nstate_combinations(context.params["nstate"], context.params["fit_scope"]),
                context.params["prior_width"],
                context.params["pt2_windows"],
                context.params["pt3_windows"],
            ))
            fit_candidates = [
                {
                    "id": f"gpd_{index + 1:03d}",
                    "nstate": dict(nstate),
                    "prior_width": float(prior_width),
                    "pt2_window": dict(pt2_window),
                    "pt3_window": dict(pt3_window),
                    "metrics": [],
                }
                for index, (nstate, prior_width, pt2_window, pt3_window) in enumerate(candidate_specs)
            ]
            window = fit_candidates[0]["pt3_window"]
            tsep, = window["tsep_ls"]
            tau_cut = int(window["tau_cut"])
        else:
            tau_cut, tsep = int(context.params["tau_cut"]), int(context.params["tsep"])
        lattice_spacing_fm = float(three[0].ensemble.a_s)
        spatial_extent = int(three[0].ensemble.L_s)
        tau = physics.plateau_window(tsep, tau_cut)
        flavors = [str(value) for value in gpd_settings.get("flavors", physics.FLAVORS)]
        flavor_indices = [physics.FLAVORS.index(value) for value in flavors]
        source_momenta, sink_momenta, kinematics, matrix_elements, unphased_matrix_elements = {}, {}, {}, [], []
        reference_z_coords = None
        resample_mode = str(context.manifest["metadata"]["resample_mode"])
        he_definition = str(gpd_settings.get("he_definition", "lorentz_invariant"))
        phase_applied = bool(gpd_settings.get("i_phase_correction", False))
        h_coeff, e_coeff = physics.he_coefficients(
            anchor_source, anchor_sink[2], spatial_extent=spatial_extent,
            nucleon_mass_lattice=float(gpd_settings["nucleon_mass_lattice"]), definition=he_definition,
        )
        plateau_quality = []
        fit_metrics = []
        projected_by_case = {}
        coefficients_by_case = {}
        amplitude_ranks = []
        kinematic_cases = []
        for case in cases:
            case_records = [item for item in three if int(item.attrs["gpd_case"]) == case]
            reference = case_records[0]
            source, sink = (tuple(json.loads(reference.attrs[key])) for key in kinematic_keys)
            if any(item.attrs[key] != reference.attrs[key] for item in case_records for key in kinematic_keys):
                raise ValueError(f"case {case} has inconsistent source or sink momenta")
            if (sink[:2] != (0, 0) or source[2] != sink[2] or abs(sink[2]) != anchor_sink[2]
                    or sum(p * p for p in source[:2]) != sum(p * p for p in anchor_source[:2])):
                raise ValueError(f"case {case} is outside the selected Q200 xi=0 asymmetric-frame kinematics")
            z_coords = list(reference.coords["z"])
            if reference_z_coords is None:
                reference_z_coords = z_coords
            if (z_coords != reference_z_coords or not z_coords or z_coords[0] != 0
                    or np.any(np.diff(z_coords) <= 0)):
                raise ValueError("GPD cases must share one increasing z grid starting at zero")
            source_momenta[case], sink_momenta[case] = source, sink
            kinematic_cases.append({"case": case, "source": source, "sink": sink})
            source_2pt, sink_2pt = gpd_two_points(two, case, source, sink)
            complex_3pt = gpd_three_points(case_records, tsep, z_coords)[:, :, flavor_indices]
            if any(list(item.coords["t"][:tsep + 1]) != list(range(tsep + 1)) for item in (source_2pt, sink_2pt)):
                raise ValueError(f"case {case} requires two-point times 0..tsep")
            factor = physics.ratio_factor(np.asarray(source_2pt.values).real, np.asarray(sink_2pt.values).real, tsep)
            raw_ratios = complex_3pt * factor[:, None, None, None, :, None]
            ratios = physics.apply_i_phase(raw_ratios, channel_axis=1) if phase_applied else raw_ratios
            if joint_fit:
                for candidate in fit_candidates:
                    _, metrics = fit_projected_gpd(
                        context, source_2pt, sink_2pt, reference, complex_3pt, z_coords, tsep,
                        int(candidate["pt3_window"]["tau_cut"]), pt2_window=candidate["pt2_window"],
                        n_states=candidate["nstate"], prior_width=candidate["prior_width"], fit_samples=False,
                    )
                    candidate["metrics"].extend(metrics)
            else:
                unphased = physics.plateau_average(raw_ratios, tau, resample_mode)
                projected = physics.plateau_average(ratios, tau, resample_mode) if phase_applied else unphased
                projected_by_case[case] = (unphased, projected)
                window = np.take(ratios, tau, axis=-2).swapaxes(-2, -1).reshape(len(ratios), -1, len(tau))
                if not np.isfinite(window).all():
                    raise ValueError(f"case {case} has nonfinite ratios in the selected plateau")
                for part in (window.real, window.imag):
                    for component in part.transpose(1, 0, 2):
                        plateau_quality.append(physics.constant_quality(component, resample_mode))
            kin = physics.kinematics_gev(
                source, sink[2], lattice_spacing_fm=lattice_spacing_fm,
                spatial_extent=spatial_extent, nucleon_mass_lattice=float(gpd_settings["nucleon_mass_lattice"]),
            )
            kinematics[case] = kin
            coefficients = physics.coefficient_matrix(kin)
            # The negative-boost convention multiplies alternating amplitudes by -1.
            weights = np.stack([h_coeff, e_coeff])
            if sink[2] < 0:
                weights *= np.where(np.arange(8) % 2 == 0, 1.0, -1.0)
            identifiable, rank = physics.identifiable_combinations(coefficients, weights)
            if not identifiable.all():
                names = ", ".join(name for name, valid in zip(("H", "E"), identifiable) if not valid)
                raise ValueError(f"case {case} Pi={source} Pf={sink} cannot identify {names} (rank {rank})")
            amplitude_ranks.append(rank)
            coefficients_by_case[case] = coefficients
        if joint_fit:
            selectable = []
            for candidate in fit_candidates:
                metrics = candidate["metrics"]
                selectable.append({
                    "id": candidate["id"],
                    "nstate": candidate["nstate"],
                    "prior_width": candidate["prior_width"],
                    "pt2_window": candidate["pt2_window"],
                    "pt3_window": candidate["pt3_window"],
                    "feasible_at_all_tune_z": True,
                    "numerical_failure": False,
                    "min_Q": min(item["min_Q"] for item in metrics),
                    "worst_chi2_dof": max(item["max_chi2_dof"] for item in metrics),
                    "n_data": min(item["n_data"] for item in metrics),
                    "n_params": max(item["n_params"] for item in metrics),
                })
            selected, fallback = select_tuned_candidate(selectable, q_min=float(context.params["q_min"]))
            selected_candidate = next(item for item in fit_candidates if item["id"] == selected["id"])
            tau_cut = int(selected_candidate["pt3_window"]["tau_cut"])
            tau = physics.plateau_window(tsep, tau_cut)
            for case in cases:
                case_records = [item for item in three if int(item.attrs["gpd_case"]) == case]
                reference = case_records[0]
                source, sink = source_momenta[case], sink_momenta[case]
                source_2pt, sink_2pt = gpd_two_points(two, case, source, sink)
                complex_3pt = gpd_three_points(case_records, tsep, reference_z_coords)[:, :, flavor_indices]
                factor = physics.ratio_factor(
                    np.asarray(source_2pt.values).real, np.asarray(sink_2pt.values).real, tsep
                )
                ratios = complex_3pt * factor[:, None, None, None, :, None]
                ratios = physics.apply_i_phase(ratios, channel_axis=1) if phase_applied else ratios
                window = np.take(ratios, tau, axis=-2).swapaxes(-2, -1).reshape(len(ratios), -1, len(tau))
                if not np.isfinite(window).all():
                    raise ValueError(f"case {case} has nonfinite ratios in the selected plateau")
                for part in (window.real, window.imag):
                    for component in part.transpose(1, 0, 2):
                        plateau_quality.append(physics.constant_quality(component, resample_mode))
                unphased, metrics = fit_projected_gpd(
                    context, source_2pt, sink_2pt, reference, complex_3pt, reference_z_coords, tsep, tau_cut,
                    pt2_window=selected_candidate["pt2_window"], n_states=selected_candidate["nstate"],
                    prior_width=selected_candidate["prior_width"], fit_samples=True,
                )
                fit_metrics.extend(metrics)
                projected_by_case[case] = (
                    unphased,
                    physics.apply_i_phase(unphased, channel_axis=1) if phase_applied else unphased,
                )
            context.state["gpd_fit_selection"] = {
                "candidate_count": len(selectable),
                "selected_candidate_id": selected["id"],
                "fallback_no_q_passing": fallback,
                "parameters": {
                    "nstate": selected["nstate"],
                    "prior_width": selected["prior_width"],
                    "pt2_window": selected["pt2_window"],
                    "pt3_window": selected["pt3_window"],
                },
            }
        for case in cases:
            unphased, projected = projected_by_case[case]
            unphased_matrix_elements.append(np.moveaxis(unphased, 1, -1))
            matrix_elements.append(physics.decompose(np.moveaxis(projected, 1, -1), coefficients_by_case[case]))
        amps = np.stack(matrix_elements, axis=1)
        z_lattice = np.asarray(reference_z_coords, dtype=float)
        z0_index = int(np.flatnonzero(np.isclose(z_lattice, 0.0, rtol=0.0, atol=1e-12))[0])
        case_consistency_z = np.flatnonzero((z_lattice > 0) & (z_lattice <= 8))
        phased_cases = []
        for case_index, case in enumerate(cases):
            current = amps[:, case_index]
            if gpd_settings.get("amplitude_phase", True):
                q3 = sink_momenta[case][2] - source_momenta[case][2]
                current = physics.reference_amplitude_phase(
                    current, q3=q3, spatial_extent=spatial_extent, z_lattice=z_lattice
                )
            phased_cases.append(physics.to_reference_convention(current, sink_momenta[case][2]))
        amplitudes = np.stack(phased_cases, axis=1)
        amps_average = amplitudes.mean(axis=1)
        he = np.stack([amps_average @ h_coeff, amps_average @ e_coeff], axis=1)
        he_by_case = np.stack([amplitudes @ h_coeff, amplitudes @ e_coeff], axis=1)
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
        case_quality = []
        for gpd_index in range(2):
            for flavor_index in range(len(flavors)):
                for part in ("real", "imag"):
                    values = getattr(
                        np.take(he_by_case[:, gpd_index, :, flavor_index, :], case_consistency_z, axis=-1), part
                    )
                    for z_index in range(values.shape[-1]):
                        replicas = values[:, :, z_index]
                        if len(cases) > 1:
                            case_quality.append(physics.constant_quality(replicas, resample_mode))
        base = three[0]
        z_fm = z_lattice * lattice_spacing_fm
        anchor_kin = kinematics[cases[0]]
        transfer_gev2 = (anchor_kin["Ef"] - anchor_kin["Ei"]) ** 2 - sum(
            anchor_kin[key] ** 2 for key in ("Qx", "Qy", "Qz")
        )
        attrs = {
            **base.attrs,
            "quantity": "case- and direction-averaged H and E GPDs",
            "target_observable": "gpd",
            "observable": "gpd",
            "polarization": "unpolarized",
            "source_momentum": json.dumps(anchor_source),
            "sink_momentum": json.dumps(anchor_sink),
            "kernel_operator": "gt",
            "parton": str(context.manifest["metadata"].get("parton", "quark")),
            "source_component": "both",
            "output_component": "both",
            "lattice_spacing_fm": lattice_spacing_fm,
            "z_unit": "fm",
            "coord_unit": "fm",
            "Pz_gev": float(kinematics[cases[0]]["P3"]),
            "xi": float(physics.skewness(anchor_source, anchor_sink[2])),
            "t_gev2": float(transfer_gev2),
            "t_energy_source": "nucleon_dispersion",
            "initial_momentum": json.dumps(list(anchor_source)),
            "final_momentum": json.dumps(list(anchor_sink)),
            "initial_momentum_gev": float(anchor_source[2] * base.ensemble.k_s),
            "final_momentum_gev": float(anchor_sink[2] * base.ensemble.k_s),
            "momentum_gev": float(kinematics[cases[0]]["P3"]),
            "phase_momentum_source": "ensemble_discrete_momentum",
            "phase_transfer_gpd": "barpsi_at_0",
            "phase_convention": "Q200 direction and case averaging",
            "i_phase_correction": int(phase_applied),
            "amplitude_phase": int(bool(gpd_settings.get("amplitude_phase", True))),
            "gpd_case_momenta": json.dumps(kinematic_cases),
            "he_definition": he_definition,
            "gpd_matrix_element_method": "nonbreit_joint_fit" if joint_fit else "plateau",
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
        output.array = output.array.assign_coords(resample=base.array.coords["resample"])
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
        from lamet_agent.stages._reporting import kinematic_series_label

        kinematic_label = kinematic_series_label(
            output.attrs,
            spacing_fm=getattr(output.ensemble, "a_s", None),
            fallback=context.job_id,
        )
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
                        label=f"{gpd}, {flavor}, {kinematic_label}",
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
        if fit_metrics:
            summary_values.update({
                "joint_fit_count": len(fit_metrics),
                "joint_fit_min_Q": min(fit["min_Q"] for fit in fit_metrics),
                "joint_fit_max_chi2_dof": max(fit["max_chi2_dof"] for fit in fit_metrics),
            })
            summary_values["gpd_fit_candidate_count"] = context.state["gpd_fit_selection"]["candidate_count"]
            summary_values["gpd_fit_selected_candidate_id"] = context.state["gpd_fit_selection"][
                "selected_candidate_id"
            ]
        context.finish(
            output,
            {
                "stage_id": context.stage_id,
                "job_id": context.job_id,
                "result": "gpd_h_e",
                "decisions": {
                    "method": "gpd_decomposition",
                    "matrix_element_method": "nonbreit_joint_fit" if joint_fit else "plateau",
                    "tsep": tsep,
                    "tau_cut": tau_cut,
                    "plateau_tau": [int(tau[0]), int(tau[-1])],
                    **({"fit_candidate": context.state["gpd_fit_selection"]} if joint_fit else {}),
                },
                "diagnostics": {
                    **summary_values,
                    "amplitude_rank_min": min(amplitude_ranks),
                    **quality_diagnostics("plateau", plateau_quality),
                    **quality_diagnostics("case_consistency", case_quality),
                    "plateau_tau_min": int(tau[0]),
                    "plateau_tau_max": int(tau[-1]),
                    "phase_correction_applied": phase_applied,
                    "phase_check_current_fraction_amplitude_imag_above_3_sigma": phase_diagnostics[
                        "with_i_phase" if phase_applied else "without_i_phase"
                    ]["fraction_amplitude_imag_above_3_sigma"],
                    "phase_check_other_fraction_amplitude_imag_above_3_sigma": phase_diagnostics[
                        "without_i_phase" if phase_applied else "with_i_phase"
                    ]["fraction_amplitude_imag_above_3_sigma"],
                    "phase_check_computed": True,
                    "case_consistency_computed": bool(case_quality),
                    "phase_correction": phase_applied,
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
