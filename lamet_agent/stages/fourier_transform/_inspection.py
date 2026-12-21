"""Inspect signed-z coverage and signal/noise before tail fitting."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from numbers import Real
from typing import Any

import numpy as np

from lamet_agent.agent import ToolContext
from lamet_agent.data import merge_sample_lineage
from lamet_agent.kernels.implementation import HBAR_C_GEV_FM
from lamet_agent.stages._kinematics import _longitudinal_skewness
from lamet_agent.stages.fourier_transform.physics import (
    _NUCLEON_HADRONS,
    bind_sample_error_mode,
    complete_signed_z,
    load_data,
    prepare_tmdwf_projection,
)


TAIL_MIN_ZMIN_FM = 0.5


def shifted_zmin_fm(value: float, offset: int, z_grid_step_fm: float) -> float:
    return round(float(value) + offset * z_grid_step_fm, 12)


def effective_zmin_fm(context: ToolContext, z_grid_step_fm: float) -> list[float]:
    """Shift each lower boundary by the requested number of measured z-grid intervals."""
    offset = int(context.params["tail_window_step_offset"])
    lower = [shifted_zmin_fm(value, offset, z_grid_step_fm) for value in context.params["zmin_fm"]]
    target = str(context.manifest["metadata"]["target_observable"]).lower()
    minimum = TAIL_MIN_ZMIN_FM
    if target == "gpd":
        minimum = float(context.params.get("gpd_min_zmin_fm", minimum))
    if any(value < minimum for value in lower):
        raise ValueError(
            f"Fourier tail fits require effective zmin_fm >= {minimum:g} fm after tail_window_step_offset"
        )
    return lower


def derive_conventions(attrs: Mapping[str, object], *, target_observable: str, sector: str) -> dict[str, object]:
    """Return the conventions selected implicitly by the reference pipeline."""
    target = str(target_observable).lower()
    parton = str(attrs.get("parton", "")).lower()
    gfix = str(attrs.get("gfix", "")).upper()
    polarization = str(attrs.get("polarization", "")).lower()
    if parton != "quark":
        raise ValueError("the migrated Fourier examples require parton='quark' provenance")
    if gfix not in {"GI", "CG"}:
        raise ValueError("Fourier input must carry GI or CG gfix provenance")
    if target in {"da", "tmdwf"}:
        if target == "tmdwf" and (
            gfix != "GI"
            or attrs.get("phase_convention") != "endpoint_from_even_midpoint"
            or attrs.get("renormalization_scheme") != "tmdwf_wilson_loop"
            or attrs.get("tmdwf_projection") not in {"real", "imag"}
        ):
            raise ValueError("GI TMDWF Fourier input requires a Wilson-renormalized midpoint projection")
        if sector != "full":
            raise ValueError("DA Fourier transformation requires sector='full'")
        source_component, output_scale = "both", 1.0
    elif target in {"pdf", "gpd"} and polarization not in {"unpolarized", "helicity", "transversity"}:
        raise ValueError(f"{target.upper()} Fourier input must carry supported polarization provenance")
    elif target == "pdf":
        try:
            source_component, output_scale = {
                "valence": ("im" if polarization == "helicity" else "re", 2.0),
                "singlet": ("re" if polarization == "helicity" else "im", 2.0),
                "full": ("both", 1.0),
            }[sector]
        except KeyError as exc:
            raise ValueError("PDF Fourier sector must be valence, singlet, or full") from exc
    elif target == "gpd":
        if sector not in {"sea", "valence", "singlet", "full"}:
            raise ValueError("GPD Fourier sector must be sea, valence, singlet, or full")
        source_component, output_scale = str(attrs.get("fitting_component", attrs.get("source_component", "both"))), 1.0
    else:
        raise ValueError("the migrated Fourier conventions support PDF, DA, and GPD targets")
    return {
        "parton": parton,
        "gfix": gfix,
        "symmetry": {"real": "even", "imag": "odd"},
        "transform": {"phase_sign": 1, "x_shift": 0.0, "prefactor": "pz_over_2pi"},
        "tail_models": ["gi_nla" if gfix == "GI" else "cg_nla"],
        "source_component": source_component,
        "output_scale": output_scale,
    }


def _momentum_vector(data: Any, key: str) -> tuple[int, int, int]:
    value = data.attrs.get(key)
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"Fourier GPD input requires {key} provenance")
    return tuple(int(component) for component in value)


def _rephase_measured_gpd(data: Any, *, target_phase: str, delta_momentum_gev: float) -> Any:
    """Convert a GPD on its measured grid between the documented endpoint phases."""
    shifts = {"barpsi_at_0": 0.0, "mid_at_0": 0.5 * float(delta_momentum_gev), "psi_at_0": float(delta_momentum_gev)}
    # This is the existing raw-input convention used by the GPD tail model when
    # no source phase attr is present; the requested phase is applied below.
    source_phase = str(data.attrs.get("phase_transfer_gpd", "barpsi_at_0"))
    if source_phase not in shifts or target_phase not in shifts:
        raise ValueError("phase_transfer_gpd must be mid_at_0, barpsi_at_0, or psi_at_0")
    if not math.isfinite(float(delta_momentum_gev)):
        raise ValueError("GPD delta momentum must be finite before phase conversion")
    z = np.asarray(data.coords["z"], dtype=float)
    z_axis = data.dims.index("z")
    shape = [1] * len(data.dims)
    shape[z_axis] = z.size
    phase_delta = shifts[target_phase] - shifts[source_phase]
    phase = np.exp(1j * phase_delta * z / HBAR_C_GEV_FM).reshape(shape)
    result = data.copy(deep=False)
    result.array = data.array.copy(data=np.asarray(data.values) * phase)
    result.array.attrs["phase_transfer_gpd"] = target_phase
    return result


def _gpd_signed_pair(
    primary: Any,
    partner: Any,
    *,
    phase_transfer_gpd: str,
    delta_momentum_gev: float,
    positive_only: bool = False,
) -> Any:
    """Combine eligible pion flows at the midpoint before conjugate reflection."""
    if primary.dims != ["z"] or partner.dims != ["z"]:
        raise ValueError("GPD Fourier inputs must have exactly one z dimension")
    if primary.ensemble != partner.ensemble or primary.resample != partner.resample:
        raise ValueError("GPD input and hermitian_partner must share ensemble and resampling")
    z = np.asarray(primary.coords["z"], dtype=float)
    partner_z = np.asarray(partner.coords["z"], dtype=float)
    if z.shape != partner_z.shape or not np.allclose(z, partner_z, rtol=0.0, atol=1e-12):
        raise ValueError("GPD input and hermitian_partner must share the z grid")
    if phase_transfer_gpd not in {"mid_at_0", "barpsi_at_0", "psi_at_0"}:
        raise ValueError("phase_transfer_gpd must be mid_at_0, barpsi_at_0, or psi_at_0")
    positive_indices = np.where(z >= 0)[0]
    positive_z = z[positive_indices]
    if positive_z.size < 2 or np.any(np.diff(positive_z) <= 0):
        raise ValueError("GPD paired completion requires at least two nonnegative z points")
    completion = "gpd_same_flow_conjugation"
    lineage = merge_sample_lineage(primary, partner)
    # The psi-at-origin branch exchanges conjugate flows in the bar-psi convention.
    origin = "mid_at_0" if phase_transfer_gpd == "mid_at_0" else "barpsi_at_0"
    primary = _rephase_measured_gpd(primary, target_phase=origin, delta_momentum_gev=delta_momentum_gev)
    partner = _rephase_measured_gpd(partner, target_phase=origin, delta_momentum_gev=-delta_momentum_gev)
    result = primary.at("z", positive_z.tolist())
    target = np.array(result.values, dtype=complex, copy=True)
    exchanged = np.asarray(partner.values)[:, positive_indices]
    if phase_transfer_gpd == "mid_at_0" and delta_momentum_gev and all(
        flow.attrs.get("hadron") == "pion" and flow.attrs.get("polarization") == "unpolarized"
        for flow in (primary, partner)
    ):
        target = exchanged = 0.5 * (target + exchanged)
        completion = "gpd_midpoint_average"
    elif phase_transfer_gpd == "psi_at_0":
        target, exchanged = exchanged.conj(), target.conj()
    if np.isclose(positive_z[0], 0.0):
        target[:, 0] = 0.5 * (target[:, 0].real + exchanged[:, 0].real)
    result.array = result.array.copy(data=target)
    if not positive_only:
        result = complete_signed_z(result, {"real": "even", "imag": "odd"})
        result.array.attrs["symmetry"] = json.dumps({"real": "explicit", "imag": "explicit"}, sort_keys=True)
    result.array = result.array.assign_coords(resample=primary.array.coords["resample"])
    result.array.attrs.update(
        lineage, signed_z_completion=completion, phase_transfer_gpd=phase_transfer_gpd,
        hermitian_partner_id=str(partner.attrs.get("correlator_id", partner.name or "")),
        delta_momentum_gev=float(delta_momentum_gev), gpd_completion_mode="paired_flow",
    )
    return result


def prepare(context: ToolContext) -> tuple[Any, float | None]:
    """Load and complete the coordinate-space input without requiring fit ranges."""
    existing = context.state.get("fourier_input")
    inspection = context.state.get("tail_inspection")
    if existing is not None and isinstance(inspection, dict):
        existing = bind_sample_error_mode(existing, context.manifest["metadata"])
        context.state["fourier_input"] = existing
        return existing, float(inspection["z_grid_step_fm"])
    value = context.inputs["input"]
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError("Fourier input accepts one source")
        value = value[0]
    data = bind_sample_error_mode(load_data(value), context.manifest["metadata"])
    target = str(context.manifest["metadata"]["target_observable"]).lower()
    bg = getattr(context, "params", {}).get("method") == "backus_gilbert"
    if not bg and target in {"pdf", "gpd"}:
        hadron = str(data.attrs.get("hadron", "")).strip().lower()
        if hadron != "pion" and hadron not in _NUCLEON_HADRONS:
            allowed = ", ".join(sorted({"pion", *_NUCLEON_HADRONS}))
            raise ValueError(
                f"Fourier input hadron must be one of {allowed} for {target.upper()} tails; "
                f"got {hadron or '<missing>'}"
            )
    if target == "gpd":
        gpd_components = data.coords.get("gpd", [])
        if gpd_components and context.params["gpd_component"] != "all":
            data = data.at("gpd", context.params["gpd_component"])
            data.array.attrs["gpd_component"] = context.params["gpd_component"]
        if "flavor" in data.dims and context.params["gpd_flavor"] != "all":
            data = data.at("flavor", context.params["gpd_flavor"])
            data.array.attrs["gpd_flavor"] = context.params["gpd_flavor"]
        source_momentum = _momentum_vector(data, "source_momentum")
        sink_momentum = _momentum_vector(data, "sink_momentum")
        initial_pz = float(source_momentum[2] * data.ensemble.k_s)
        final_pz = float(sink_momentum[2] * data.ensemble.k_s)
        delta_momentum = float((sink_momentum[2] - source_momentum[2]) * data.ensemble.k_s)
        average_momentum = 0.5 * (final_pz + initial_pz)
        xi_value = data.attrs.get("xi")
        t_value = data.attrs.get("t_gev2")
        attrs = data.array.attrs
        attrs.pop("t_gev2", None)
        attrs.update(
            {
                "initial_momentum": json.dumps(source_momentum),
                "final_momentum": json.dumps(sink_momentum),
                "initial_momentum_gev": initial_pz,
                "final_momentum_gev": final_pz,
                "delta_momentum_gev": delta_momentum,
                "phase_momentum_source": "ensemble_discrete_momentum",
                "momentum_gev": average_momentum,
                "Pz_gev": average_momentum,
                "xi": float(xi_value)
                if isinstance(xi_value, Real)
                and not isinstance(xi_value, bool)
                and math.isfinite(float(xi_value))
                else _longitudinal_skewness(initial_pz, final_pz),
            }
        )
        if isinstance(t_value, Real) and not isinstance(t_value, bool):
            attrs["t_gev2"] = float(t_value)
        elif np.array_equal(source_momentum, sink_momentum):
            attrs["t_gev2"] = 0.0
        elif str(data.attrs.get("hadron", "")).strip().lower() == "pion":
            initial_energy = np.sqrt(
                float(data.ensemble.m_pi) ** 2 + (float(data.ensemble.k_s) * np.linalg.norm(source_momentum)) ** 2
            )
            final_energy = np.sqrt(
                float(data.ensemble.m_pi) ** 2 + (float(data.ensemble.k_s) * np.linalg.norm(sink_momentum)) ** 2
            )
            delta_spatial_sq = (float(data.ensemble.k_s) ** 2) * sum(
                (sink - source) ** 2 for sink, source in zip(sink_momentum, source_momentum)
            )
            attrs["t_gev2"] = float((final_energy - initial_energy) ** 2 - delta_spatial_sq)
            attrs["t_energy_source"] = "pion_dispersion"
        partner_value = context.inputs.get("hermitian_partner")
        source_phase = str(attrs.get("phase_transfer_gpd", "barpsi_at_0"))
        target_phase = str(context.params.get("phase_transfer_gpd", source_phase))
        if partner_value is not None:
            partner = bind_sample_error_mode(load_data(partner_value), context.manifest["metadata"])
            if "gpd" in partner.dims and context.params["gpd_component"] != "all":
                partner = partner.at("gpd", context.params["gpd_component"])
                partner.array.attrs["gpd_component"] = context.params["gpd_component"]
            if "flavor" in partner.dims and context.params["gpd_flavor"] != "all":
                partner = partner.at("flavor", context.params["gpd_flavor"])
                partner.array.attrs["gpd_flavor"] = context.params["gpd_flavor"]
            if partner.attrs.get("coord_unit") != "fm":
                raise ValueError("GPD hermitian_partner coordinates must be in fm")
            partner_source = _momentum_vector(partner, "source_momentum")
            partner_sink = _momentum_vector(partner, "sink_momentum")
            if partner_source != sink_momentum or partner_sink != source_momentum:
                raise ValueError("GPD hermitian_partner must exchange source and sink momenta")
            data = _gpd_signed_pair(
                data,
                partner,
                phase_transfer_gpd=target_phase, positive_only=bg,
                delta_momentum_gev=delta_momentum,
            )
            if isinstance(partner_value, str):
                data.array.attrs["hermitian_partner_id"] = partner_value
        elif target_phase != source_phase:
            data = _rephase_measured_gpd(data, target_phase=target_phase, delta_momentum_gev=delta_momentum)
        if bg:
            data.array.attrs.update(gpd_ft_semantics="positive_z_backus_gilbert", phase_transfer_gpd=target_phase)
    if bg:
        return data, None
    if target == "tmdwf":
        data = prepare_tmdwf_projection(data, context.params["tmdwf_projection"], context.params["negative_z"])
    if data.attrs.get("coord_unit") != "fm":
        raise ValueError("Fourier input coordinates must be in fm")
    momentum = data.attrs.get("momentum_gev")
    if (
        not isinstance(momentum, (int, float))
        or isinstance(momentum, bool)
        or not math.isfinite(float(momentum))
        or float(momentum) <= 0
    ):
        raise ValueError("Fourier input requires finite positive momentum_gev")
    conventions = derive_conventions(
        data.attrs,
        target_observable=str(context.manifest["metadata"]["target_observable"]),
        sector=str(context.params["scheme_scan"]["sector"]),
    )
    if conventions["parton"] != context.manifest["metadata"]["parton"]:
        raise ValueError("Fourier input parton provenance conflicts with metadata.parton")
    if target == "gpd" and partner_value is None:
        q200_cases = json.loads(str(data.attrs.get("gpd_case_momenta", "[]")))
        q200_transverse_transfers = {
            (
                int(case["sink"][0]) - int(case["source"][0]),
                int(case["sink"][1]) - int(case["source"][1]),
                int(case["source"][2]),
            )
            for case in q200_cases
            if int(case["source"][2]) == int(case["sink"][2])
        }
        q200_xi_zero_h_e = (
            data.attrs.get("phase_convention") == "Q200 PT z-direction symmetrization and selected-case averaging"
            and data.attrs.get("method") == "lsqfit"
            and data.attrs.get("fitting_form") == "NonBreit"
            and data.attrs.get("he_definition") == "lorentz_invariant"
            and data.attrs.get("polarization") == "unpolarized"
            and bool(gpd_components)
            and set(gpd_components).issubset({"H", "E"})
            and np.isclose(float(data.attrs.get("xi", np.nan)), 0.0, rtol=0.0, atol=1e-12)
            and source_momentum[2] == sink_momentum[2]
            and bool(q200_cases)
            and tuple(q200_cases[0]["source"]) == source_momentum
            and tuple(q200_cases[0]["sink"]) == sink_momentum
            and all(
                int(case["source"][2]) == int(case["sink"][2])
                and abs(int(case["source"][2])) == abs(source_momentum[2])
                and tuple(case["sink"][:2]) == (0, 0)
                and sum(int(value) ** 2 for value in case["source"][:2])
                == sum(value**2 for value in source_momentum[:2])
                for case in q200_cases
            )
            and len(q200_transverse_transfers) > 1
            and int(data.attrs.get("gpd_case_count", 0)) == len(q200_cases)
            and len(q200_transverse_transfers) == len(q200_cases)
            and data.attrs.get("gpd_case_coverage") in {"selected_q200_subset", "full_q200_orbit"}
            and all((-delta_x, -delta_y, pz) in q200_transverse_transfers
                    for delta_x, delta_y, pz in q200_transverse_transfers)
        )
        z = np.asarray(data.coords["z"], dtype=float)
        if z.size > 1 and z[0] < 0.0 and np.allclose(z, -z[::-1], rtol=0.0, atol=1e-12):
            data.array.attrs.update(
                symmetry=json.dumps({"real": "explicit", "imag": "explicit"}, sort_keys=True),
                gpd_completion_mode="measured_signed_z", hermitian_partner_id="",
            )
        else:
            pion_midpoint = (
                hadron == "pion" and conventions["gfix"] == "GI" and attrs.get("polarization") == "unpolarized"
                and attrs.get("kernel_operator") == "gt" and target_phase == "mid_at_0" and np.all(z >= 0)
            )
            projected_he = (
                attrs.get("gpd_case_coverage") == "asymmetric_frame" and attrs.get("he_definition") == "lorentz_invariant"
                and attrs.get("polarization") == "unpolarized" and source_phase == target_phase == "mid_at_0"
                and attrs.get("method") == "lsqfit" and delta_momentum and gpd_components
                and set(gpd_components).issubset({"H", "E"})
            )
            if source_momentum != sink_momentum and not (q200_xi_zero_h_e or pion_midpoint or projected_he):
                raise ValueError("non-forward GPD input requires hermitian_partner")
            replicas = data.array.coords["resample"]
            data = complete_signed_z(data, conventions["symmetry"])
            data.array = data.array.assign_coords(resample=replicas)
            data.array.attrs.update(
                gpd_completion_mode=("q200_xi_zero_h_e" if q200_xi_zero_h_e else
                                     "projected_h_e" if projected_he else "single_flow"),
                hermitian_partner_id="", phase_transfer_gpd=target_phase,
            )
    elif target != "gpd":
        data = complete_signed_z(data, conventions["symmetry"])
    z = np.asarray(data.coords["z"], dtype=float)
    if z.size < 2 or np.any(~np.isfinite(z)) or np.any(np.diff(z) <= 0):
        raise ValueError("Fourier z coordinates must be finite and strictly increasing")
    positive = z[z >= 0]
    if positive.size < 2:
        raise ValueError("Fourier input requires at least two nonnegative z coordinates")
    differences = np.diff(positive)
    grid_step = float(differences[0])
    if grid_step <= 0 or not np.allclose(differences, grid_step, rtol=0.0, atol=1e-12):
        raise ValueError("Fourier input z coordinates must be uniformly spaced")
    context.state["fourier_input"] = data
    context.state["fourier_conventions"] = conventions
    context.state["tail_inspection"] = {
        "z_min_fm": min(data.coords["z"]),
        "z_max_fm": max(data.coords["z"]),
        "n_z": len(data.coords["z"]),
        "n_sample": data.n_sample,
        "coord_unit": data.attrs["coord_unit"],
        "z_grid_step_fm": grid_step,
    }
    return data, grid_step


def run(context: ToolContext) -> dict[str, object]:
    """Inspect the prepared input and validate the effective fit ranges."""
    data, z_grid_step = prepare(context)
    z = np.asarray(data.coords["z"], dtype=float)
    parameters = context.params
    effective_zmin = effective_zmin_fm(context, z_grid_step)
    if any(value < 0 for value in effective_zmin):
        raise ValueError("tail_window_step_offset shifts zmin_fm below zero")
    if float(parameters["zmax_ext_fm"]) < float(np.max(np.abs(z))) - 1e-12:
        raise ValueError("zmax_ext_fm cannot be smaller than the input z coverage")
    positive_z = z[z >= 0]
    grid_values = [*effective_zmin, *parameters["zmax_fm"]]
    if any(not np.any(np.isclose(positive_z, float(value), rtol=0.0, atol=1e-12)) for value in grid_values):
        raise ValueError("effective Fourier fit boundaries must lie on the input z grid")
    input_max = float(np.max(np.abs(z)))
    if any(float(value) > input_max + 1e-12 for value in parameters["zmax_fm"]):
        raise ValueError("every zmax_fm candidate must be covered by the input z grid")
    state_keys = ["fourier_input", "fourier_conventions", "tail_inspection"]
    return {
        "summary": "inspected and completed signed z grid",
        "metrics": context.state["tail_inspection"],
        "state_keys": state_keys,
        "artifacts": [],
    }


__all__ = ["derive_conventions", "effective_zmin_fm", "prepare", "run"]
