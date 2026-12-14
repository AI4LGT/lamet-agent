"""Adapt descriptor channels to the Q200 correlator analysis."""

from __future__ import annotations

import json

import numpy as np

from lamet_agent.data import EnsembleData
from lamet_agent.parallel import FitNumericalError

from . import physics


def decomposition_settings(params):
    if params.get("analysis_method") == "gpd_decomposition" and params.get("decompose_gpd") is None:
        return {
            key: params[key]
            for key in (
                "nucleon_mass_lattice", "flavors", "i_phase_correction", "amplitude_phase", "he_definition"
            )
            if params.get(key) is not None
        }
    return params.get("decompose_gpd")


def gpd_two_points(two, case, source, sink):
    matches = []
    for momentum in (source, sink):
        candidates = [
            item for item in two
            if all(tuple(json.loads(item.attrs[key])) == momentum for key in ("source_momentum", "sink_momentum"))
            and item.attrs.get("gpd_case", case) == case
        ]
        if len(candidates) != 1:
            raise ValueError(f"case {case} requires one two-point record for momentum {momentum}")
        matches.append(candidates[0])
    return tuple(matches)


def gpd_three_points(records, tsep, z_coords):
    """Return sample, channel, flavor, direction, tau, z."""
    for record in records:
        if (record.attrs.get("current_operator") is not None
                and str(record.attrs["current_operator"]).lower() != str(record.attrs.get("gamma", "")).lower()):
            raise ValueError(f"Q200 current_operator and gamma selectors disagree on {record.name}")
        if (list(record.coords["tau"]) != list(range(tsep + 1)) or list(record.coords["z"]) != z_coords
                or record.attrs.get("source_sink_separation") != tsep):
            raise ValueError(f"inconsistent tau, z or tsep on {record.name}")
    if all(record.dims == ["tau", "z", "packed_component"] for record in records):
        channels = {(item.attrs["projector"], item.attrs["gamma"]): item.values for item in records}
        if len(records) != len(physics.CHANNELS) or set(channels) != set(physics.CHANNELS):
            raise ValueError("packed Q200 inputs require exactly one record per projector and current")
        if any(list(item.coords["packed_component"]) != list(range(8)) for item in records):
            raise ValueError("packed Q200 inputs require eight ordered real/imaginary components")
        return physics.flavor_combinations(np.stack([channels[key] for key in physics.CHANNELS], axis=1))
    leaves = {}
    for item in records:
        if (item.dims != ["stout", "projection", "tau", "z"] or len(item.coords["stout"]) != 1
                or set(item.coords["projection"]) != set(physics.PROJECTORS)):
            raise ValueError("Q200 separated inputs require one stout level and all four projectors")
        key = (item.attrs["gamma"], item.attrs["gpd_flavor"], item.attrs["gpd_direction"])
        if key in leaves:
            raise ValueError(f"duplicate Q200 channel {key}")
        leaves[key] = item
    expected = {(gamma, flavor, direction) for gamma in physics.GAMMAS for flavor in ("u", "d")
                for direction in ("plus", "minus")}
    if set(leaves) != expected or len({item.coords["stout"][0] for item in records}) != 1:
        raise ValueError("Q200 requires every current/flavor/direction and one common stout level")
    packed_channels = []
    for proj, gamma in physics.CHANNELS:
        packed = []
        for flavor, direction in (("d", "plus"), ("d", "minus"), ("u", "plus"), ("u", "minus")):
            item = leaves[gamma, flavor, direction]
            raw = np.asarray(item.values)[:, 0, list(item.coords["projection"]).index(proj)]
            packed.extend((raw.real, raw.imag))
        packed_channels.append(np.stack(packed, axis=-1))
    return physics.flavor_combinations(np.stack(packed_channels, axis=1))


def fit_projected_gpd(
    context, source, sink, template, values, z_coords, tsep, tau_cut, *, pt2_window, n_states, prior_width,
    fit_samples,
):
    """Tune or fit each projected complex channel on aligned bootstrap replicas."""
    from ._inspection import _automatic_correlator_rescale

    params = context.params
    two = {"initial": source, "final": sink}
    pair = pt2_window if "initial" in pt2_window else None
    initial = pt2_window.get("initial", pt2_window)
    scale = _automatic_correlator_rescale(two, list(pair.values()) if pair else [initial])["correlator_rescale"]
    shape = values.shape
    fitted = np.empty((*shape[:4], shape[-1]), dtype=complex) if fit_samples else None
    diagnostics = []
    for channel, flavor, direction in np.ndindex(shape[1:4]):
        samples = values[:, channel, flavor, direction, None, :, :]
        three = EnsembleData(
            template.ensemble, template.resample, list(samples), ["tsep", "tau", "z"],
            {"tsep": [tsep], "tau": list(range(tsep + 1)), "z": z_coords},
            attrs=dict(template.attrs), name=template.name,
        )
        three.array = three.array.assign_coords(resample=template.array.coords["resample"])
        result, metrics = physics.fit_matrix_element_samples(
            {**two, "three": three}, fitting_form=params["fitting_form"], fit_scope=params["fit_scope"],
            components=params["component"], tmin=initial["tmin"], tmax=initial["tmax"],
            pt2_windows_by_state=pair, tsep_values=[tsep],
            tau_min=tau_cut, n_states=n_states,
            prior_width=prior_width, correlator_rescale=scale, svdcut=params["svdcut"],
            posterior_prior_error_scale=params["posterior_prior_error_scale"],
            sample_prior_mode=params["sample_prior_mode"], priors=params["priors"],
            sample_error_mode=context.manifest["metadata"]["sample_error_mode"],
            workers=context.workers, fit_samples=fit_samples, _parallel=context._parallel,
        )
        if fit_samples:
            if result is None or not np.isfinite(result.values).all():
                raise FitNumericalError(f"nonfinite Q200 NonBreit fit at projected channel {channel}")
            fitted[:, channel, flavor, direction] = result.values
        diagnostics.append({
            "min_Q": float(metrics["min_Q"]),
            "max_chi2_dof": float(metrics["max_chi2_dof"]),
            "n_data": min(int(fit["n_data"]) for fit in metrics["fits"]),
            "n_params": max(int(fit["n_params"]) for fit in metrics["fits"]),
        })
    return (fitted if fit_samples else None), diagnostics
