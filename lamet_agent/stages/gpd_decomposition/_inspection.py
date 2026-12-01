"""Prepare resampled ratios once per job and summarise plateau-window candidates.

The preparation is cached in ``context.state`` so the plateau recommendation
(run as a contract null hook) and the workflow share one resampling plan and do
not reread the data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import chi2 as chi2_distribution

from lamet_agent.data import sample_sdev

from . import physics
from ._input import list_cases, read_case, read_common

_STATE_KEY = "gpd_decomposition_prepared"
SIGNIFICANCE = 3.0
EVIDENCE_Z = (0, 2, 4, 6, 8)
EVIDENCE_CHANNELS = ((13, "g0"), (13, "g3"))


@dataclass
class Prepared:
    """Resampled ratios of every case, sharing one sample plan."""

    path: Path
    mode: str
    tsep: int
    conf_list: np.ndarray
    cases: list[int]
    source_momenta: dict[int, tuple[int, int, int]]
    sink_momenta: dict[int, tuple[int, int, int]]
    z: np.ndarray
    flavors: list[str]  # selected flavor combinations, in the order of the flavor axis
    ratio: np.ndarray  # (sample, case, channel, flavor, direction, tau, z), complex, before the i phase
    kinematics: dict[int, dict[str, float]]
    he_reference: tuple[np.ndarray, np.ndarray]  # H and E coefficients of the case-1 kinematics
    i_phase_correction: bool  # MEs.py ``oper`` on the I_PHASE_CHANNELS
    amplitude_phase: bool  # phase.py convention on the amplitudes
    spatial_extent: int
    scan: dict[int, dict[str, Any]] = field(default_factory=dict)


def _input_path(context, key: str = "data") -> Path:
    value = context.inputs[key]
    if isinstance(value, dict):
        value = value.get("file", value.get("path"))
    return Path(value)


def prepare(context) -> Prepared:
    """Load, resample and form ratios once; later calls return the cached result."""
    cached = context.state.get(_STATE_KEY)
    if isinstance(cached, Prepared):
        return cached
    params, metadata = context.params, context.manifest["metadata"]
    path = _input_path(context)
    tsep, stout = int(params["tsep"]), int(params["stout"])
    mode = str(metadata["resample_mode"])
    conf_list, sink_raw = read_common(path)
    weights = physics.resample_weights(
        conf_list.size,
        mode,
        bin_size=int(metadata.get("bin_size", 1)),
        n_bootstrap=int(metadata["samples"]) if mode == "bootstrap" else None,
        seed=int(metadata.get("random_seed", 0)),
    )
    sink = physics.resample(sink_raw, weights)
    cases = list_cases(path)
    if not cases:
        raise ValueError(f"{path}: no case<c> groups found")
    flavors = [str(flavor) for flavor in params.get("flavors", list(physics.FLAVORS))]
    flavor_index = [physics.FLAVORS.index(flavor) for flavor in flavors]
    ratios, source_momenta, sink_momenta, kinematics = [], {}, {}, {}
    n_z = None
    for case in cases:
        data = read_case(path, case, stout)
        if data.three_point.shape[2] != tsep + 1:
            raise ValueError(
                f"case{case}: the 3pt tau axis has {data.three_point.shape[2]} points, expected tsep+1={tsep + 1}"
            )
        n_z = data.three_point.shape[3] if n_z is None else n_z
        if data.three_point.shape[3] != n_z:
            raise ValueError("all cases must share the same z range")
        # (N, channel, flavor, direction, tau, z) for the selected flavors only
        complex_3pt = physics.flavor_combinations(data.three_point)[:, :, flavor_index]
        samples = physics.resample(complex_3pt, weights)
        factor = physics.ratio_factor(physics.resample(data.two_point_source, weights), sink, tsep)
        samples = samples * factor[:, None, None, None, :, None]
        ratios.append(samples)
        source_momenta[case], sink_momenta[case] = data.source_momentum, data.sink_momentum
        kinematics[case] = physics.kinematics_gev(
            data.source_momentum,
            data.sink_momentum[2],
            lattice_spacing_fm=float(params["lattice_spacing_fm"]),
            spatial_extent=int(params["spatial_extent"]),
            nucleon_mass_lattice=float(params["nucleon_mass_lattice"]),
        )
    _check_case_equivalence(source_momenta, sink_momenta)
    he_reference = physics.he_coefficients(
        source_momenta[1],
        sink_momenta[1][2],
        spatial_extent=int(params["spatial_extent"]),
        nucleon_mass_lattice=float(params["nucleon_mass_lattice"]),
        definition=str(params.get("he_definition", "lorentz_invariant")),
    )
    prepared = Prepared(
        path=path, mode=mode, tsep=tsep, conf_list=conf_list, cases=cases, source_momenta=source_momenta,
        sink_momenta=sink_momenta, z=np.arange(n_z), flavors=flavors, ratio=np.stack(ratios, axis=1),
        kinematics=kinematics,
        he_reference=he_reference,
        i_phase_correction=bool(params.get("i_phase_correction", False)),
        amplitude_phase=bool(params.get("amplitude_phase", True)),
        spatial_extent=int(params["spatial_extent"]),
    )
    context.state[_STATE_KEY] = prepared
    return prepared


# ----------------------------------------------------------------------------
# Plateau, amplitudes, H/E for one window
# ----------------------------------------------------------------------------
def phased_ratio(prepared: Prepared) -> np.ndarray:
    """Ratios with the configured i phase, on the same footing as the plateau values."""
    if prepared.i_phase_correction:
        return physics.apply_i_phase(prepared.ratio, channel_axis=2)
    return prepared.ratio


def plateau(prepared: Prepared, tau_cut: int, *, i_phase: bool | None = None) -> np.ndarray:
    """Plateau matrix elements ``(sample, case, channel, flavor, direction, z)``.

    The i phase commutes with the plateau average (its weights follow the
    swapped real and imaginary parts), so it is applied afterwards.
    """
    tau = physics.plateau_window(prepared.tsep, tau_cut)
    values = physics.plateau_average(prepared.ratio, tau, prepared.mode, tau_axis=-2)
    apply = prepared.i_phase_correction if i_phase is None else i_phase
    return physics.apply_i_phase(values, channel_axis=2) if apply else values


def amplitudes(prepared: Prepared, matrix_elements: np.ndarray) -> np.ndarray:
    """Amplitudes ``(sample, case, flavor, direction, z, amplitude)``."""
    out = []
    for index, case in enumerate(prepared.cases):
        per_case = np.moveaxis(matrix_elements[:, index], 1, -1)  # (sample, flavor, dir, z, channel)
        out.append(physics.decompose(per_case, physics.coefficient_matrix(prepared.kinematics[case])))
    return np.stack(out, axis=1)


def case_amplitudes(prepared: Prepared, amps: np.ndarray) -> np.ndarray:
    """Direction-symmetrized amplitudes of every case in the case-1 convention.

    Input ``(sample, case, flavor, direction, z, amplitude)``; output
    ``(sample, case, flavor, z, amplitude)`` (A_ave.py before the case sum).
    """
    return np.stack(
        [
            physics.to_reference_convention(_amplitude_phase(prepared, amps[:, index], case),
                                            prepared.sink_momenta[case][2])
            for index, case in enumerate(prepared.cases)
        ],
        axis=1,
    )


def _amplitude_phase(prepared: Prepared, amps: np.ndarray, case: int) -> np.ndarray:
    if not prepared.amplitude_phase:
        return amps
    q3 = prepared.sink_momenta[case][2] - prepared.source_momenta[case][2]
    return physics.reference_amplitude_phase(amps, q3=q3, spatial_extent=prepared.spatial_extent)


def phase_check(prepared: Prepared, tau_cut: int) -> dict[str, Any]:
    """Local-limit test of the i phase: at z = 0 the amplitudes are form factors and must be real.

    For both settings of ``i_phase_correction`` the imaginary parts of the
    amplitudes entering H and E are compared with their uncertainties, per case
    and flavor, using the z+ direction before any averaging (which would force
    Im = 0 at z = 0).  The H and E values at z = 0 are reported for comparison
    with the Dirac and Pauli form factors.
    """
    used = "with_i_phase" if prepared.i_phase_correction else "without_i_phase"
    result: dict[str, Any] = {"used": used}
    direction = physics.DIRECTIONS.index("z+")
    flavor, flavor_name = 0, prepared.flavors[0]
    for label, apply in (("without_i_phase", False), ("with_i_phase", True)):
        amps = amplitudes(prepared, plateau(prepared, tau_cut, i_phase=apply))[:, :, :, direction, 0]
        selected = amps[..., list(physics.H_E_AMPLITUDES)]  # (sample, case, flavor, amplitude)
        sigma = sample_sdev(selected.imag, prepared.mode)
        pull = np.abs(selected.imag.mean(0)) / np.where(sigma > 0, sigma, np.inf)
        he_local = h_and_e(prepared, amps[:, 0])  # case 1: (sample, gpd, flavor)
        result[label] = {
            "median_abs_im_over_sigma": round(float(np.median(pull)), 3),
            "fraction_above_3_sigma": round(float(np.mean(pull > 3)), 3),
            f"case1_{flavor_name}_z0": {
                name: _gvar_text(he_local[:, index, flavor].real.mean(),
                                 sample_sdev(he_local[:, index, flavor].real, prepared.mode))
                for index, name in enumerate(("H", "E"))
            },
        }
    other = "without_i_phase" if used == "with_i_phase" else "with_i_phase"
    result["warning"] = (
        f"amplitudes at z=0 are far from real with the current setting, but consistent with real for {other}; "
        "check i_phase_correction"
        if result[used]["fraction_above_3_sigma"] > 0.1 and result[other]["fraction_above_3_sigma"] < 0.03
        else None
    )
    return result


def averaged_amplitudes(prepared: Prepared, amps: np.ndarray) -> np.ndarray:
    """Average over equivalent cases: ``(sample, flavor, z, amplitude)``."""
    return case_amplitudes(prepared, amps).mean(axis=1)


def h_and_e(prepared: Prepared, amps: np.ndarray) -> np.ndarray:
    """H and E from amplitudes in the case-1 convention; the gpd axis is inserted at position 1."""
    h_coe, e_coe = prepared.he_reference
    return np.stack([amps @ h_coe, amps @ e_coe], axis=1)


def _check_case_equivalence(source_momenta: dict, sink_momenta: dict) -> None:
    """Every case must be the A_ave.py image of case 1, with Pf_z flipped for cases 5-8."""
    if 1 not in source_momenta:
        raise ValueError("case1 is required: it defines the reference kinematics for averaging")
    reference, reference_pz = source_momenta[1], sink_momenta[1][2]
    if reference_pz <= 0:
        raise ValueError("case1 must have a positive sink momentum along z")
    for case, momentum in source_momenta.items():
        expected = physics.equivalent_source_momentum(reference, case)
        expected_pf = (0, 0, reference_pz if case <= 4 else -reference_pz)
        if tuple(momentum) != expected or tuple(sink_momenta[case]) != expected_pf:
            raise ValueError(
                f"case{case}: Pi={momentum}, Pf={sink_momenta[case]} is not equivalent to case1 "
                f"(expected Pi={expected}, Pf={expected_pf})"
            )


# ----------------------------------------------------------------------------
# Candidate scan (evidence for the plateau recommendation)
# ----------------------------------------------------------------------------
def candidates(tsep: int) -> list[int]:
    return list(range(1, physics.max_tau_cut(tsep) + 1))


def _gvar_text(mean: float, sdev: float) -> str:
    import gvar

    return str(gvar.gvar(float(mean), float(sdev)))


def _percentiles(values: np.ndarray) -> dict[str, float | None]:
    if values.size == 0:
        return {"median": None, "p90": None}
    return {"median": float(np.median(values)), "p90": float(np.percentile(values, 90))}


def scan(prepared: Prepared) -> dict[int, dict[str, Any]]:
    """Quality metrics of every candidate window, computed once and cached."""
    if prepared.scan:
        return prepared.scan
    mode, tsep = prepared.mode, prepared.tsep
    windows = candidates(tsep)
    plateaus = {cut: plateau(prepared, cut) for cut in windows}
    # Significant components are judged once, from the widest window.
    reference = plateaus[windows[0]]
    significant = {
        part: np.abs(getattr(reference, part).mean(0)) > SIGNIFICANCE * sample_sdev(getattr(reference, part), mode)
        for part in ("real", "imag")
    }
    for position, cut in enumerate(windows):
        tau = physics.plateau_window(tsep, cut)
        window = np.moveaxis(np.take(prepared.ratio, tau, axis=-2), -2, -1)  # tau last
        chi2_per_dof, p_values, shifts, rel_errors = [], [], [], []
        for part in ("real", "imag"):
            chi2, dof = physics.correlated_constant_chi2(getattr(window, part), mode)
            mask = significant[part]
            chi2_per_dof.append((chi2 / dof)[mask])
            p_values.append(chi2_distribution.sf(chi2[mask], dof))
            values = getattr(plateaus[cut], part)
            rel_errors.append(sample_sdev(values, mode)[mask] / np.abs(values.mean(0))[mask])
            if position + 1 < len(windows):
                difference = values - getattr(plateaus[windows[position + 1]], part)
                spread = sample_sdev(difference, mode)
                shifts.append((np.abs(difference.mean(0)) / np.where(spread > 0, spread, np.inf))[mask])
        chi2_all, p_all = np.concatenate(chi2_per_dof), np.concatenate(p_values)
        entry: dict[str, Any] = {
            "tau_window": [int(tau[0]), int(tau[-1])],
            "n_tau": int(tau.size),
            "n_significant_components": int(chi2_all.size),
            "correlated_chi2_per_dof": _percentiles(chi2_all),
            "fraction_p_below_0.05": float(np.mean(p_all < 0.05)) if p_all.size else None,
            "relative_error": _percentiles(np.concatenate(rel_errors)),
        }
        if shifts:
            shift_all = np.concatenate(shifts)
            entry["shift_to_next_narrower_window_in_sigma"] = _percentiles(shift_all) | {
                "fraction_above_1": float(np.mean(shift_all > 1)) if shift_all.size else None
            }
        prepared.scan[cut] = entry
    return prepared.scan


def evidence(prepared: Prepared) -> dict[str, Any]:
    """Compact JSON evidence for the plateau-window recommendation."""
    mode, tsep = prepared.mode, prepared.tsep
    case_index = 0
    flavor, direction = 0, physics.DIRECTIONS.index("z+")
    flavor_name = prepared.flavors[flavor]
    ratio = phased_ratio(prepared)
    windows = candidates(tsep)
    plateaus = {cut: plateau(prepared, cut) for cut in windows}
    he_preview = {
        cut: h_and_e(prepared, averaged_amplitudes(prepared, amplitudes(prepared, plateaus[cut]))) for cut in windows
    }  # (sample, gpd, flavor, z)
    z_points = [z for z in EVIDENCE_Z if z < prepared.z.size]
    channels = []
    for proj, gamma in EVIDENCE_CHANNELS:
        channel = physics.CHANNELS.index((proj, gamma))
        series = ratio[:, case_index, channel, flavor, direction]  # (sample, tau, z)
        for part in ("real", "imag"):
            values = getattr(series, part)
            mean, sdev = values.mean(0), sample_sdev(values, mode)
            rows = {}
            for z in z_points:
                plateau_values = {
                    str(cut): _gvar_text(
                        getattr(plateaus[cut][:, case_index, channel, flavor, direction, z], part).mean(),
                        sample_sdev(getattr(plateaus[cut][:, case_index, channel, flavor, direction, z], part), mode),
                    )
                    for cut in windows
                }
                rows[str(z)] = {
                    "ratio_vs_tau": [_gvar_text(mean[t, z], sdev[t, z]) for t in range(tsep + 1)],
                    "plateau_by_tau_cut": plateau_values,
                }
            channels.append({"channel": f"proj{proj}/{gamma}", "component": part, "z": rows})
    he_rows = {}
    for gpd_index, name in enumerate(("H", "E")):
        for part in ("real", "imag"):
            for z in z_points:
                if part == "imag" and z == 0:
                    continue  # identically zero after direction symmetrization
                he_rows[f"{part} {name}(z={z})"] = {
                    str(cut): _gvar_text(
                        getattr(he_preview[cut][:, gpd_index, flavor, z], part).mean(),
                        sample_sdev(getattr(he_preview[cut][:, gpd_index, flavor, z], part), mode),
                    )
                    for cut in windows
                }
    case = prepared.cases[case_index]
    return {
        "tsep": tsep,
        "tau_cut_candidates": windows,
        "window_definition": "tau in [tau_cut, tsep - tau_cut]",
        "resample_mode": mode,
        "n_configurations": int(prepared.conf_list.size),
        "n_cases": len(prepared.cases),
        "significance_threshold_sigma": SIGNIFICANCE,
        "window_quality_over_all_channels": {str(cut): entry for cut, entry in scan(prepared).items()},
        "representative_ratio": {
            "case": case,
            "source_momentum": list(prepared.source_momenta[case]),
            "sink_momentum": list(prepared.sink_momenta[case]),
            "flavor": flavor_name,
            "direction": "z+",
            "channels": channels,
        },
        "averaged_H_E_by_tau_cut": {
            "flavor": flavor_name,
            "averaging": "all cases mapped to case1 and both Wilson-line directions combined",
            "values": he_rows,
        },
    }
