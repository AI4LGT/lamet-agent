"""Ratio -> plateau -> amplitudes -> case/direction average -> H and E, for one standardized data file."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.data import EnsembleData, sample_covariance, sample_sdev

from . import physics
from ._inspection import (
    _input_path,
    amplitudes,
    averaged_amplitudes,
    case_amplitudes,
    h_and_e,
    phase_check,
    phased_ratio,
    plateau,
    prepare,
    scan,
)


def _ensemble(prepared, values: np.ndarray, dims: list[str], coords: dict[str, list], attrs: dict) -> EnsembleData:
    return EnsembleData(None, prepared.mode, list(values), dims, coords, attrs)


def _text(values: np.ndarray, mode: str) -> str:
    return f"{values.mean():.4g} +- {sample_sdev(values, mode):.2g}"


def _case_consistency(prepared, he_by_case: np.ndarray, max_z: int) -> dict[str, Any]:
    """Correlated chi2/dof of the cases around their common value, per z.

    ``he_by_case`` has shape ``(sample, gpd, case, flavor, z)`` in the case-1
    convention.  After the A_ave.py mapping every case estimates the same H and
    E, so a large chi2/dof points to a sign or phase convention problem.
    """
    n_case = he_by_case.shape[2]
    result: dict[str, Any] = {}
    if n_case < 2:
        return result
    ones = np.ones(n_case)
    for gpd_index, gpd in enumerate(("H", "E")):
        for flavor_index, flavor in enumerate(prepared.flavors):
            for part in ("real", "imag"):
                per_z = []
                for z in range(1, min(max_z, prepared.z.size - 1) + 1):
                    values = getattr(he_by_case[:, gpd_index, :, flavor_index, z], part)
                    inverse = np.linalg.pinv(sample_covariance(values, prepared.mode), hermitian=True)
                    mean = values.mean(0)
                    residual = mean - (ones @ inverse @ mean) / (ones @ inverse @ ones)
                    per_z.append(round(float(residual @ inverse @ residual) / (n_case - 1), 3))
                result[f"{gpd}/{flavor}/{part}"] = {"z": list(range(1, len(per_z) + 1)), "chi2_per_dof": per_z}
    return result


def _draw_plateau_figure(path: str, title: str, tau: np.ndarray, window: tuple[int, int], mean: np.ndarray,
                         sdev: np.ndarray, center: np.ndarray, error: np.ndarray) -> None:
    """Draw one ratio-versus-tau figure: one panel per z, Re and Im with the plateau band.

    ``mean``/``sdev`` have shape ``(2, tau, z)`` and ``center``/``error`` shape
    ``(2, z)``, the first axis being (real, imaginary).  Module level so that it
    can run in worker processes.
    """
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    n_z = mean.shape[-1]
    n_col = min(7, n_z)
    n_row = int(np.ceil(n_z / n_col))
    figure = Figure(figsize=(2.6 * n_col, 2.1 * n_row + 0.5))
    axes = figure.subplots(n_row, n_col, squeeze=False)
    figure.subplots_adjust(left=0.04, right=0.99, bottom=0.06, top=1 - 0.5 / (2.1 * n_row + 0.5) - 0.03,
                           wspace=0.3, hspace=0.5)
    colors = ("tab:blue", "tab:orange")
    for z in range(n_row * n_col):
        axis = axes[z // n_col, z % n_col]
        if z >= n_z:
            axis.set_visible(False)
            continue
        for part, color in enumerate(colors):
            y, e = mean[part, :, z], sdev[part, :, z]
            axis.vlines(tau, y - e, y + e, color=color, lw=0.8)
            axis.plot(tau, y, "o", ms=2.5, color=color, label=("Re", "Im")[part])
            axis.add_patch(Rectangle((window[0], center[part, z] - error[part, z]), window[1] - window[0],
                                     2 * error[part, z], color=color, alpha=0.3, lw=0))
        axis.set_title(f"z={z}", fontsize=8)
        axis.tick_params(labelsize=6)
    axes[0, 0].legend(fontsize=6, loc="best")
    figure.suptitle(title, fontsize=10)
    figure.savefig(path, dpi=80)


def _plot_all_plateaus(prepared, matrix_elements: np.ndarray, tau_cut: int, directory, workers: int) -> list[str]:
    """Ratio-versus-tau figures for every case, flavor, direction and channel.

    The ratios carry the same i phase as the plateau values; each panel shows
    the selected window as a band of the plateau value.  Figures are drawn in
    up to ``workers`` processes.  Returns paths relative to ``directory``.
    """
    ratio = phased_ratio(prepared)  # (sample, case, channel, flavor, direction, tau, z)
    mode = prepared.mode
    means = np.stack([ratio.real.mean(0), ratio.imag.mean(0)])
    sdevs = np.stack([sample_sdev(ratio.real, mode), sample_sdev(ratio.imag, mode)])
    centers = np.stack([matrix_elements.real.mean(0), matrix_elements.imag.mean(0)])
    errors = np.stack([sample_sdev(matrix_elements.real, mode), sample_sdev(matrix_elements.imag, mode)])
    tau = np.arange(prepared.tsep + 1)
    window = physics.plateau_window(prepared.tsep, tau_cut)
    bounds = (int(window[0]), int(window[-1]))
    tasks, written = [], []
    for case_index, case in enumerate(prepared.cases):
        (directory / f"case{case}").mkdir(parents=True, exist_ok=True)
        for flavor_index, flavor in enumerate(prepared.flavors):
            for direction_index, direction in enumerate(physics.DIRECTIONS):
                for channel_index, (proj, gamma) in enumerate(physics.CHANNELS):
                    key = (slice(None), case_index, channel_index, flavor_index, direction_index)
                    name = f"case{case}/{flavor}_{direction}_proj{proj}_{gamma}.png"
                    title = (f"case{case}  Pi={prepared.source_momenta[case]}  Pf={prepared.sink_momenta[case]}  "
                             f"proj{proj}/{gamma}  {flavor}  {direction}  window tau={bounds[0]}..{bounds[1]}")
                    tasks.append((str(directory / name), title, tau, bounds, means[key], sdevs[key],
                                  centers[key], errors[key]))
                    written.append(name)
    if workers > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_draw_plateau_figure, *zip(*tasks), chunksize=8))
    else:
        for task in tasks:
            _draw_plateau_figure(*task)
    return written


def _load_reference(path, template: str, flavors: list[str], imag_sign: int) -> dict:
    """Reference H and E as ``{(gpd, flavor): (mean, sdev)}`` with complex mean and (re, im) sdev.

    Each dataset has shape ``(sample, z, 2)``; the imaginary part is multiplied
    by ``imag_sign`` to match this stage's sign convention.
    """
    import h5py

    reference = {}
    with h5py.File(path, "r") as handle:
        for gpd in ("H", "E"):
            for flavor in flavors:
                key = template.format(gpd=gpd, flavor=flavor)
                if key not in handle:
                    raise KeyError(f"reference file {path} has no dataset '{key}'")
                values = np.asarray(handle[key][...], dtype=float)
                if values.ndim != 3 or values.shape[-1] != 2:
                    raise ValueError(f"reference dataset '{key}' must have shape (sample, z, 2)")
                mean = values[..., 0].mean(0) + 1j * imag_sign * values[..., 1].mean(0)
                sdev = np.stack([values[..., 0].std(0), values[..., 1].std(0)])
                reference[(gpd, flavor)] = (mean, sdev)
    return reference


def _compare_reference(prepared, he: np.ndarray, reference: dict) -> dict[str, Any]:
    """Per-z deviation (ours - reference) / sqrt(sigma_ours^2 + sigma_ref^2) on the common z range."""
    table: dict[str, Any] = {}
    for gpd_index, gpd in enumerate(("H", "E")):
        for flavor_index, flavor in enumerate(prepared.flavors):
            ref_mean, ref_sdev = reference[(gpd, flavor)]
            n_z = min(prepared.z.size, ref_mean.size)
            for part_index, part in enumerate(("real", "imag")):
                ours = getattr(he[:, gpd_index, flavor_index, :n_z], part)
                ours_mean, ours_sdev = ours.mean(0), sample_sdev(ours, prepared.mode)
                ref = getattr(ref_mean[:n_z], part)
                sigma = np.sqrt(ours_sdev**2 + ref_sdev[part_index, :n_z] ** 2)
                pull = np.where(sigma > 0, (ours_mean - ref) / np.where(sigma > 0, sigma, 1.0), 0.0)
                table[f"{gpd}/{flavor}/{part}"] = {
                    "max_abs_pull": round(float(np.max(np.abs(pull))), 3),
                    "median_abs_pull": round(float(np.median(np.abs(pull))), 3),
                    "z": list(range(n_z)),
                    "ours": [round(float(v), 5) for v in ours_mean],
                    "reference": [round(float(v), 5) for v in ref],
                    "pull": [round(float(v), 2) for v in pull],
                }
    return table


def _plot_gpd(prepared, he: np.ndarray, gpd_index: int, path, reference: dict | None = None,
              label: str = "") -> None:
    """Re and Im of one averaged GPD (H or E) in one panel, optionally with the reference overlaid."""
    from matplotlib.figure import Figure

    name = ("H", "E")[gpd_index]
    figure = Figure(figsize=(7, 4.5))
    axis = figure.subplots()
    colors = ("tab:blue", "tab:orange")
    for flavor_index, flavor in enumerate(prepared.flavors):
        suffix = f" ({flavor})" if len(prepared.flavors) > 1 else ""
        for part_index, (part, marker) in enumerate((("real", "o"), ("imag", "s"))):
            values = getattr(he[:, gpd_index, flavor_index], part)
            label = ("Re " if part == "real" else "Im ") + name + suffix
            axis.errorbar(np.arange(values.shape[-1]) - 0.08, values.mean(0), sample_sdev(values, prepared.mode),
                          fmt=marker,
                          ms=3.5, capsize=2, color=colors[part_index], label=label + " (this work)")
            if reference is not None:
                ref_mean, ref_sdev = reference[(name, flavor)]
                z_ref = np.arange(ref_mean.size)
                axis.errorbar(z_ref + 0.08, getattr(ref_mean, part), ref_sdev[part_index], fmt=marker, ms=4,
                              capsize=2, mfc="none", color=colors[part_index], alpha=0.8,
                              label=label + " (reference)")
    axis.axhline(0, color="k", lw=0.5)
    axis.set_xlabel("z / a")
    axis.set_ylabel(name)
    title = f"{name}{label}, {', '.join(prepared.flavors)} (average over cases and z directions)"
    axis.set_title(title + (" vs reference" if reference is not None else ""), fontsize=10)
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def _write_amplitudes_hdf5(prepared, amps_average: np.ndarray, path) -> None:
    """Case- and direction-averaged A1..A8 per flavor as (sample, z, 2) datasets named 'A<i>_<flavor>'."""
    import h5py

    with h5py.File(path, "w") as handle:
        handle["z"] = prepared.z
        for index, amplitude in enumerate(physics.AMPLITUDES):
            for flavor_index, flavor in enumerate(prepared.flavors):
                values = amps_average[:, flavor_index, :, index]
                handle[f"{amplitude}_{flavor}"] = np.stack([values.real, values.imag], axis=-1)
        handle.attrs["layout"] = (
            "dataset A<i>_<flavor>: (sample, z, [real, imag]); averaged over cases and z+/z- in the case-1 convention"
        )
        handle.attrs["resample_mode"] = prepared.mode


def _write_he_hdf5(prepared, he: np.ndarray, path, note: str = "bare") -> None:
    """H and E per flavor as (sample, z, 2) datasets named '<gpd>_<flavor>', like the reference files."""
    import h5py

    with h5py.File(path, "w") as handle:
        handle["z"] = np.arange(he.shape[-1])
        for gpd_index, gpd in enumerate(("H", "E")):
            for flavor_index, flavor in enumerate(prepared.flavors):
                values = he[:, gpd_index, flavor_index]
                handle[f"{gpd}_{flavor}"] = np.stack([values.real, values.imag], axis=-1)
        handle.attrs["layout"] = (
            f"dataset <gpd>_<flavor>: (sample, z, [real, imag]); averaged over cases and z+/z-; {note}"
        )
        handle.attrs["resample_mode"] = prepared.mode


def run(context: ToolContext, session: LlmSession) -> None:
    del session  # the only model call is the tau_cut null hook, resolved before the workflow
    prepared = prepare(context)
    tau_cut = int(context.params["tau_cut"])
    window = physics.plateau_window(prepared.tsep, tau_cut)
    matrix_elements = plateau(prepared, tau_cut)
    amps = amplitudes(prepared, matrix_elements)  # (sample, case, flavor, direction, z, amplitude)
    amps_by_case = case_amplitudes(prepared, amps)  # (sample, case, flavor, z, amplitude), case-1 convention
    amps_average = averaged_amplitudes(prepared, amps)  # (sample, flavor, z, amplitude)
    he = h_and_e(prepared, amps_average)  # (sample, gpd, flavor, z)
    he_by_case = h_and_e(prepared, amps_by_case)  # (sample, gpd, case, flavor, z)

    attrs = {
        "source": str(prepared.path),
        "tsep": prepared.tsep,
        "tau_cut": tau_cut,
        "plateau_tau": json.dumps([int(window[0]), int(window[-1])]),
        "lattice_spacing_fm": float(context.params["lattice_spacing_fm"]),
        "spatial_extent": int(context.params["spatial_extent"]),
        "nucleon_mass_lattice": float(context.params["nucleon_mass_lattice"]),
        "stout": int(context.params["stout"]),
        "source_momenta": json.dumps({str(c): list(p) for c, p in prepared.source_momenta.items()}),
        "sink_momenta": json.dumps({str(c): list(p) for c, p in prepared.sink_momenta.items()}),
        "n_configurations": int(prepared.conf_list.size),
        "i_phase_channels": json.dumps(
            sorted(f"proj{p}/{g}" for p, g in physics.I_PHASE_CHANNELS)
            if context.params.get("i_phase_correction", False) else []
        ),
        "amplitude_phase": "conj(A) * exp(-i s z (Pf_z - Pi_z) pi / L)" if prepared.amplitude_phase else "none",
        "he_definition": str(context.params.get("he_definition", "lorentz_invariant")),
        "z_unit": "lattice",
    }
    cases = [int(case) for case in prepared.cases]
    z = [int(value) for value in prepared.z]
    convention = {
        "reference_case": 1,
        "averaging": "phase.py convention, then A_ave.py: Re from (z+ + z-)/2, Im from (z+ - z-)/2; "
        "cases 5-8 map A1,3,5,7 -> conj, A2,4,6,8 -> -conj; mean over cases",
    }
    output = _ensemble(
        prepared,
        he,
        ["gpd", "flavor", "z"],
        {"gpd": ["H", "E"], "flavor": list(prepared.flavors), "z": z},
        attrs | convention | {"quantity": "case- and direction-averaged H and E GPDs in coordinate space"},
    )
    he_case_data = _ensemble(
        prepared,
        he_by_case,
        ["gpd", "case", "flavor", "z"],
        {"gpd": ["H", "E"], "case": cases, "flavor": list(prepared.flavors), "z": z},
        attrs | convention | {"quantity": "H and E of each case in the case-1 convention"},
    )
    averaged_amplitude_data = _ensemble(
        prepared,
        np.moveaxis(amps_average, -1, 1),  # (sample, amplitude, flavor, z)
        ["amplitude", "flavor", "z"],
        {"amplitude": list(physics.AMPLITUDES), "flavor": list(prepared.flavors), "z": z},
        attrs | convention | {"quantity": "case- and direction-averaged amplitudes A1..A8"},
    )
    amplitude_data = _ensemble(
        prepared,
        np.moveaxis(amps, -1, 1),  # (sample, amplitude, case, flavor, direction, z)
        ["amplitude", "case", "flavor", "direction", "z"],
        {"amplitude": list(physics.AMPLITUDES), "case": cases, "flavor": list(prepared.flavors),
         "direction": list(physics.DIRECTIONS), "z": z},
        attrs | {"quantity": "Lorentz-invariant amplitudes A1..A8 of every case and direction"},
    )
    channel_labels = [f"proj{p}/{g}" for p, g in physics.CHANNELS]
    me_data = _ensemble(
        prepared,
        matrix_elements,
        ["case", "channel", "flavor", "direction", "z"],
        {"case": cases, "channel": channel_labels, "flavor": list(prepared.flavors),
         "direction": list(physics.DIRECTIONS), "z": z},
        attrs | {"quantity": "plateau matrix elements"},
    )

    directory = context.artifact_directory
    (directory / "plots").mkdir(parents=True, exist_ok=True)
    output.to_netcdf(directory / "output.nc")
    he_case_data.to_netcdf(directory / "he_by_case.nc")
    averaged_amplitude_data.to_netcdf(directory / "amplitudes_averaged.nc")
    amplitude_data.to_netcdf(directory / "amplitudes.nc")
    me_data.to_netcdf(directory / "matrix_elements.nc")
    reference = None
    if context.params.get("compare_reference", False):
        reference = _load_reference(
            _input_path(context, "reference"),
            str(context.params.get("reference_key", "quasi/P3_Q2_{gpd}_{flavor}")),
            prepared.flavors,
            int(context.params.get("reference_imag_sign", -1)),
        )
    _write_he_hdf5(prepared, he, directory / "H_E.hdf5")
    _write_amplitudes_hdf5(prepared, amps_average, directory / "amplitudes_averaged.hdf5")
    _plot_gpd(prepared, he, 0, directory / "plots" / "H.png", reference)
    _plot_gpd(prepared, he, 1, directory / "plots" / "E.png", reference)
    comparison = _compare_reference(prepared, he, reference) if reference is not None else None
    if comparison is not None:
        (directory / "reference_comparison.json").write_text(json.dumps(comparison, indent=1), encoding="utf-8")
    plateau_dir = directory / "plots" / "plateau"
    plateau_dir.mkdir(parents=True, exist_ok=True)
    plateau_files = []
    if context.params.get("plot_all_plateaus", True):
        workers = int(context.manifest["metadata"].get("workers", 1) or 1)
        plateau_files = _plot_all_plateaus(prepared, matrix_elements, tau_cut, plateau_dir, workers)
    (plateau_dir / "index.json").write_text(json.dumps(plateau_files, indent=1), encoding="utf-8")
    window_scan = scan(prepared)
    (directory / "plateau_scan.json").write_text(json.dumps(window_scan, indent=1), encoding="utf-8")

    provenance = context.state.get("null_hook_provenance", {}).get("tau_cut")
    suggestions = context.state.get("plateau_window_provenance", [])
    summary = {
        "stage_id": context.stage_id,
        "job_id": context.job_id,
        "result": "gpd_h_e",
        "decisions": {
            "tau_cut": tau_cut,
            "plateau_tau": [int(window[0]), int(window[-1])],
            "tau_cut_source": "model" if provenance else "manifest",
            "tau_cut_rationale": suggestions[-1]["rationale"] if suggestions else None,
        },
        "diagnostics": {
            "n_configurations": int(prepared.conf_list.size),
            "n_samples": int(he.shape[0]),
            "cases": {str(c): {"Pi": list(prepared.source_momenta[c]), "Pf": list(prepared.sink_momenta[c])}
                      for c in prepared.cases},
            "selected_window_quality": window_scan.get(tau_cut),
            "H_E_z0_real": {
                flavor: {"H": _text(he[:, 0, index, 0].real, prepared.mode),
                         "E": _text(he[:, 1, index, 0].real, prepared.mode)}
                for index, flavor in enumerate(prepared.flavors)
            },
            "case_consistency": _case_consistency(prepared, he_by_case, max_z=8),
            "phase_check": phase_check(prepared, tau_cut),
            "reference_comparison": None if comparison is None else {
                key: {"max_abs_pull": entry["max_abs_pull"], "median_abs_pull": entry["median_abs_pull"]}
                for key, entry in comparison.items()
            },
        },
        "artifacts": [
            "output.nc",
            "H_E.hdf5",
            "amplitudes_averaged.hdf5",
            "he_by_case.nc",
            "amplitudes_averaged.nc",
            "amplitudes.nc",
            "matrix_elements.nc",
            "plateau_scan.json",
            "plots/H.png",
            "plots/E.png",
            "plots/plateau/index.json",
        ],
    }
    if comparison is not None:
        summary["artifacts"].append("reference_comparison.json")
    context.finish(output, summary)
