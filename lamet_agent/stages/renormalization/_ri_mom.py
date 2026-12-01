"""Publish RI/MOM renormalization with an external Z(z) table (reference renormal.py)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from lamet_agent.agent import ToolContext
from lamet_agent.data import EnsembleData, sample_sdev
from lamet_agent.stages.renormalization.physics import load_data


def load_ri_mom_factor(path) -> np.ndarray:
    """Complex Z(z) from a text table with columns (scale, z/a, Re Z, Im Z, dRe Z, dIm Z).

    Rows must list z/a = 0, 1, 2, ... in order. The uncertainty columns are not
    used, as in the reference renormal.py.
    """
    table = np.loadtxt(path, ndmin=2)
    if table.shape[1] < 4:
        raise ValueError(f"{path}: expected at least four columns (scale, z/a, Re Z, Im Z)")
    if not np.array_equal(table[:, 1], np.arange(table.shape[0])):
        raise ValueError(f"{path}: the second column must list z/a = 0, 1, 2, ... in order")
    return table[:, 2] + 1j * table[:, 3]


def apply_ri_mom(target: EnsembleData, z_factor: np.ndarray, *, conjugate: bool = True) -> EnsembleData:
    """renormal.py: X_R(z) = conj(X_bare(z)) * Z(z), sample by sample, on the common z range.

    ``target`` must carry a lattice-unit integer ``z`` coordinate. With
    ``conjugate`` false the target is multiplied without conjugation.
    """
    if "z" not in target.dims:
        raise ValueError("RI/MOM renormalization needs a target with a z dimension")
    z_values = [float(value) for value in target.coords["z"]]
    if any(value != int(value) or value < 0 for value in z_values):
        raise ValueError("RI/MOM renormalization needs z in lattice units (nonnegative integers)")
    keep = [index for index, value in enumerate(z_values) if int(value) < z_factor.size]
    if not keep:
        raise ValueError("the target and the Z table share no z values")
    axis = target.dims.index("z") + 1  # leading sample axis
    values = np.take(np.asarray(target.values), keep, axis=axis)
    shape = [1] * values.ndim
    shape[axis] = len(keep)
    factor = z_factor[[int(z_values[index]) for index in keep]].reshape(shape)
    renormalized = (np.conj(values) if conjugate else values) * factor
    coords = {name: list(target.coords[name]) for name in target.dims}
    coords["z"] = [int(z_values[index]) for index in keep]
    attrs = dict(target.attrs) | {
        "renormalization": "RI/MOM external factor: X_R = conj(X_bare) * Z(z)" if conjugate
        else "RI/MOM external factor: X_R = X_bare * Z(z)",
        "renormalization_uncertainty": "Z uncertainties not propagated",
    }
    return EnsembleData(target.ensemble, target.resample, list(renormalized), list(target.dims), coords, attrs)


def _path(value) -> Path:
    if isinstance(value, dict):
        value = value.get("file", value.get("path"))
    return Path(value)


def _components(result) -> list[tuple[str, tuple[int, ...]]]:
    """(name, index) for every combination of the non-z coordinates, e.g. ('H_u-d', (0, 0))."""
    other = [dim for dim in result.dims if dim != "z"]
    labels = [[str(value) for value in result.coords[dim]] for dim in other]
    return [
        ("_".join(names) if names else "result", tuple(index))
        for names, index in zip(itertools.product(*labels), itertools.product(*(range(len(item)) for item in labels)))
    ]


def _series(values: np.ndarray, dims: list[str], index: tuple[int, ...]) -> np.ndarray:
    """(sample, z) slice of one component."""
    moved = np.moveaxis(values, dims.index("z") + 1, -1)  # (sample, other..., z)
    return moved[(slice(None), *index)]


def _write_hdf5(result, path: Path) -> None:
    import h5py

    values = np.asarray(result.values)
    with h5py.File(path, "w") as handle:
        handle["z"] = np.asarray(result.coords["z"])
        for name, index in _components(result):
            series = _series(values, result.dims, index)
            handle[name] = np.stack([series.real, series.imag], axis=-1)
        handle.attrs["layout"] = "dataset <components>: (sample, z, [real, imag]); renormalized"


def _plot(result, directory: Path) -> list[str]:
    from matplotlib.figure import Figure

    values = np.asarray(result.values)
    z = np.asarray(result.coords["z"])
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, index in _components(result):
        series = _series(values, result.dims, index)
        figure = Figure(figsize=(7, 4.5))
        axis = figure.subplots()
        for offset, (part, marker) in enumerate((("real", "o"), ("imag", "s"))):
            component = getattr(series, part)
            axis.errorbar(z + 0.08 * offset, component.mean(0), sample_sdev(component, result.resample), fmt=marker,
                          ms=3.5, capsize=2, label=("Re " if part == "real" else "Im ") + name)
        axis.axhline(0, color="k", lw=0.5)
        axis.set_xlabel("z / a")
        axis.set_title(f"{name}, RI/MOM renormalized")
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(directory / f"{name}_renormalized.png", dpi=120)
        written.append(f"plots/{name}_renormalized.png")
    return written


def run(context: ToolContext) -> None:
    conjugate = bool(context.params.get("conjugate", True))
    target = load_data(context.inputs["target"])
    z_factor_path = _path(context.inputs["z_factor"])
    result = apply_ri_mom(target, load_ri_mom_factor(z_factor_path), conjugate=conjugate)
    result.array.attrs["sample_error_mode"] = str(context.manifest["metadata"]["sample_error_mode"])
    result.array.attrs["z_factor_file"] = str(z_factor_path)
    directory = context.artifact_directory
    result.to_netcdf(directory / "output.nc")
    _write_hdf5(result, directory / "renormalized.hdf5")
    plots = _plot(result, directory / "plots")
    values = np.asarray(result.values)
    z = [int(value) for value in result.coords["z"]]
    diagnostics = {
        "strategy": "ri_mom", "type": "apply", "conjugate": conjugate,
        "z_factor_file": str(z_factor_path), "dims": result.dims, "z_range_lattice": [min(z), max(z)],
        "z_count": len(z), "sample_count": result.n_sample,
        "z0_real": {
            name: f"{_series(values, result.dims, index)[:, 0].real.mean():.4g} +- "
            f"{sample_sdev(_series(values, result.dims, index)[:, 0].real, result.resample):.2g}"
            for name, index in _components(result)
        },
    }
    diagnostic_path = directory / "diagnostics" / "renormalization.json"
    diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostic_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    context.finish(result, {
        "stage_id": context.stage_id, "job_id": context.job_id, "result": "renormalized_matrix_element",
        "decisions": {"strategy": "ri_mom", "type": "apply", "conjugate": conjugate},
        "diagnostics": diagnostics,
        "artifacts": ["output.nc", "renormalized.hdf5", "diagnostics/renormalization.json", *plots],
    })
