"""RI/MOM matrix matching of quasi-distributions to the light cone (reference RM_match.py).

The one-loop RI'/MOM (pslash projector) matching kernel and its discretised
plus prescription are ported unchanged from the matrix-matching part of
RM_match.py. All momenta and scales are in lattice units, as in that script.
The quasi-distribution is related to the light-cone one by q~ = M q with
M = I + C; the light-cone distribution is obtained per sample by inverting M.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lamet_agent.agent import ToolContext
from lamet_agent.data import EnsembleData, sample_sdev
from lamet_agent.stages._reporting import artifact_rows, describe_grid, figure_lines, format_value

CF = 4 / 3
HBAR_C_GEV_FM = 0.1973269631


# ----------------------------------------------------------------------------
# Kernel (RM_match.py)
# ----------------------------------------------------------------------------
def f1ps(x, pz_over_mu):
    if x >= 1:
        return (1 + x**2) / (1 - x) * np.log(x / (x - 1)) + 1
    elif 0 < x < 1:
        return (1 + x**2) / (1 - x) * np.log(4 * x * (1 - x) * pz_over_mu**2) - x * (1 + x) / (1 - x)
    elif x <= 0:
        return -(1 + x**2) / (1 - x) * np.log(x / (x - 1)) - 1


def f2ps(x, r):
    if x >= 1:
        I1 = (3 - 3 * r - 2 * x) / 2 / (r - 1) / (x - 1) + (4 * r * x - 8 * x**2 + 8 * x**3) / (
            r - 4 * x + 4 * x**2
        ) ** 2
        I2 = (2 - 2 * r - r * x + 2 * x**2) / (r - 1) ** (3 / 2) / (x - 1) * np.arctan((r - 1) ** 0.5 / (2 * x - 1))
        return I1 + I2
    elif 0 < x < 1:
        I1 = (3 - 3 * r - 2 * x + 4 * x**2) / 2 / (r - 1) / (1 - x)
        I2 = (-2 + 2 * r + r * x - 2 * x**2) / (r - 1) ** (3 / 2) / (1 - x) * np.arctan((r - 1) ** 0.5)
        return I1 + I2
    elif x <= 0:
        I1 = -(3 - 3 * r - 2 * x) / 2 / (r - 1) / (x - 1) - (4 * r * x - 8 * x**2 + 8 * x**3) / (
            r - 4 * x + 4 * x**2
        ) ** 2
        I2 = -(2 - 2 * r - r * x + 2 * x**2) / (r - 1) ** (3 / 2) / (x - 1) * np.arctan((r - 1) ** 0.5 / (2 * x - 1))
        return I1 + I2


def I_xy(x_list):
    N_points = len(x_list)
    I_matrix = np.eye(N_points)
    return I_matrix


def C_RM_matrix(x_list, pz, mu, *, pzR, muR, alphas):
    """One-loop matching matrix C(x, y); the diagonal implements the plus prescription."""
    N_points = len(x_list)
    matrix = np.zeros((N_points, N_points))
    dy = x_list[1] - x_list[0]
    for j in range(N_points):
        y = x_list[j]
        col_sum_off_diag = 0.0
        for i in range(N_points):
            if i == j:
                continue
            x = x_list[i]
            xi = x / y
            val = 0.0
            val = f1ps(xi, y * pz / mu)
            val -= abs(y) * pz / pzR * f2ps(1 + y * pz / pzR * (xi - 1), muR**2 / pzR**2)
            measure = dy / abs(y)
            matrix[i, j] = val * measure
            col_sum_off_diag += matrix[i, j]
        matrix[j, j] = -col_sum_off_diag
    return alphas * CF / 2 / np.pi * matrix


def matching_matrix(x_list, pz, mu, *, pzR, muR, alphas) -> np.ndarray:
    """M = I + C with q~ = M q (RM_match.py)."""
    return I_xy(x_list) + C_RM_matrix(x_list, pz, mu, pzR=pzR, muR=muR, alphas=alphas)


def check_grid(x_list: np.ndarray) -> None:
    """The discretisation needs a uniform grid that avoids y = 0 (the kernel contains 1/|y|)."""
    steps = np.diff(x_list)
    if x_list.size < 2 or not np.allclose(steps, steps[0], rtol=1e-6, atol=0.0):
        raise ValueError("RI/MOM matrix matching needs a uniform x grid")
    if np.any(np.abs(x_list) < 1e-12):
        raise ValueError("RI/MOM matrix matching needs an x grid without x = 0 (use an even number of points)")


# ----------------------------------------------------------------------------
# Stage job
# ----------------------------------------------------------------------------
def _load(value) -> EnsembleData:
    if isinstance(value, EnsembleData):
        return value
    if isinstance(value, dict):
        value = value.get("file", value.get("path"))
    return EnsembleData.from_netcdf(Path(value))


def _plot(x, quasi, matched, mode, name, path) -> None:
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 4.5))
    axis = figure.subplots()
    for values, label in ((quasi, f"quasi-{name}"), (matched, f"light-cone {name} (RI/MOM matched)")):
        mean, error = values.mean(0), sample_sdev(values, mode)
        (line,) = axis.plot(x, mean, label=label)
        axis.fill_between(x, mean - error, mean + error, color=line.get_color(), alpha=0.3, lw=0)
    axis.axhline(0, color="k", lw=0.5)
    axis.set_xlabel("x")
    axis.set_ylabel(f"{name}(x)")
    axis.set_title(f"RI/MOM matrix matching: {name}")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def _apply(matrix: np.ndarray, values: np.ndarray, inversion: str) -> np.ndarray:
    """Light-cone values from quasi values (..., x) with the selected inversion."""
    flat = values.reshape(-1, matrix.shape[0]).T
    if inversion == "inverse":
        matched = np.linalg.solve(matrix, flat)
    else:  # first order: q = (I - C) q~
        matched = (2 * np.eye(matrix.shape[0]) - matrix) @ flat
    return matched.T.reshape(values.shape)


def _compare(context, quasi: EnsembleData, x_list, matched: np.ndarray, inversion: str, directory) -> dict:
    """Compare this run's light-cone result with <group>/<gpd>/zmax<reference_zmax> (first flavor)."""
    import h5py
    from matplotlib.figure import Figure

    ref_zmax = int(context.params.get("reference_zmax", 9))
    value = context.inputs["reference"]
    if isinstance(value, dict):
        value = value.get("file", value.get("path"))
    group_name = str(context.params.get("reference_group", "lightcone"))
    run_params = {key: (quasi.attrs[key].item() if hasattr(quasi.attrs.get(key), "item") else quasi.attrs.get(key))
                  for key in ("zmax", "xc_bg", "rho")}
    table = {"this_run": run_params | {"inversion": inversion}, "reference_zmax": ref_zmax}
    dims = list(quasi.dims)
    if dims[:2] != ["gpd", "flavor"]:
        raise ValueError(f"the light-cone comparison needs dims ['gpd', 'flavor', 'x'], got {dims}")
    with h5py.File(value, "r") as file:
        handle = file[group_name] if group_name else file
        for g, gpd in enumerate(str(v) for v in quasi.coords["gpd"]):
            key = f"{gpd}/zmax{ref_zmax}"
            if key not in handle:
                continue
            rx, rv, re_ = (handle[key][name][...] for name in ("x", "value", "error"))
            ref_attrs = dict(handle[key].attrs)
            ours = matched[:, g, 0]
            mean, error = ours.mean(0), sample_sdev(ours, quasi.resample)
            core = (np.abs(x_list) <= 1.0) & (np.abs(x_list) > 0.01)
            pull = (mean - np.interp(x_list, rx, rv)) / np.hypot(error, np.interp(x_list, rx, re_))
            table[gpd] = {"median_abs_pull": round(float(np.median(np.abs(pull[core]))), 3),
                          "max_abs_pull": round(float(np.max(np.abs(pull[core]))), 3),
                          "range": "0.01 < |x| <= 1"}
            figure = Figure(figsize=(7, 4.5))
            axis = figure.subplots()
            axis.fill_between(x_list, mean - error, mean + error, color="tab:blue", alpha=0.35, lw=0)
            axis.plot(x_list, mean, color="tab:blue",
                      label=f"this work, {quasi.coords['flavor'][0]} (zmax={run_params['zmax']}, "
                      f"xc_bg={run_params['xc_bg']}, rho={run_params['rho']})")
            inside = (rx >= x_list[0]) & (rx <= x_list[-1])
            axis.fill_between(rx[inside], (rv - re_)[inside], (rv + re_)[inside], color="tab:red", alpha=0.2, lw=0)
            axis.plot(rx[inside], rv[inside], "--", color="tab:red", lw=1.4,
                      label=f"reference (zmax={ref_zmax}, xc_bg={ref_attrs.get('BG_xc', '?')}, "
                      f"rho={ref_attrs.get('rho', '?')})")
            axis.axhline(0, color="k", lw=0.5)
            axis.set_xlim(-1, 1)
            axis.set_xlabel("x")
            axis.set_ylabel(f"{gpd}(x)")
            axis.set_title(f"light-cone {gpd}: this work vs reference ({inversion})", fontsize=10)
            axis.legend(fontsize=7)
            figure.tight_layout()
            figure.savefig(directory / "plots" / f"{gpd}_lightcone_compare.png", dpi=120)
    (directory / "reference_comparison.json").write_text(json.dumps(table, indent=1, default=str), encoding="utf-8")
    return table


def run(context: ToolContext) -> None:
    params = context.params
    quasi = _load(context.inputs["quasi"])
    if quasi.dims[-1] != "x":
        raise ValueError(f"RI/MOM matching needs x as the last dimension, got {quasi.dims}")
    x_all = np.asarray([float(value) for value in quasi.coords["x"]])
    window = params["lc_x_ls"]
    if isinstance(window, dict):
        keep = (x_all >= float(window["start"])) & (x_all <= float(window["stop"]))
    else:
        keep = np.isin(np.round(x_all, 10), np.round(np.asarray(window, dtype=float), 10))
        if keep.sum() != len(window):
            raise ValueError("lc_x_ls lists x values that are not on the quasi grid")
    x_list = x_all[keep]
    check_grid(x_list)
    pz = float(params["pz_lattice"]) if "pz_lattice" in params else (
        int(quasi.attrs["pz_units_of_2pi_over_L"]) * 2 * np.pi / int(quasi.attrs["spatial_extent"]))
    # The MS-bar scale follows the job's physical scale (and its systematic variations).
    mu = float(params["mu"]) * float(params["lattice_spacing_fm"]) / HBAR_C_GEV_FM
    muR, pzR, alphas = (float(params[key]) for key in ("mu_r_lattice", "pz_r_lattice", "alpha_s"))
    matrix = matching_matrix(x_list, pz, mu, pzR=pzR, muR=muR, alphas=alphas)
    inversion = str(params.get("inversion", "inverse"))

    values = np.asarray(quasi.values)[..., keep].real  # (sample, ..., x)
    matched = _apply(matrix, values, inversion)

    coords = {dim: list(quasi.coords[dim]) for dim in quasi.dims}
    coords["x"] = [round(float(v), 10) for v in x_list]
    attrs = dict(quasi.attrs) | {
        "matching": "RI/MOM matrix matching (RM_match.py), q~ = (I + C) q", "inversion": inversion,
        "mu_lattice": mu, "mu_r_lattice": muR, "pz_r_lattice": pzR, "pz_lattice": pz, "alpha_s": alphas,
        "mu_gev": float(params["mu"]), "lattice_spacing_fm": float(params["lattice_spacing_fm"]),
    }
    output = EnsembleData(quasi.ensemble, quasi.resample, list(matched), list(quasi.dims), coords, attrs)
    directory = context.artifact_directory
    (directory / "plots").mkdir(parents=True, exist_ok=True)
    output.to_netcdf(directory / "output.nc")
    np.save(directory / "matching_matrix.npy", matrix)

    import h5py

    other = [dim for dim in quasi.dims if dim != "x"]
    plots = []
    with h5py.File(directory / "lightcone_gpd.hdf5", "w") as handle:
        handle["x"] = x_list
        for index in np.ndindex(*[len(quasi.coords[dim]) for dim in other]):
            name = "_".join(str(quasi.coords[dim][i]) for dim, i in zip(other, index)) or "result"
            handle[name] = matched[(slice(None), *index)]
            handle[f"quasi_{name}"] = values[(slice(None), *index)]
            _plot(x_list, values[(slice(None), *index)], matched[(slice(None), *index)], quasi.resample, name,
                  directory / "plots" / f"{name}_matched.png")
            plots.append(f"plots/{name}_matched.png")
        handle.attrs["layout"] = "dataset <components>: (sample, x) light cone; quasi_<components>: input"

    summary_values = {}
    for index in np.ndindex(*[len(quasi.coords[dim]) for dim in other]):
        name = "_".join(str(quasi.coords[dim][i]) for dim, i in zip(other, index)) or "result"
        series = matched[(slice(None), *index)]
        dx = x_list[1] - x_list[0]
        integral = series.sum(axis=-1) * dx
        summary_values[name] = {
            "integral_lightcone": f"{integral.mean():.4g} +- {sample_sdev(integral, quasi.resample):.2g}",
            "integral_quasi": f"{(values[(slice(None), *index)].sum(axis=-1) * dx).mean():.4g}",
        }
    (directory / "diagnostics.json").write_text(json.dumps(summary_values, indent=1), encoding="utf-8")
    comparison = None
    if params.get("compare_reference", False):
        comparison = _compare(context, quasi, x_list, matched, inversion, directory)
        compare_plots = sorted(path.name for path in (directory / "plots").glob("*_lightcone_compare.png"))
        plots += [f"plots/{name}" for name in compare_plots]
    context.finish(output, {
        "stage_id": context.stage_id, "job_id": context.job_id, "result": "lightcone_distribution",
        "decisions": {"method": "ri_mom", "inversion": inversion, "mu_gev": float(params["mu"]),
                      "lattice_spacing_fm": float(params["lattice_spacing_fm"]), "mu_lattice": mu, "mu_r_lattice": muR,
                      "pz_r_lattice": pzR, "pz_lattice": pz, "alpha_s": alphas},
        "diagnostics": {"x_count": int(x_list.size), "x_range": [float(x_list[0]), float(x_list[-1])],
                        "integrals": summary_values, "reference_comparison": comparison},
        "artifacts": ["output.nc", "lightcone_gpd.hdf5", "matching_matrix.npy", "diagnostics.json", *plots]
        + (["reference_comparison.json"] if comparison is not None else []),
    })


def report_lines(records, artifact_directory):
    """Stage-report section for RI/MOM matrix-matching jobs."""
    lines = ["# RI/MOM Matrix Matching", "",
             "The quasi-distribution is related to the light-cone distribution by q~(x) = sum_y [I + C](x, y) q(y), "
             "with the one-loop RI'/MOM (pslash) kernel C of RM_match.py on a uniform x grid without x = 0; the "
             "diagonal of C implements the plus prescription. The light-cone distribution is obtained replica by "
             "replica by solving this linear system (inversion = inverse) or as q = (I - C) q~ (first_order). "
             "Scales and momenta are in lattice units.", ""]
    for record in records:
        lines.extend([f"## `{record.job_id}`", "", "| setting | value |", "|---|---|"])
        for key, value in record.summary["decisions"].items():
            lines.append(f"| {key} | {format_value(value)} |")
        for key, value in record.summary["diagnostics"].items():
            lines.append(f"| {key} | {format_value(value)} |")
        lines.extend(["", describe_grid(record.output.coords["x"]), "",
                      *figure_lines(record, artifact_directory), "", "| job | artifact |", "|---|---|",
                      *artifact_rows(record, artifact_directory), ""])
    return lines
