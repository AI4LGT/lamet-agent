"""Backus-Gilbert reconstruction of quasi-GPDs from renormalized coordinate-space H and E."""

from __future__ import annotations

import json

import numpy as np

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.data import EnsembleData, sample_sdev

from ._inspection import prepare, reconstruct, scan


def _plot(prepared, results: dict[int, np.ndarray], zmax: int, gpd_index: int, path) -> None:
    """f(x) with its error band for the chosen zmax, and the neighbouring zmax as dashed lines."""
    from matplotlib.figure import Figure

    name = prepared.gpds[gpd_index]
    figure = Figure(figsize=(7, 4.5))
    axis = figure.subplots()
    for flavor_index, flavor in enumerate(prepared.flavors):
        values = results[zmax][:, gpd_index, flavor_index]
        mean, error = values.mean(0), sample_sdev(values, prepared.mode)
        (line,) = axis.plot(prepared.x, mean, label=f"{name}(x), {flavor}, zmax={zmax}")
        axis.fill_between(prepared.x, mean - error, mean + error, color=line.get_color(), alpha=0.3, lw=0)
        for neighbour in (zmax - 1, zmax + 1):
            if neighbour in results:
                axis.plot(prepared.x, results[neighbour][:, gpd_index, flavor_index].mean(0), "--", lw=0.8,
                          color=line.get_color(), alpha=0.7, label=f"zmax={neighbour}")
    axis.axhline(0, color="k", lw=0.5)
    axis.set_xlabel("x")
    axis.set_ylabel(f"{name}(x)")
    axis.set_title(f"Backus-Gilbert quasi-{name}")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def _load_reference(value, gpds: list[str], group_name: str, ref_zmax: int) -> tuple[dict, dict]:
    """{gpd: {zmax: (x, value, error)}} from <group_name>/<gpd>/zmax<n>, and the attributes of zmax=ref_zmax."""
    import h5py

    if isinstance(value, dict):
        value = value.get("file", value.get("path"))
    reference: dict = {}
    attrs: dict = {}
    with h5py.File(value, "r") as file:
        handle = file[group_name] if group_name else file
        for gpd in gpds:
            if gpd not in handle:
                continue
            for key in handle[gpd]:
                group = handle[gpd][key]
                zmax = int(key.replace("zmax", ""))
                reference.setdefault(gpd, {})[zmax] = (group["x"][...], group["value"][...], group["error"][...])
                if zmax == ref_zmax and not attrs:
                    attrs = {name: group.attrs[name].item() if hasattr(group.attrs[name], "item")
                             else group.attrs[name] for name in group.attrs}
    if not any(ref_zmax in item for item in reference.values()):
        raise ValueError(f"reference file has no {group_name}/<gpd>/zmax{ref_zmax}")
    return reference, attrs


def _plot_compare(prepared, quasi: np.ndarray, params: tuple, gpd_index: int, reference: dict, ref_zmax: int,
                  ref_attrs: dict, path) -> None:
    """This run's result against the reference curve; first flavor."""
    from matplotlib.figure import Figure

    name = prepared.gpds[gpd_index]
    zmax, xc_bg, rho = params
    figure = Figure(figsize=(7, 4.5))
    axis = figure.subplots()
    values = quasi[:, gpd_index, 0]
    mean, error = values.mean(0), sample_sdev(values, prepared.mode)
    axis.fill_between(prepared.x, mean - error, mean + error, color="tab:blue", alpha=0.35, lw=0)
    axis.plot(prepared.x, mean, color="tab:blue",
              label=f"this work, {prepared.flavors[0]} (zmax={zmax}, xc_bg={xc_bg}, rho={rho})")
    x, center, sigma = reference[name][ref_zmax]
    inside = (x >= prepared.x[0]) & (x <= prepared.x[-1])
    axis.fill_between(x[inside], (center - sigma)[inside], (center + sigma)[inside], color="tab:red", alpha=0.2,
                      lw=0)
    ref_label = f"reference (zmax={ref_zmax}, xc_bg={ref_attrs.get('BG_xc', '?')}, rho={ref_attrs.get('rho', '?')})"
    axis.plot(x[inside], center[inside], "--", color="tab:red", lw=1.4, label=ref_label)
    axis.axhline(0, color="k", lw=0.5)
    axis.set_xlabel("x")
    axis.set_ylabel(f"{name}(x)")
    axis.set_title(f"quasi-{name}: this work vs reference", fontsize=10)
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def _compare(prepared, quasi: np.ndarray, params: tuple, reference: dict, ref_zmax: int) -> dict:
    """(this run - reference) / combined sigma on the x grid of this run."""
    zmax, xc_bg, rho = params
    table = {"this_run": {"zmax": zmax, "xc_bg": xc_bg, "rho": rho}, "reference_zmax": ref_zmax}
    for g, gpd in enumerate(prepared.gpds):
        if ref_zmax not in reference.get(gpd, {}):
            continue
        values = quasi[:, g, 0]
        mean, error = values.mean(0), sample_sdev(values, prepared.mode)
        x, center, sigma = reference[gpd][ref_zmax]
        pull = (mean - np.interp(prepared.x, x, center)) / np.hypot(error, np.interp(prepared.x, x, sigma))
        # The reconstruction jumps at x = 0; interpolating the reference across the jump is meaningless there.
        away = (np.abs(prepared.x) > 0.01) & (prepared.x >= x[0]) & (prepared.x <= x[-1])
        table[gpd] = {"median_abs_pull": round(float(np.median(np.abs(pull[away]))), 3),
                      "max_abs_pull": round(float(np.max(np.abs(pull[away]))), 3),
                      "excluded": "|x| <= 0.01 (jump of the reconstruction at x = 0)"}
    return table


def run(context: ToolContext, session: LlmSession) -> None:
    del session  # the only model call is the parameter null hook, resolved before the workflow
    prepared = prepare(context)
    zmax, xc_bg, rho = int(context.params["zmax"]), float(context.params["xc_bg"]), float(context.params["rho"])
    if zmax > int(prepared.z[-1]):
        raise ValueError(f"zmax={zmax} exceeds the largest available z/a={int(prepared.z[-1])}")
    results = {value: reconstruct(prepared, value, xc_bg, rho)
               for value in (zmax - 1, zmax, zmax + 1) if 1 <= value <= int(prepared.z[-1])}
    quasi = results[zmax]  # (sample, gpd, flavor, x)

    directory = context.artifact_directory
    (directory / "plots").mkdir(parents=True, exist_ok=True)
    attrs = {"method": "Backus-Gilbert (BG_mode.py)", "zmax": zmax, "xc_bg": xc_bg, "rho": rho,
             "input_imag_sign": int(context.params.get("input_imag_sign", 1)),
             "pz_units_of_2pi_over_L": int(context.params["pz"]),
             "spatial_extent": int(context.params["spatial_extent"])}
    output = EnsembleData(None, prepared.mode, list(quasi), ["gpd", "flavor", "x"],
                          {"gpd": prepared.gpds, "flavor": prepared.flavors,
                           "x": [round(float(v), 10) for v in prepared.x]}, attrs)
    output.to_netcdf(directory / "output.nc")
    import h5py

    with h5py.File(directory / "quasi_gpd.hdf5", "w") as handle:
        handle["x"] = prepared.x
        for g, gpd in enumerate(prepared.gpds):
            for f, flavor in enumerate(prepared.flavors):
                handle[f"{gpd}_{flavor}"] = quasi[:, g, f]
        handle.attrs["layout"] = "dataset <gpd>_<flavor>: (sample, x); Backus-Gilbert quasi-distribution"
        for key, value in attrs.items():
            handle.attrs[key] = value
    for g, gpd in enumerate(prepared.gpds):
        _plot(prepared, results, zmax, g, directory / "plots" / f"{gpd}_x.png")
    comparison = None
    if context.params.get("compare_reference", False):
        ref_zmax = int(context.params.get("reference_zmax", 9))
        reference, ref_attrs = _load_reference(context.inputs["reference"], prepared.gpds,
                                               str(context.params.get("reference_group", "quasi")), ref_zmax)
        for g, gpd in enumerate(prepared.gpds):
            if ref_zmax in reference.get(gpd, {}):
                _plot_compare(prepared, quasi, (zmax, xc_bg, rho), g, reference, ref_zmax, ref_attrs,
                              directory / "plots" / f"{gpd}_x_compare.png")
        comparison = _compare(prepared, quasi, (zmax, xc_bg, rho), reference, ref_zmax)
        (directory / "reference_comparison.json").write_text(json.dumps(comparison, indent=1), encoding="utf-8")
    metrics = scan(prepared) if context.state.get("bg_parameter_provenance") else None
    if metrics is not None:
        (directory / "bg_scan.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    provenance = context.state.get("null_hook_provenance", {})
    suggestions = context.state.get("bg_parameter_provenance", [])
    summary = {
        "stage_id": context.stage_id,
        "job_id": context.job_id,
        "result": "quasi_gpd_x_space",
        "decisions": {
            "zmax": zmax, "xc_bg": xc_bg, "rho": rho,
            "source": {key: ("model" if provenance.get(key) else "manifest") for key in ("zmax", "xc_bg", "rho")},
            "rationale": suggestions[-1]["rationale"] if suggestions else None,
        },
        "diagnostics": {
            "x_range": [float(prepared.x[0]), float(prepared.x[-1])], "x_count": int(prepared.x.size),
            "n_samples": int(quasi.shape[0]),
            "value_at_x0": {
                f"{gpd}_{flavor}": f"{quasi[:, g, f, np.argmin(np.abs(prepared.x))].mean():.4g} +- "
                f"{sample_sdev(quasi[:, g, f, np.argmin(np.abs(prepared.x))], prepared.mode):.2g}"
                for g, gpd in enumerate(prepared.gpds) for f, flavor in enumerate(prepared.flavors)
            },
        },
        "artifacts": ["output.nc", "quasi_gpd.hdf5", *[f"plots/{gpd}_x.png" for gpd in prepared.gpds]]
        + (["bg_scan.json"] if metrics is not None else []),
    }
    if comparison is not None:
        summary["diagnostics"]["reference_comparison"] = comparison
        compare_plots = [f"plots/{gpd}_x_compare.png" for gpd in prepared.gpds]
        summary["artifacts"] += ["reference_comparison.json"] + [
            name for name in compare_plots if (directory / name).is_file()]
    context.finish(output, summary)
