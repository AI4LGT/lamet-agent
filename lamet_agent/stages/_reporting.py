"""Shared, deterministic helpers for stage-level Markdown reports."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class StageReportRecord:
    """One completed job presented to its owning stage reporter."""

    job_id: str
    params: Mapping[str, Any]
    inputs: Mapping[str, Any]
    output: Any
    summary: Mapping[str, Any]
    artifact_directory: Path


GPD_LABELS = {
    "H": "$H$", "E": "$E$",
    "Htilde": r"$\widetilde H$", "Etilde": r"$\widetilde E$",
    "HT": r"$H_T$", "ET": r"$E_T$", "HtildeT": r"$\widetilde H_T$", "EtildeT": r"$\widetilde E_T$",
}


def format_value(value: Any) -> str:
    """Format compact scalar or structured report values deterministically."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:.6g}" if math.isfinite(value) else str(value)
    if isinstance(value, (dict, list, tuple)):
        return f"`{json.dumps(value, sort_keys=True, ensure_ascii=False)}`"
    return str(value)


def output_attrs(record: StageReportRecord) -> Mapping[str, Any]:
    attrs = getattr(record.output, "attrs", {})
    return attrs if isinstance(attrs, Mapping) else {}


def kinematic_series_label(
    attrs: Mapping[str, Any],
    *,
    spacing_fm: Any,
    fallback: str = "",
    coordinate: str | None = None,
) -> str:
    """Format one common kinematic label for PDF/DA and GPD stage plots."""
    spacing = float(spacing_fm) if isinstance(spacing_fm, Real) and not isinstance(spacing_fm, bool) else float("nan")
    spacing_label = rf", $a={spacing:.2f}\,\mathrm{{fm}}$" if math.isfinite(spacing) and spacing > 0.0 else ""
    target = str(attrs.get("target_observable", attrs.get("observable", ""))).lower()
    is_gpd = target == "gpd"
    if is_gpd:
        if spacing_label and spacing != round(spacing, 2):
            spacing_label = rf", $a={spacing:.4g}\,\mathrm{{fm}}$"
        xi = attrs.get("xi")
        if not isinstance(xi, Real) or isinstance(xi, bool) or not math.isfinite(float(xi)):
            if attrs.get("momentum_gev") == 0.0 and attrs.get("t_gev2") == 0.0:
                return rf"$P_z=0$ reference ($\xi$ undefined), $Q^2=0.00\,\mathrm{{GeV}}^2${spacing_label}"
            return fallback
        if coordinate == "Q2":
            return rf"$\xi={float(xi):.2f}${spacing_label}"
        t_value = attrs.get("t_gev2")
        if not isinstance(t_value, Real) or isinstance(t_value, bool) or not math.isfinite(float(t_value)):
            return fallback
        q2 = 0.0 if float(t_value) == 0.0 else -float(t_value)
        skew = (rf"$|\xi|={abs(xi):.2f}$, paired average" if attrs.get("signed_z_completion") == "gpd_midpoint_average"
                else rf"$\xi={float(xi):.2f}$")
        transfer = f"{q2:.3g}" if 0 < abs(q2) < 0.1 else f"{q2:.2f}"
        return rf"$Q^2={transfer}\,\mathrm{{GeV}}^2$, {skew}{spacing_label}"
    momentum = attrs.get("momentum_gev")
    if isinstance(momentum, Real) and not isinstance(momentum, bool) and math.isfinite(float(momentum)):
        symbol = r"P_z" if attrs.get("longitudinal_direction") is not None else "P"
        return rf"${symbol}={float(momentum):.2f}\,\mathrm{{GeV}}${spacing_label}"
    return fallback


def artifact_rows(record: StageReportRecord, stage_directory: Path) -> list[str]:
    """Return verified Markdown rows for every artifact declared by a job."""
    raw = record.summary.get("artifacts", [])
    if not isinstance(raw, list) or any(not isinstance(value, str) for value in raw):
        raise TypeError(f"job '{record.job_id}' summary.artifacts must be a string list")
    rows: list[str] = []
    for relative in raw:
        path = (record.artifact_directory / relative).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"job '{record.job_id}' declared missing artifact: {path}")
        link = path.relative_to(stage_directory.resolve()).as_posix()
        rows.append(f"| `{record.job_id}` | [{relative}]({link}) |")
    return rows


def figure_lines(record: StageReportRecord, stage_directory: Path) -> list[str]:
    """Render SVG plots inline and link all other declared plot formats."""
    raw = record.summary.get("artifacts", [])
    if not isinstance(raw, list):
        raise TypeError(f"job '{record.job_id}' summary.artifacts must be a list")
    lines: list[str] = []
    for relative in raw:
        if not isinstance(relative, str) or Path(relative).suffix.lower() not in {".pdf", ".svg"}:
            continue
        path = (record.artifact_directory / relative).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"job '{record.job_id}' declared missing plot: {path}")
        link = path.relative_to(stage_directory.resolve()).as_posix()
        label = f"{record.job_id}: {Path(relative).stem}"
        lines.append(f"![{label}]({link})" if path.suffix.lower() == ".svg" else f"[{label}]({link})")
    return lines or ["No plot artifacts were declared."]


def describe_grid(values: Any, *, symbol: str = "x") -> str:
    """Describe a finite one-dimensional coordinate grid."""
    grid = np.asarray(values, dtype=float)
    if grid.ndim != 1 or not grid.size or np.any(~np.isfinite(grid)):
        return "not available"
    if grid.size == 1:
        return f"one point at ${symbol}={grid[0]:.6g}$"
    spacing = np.diff(grid)
    if np.allclose(spacing, spacing[0], rtol=1e-7, atol=1e-12):
        return (
            f"{grid.size} points from ${symbol}={grid[0]:.6g}$ to ${symbol}={grid[-1]:.6g}$ "
            f"with $\\Delta {symbol}={spacing[0]:.6g}$"
        )
    return f"{grid.size} nonuniform points from ${symbol}={grid.min():.6g}$ to ${symbol}={grid.max():.6g}$"


_OVERLAY_SERIES_LIMIT = 6


def overlay_groups(items: list[Any], *, limit: int = _OVERLAY_SERIES_LIMIT) -> list[list[Any]]:
    """Split overlay series into even groups that never exceed the series limit."""
    if limit < 1:
        raise ValueError("overlay series limit must be a positive integer")
    count = len(items)
    if count == 0:
        return []
    n_groups = math.ceil(count / limit)
    base, extra = divmod(count, n_groups)
    groups: list[list[Any]] = []
    start = 0
    for index in range(n_groups):
        size = base + (1 if index < extra else 0)
        groups.append(items[start : start + size])
        start += size
    return groups


def grid_segments(values: Any) -> list[np.ndarray]:
    """Split an ordered grid where spacing exceeds twice its median spacing."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError("report grid must be nonempty, finite and strictly increasing")
    spacing = np.diff(x)
    cuts = np.flatnonzero(spacing > 2 * np.median(spacing) + 1e-12) + 1 if x.size >= 4 else []
    return list(np.split(np.arange(x.size), cuts))


def stage_overlay_lines(
    records: tuple[StageReportRecord, ...],
    artifact_directory: Path,
    *,
    coordinate: str,
    stem: str,
    ylabel: str | Mapping[str, str],
    xlabel: str | None = None,
    band: bool = False,
    series_label: Callable[[StageReportRecord], str] | None = None,
    split_gaps: bool = False,
    legend_below: bool = False,
    scale_gpd_z_by_spacing: bool = False,
    separate_zero_transfer: bool = False,
) -> list[str]:
    """Create stage-level real/imaginary overlays from compatible 1D outputs."""
    from lamet_agent.plotting import configure_plot, errorband, errorline, save_figure, series_color, start_plot

    usable = [
        record for record in records
        if coordinate in getattr(record.output, "dims", [])
        and (
            getattr(record.output, "dims", None) == [coordinate]
            or str(output_attrs(record).get("target_observable", "")).lower() == "gpd"
        )
    ]
    if not usable:
        return ["No compatible one-dimensional outputs were available for a stage overlay."]
    q2_zero_records = [record for record in usable if output_attrs(record).get("t_gev2") == 0.0]
    q2_nonzero_records = [
        record for record in usable
        if output_attrs(record).get("t_gev2") is not None and output_attrs(record).get("t_gev2") != 0.0
    ]
    separate_q2 = (
        separate_zero_transfer
        and all(str(output_attrs(record).get("target_observable", "")).lower() == "gpd" for record in usable)
        and len(q2_zero_records) + len(q2_nonzero_records) == len(usable)
        and q2_zero_records and q2_nonzero_records
    )
    channel_group_limit = max(
        1,
        _OVERLAY_SERIES_LIMIT // max(
            math.prod(len(record.output.coords[dim]) for dim in record.output.dims if dim != coordinate)
            for record in usable
        ),
    )
    partitions = (
        (("_q2_zero", "$Q^2=0$", q2_zero_records), ("_q2_nonzero", "$Q^2\\ne0$", q2_nonzero_records))
        if separate_q2 else (("", "", usable),)
    )
    components_by_job = {}
    gpd_boosts = {}
    for record in usable:
        attrs = output_attrs(record)
        is_gpd = str(attrs.get("target_observable", "")).lower() == "gpd"
        momentum = attrs.get("momentum_gev")
        if is_gpd and isinstance(momentum, Real) and math.isfinite(momentum):
            gpd_boosts[record.job_id] = momentum
        component = attrs.get("output_component", attrs.get("fitting_component"))
        values = record.output.values
        parts = ("real", "imag") if np.iscomplexobj(values) else ("real",)
        if is_gpd and component in {"re", "im"}:
            unfit = values.imag if component == "re" else values.real
            if not np.iscomplexobj(values) or not np.any(unfit):
                parts = ("real",) if component == "re" else ("imag",)
        components_by_job[record.job_id] = parts
    available = set().union(*components_by_job.values())
    show_boost = coordinate in {"z", "x"} and len(set(gpd_boosts.values())) > 1
    draw = errorband if band else errorline
    lines: list[str] = (
        [
            "The $Q^2=0$ reference is plotted separately from nonzero-transfer GPDs so its statistical range does not "
            "compress the other curves.",
            "",
        ]
        if separate_q2
        else []
    )
    for component, suffix in (("real", "Re"), ("imag", "Im")):
        if component not in available:
            continue
        if isinstance(ylabel, Mapping):
            axis_ylabel = str(ylabel[component])
            caption = suffix or axis_ylabel
        else:
            axis_ylabel = f"{suffix} {ylabel}".strip()
            caption = suffix or ylabel
        suffix_name = f"_{component}" if len(available) > 1 else ""
        plot_groups = []
        for plot_suffix, q2_label, records_by_q2 in partitions:
            selected = [record for record in records_by_q2 if component in components_by_job[record.job_id]]
            groups = overlay_groups(selected, limit=channel_group_limit)
            plot_groups.extend(
                (plot_suffix, q2_label, index, group, len(groups)) for index, group in enumerate(groups, start=1)
            )
        for plot_suffix, q2_label, group_index, group, group_count in plot_groups:
            start_plot()
            series_index = 0
            title = None
            for record in group:
                channel_dims = [dim for dim in record.output.dims if dim != coordinate]
                channel_indices = np.ndindex(tuple(len(record.output.coords[dim]) for dim in channel_dims))
                for channel_index in channel_indices:
                    channel = record.output
                    labels = []
                    for dim, index in zip(channel_dims, channel_index):
                        value = record.output.coords[dim][index]
                        labels.append(GPD_LABELS.get(value, f"gpd={value}") if dim == "gpd" else f"{dim}={value}")
                        channel = channel.at(dim, value)
                    channel_label = ", ".join(labels)
                    data = getattr(channel, component) if np.iscomplexobj(channel.values) else channel
                    mode = str(data.attrs.get("sample_error_mode", "covariance"))
                    average = data.average(mode)
                    x = np.asarray(data.coords[coordinate])
                    if (scale_gpd_z_by_spacing and coordinate == "z"
                            and str(data.attrs.get("target_observable", "")).lower() == "gpd"
                            and data.attrs.get("coord_unit") == "fm"):
                        x = x / float(data.ensemble.a_s)
                    segments = grid_segments(x) if split_gaps else [np.arange(len(x))]
                    if series_label is not None:
                        label = series_label(record)
                    else:
                        label = kinematic_series_label(
                            output_attrs(record),
                            spacing_fm=getattr(record.output.ensemble, "a_s", None),
                            fallback=record.job_id,
                            coordinate=coordinate,
                        )
                    if show_boost and record.job_id in gpd_boosts and gpd_boosts[record.job_id] != 0.0:
                        label += rf", $P_z={gpd_boosts[record.job_id]:.2f}\,\mathrm{{GeV}}$"
                    if "gpd" in channel_dims and len(group) == 1:
                        title, label = label, channel_label
                    elif channel_label:
                        label = f"{label}, {channel_label}"
                    for segment_index, indices in enumerate(segments):
                        draw(x[indices], average[indices], color=series_color(series_index),
                             label=label if segment_index == 0 else None)
                    series_index += 1
            configure_plot(
                xlabel=xlabel or coordinate,
                ylabel=axis_ylabel,
                legend=True,
                legend_below=legend_below,
                title=title,
            )
            if group_count == 1:
                plot_stem = f"{stem}{plot_suffix}{suffix_name}"
                plot_caption = f"{caption} stage overlay {q2_label}".strip()
            else:
                plot_stem = f"{stem}{plot_suffix}{suffix_name}_{group_index}"
                plot_caption = f"{caption} stage overlay {q2_label} ({group_index}/{group_count})".strip()
            pdf = artifact_directory / "plots" / f"{plot_stem}.pdf"
            svg = artifact_directory / "plots" / f"{plot_stem}.svg"
            save_figure(pdf, svg)
            lines.extend(
                [
                    f"![{plot_caption}](plots/{svg.name})",
                    "",
                    f"[{plot_caption} (PDF)](plots/{pdf.name})",
                    "",
                ]
            )
    return lines


def write_report(artifact_directory: Path, lines: list[str]) -> Path:
    """Write the one canonical stage report."""
    path = artifact_directory / "report.md"
    if path.exists():
        raise FileExistsError(f"stage report already exists: {path}")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path
