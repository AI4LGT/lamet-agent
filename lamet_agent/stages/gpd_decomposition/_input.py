"""Read the standardized nucleon GPD HDF5 file.

Expected layout (row i of every array belongs to ``conf_list[i]``)::

    conf_list                                       (N,)
    2pt_sink                                        (N, T)
    case<c>/3pt/stout<s>/proj<p>/<gamma>/Pi=...     (N, tau, z, 8)
    case<c>/2pt_source/Pi=...                       (N, T)

Each ``case<c>`` group carries the integer attributes ``Pi`` and ``Pf``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .physics import CHANNELS

_CASE_RE = re.compile(r"^case(\d+)$")


@dataclass(frozen=True)
class CaseData:
    """Raw configuration-major data of one source/sink kinematic case."""

    case: int
    source_momentum: tuple[int, int, int]
    sink_momentum: tuple[int, int, int]
    three_point: np.ndarray  # (N, channel, tau, z, 8), channels in physics.CHANNELS order
    two_point_source: np.ndarray  # (N, T)


def list_cases(path: str | Path) -> list[int]:
    with h5py.File(path, "r") as handle:
        return sorted(int(match.group(1)) for name in handle if (match := _CASE_RE.match(name)))


def read_common(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(conf_list, two_point_sink)``."""
    with h5py.File(path, "r") as handle:
        for key in ("conf_list", "2pt_sink"):
            if key not in handle:
                raise KeyError(f"{path}: missing dataset '{key}'")
        conf_list = np.asarray(handle["conf_list"][...], dtype=int)
        sink = np.asarray(handle["2pt_sink"][...], dtype=float)
    if sink.shape[0] != conf_list.size:
        raise ValueError(f"{path}: 2pt_sink has {sink.shape[0]} rows but conf_list has {conf_list.size}")
    return conf_list, sink


def read_case(path: str | Path, case: int, stout: int) -> CaseData:
    """Read one case; raise with a precise message when the layout is not as expected."""
    with h5py.File(path, "r") as handle:
        n_conf = handle["conf_list"].shape[0]
        group = handle[f"case{case}"]
        pi = tuple(int(v) for v in group.attrs["Pi"])
        pf = tuple(int(v) for v in group.attrs["Pf"])
        label = "Pi=" + "_".join(f"{v:+d}" for v in pi)
        blocks = []
        for proj, gamma in CHANNELS:
            key = f"3pt/stout{stout}/proj{proj}/{gamma}/{label}"
            if key not in group:
                raise KeyError(f"{path}: case{case} is missing '{key}'")
            blocks.append(np.asarray(group[key][...], dtype=float))
        source_key = f"2pt_source/{label}"
        if source_key not in group:
            raise KeyError(f"{path}: case{case} is missing '{source_key}'")
        source = np.asarray(group[source_key][...], dtype=float)
    three = np.stack(blocks, axis=1)
    if three.shape[0] != n_conf or source.shape[0] != n_conf:
        raise ValueError(f"{path}: case{case} rows do not match conf_list")
    if three.ndim != 5 or three.shape[-1] != 8:
        raise ValueError(f"{path}: case{case} 3pt arrays must have shape (N, tau, z, 8)")
    return CaseData(case, pi, pf, three, source)
