"""Prepare the Backus-Gilbert inputs once per job and scan the parameter candidates.

The kernel integrals depend only on the Ioffe times and xc_bg, so they are
computed once per xc_bg and cached in ``context.state``; every (zmax, rho)
candidate and every bootstrap sample then reuses them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lamet_agent.data import EnsembleData, sample_sdev

from . import physics

_STATE_KEY = "backus_gilbert_prepared"
EVIDENCE_X = (-0.6, -0.3, 0.0, 0.3, 0.6, 0.9)
WIDTH_XBAR = (0.3, 0.6)


@dataclass
class Prepared:
    mode: str
    gpds: list[str]
    flavors: list[str]
    z: np.ndarray  # lattice units
    values: np.ndarray  # (sample, gpd, flavor, z), complex
    nu: np.ndarray  # Ioffe times nu = z * Pz
    x: np.ndarray
    zmax_candidates: list[int]
    xc_candidates: list[float]
    rho_candidates: list[float]
    lattice_spacing_fm: float | None
    kernels: dict[float, tuple] = field(default_factory=dict)  # xc -> ((u_cos, M_cos), (u_sin, M_sin))
    weights: dict[tuple, tuple] = field(default_factory=dict)  # (zmax, xc, rho) -> (W_re, W_im, a_cos)
    scan: dict[str, Any] = field(default_factory=dict)


def _load(value) -> EnsembleData:
    if isinstance(value, EnsembleData):
        return value
    if isinstance(value, dict):
        value = value.get("file", value.get("path"))
    path = Path(value)
    if path.suffix.lower() != ".nc":
        raise ValueError(f"Backus-Gilbert input must be a NetCDF artifact: {path}")
    return EnsembleData.from_netcdf(path)


def prepare(context) -> Prepared:
    cached = context.state.get(_STATE_KEY)
    if isinstance(cached, Prepared):
        return cached
    params = context.params
    data = _load(context.inputs["data"])
    if data.dims != ["gpd", "flavor", "z"]:
        raise ValueError(f"Backus-Gilbert input must have dims ['gpd', 'flavor', 'z'], got {data.dims}")
    z = np.asarray([int(value) for value in data.coords["z"]])
    if not np.array_equal(z, np.arange(z.size)):
        raise ValueError("Backus-Gilbert input must hold z/a = 0, 1, 2, ... in order")
    pz = int(params["pz"]) * 2 * np.pi / int(params["spatial_extent"])
    zmax_min = int(params.get("zmax_min", 7))
    if zmax_min > z[-1]:
        raise ValueError(f"zmax_min={zmax_min} exceeds the largest available z/a={z[-1]}")
    spacing = data.attrs.get("lattice_spacing_fm")
    # Sign convention of the imaginary part entering the reconstruction (see input_imag_sign in contract.py).
    imag_sign = int(params.get("input_imag_sign", 1))
    raw = np.asarray(data.values)
    values = raw.real + 1j * imag_sign * raw.imag
    prepared = Prepared(
        mode=str(data.resample),
        gpds=[str(value) for value in data.coords["gpd"]],
        flavors=[str(value) for value in data.coords["flavor"]],
        z=z,
        values=values,
        nu=z * pz,
        x=np.linspace(float(params.get("x_min", -1.0)), float(params.get("x_max", 1.0)),
                      int(params.get("x_count", 201))),
        zmax_candidates=list(range(zmax_min, int(z[-1]) + 1)),
        xc_candidates=[float(value) for value in params.get("xc_bg_candidates", [2.0, 3.0, 4.0])],
        rho_candidates=[float(value) for value in params.get("rho_candidates", [1e-4, 1e-3, 1e-2])],
        lattice_spacing_fm=float(spacing) if spacing is not None else None,
    )
    context.state[_STATE_KEY] = prepared
    return prepared


def _kernels(prepared: Prepared, xc: float):
    if xc not in prepared.kernels:
        prepared.kernels[xc] = (
            physics.kernel_moments(prepared.nu, xc, is_sin=False),
            physics.kernel_moments(prepared.nu, xc, is_sin=True),
        )
    return prepared.kernels[xc]


def weights(prepared: Prepared, zmax: int, xc: float, rho: float):
    key = (int(zmax), float(xc), float(rho))
    if key not in prepared.weights:
        (u_cos, m_cos), (u_sin, m_sin) = _kernels(prepared, float(xc))
        n = int(zmax) + 1
        a_cos = physics.coefficient_grid(u_cos, m_cos, float(rho), n)
        a_sin = physics.coefficient_grid(u_sin, m_sin, float(rho), n)
        w_re, w_im = physics.reconstruction_weights(prepared.x, a_cos, a_sin)
        prepared.weights[key] = (w_re, w_im, a_cos)
    return prepared.weights[key]


def reconstruct(prepared: Prepared, zmax: int, xc: float, rho: float) -> np.ndarray:
    """Quasi-distributions f(x) for every sample: (sample, gpd, flavor, x)."""
    w_re, w_im, _ = weights(prepared, zmax, xc, rho)
    data = prepared.values[..., : int(zmax) + 1]
    return np.einsum("xz,sgfz->sgfx", w_re, data.real) + np.einsum("xz,sgfz->sgfx", w_im, data.imag)


def _text(values: np.ndarray, mode: str) -> str:
    import gvar

    return str(gvar.gvar(float(values.mean()), float(sample_sdev(values, mode))))


def scan(prepared: Prepared) -> dict[str, Any]:
    """Quality metrics of every (zmax, xc_bg, rho) candidate for the first flavor."""
    if prepared.scan:
        return prepared.scan
    flavor = 0
    combos = []
    for xc in prepared.xc_candidates:
        (_, m_cos), _ = _kernels(prepared, xc)
        width_index = [int(round((xbar - physics.DX_BAR / 2) / physics.DX_BAR)) for xbar in WIDTH_XBAR]
        for rho in prepared.rho_candidates:
            previous = None
            for zmax in prepared.zmax_candidates:
                result = reconstruct(prepared, zmax, xc, rho)[:, :, flavor]  # (sample, gpd, x)
                entry = {"zmax": zmax, "xc_bg": xc, "rho": rho}
                for g, gpd in enumerate(prepared.gpds):
                    entry[f"median_sigma_{gpd}"] = round(float(np.median(sample_sdev(result[:, g], prepared.mode))), 4)
                    if previous is not None:
                        diff = result[:, g] - previous[:, g]
                        spread = sample_sdev(diff, prepared.mode)
                        shift = np.abs(diff.mean(0)) / np.where(spread > 0, spread, np.inf)
                        entry[f"median_shift_from_zmax_minus_1_{gpd}_sigma"] = round(float(np.median(shift)), 3)
                _, _, a_cos = weights(prepared, zmax, xc, rho)
                entry["resolution_width"] = {
                    str(xbar): round(physics.resolution_spread(m_cos, a_cos, index), 4)
                    for xbar, index in zip(WIDTH_XBAR, width_index)
                }
                combos.append(entry)
                previous = result
    signal = {}
    for zmax in prepared.zmax_candidates:
        row = {}
        for g, gpd in enumerate(prepared.gpds):
            values = prepared.values[:, g, flavor, zmax]
            sigma = np.hypot(sample_sdev(values.real, prepared.mode), sample_sdev(values.imag, prepared.mode))
            row[f"{gpd}_abs_over_sigma"] = round(float(np.abs(values.mean()) / sigma), 2) if sigma > 0 else None
        if prepared.lattice_spacing_fm is not None:
            row["z_fm"] = round(zmax * prepared.lattice_spacing_fm, 3)
        signal[str(zmax)] = row
    prepared.scan = {"candidates": combos, "signal_at_zmax": signal}
    return prepared.scan


def evidence(prepared: Prepared) -> dict[str, Any]:
    """Compact JSON evidence for the parameter recommendation."""
    metrics = scan(prepared)
    flavor = 0
    xc_mid = prepared.xc_candidates[len(prepared.xc_candidates) // 2]
    rho_mid = prepared.rho_candidates[len(prepared.rho_candidates) // 2]
    x_index = {x: int(np.argmin(np.abs(prepared.x - x))) for x in EVIDENCE_X}
    values = {}
    for zmax in prepared.zmax_candidates:
        result = reconstruct(prepared, zmax, xc_mid, rho_mid)[:, :, flavor]
        values[str(zmax)] = {
            f"{gpd}(x={x})": _text(result[:, g, index], prepared.mode)
            for g, gpd in enumerate(prepared.gpds)
            for x, index in x_index.items()
        }
    return {
        "method": "Backus-Gilbert reconstruction of f(x) from f(nu) at nu = z * Pz, z = 0..zmax",
        "flavor": prepared.flavors[flavor],
        "pz_lattice_units": round(float(prepared.nu[1]) if prepared.nu.size > 1 else 0.0, 6),
        "x_range": [float(prepared.x[0]), float(prepared.x[-1])],
        "allowed": {
            "zmax": prepared.zmax_candidates,
            "xc_bg": prepared.xc_candidates,
            "rho": prepared.rho_candidates,
        },
        "signal_of_input_at_zmax": metrics["signal_at_zmax"],
        "candidate_quality": metrics["candidates"],
        "values_vs_zmax": {"xc_bg": xc_mid, "rho": rho_mid, "values": values},
    }
