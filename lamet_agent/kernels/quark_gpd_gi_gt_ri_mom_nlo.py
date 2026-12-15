"""RI'/MOM pslash NLO matrix matching for xi=0 quark distributions."""

from __future__ import annotations

from typing import Literal

import numpy as np

CF = 4.0 / 3.0
HBAR_C_GEV_FM = 0.1973269631


def _f1ps(x: float, pz_over_mu: float) -> float:
    if x >= 1.0:
        return (1.0 + x**2) / (1.0 - x) * np.log(x / (x - 1.0)) + 1.0
    if x > 0.0:
        return (1.0 + x**2) / (1.0 - x) * np.log(4.0 * x * (1.0 - x) * pz_over_mu**2) - x * (1.0 + x) / (1.0 - x)
    return -(1.0 + x**2) / (1.0 - x) * np.log(x / (x - 1.0)) - 1.0


def _f2ps(x: float, r: float) -> float:
    if x >= 1.0:
        i1 = (3.0 - 3.0 * r - 2.0 * x) / (2.0 * (r - 1.0) * (x - 1.0))
        i1 += (4.0 * r * x - 8.0 * x**2 + 8.0 * x**3) / (r - 4.0 * x + 4.0 * x**2) ** 2
        i2 = (2.0 - 2.0 * r - r * x + 2.0 * x**2) / ((r - 1.0) ** 1.5 * (x - 1.0))
        i2 *= np.arctan(np.sqrt(r - 1.0) / (2.0 * x - 1.0))
        return i1 + i2
    if x > 0.0:
        i1 = (3.0 - 3.0 * r - 2.0 * x + 4.0 * x**2) / (2.0 * (r - 1.0) * (1.0 - x))
        i2 = (-2.0 + 2.0 * r + r * x - 2.0 * x**2) / ((r - 1.0) ** 1.5 * (1.0 - x))
        return i1 + i2 * np.arctan(np.sqrt(r - 1.0))
    i1 = -(3.0 - 3.0 * r - 2.0 * x) / (2.0 * (r - 1.0) * (x - 1.0))
    i1 -= (4.0 * r * x - 8.0 * x**2 + 8.0 * x**3) / (r - 4.0 * x + 4.0 * x**2) ** 2
    i2 = -(2.0 - 2.0 * r - r * x + 2.0 * x**2) / ((r - 1.0) ** 1.5 * (x - 1.0))
    return i1 + i2 * np.arctan(np.sqrt(r - 1.0) / (2.0 * x - 1.0))


def kernel(
    x_out: np.ndarray,
    x_in: np.ndarray,
    *,
    momentum_gev: float,
    scale_gev: float,
    lattice_spacing_fm: float,
    alpha_s: float = 0.4044,
    mu_r_lattice: float = 1.95145938007,
    pz_r_lattice: float = 1.0471975512,
    inversion: Literal["inverse", "first_order"] = "inverse",
) -> np.ndarray:
    """Return selected rows of ``I+C`` after forming C on the full input grid.

    The diagonal is fixed by the discretized plus prescription column by column
    on the complete quasi grid, so selecting output x rows cannot change it.
    ``scale_gev`` and ``momentum_gev`` are converted to lattice units using a.
    """
    x = np.asarray(x_in, dtype=float)
    rows = np.asarray(x_out, dtype=float)
    dx = np.diff(x) if x.ndim == 1 else np.empty(0)
    if (
        x.ndim != 1
        or x.size < 2
        or not np.all(np.isfinite(x))
        or np.any(dx <= 0.0)
        or not np.allclose(dx, dx[0], rtol=1e-6, atol=0.0)
    ):
        raise ValueError("RI/MOM matching requires a strictly increasing uniform full quasi x grid")
    if rows.ndim != 1 or not np.all(np.isfinite(rows)):
        raise ValueError("RI/MOM output x values must be a finite one-dimensional array")
    if np.any(np.abs(x) < 1e-12):
        raise ValueError("RI/MOM matching requires a full quasi x grid without x=0")
    if not np.isfinite(lattice_spacing_fm) or lattice_spacing_fm <= 0.0:
        raise ValueError("lattice_spacing_fm must be finite and positive")
    if not np.isfinite(momentum_gev) or momentum_gev <= 0.0 or not np.isfinite(scale_gev) or scale_gev <= 0.0:
        raise ValueError("momentum_gev and scale_gev must be finite and positive")
    if (
        not np.isfinite(alpha_s)
        or alpha_s <= 0.0
        or not np.isfinite(mu_r_lattice)
        or mu_r_lattice <= 0.0
        or not np.isfinite(pz_r_lattice)
        or pz_r_lattice <= 0.0
    ):
        raise ValueError("RI/MOM scales and alpha_s must be finite and positive")
    if inversion not in {"inverse", "first_order"}:
        raise ValueError("inversion must be 'inverse' or 'first_order'")
    ratio = float(mu_r_lattice) / float(pz_r_lattice)
    r = ratio * ratio
    if not np.isfinite(r) or r <= 1.0:
        raise ValueError("RI'/MOM pslash kernel requires r=mu_R^2/pz_R^2 > 1")

    # The closed form subtracts terms of order 1/(r-1). Near the boundary
    # double precision loses relative accuracy; no limiting prescription is implemented.
    if r - 1.0 < 1e-6:
        raise ValueError("RI/MOM subtraction point is too close to r=1 for this double-precision expression")
    momentum_lattice = momentum_gev * lattice_spacing_fm / HBAR_C_GEV_FM
    scale_lattice = scale_gev * lattice_spacing_fm / HBAR_C_GEV_FM
    full = np.eye(x.size, dtype=float)
    correction = np.zeros_like(full)
    for j, y in enumerate(x):
        column_sum = 0.0
        for i, value in enumerate(x):
            if i == j:
                continue
            r_x = value / y
            coefficient = _f1ps(r_x, y * momentum_lattice / scale_lattice)
            coefficient -= (
                abs(y)
                * momentum_lattice
                / pz_r_lattice
                * _f2ps(1.0 + y * momentum_lattice / pz_r_lattice * (r_x - 1.0), r)
            )
            correction[i, j] = coefficient * dx[0] / abs(y)
            column_sum += correction[i, j]
        correction[j, j] = -column_sum
    full += alpha_s * CF / (2.0 * np.pi) * correction
    if not np.isfinite(full).all():
        raise ValueError("nonfinite RI/MOM matching operator")
    if inversion == "inverse":
        full = np.linalg.inv(full)
    else:
        full = 2.0 * np.eye(x.size, dtype=float) - full
    if not np.isfinite(full).all():
        raise ValueError("nonfinite RI/MOM inverse operator")
    row_indices = []
    for value in rows:
        matches = np.flatnonzero(np.isclose(x, value, rtol=0.0, atol=1e-10))
        if len(matches) != 1:
            raise ValueError("RI/MOM output x values must be selected from the full quasi grid")
        row_indices.append(int(matches[0]))
    return full[np.asarray(row_indices, dtype=int)]
