"""Numerical kernels for the nucleon GPD ratio, plateau, amplitude and H/E chain.

Every function here is independent of the agent runtime so it can be unit-tested
directly.  Arrays carry a leading sample axis wherever they hold resampled data.

Conventions are ported from the reference scripts ``MEs.py`` (ratio, phase,
plateau), ``non_zero.py``/``pall.py`` (amplitude decomposition) and ``HE.py``
(``standard`` H/E combination).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from lamet_agent.data import sample_sdev

HBAR_C_GEV_FM = 0.1973269631

PROJECTORS: tuple[int, ...] = (13, 4, 5, 6)
GAMMAS: tuple[str, ...] = ("g0", "g1", "g2", "g3")
CHANNELS: tuple[tuple[int, str], ...] = tuple((proj, gamma) for proj in PROJECTORS for gamma in GAMMAS)
FLAVORS: tuple[str, ...] = ("u-d", "u+d")
DIRECTIONS: tuple[str, ...] = ("z+", "z-")
AMPLITUDES: tuple[str, ...] = tuple(f"A{index}" for index in range(1, 9))
# Amplitudes with a nonzero H or E coefficient in HE.py ``standard`` (A1, A3, A4, A5, A6, A8).
H_E_AMPLITUDES: tuple[int, ...] = (0, 2, 3, 4, 5, 7)

# Columns of the raw 3pt array: (flavor, direction) -> (real column, imaginary column).
RAW_COLUMNS: dict[tuple[str, str], tuple[int, int]] = {
    ("d", "z+"): (0, 1),
    ("d", "z-"): (2, 3),
    ("u", "z+"): (4, 5),
    ("u", "z-"): (6, 7),
}

# Channels multiplied by i after the ratio when ``i_phase_correction`` is enabled
# (``oper`` in MEs.py: (re, im) -> (-im, re)); the ``phase_check`` diagnostic tests whether it is needed.
I_PHASE_CHANNELS: frozenset[tuple[int, str]] = frozenset(
    {(4, "g0"), (5, "g0"), (13, "g1"), (13, "g2"), (13, "g3")}
)

ResampleMode = Literal["bootstrap", "jackknife"]


# ----------------------------------------------------------------------------
# Resampling
# ----------------------------------------------------------------------------
def resample_weights(
    n_conf: int, mode: ResampleMode, *, bin_size: int = 1, n_bootstrap: int | None = None, seed: int | None = None
) -> np.ndarray:
    """Return a ``(n_sample, n_conf)`` matrix whose rows average configurations into one sample.

    Configurations are first combined into consecutive bins of ``bin_size``
    (an incomplete final bin is dropped).  Bootstrap draws ``n_bootstrap``
    replicas of the bins with ``numpy.random.default_rng(seed)``; jackknife
    deletes one bin at a time.  The same matrix is applied to every correlator,
    so all resampled quantities share one sample plan.
    """
    if bin_size < 1 or bin_size > n_conf:
        raise ValueError("bin_size must be between 1 and the number of configurations")
    n_bin = n_conf // bin_size
    if n_bin < 2:
        raise ValueError("at least two bins are required for resampling")
    bin_of_conf = np.full(n_conf, -1)
    bin_of_conf[: n_bin * bin_size] = np.repeat(np.arange(n_bin), bin_size)
    if mode == "bootstrap":
        if not n_bootstrap or n_bootstrap < 1:
            raise ValueError("bootstrap needs a positive number of samples")
        draws = np.random.default_rng(seed).integers(0, n_bin, (n_bootstrap, n_bin))
        bin_weights = np.stack([np.bincount(row, minlength=n_bin) for row in draws]) / n_bin
    elif mode == "jackknife":
        bin_weights = (np.ones((n_bin, n_bin)) - np.eye(n_bin)) / (n_bin - 1)
    else:
        raise ValueError(f"unknown resample mode '{mode}'")
    weights = np.zeros((bin_weights.shape[0], n_conf))
    used = bin_of_conf >= 0
    weights[:, used] = bin_weights[:, bin_of_conf[used]] / bin_size
    return weights


def resample(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Apply a resampling matrix to configuration-major data ``(n_conf, ...)``."""
    return np.tensordot(weights, values, axes=(1, 0))


# ----------------------------------------------------------------------------
# Three-point data, ratio and plateau
# ----------------------------------------------------------------------------
def flavor_combinations(raw: np.ndarray) -> np.ndarray:
    """Convert raw ``(..., tau, z, 8)`` columns to complex ``(..., flavor, direction, tau, z)``.

    The flavor axis follows ``FLAVORS`` (u-d, u+d) and the direction axis
    follows ``DIRECTIONS`` (z+, z-).
    """
    raw = np.asarray(raw, dtype=float)
    if raw.shape[-1] != 8:
        raise ValueError("raw 3pt data must have eight packed columns on the last axis")

    def complex_column(flavor: str, direction: str) -> np.ndarray:
        real, imag = RAW_COLUMNS[(flavor, direction)]
        return raw[..., real] + 1j * raw[..., imag]

    per_direction = []
    for direction in DIRECTIONS:
        up, down = complex_column("u", direction), complex_column("d", direction)
        per_direction.append(np.stack([up - down, up + down], axis=-3))
    return np.stack(per_direction, axis=-3)


def ratio_factor(c2_source: np.ndarray, c2_sink: np.ndarray, tsep: int) -> np.ndarray:
    """Two-point factor multiplying C3(tau) for the non-Breit-frame ratio.

    R = C3 / C2f(t) * sqrt(|C2i(t-tau) C2f(tau) C2f(t) / (C2f(t-tau) C2i(tau) C2i(t))|),
    with source momentum i, sink momentum f and t = tsep.  Inputs have shape
    ``(..., n_t)``; the result has shape ``(..., tsep + 1)`` over tau = 0..tsep.
    """
    c2i, c2f = np.asarray(c2_source, dtype=float), np.asarray(c2_sink, dtype=float)
    if c2i.shape[-1] <= tsep or c2f.shape[-1] <= tsep:
        raise ValueError("two-point functions must extend to tsep")
    tau = np.arange(tsep + 1)
    f_t, i_t = c2f[..., tsep : tsep + 1], c2i[..., tsep : tsep + 1]
    root = np.abs(c2i[..., tsep - tau] * c2f[..., tau] * f_t / (c2f[..., tsep - tau] * c2i[..., tau] * i_t))
    return np.sqrt(root) / f_t


def apply_phase_convention(values: np.ndarray, channel: tuple[int, str]) -> np.ndarray:
    """Multiply the channels listed in ``I_PHASE_CHANNELS`` by i (MEs.py ``oper``)."""
    return values * 1j if channel in I_PHASE_CHANNELS else values


def apply_i_phase(matrix_elements: np.ndarray, *, channel_axis: int) -> np.ndarray:
    """Apply ``apply_phase_convention`` to every channel along ``channel_axis`` (CHANNELS order)."""
    factor = np.array([1j if channel in I_PHASE_CHANNELS else 1.0 for channel in CHANNELS])
    shape = [1] * matrix_elements.ndim
    shape[channel_axis] = len(CHANNELS)
    return matrix_elements * factor.reshape(shape)


def plateau_window(tsep: int, tau_cut: int) -> np.ndarray:
    """Insertion times tau in [tau_cut, tsep - tau_cut]; at least two points are required."""
    if tau_cut < 0 or tsep - 2 * tau_cut < 1:
        raise ValueError(f"tau_cut={tau_cut} leaves fewer than two insertion times for tsep={tsep}")
    return np.arange(tau_cut, tsep - tau_cut + 1)


def max_tau_cut(tsep: int) -> int:
    return (tsep - 1) // 2


def plateau_average(samples: np.ndarray, tau: np.ndarray, mode: ResampleMode, *, tau_axis: int = -2) -> np.ndarray:
    """Inverse-variance weighted tau average, separately for real and imaginary parts.

    ``samples`` has a leading sample axis and ``tau_axis`` must be negative.
    Weights are 1/sigma^2 of each tau point, computed once from all samples and
    normalised over the window, as in MEs.py.  A component whose uncertainty
    vanishes anywhere in the window is averaged with equal weights.  The tau
    axis is removed from the result.
    """
    if tau_axis >= 0:
        raise ValueError("tau_axis must be given as a negative axis")
    window = np.take(samples, tau, axis=tau_axis)

    def component(values: np.ndarray) -> np.ndarray:
        sigma = sample_sdev(values, mode)
        usable = np.all(sigma > 0, axis=tau_axis, keepdims=True)
        weight = np.where(usable, 1.0 / np.where(sigma > 0, sigma, 1.0) ** 2, 1.0)
        weight = weight / weight.sum(axis=tau_axis, keepdims=True)
        return np.sum(values * weight, axis=tau_axis)

    return component(window.real) + 1j * component(window.imag)


def correlated_constant_chi2(samples: np.ndarray, mode: ResampleMode) -> tuple[np.ndarray, int]:
    """Correlated chi^2 of a constant fit along the last axis of real ``samples``.

    Returns ``(chi2, dof)`` with ``chi2`` over the remaining physical axes.  The
    covariance of the mean follows ``lamet_agent.data.sample_covariance`` for
    plain bootstrap or jackknife samples; singular covariances use a
    pseudo-inverse.
    """
    samples = np.asarray(samples, dtype=float)
    n_sample, n_point = samples.shape[0], samples.shape[-1]
    flat = samples.reshape(n_sample, -1, n_point)
    mean = flat.mean(axis=0)
    delta = flat - mean
    covariance = np.einsum("sci,scj->cij", delta, delta)
    if mode == "bootstrap":
        covariance /= n_sample - 1
    elif mode == "jackknife":
        covariance *= (n_sample - 1) / n_sample
    else:
        raise ValueError(f"unknown resample mode '{mode}'")
    inverse = np.linalg.pinv(covariance, hermitian=True)
    ones = np.ones(n_point)
    norm = np.einsum("i,cij,j->c", ones, inverse, ones)
    best = np.einsum("i,cij,cj->c", ones, inverse, mean) / np.where(norm > 0, norm, 1.0)
    residual = mean - best[:, None]
    chi2 = np.einsum("ci,cij,cj->c", residual, inverse, residual)
    return chi2.reshape(samples.shape[1:-1]), n_point - 1


# ----------------------------------------------------------------------------
# Kinematics and amplitude decomposition (pall.py / non_zero.py)
# ----------------------------------------------------------------------------
def kinematics_gev(
    source_momentum: tuple[int, int, int], sink_pz: int, *, lattice_spacing_fm: float, spatial_extent: int,
    nucleon_mass_lattice: float,
) -> dict[str, float]:
    """Physical kinematics used by ``pall.py``: Pf = (0, 0, sink_pz), Q = Pf - Pi, all in GeV."""
    a = float(lattice_spacing_fm)
    unit = 2 * np.pi / (spatial_extent * a) * HBAR_C_GEV_FM
    m = nucleon_mass_lattice / a * HBAR_C_GEV_FM
    pix, piy, piz = (component * unit for component in source_momentum)
    pf = sink_pz * unit
    qx, qy, qz = -pix, -piy, pf - piz
    ef = math.sqrt(pf**2 + m**2)
    ei = math.sqrt(pix**2 + piy**2 + piz**2 + m**2)
    k = 2 * m**2 / math.sqrt(ef * ei * (ef + m) * (ei + m))
    return {"K": k, "m": m, "Ef": ef, "Ei": ei, "P3": pf, "Qx": qx, "Qy": qy, "Qz": qz, "z_unit": a / HBAR_C_GEV_FM}


def channel_coefficients(kin: dict[str, float], proj: int, gamma: str) -> np.ndarray:
    """Eight decomposition coefficients of one (projector, gamma) matrix element (non_zero.py)."""
    K, m, Ef, Ei = kin["K"], kin["m"], kin["Ef"], kin["Ei"]
    P3, Qx, Qy, Qz, z_unit = kin["P3"], kin["Qx"], kin["Qy"], kin["Qz"], kin["z_unit"]
    C = np.zeros(8)
    if proj == 13 and gamma == "g0":
        C[0] = (Ef + Ei) * ((Ef + m) * (Ei + m) + P3 * (Qz - P3)) / 8 / m**3
        C[2] = (Ef - Ei) * ((Ef + m) * (Ei + m) + P3 * (Qz - P3)) / 4 / m**3
        C[3] = ((Ei - Ef) * P3 + (Ef + m) * Qz) / 4 / m * z_unit
        C[4] = ((Ef - Ei) * (Ef + Ei) * (Ef + m) - (Ef + Ei + 2 * m) * P3 * Qz) / 4 / m**3
        C[5] = (Ef + Ei) * (-3 * Qz * P3**2 + Qz**2 * P3 + 2 * Ef * (Ef - Ei) * P3 + (Ei - m) * (Ef + m) * Qz) \
            / 8 / m**3 * z_unit
        C[7] = (Ef - Ei) * (-3 * Qz * P3**2 + Qz**2 * P3 + 2 * Ef * (Ef - Ei) * P3 + (Ei - m) * (Ef + m) * Qz) \
            / 4 / m**3 * z_unit
    elif proj == 4 and gamma == "g0":
        C[0] = (Ef + Ei) * P3 * Qy / 8 / m**3
        C[2] = (Ef - Ei) * P3 * Qy / 4 / m**3
        C[3] = (Ef + m) * Qy / 4 / m * z_unit
        C[4] = -(Ef + Ei + 2 * m) * P3 * Qy / 4 / m**3
        C[5] = -(Ef + Ei) * ((Ef + m) ** 2 + P3 * (P3 - Qz)) * Qy / 8 / m**3 * z_unit
        C[7] = -(Ef - Ei) * ((Ef + m) ** 2 + P3 * (P3 - Qz)) * Qy / 4 / m**3 * z_unit
        C = -C
    elif proj == 5 and gamma == "g0":
        C[0] = -(Ef + Ei) * P3 * Qx / 8 / m**3
        C[2] = -(Ef - Ei) * P3 * Qx / 4 / m**3
        C[3] = -(Ef + m) * Qx / 4 / m * z_unit
        C[4] = (Ef + Ei + 2 * m) * P3 * Qx / 4 / m**3
        C[5] = (Ef + Ei) * ((Ef + m) ** 2 + P3 * (P3 - Qz)) * Qx / 8 / m**3 * z_unit
        C[7] = (Ef - Ei) * ((Ef + m) ** 2 + P3 * (P3 - Qz)) * Qx / 4 / m**3 * z_unit
        C = -C
    elif proj == 13 and gamma in ("g1", "g2"):
        Qt = Qx if gamma == "g1" else Qy
        C[0] = -Qt * ((Ef + m) * (Ei + m) + P3 * (Qz - P3)) / 8 / m**3
        C[2] = Qt * ((Ef + m) * (Ei + m) + P3 * (Qz - P3)) / 4 / m**3
        C[3] = -P3 * Qt / 4 / m * z_unit
        C[4] = -Qt * (P3 * (P3 - Qz) - (Ei - m) * (Ef + m)) / 4 / m**3
        C[5] = -Qt * (-3 * Qz * P3**2 + Qz**2 * P3 + 2 * Ef * (Ef - Ei) * P3 + (Ei - m) * (Ef + m) * Qz) \
            / 8 / m**3 * z_unit
        C[7] = -Qt * (P3 * (-((Ef - Ei) ** 2) + Qx**2 + Qy**2) + (Ef - Ei) * (Ef + m) * Qz) / 4 / m**3 * z_unit
    elif proj == 4 and gamma == "g1":
        C[0] = -P3 * Qx * Qy / 8 / m**3
        C[2] = P3 * Qx * Qy / 4 / m**3
        C[4] = P3 * Qx * Qy / 4 / m**3
        C[5] = Qx * ((Ef + m) ** 2 + P3 * (P3 - Qz)) * Qy / 8 / m**3 * z_unit
        C[7] = -Qx * ((Ef + m) ** 2 + P3 * (P3 - Qz)) * Qy / 4 / m**3 * z_unit
    elif proj == 5 and gamma == "g1":
        C[0] = P3 * Qx**2 / 8 / m**3
        C[2] = -P3 * Qx**2 / 4 / m**3
        C[3] = ((Ef + m) * (Ei + m) + P3 * (P3 - Qz)) / 4 / m * z_unit
        C[4] = -(
            P3 * Qz**2 + ((Ef + m) ** 2 - 3 * P3**2) * Qz
            - P3 * (Ef**2 + 2 * m * Ef + Ei**2 - Qy**2 - 2 * m * (Ei + m) - 2 * (P3**2 + Qx**2))
        ) / 4 / m**3
        C[5] = -((Ef + m) ** 2 + P3 * (P3 - Qz)) * Qx**2 / 8 / m**3 * z_unit
        C[7] = ((Ef + m) ** 2 + P3 * (P3 - Qz)) * Qx**2 / 4 / m**3 * z_unit
    elif proj == 6 and gamma == "g1":
        C[3] = P3 * Qy / 4 / m * z_unit
        C[4] = (Ef + m - P3) * (Ef + m + P3) * Qy / 4 / m**3
    elif proj == 4 and gamma == "g2":
        C[0] = -P3 * Qy**2 / 8 / m**3
        C[2] = P3 * Qy**2 / 4 / m**3
        C[3] = -((Ef + m) * (Ei + m) + P3 * (P3 - Qz)) / 4 / m * z_unit
        C[4] = (P3 * (Qy**2 - 2 * Ef * m + 2 * Ei * m) + (Ef + m - P3) * (Ef + m + P3) * Qz) / 4 / m**3
        C[5] = ((Ef + m) ** 2 + P3 * (P3 - Qz)) * Qy**2 / 8 / m**3 * z_unit
        C[7] = -((Ef + m) ** 2 + P3 * (P3 - Qz)) * Qy**2 / 4 / m**3 * z_unit
    elif proj == 5 and gamma == "g2":
        C[0] = P3 * Qx * Qy / 8 / m**3
        C[2] = -P3 * Qx * Qy / 4 / m**3
        C[4] = -P3 * Qx * Qy / 4 / m**3
        C[5] = -Qx * ((Ef + m) ** 2 + P3 * (P3 - Qz)) * Qy / 8 / m**3 * z_unit
        C[7] = Qx * ((Ef + m) ** 2 + P3 * (P3 - Qz)) * Qy / 4 / m**3 * z_unit
    elif proj == 6 and gamma == "g2":
        C[3] = -P3 * Qx / 4 / m * z_unit
        C[4] = -(Ef + m - P3) * (Ef + m + P3) * Qx / 4 / m**3
    elif proj == 13 and gamma == "g3":
        common = (Ef + m) * (Ei + m) + P3 * (Qz - P3)
        shape = 3 * Qz * P3**2 - Qz**2 * P3 + 2 * Ef * (Ei - Ef) * P3 - (Ei - m) * (Ef + m) * Qz
        C[0] = (2 * P3 - Qz) * common / 8 / m**3
        C[1] = -common / 4 / m * z_unit
        C[2] = common * Qz / 4 / m**3
        C[4] = -(P3 * (-((Ef - Ei) ** 2) + Qx**2 + Qy**2) + (Ef - Ei) * (Ef + m) * Qz) / 4 / m**3
        C[5] = -(2 * P3 - Qz) * shape / 8 / m**3 * z_unit
        C[6] = shape / 4 / m * z_unit**2
        C[7] = -Qz * shape / 4 / m**3 * z_unit
    elif proj == 4 and gamma == "g3":
        factor = (Ef + m) ** 2 + P3 * (P3 - Qz)
        C[0] = P3 * Qy * (2 * P3 - Qz) / 8 / m**3
        C[1] = -P3 * Qy / 4 / m * z_unit
        C[2] = P3 * Qy * Qz / 4 / m**3
        C[4] = -Qy * factor / 4 / m**3
        C[5] = -Qy * factor * (2 * P3 - Qz) / 8 / m**3 * z_unit
        C[6] = Qy * factor / 4 / m * z_unit**2
        C[7] = -Qy * factor * Qz / 4 / m**3 * z_unit
    elif proj == 5 and gamma == "g3":
        factor = (Ef + m) ** 2 + P3 * (P3 - Qz)
        C[0] = P3 * Qx * (Qz - 2 * P3) / 8 / m**3
        C[1] = P3 * Qx / 4 / m * z_unit
        C[2] = -P3 * Qx * Qz / 4 / m**3
        C[4] = Qx * factor / 4 / m**3
        C[5] = Qx * factor * (2 * P3 - Qz) / 8 / m**3 * z_unit
        C[6] = -Qx * factor / 4 / m * z_unit**2
        C[7] = Qx * factor * Qz / 4 / m**3 * z_unit
    elif (proj, gamma) in ((6, "g0"), (6, "g3")):
        pass  # identically zero
    else:
        raise ValueError(f"unsupported channel proj{proj}/{gamma}")
    return K * C


def coefficient_matrix(kin: dict[str, float]) -> np.ndarray:
    """``(16, 8)`` matrix in ``CHANNELS`` order (projector outer, gamma inner), as in pall.py."""
    return np.stack([channel_coefficients(kin, proj, gamma) for proj, gamma in CHANNELS])


def decompose(matrix_elements: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Least-squares amplitudes from matrix elements with the channel axis last.

    ``matrix_elements`` has shape ``(..., 16)``; the result has shape ``(..., 8)``.
    Identical to ``numpy.linalg.lstsq(CC, ME)`` for every sample and z.
    """
    flat = np.asarray(matrix_elements).reshape(-1, coefficients.shape[0]).T
    amplitudes, *_ = np.linalg.lstsq(coefficients, flat, rcond=None)
    return amplitudes.T.reshape(*np.shape(matrix_elements)[:-1], coefficients.shape[1])


# ----------------------------------------------------------------------------
# Reference amplitude phase convention (phase.py)
# ----------------------------------------------------------------------------
def reference_amplitude_phase(amplitudes: np.ndarray, *, q3: int, spatial_extent: int) -> np.ndarray:
    """``phase.py``: A -> conj(A) * exp(-i s z Q3 pi / L), with s = +1 (z+) or -1 (z-).

    ``amplitudes`` has shape ``(..., direction, z, amplitude)`` with directions in
    ``DIRECTIONS`` order and z in lattice units; ``q3 = Pf_z - Pi_z`` in units of
    2 pi / L.  At zero skewness (q3 = 0) only the complex conjugation remains.
    """
    n_z = amplitudes.shape[-2]
    sign = np.array([1.0 if direction == "z+" else -1.0 for direction in DIRECTIONS])
    phase = np.exp(-1j * sign[:, None] * np.arange(n_z)[None, :] * q3 * np.pi / spatial_extent)
    return np.conj(amplitudes) * phase[..., None]


# ----------------------------------------------------------------------------
# Averaging equivalent cases and directions (A_ave.py)
# ----------------------------------------------------------------------------
def equivalent_source_momentum(reference: tuple[int, int, int], case: int) -> tuple[int, int, int]:
    """Source momentum of ``case`` equivalent to the case-1 momentum (``Pi_tran`` in A_ave.py)."""
    x, y, z = reference
    table = {
        1: (x, y, z), 2: (-x, y, z), 3: (y, x, z), 4: (y, -x, z),
        5: (x, y, -z), 6: (-x, y, -z), 7: (y, x, -z), 8: (y, -x, -z),
    }
    if case not in table:
        raise ValueError(f"unknown case {case}")
    return table[case]


def symmetrize_directions(plus: np.ndarray, minus: np.ndarray) -> np.ndarray:
    """Combine Wilson-line directions: Re from (z+ + z-)/2 and Im from (z+ - z-)/2.

    Equivalent to ``(A(z+) + conj(A(z-))) / 2``, as in A_ave.py.
    """
    return 0.5 * (plus + np.conj(minus))


def reflect_sink_momentum(amplitudes: np.ndarray) -> np.ndarray:
    """Map amplitudes of a case with Pf_z < 0 onto the Pf_z > 0 convention (A_ave.py, cases 5-8).

    A1, A3, A5, A7 -> conj(A); A2, A4, A6, A8 -> -conj(A).  The amplitude axis is last.
    """
    sign = np.where(np.arange(amplitudes.shape[-1]) % 2 == 0, 1.0, -1.0)
    return sign * np.conj(amplitudes)


def to_reference_convention(amplitudes: np.ndarray, sink_pz: int) -> np.ndarray:
    """Direction-symmetrized amplitudes of one case in the Pf_z > 0 convention.

    ``amplitudes`` has shape ``(..., direction, z, amplitude)`` with directions
    ordered as ``DIRECTIONS``; the direction axis is removed.
    """
    plus = np.take(amplitudes, DIRECTIONS.index("z+"), axis=-3)
    minus = np.take(amplitudes, DIRECTIONS.index("z-"), axis=-3)
    combined = symmetrize_directions(plus, minus)
    return reflect_sink_momentum(combined) if sink_pz < 0 else combined


# ----------------------------------------------------------------------------
# H and E (HE.py ``standard``), lattice units
# ----------------------------------------------------------------------------
HE_DEFINITIONS: tuple[str, ...] = ("lorentz_invariant", "standard")


def he_coefficients(
    source_momentum: tuple[int, int, int], sink_pz: int, *, spatial_extent: int, nucleon_mass_lattice: float,
    definition: str = "lorentz_invariant",
) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients of A1..A8 giving H and E, in lattice units.

    ``lorentz_invariant``: ``HE.py::Lorentz_invariant``, i.e. Eqs. (41)-(42) of
    arXiv:2209.05373, H = A1 + (z.Delta / z.P) A3 and
    E = -A1 - (z.Delta / z.P) A3 + 2 A5 + 2 P.z A6 + 2 Delta.z A8; at zero
    skewness H = A1 and E = -A1 + 2 A5 + 2 z P3 A6.
    ``standard``: ``HE.py::standard`` (gamma0-based definition).
    """
    if definition == "lorentz_invariant":
        unit = 2 * np.pi / spatial_extent
        pfz, piz = sink_pz * unit, source_momentum[2] * unit
        ratio = 2 * (pfz - piz) / (pfz + piz)
        h = np.array([1, 0, ratio, 0, 0, 0, 0, 0], dtype=float)
        e = np.array([-1, 0, -ratio, 0, 2, pfz + piz, 0, 2 * (pfz - piz)], dtype=float)
        return h, e
    if definition != "standard":
        raise ValueError(f"unknown H/E definition '{definition}'")
    unit = 2 * np.pi / spatial_extent
    m = float(nucleon_mass_lattice)
    pfz = sink_pz * unit
    pix, piy, piz = (component * unit for component in source_momentum)
    qx, qy = -pix, -piy
    ef = math.sqrt(m**2 + pfz**2)
    ei = math.sqrt(m**2 + qx**2 + qy**2 + piz**2)
    ep, em = ef + ei, ef - ei
    xi = (piz - pfz) / (piz + pfz)
    h4 = 2 * m**2 * em / (1 - xi) / ep / (pfz + piz)
    h6 = (qx**2 + qy**2 - em**2 / (1 - xi) - xi / (1 - xi) * ep * em) / (pfz + piz)
    e4 = -2 * m**2 * (ep + em) / (1 - xi) / ep / (pfz + piz)
    e6 = (em**2 - qx**2 - qy**2 + (ep + em) * (ep + xi * em) / (1 - xi)) / (pfz + piz)
    h = np.array([1, 0, 2 * em / ep, h4, 0, h6, 0, h6 * 2 * em / ep])
    e = np.array([-1, 0, -2 * em / ep, e4, 2, e6, 0, e6 * 2 * em / ep])
    return h, e


def skewness(source_momentum: tuple[int, int, int], sink_pz: int) -> float:
    piz = source_momentum[2]
    return (piz - sink_pz) / (piz + sink_pz)


def momentum_transfer_t(
    source_momentum: tuple[int, int, int], sink_pz: int, *, spatial_extent: int, nucleon_mass_lattice: float,
    lattice_spacing_fm: float,
) -> float:
    """t = (Pf - Pi)^2 in GeV^2 (negative for spacelike transfer)."""
    unit = 2 * np.pi / spatial_extent
    m = float(nucleon_mass_lattice)
    pi = np.asarray(source_momentum, dtype=float) * unit
    pf = np.array([0.0, 0.0, sink_pz * unit])
    ef, ei = math.sqrt(m**2 + pf @ pf), math.sqrt(m**2 + pi @ pi)
    q = pf - pi
    t_lattice = (ef - ei) ** 2 - q @ q
    return t_lattice * (HBAR_C_GEV_FM / lattice_spacing_fm) ** 2
