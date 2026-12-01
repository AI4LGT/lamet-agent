"""Backus-Gilbert reconstruction, ported from the reference ``BG_mode.py``.

The numerics follow the reference script exactly, which itself reproduces an
earlier C implementation, including its behaviour at the edge of the x grid.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad


def bg_reconstruct(x_list, nu_list, fz, xc_bg: float = 3, rho: float = 0.001) -> np.ndarray:
    """Reconstruct f(x) on ``x_list`` from complex values ``fz`` at Ioffe times ``nu_list``.

    Mirrors ``BG_reconstruct`` of BG_mode.py: Backus-Gilbert coefficients for the
    cosine (real part) and sine (imaginary part) kernels on a fixed x-bar grid
    with step 0.01 over [0, xc_bg], Tikhonov regulator ``rho``, then linear
    interpolation in |x|.
    """
    # 1. Fixed step of the C implementation.
    dxB = 0.01
    nn = len(nu_list)
    # x-bar grid, as the indxbar mapping range of the C implementation.
    xbar_grid = np.arange(dxB / 2, xc_bg + dxB * 0.6, dxB)

    # 2. Precompute the coefficients Acos and Asin (global arrays in the C implementation).
    def get_coeff_grid(is_sin):
        # Integrals of the target vector u.
        u = np.array([quad(lambda y: (np.sin(n * y) if is_sin else np.cos(n * y)), 0, xc_bg)[0] for n in nu_list])
        # Length 1000 to mimic XMAX of the C implementation.
        grid_a = np.zeros((1000, nn))
        for idx, xb in enumerate(xbar_grid):
            M = np.zeros((nn, nn))
            for i in range(nn):
                for j in range(i, nn):
                    # Penalty term (y - xb)**2.
                    v, _ = quad(
                        lambda y: (y - xb) ** 2
                        * (np.sin(nu_list[i] * y) if is_sin else np.cos(nu_list[i] * y))
                        * (np.sin(nu_list[j] * y) if is_sin else np.cos(nu_list[j] * y)),
                        0,
                        xc_bg,
                    )
                    M[i, j] = M[j, i] = v
            M += rho * np.eye(nn)
            ai = np.linalg.solve(M, u)
            grid_a[idx] = ai / np.dot(ai, u)
        return grid_a

    a_cos_grid = get_coeff_grid(is_sin=False)
    a_sin_grid = get_coeff_grid(is_sin=True)

    # 3. Inner function: integrate_matrix_elements of the C implementation.
    def get_ime(idx, mr, mi, sx):
        # 0.5 * (Acos * Re + sign * Asin * Im)
        # Rows beyond the x-bar grid are zero, reproducing the boundary behaviour of the C implementation.
        v = 0.5 * np.dot(a_cos_grid[idx], mr)
        if sx == 1:
            v += 0.5 * np.dot(-a_sin_grid[idx], mi)
        else:
            v += 0.5 * np.dot(a_sin_grid[idx], mi)
        return v

    # 4. Reconstruction.
    fx = np.zeros(len(x_list))
    mr, mi = fz.real, fz.imag

    for i, x in enumerate(x_list):
        sx = -1 if x < 0 else 1
        abs_x = abs(x)
        # Linear-interpolation indices of the C implementation.
        il = int(abs_x / dxB)
        iu = il + 1
        weight = (abs_x - il * dxB) / dxB

        # q_lower + weight * (q_upper - q_lower), as in the C implementation.
        val_l = get_ime(il, mr, mi, sx)
        val_u = get_ime(iu, mr, mi, sx)  # near xc_bg, iu can point to all-zero coefficients

        fx[i] = val_l + weight * (val_u - val_l)

    return fx


# ----------------------------------------------------------------------------
# The same reconstruction, organised for many samples and parameter scans
# ----------------------------------------------------------------------------
DX_BAR = 0.01  # x-bar step of the C implementation
GRID_ROWS = 1000  # XMAX of the C implementation


def xbar_grid(xc_bg: float) -> np.ndarray:
    return np.arange(DX_BAR / 2, xc_bg + DX_BAR * 0.6, DX_BAR)


def kernel_moments(nu_all, xc_bg: float, is_sin: bool) -> tuple[np.ndarray, np.ndarray]:
    """u_n and M_nm(x-bar) of bg_reconstruct, for all Ioffe times at once.

    Every integral is the same ``quad`` call as in bg_reconstruct, so the matrix
    for the first n Ioffe times is the leading n x n block of the full matrix.
    """
    nu_all = np.asarray(nu_all, dtype=float)
    u = np.array([quad(lambda y: (np.sin(n * y) if is_sin else np.cos(n * y)), 0, xc_bg)[0] for n in nu_all])
    grid = xbar_grid(xc_bg)
    nn = nu_all.size
    moments = np.zeros((grid.size, nn, nn))
    for idx, xb in enumerate(grid):
        for i in range(nn):
            for j in range(i, nn):
                v, _ = quad(
                    lambda y: (y - xb) ** 2
                    * (np.sin(nu_all[i] * y) if is_sin else np.cos(nu_all[i] * y))
                    * (np.sin(nu_all[j] * y) if is_sin else np.cos(nu_all[j] * y)),
                    0,
                    xc_bg,
                )
                moments[idx, i, j] = moments[idx, j, i] = v
    return u, moments


def coefficient_grid(u: np.ndarray, moments: np.ndarray, rho: float, n: int) -> np.ndarray:
    """Normalised Backus-Gilbert coefficients for the first ``n`` Ioffe times (rows beyond the grid are zero)."""
    grid_a = np.zeros((GRID_ROWS, n))
    for idx in range(moments.shape[0]):
        matrix = moments[idx, :n, :n] + rho * np.eye(n)
        ai = np.linalg.solve(matrix, u[:n])
        grid_a[idx] = ai / np.dot(ai, u[:n])
    return grid_a


def reconstruction_weights(x_list, a_cos: np.ndarray, a_sin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear weights with f(x) = W_re @ Re f(nu) + W_im @ Im f(nu), identical to bg_reconstruct."""
    x_list = np.asarray(x_list, dtype=float)
    n = a_cos.shape[1]
    w_re, w_im = np.zeros((x_list.size, n)), np.zeros((x_list.size, n))
    for i, x in enumerate(x_list):
        sign = -1.0 if x >= 0 else 1.0  # sx = 1 uses -Asin, sx = -1 uses +Asin
        abs_x = abs(x)
        il = int(abs_x / DX_BAR)
        iu = il + 1
        weight = (abs_x - il * DX_BAR) / DX_BAR
        w_re[i] = 0.5 * a_cos[il] + weight * (0.5 * a_cos[iu] - 0.5 * a_cos[il])
        w_im[i] = sign * (0.5 * a_sin[il] + weight * (0.5 * a_sin[iu] - 0.5 * a_sin[il]))
    return w_re, w_im


def resolution_spread(moments: np.ndarray, coefficients: np.ndarray, xbar_index: int) -> float:
    """Width sqrt(a^T M a) of the resolution function at one x-bar grid point (unregularised M)."""
    n = coefficients.shape[1]
    a = coefficients[xbar_index]
    return float(np.sqrt(max(a @ moments[xbar_index, :n, :n] @ a, 0.0)))
