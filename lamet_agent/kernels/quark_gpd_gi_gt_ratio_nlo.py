"""GI gamma^t unpolarized quark GPD ratio-scheme NLO kernel."""

from __future__ import annotations

import numpy as np

from lamet_agent.kernels.quark_gpd_gi_gt_hybrid_nlo import _alphas_nloop, _build_matrix


def kernel(
    x_out: np.ndarray,
    x_in: np.ndarray,
    *,
    momentum_gev: float,
    scale_gev: float,
    skewness: float,
    eps: float = 1e-12,
    epsilon2: float = 1e-5,
    hierarchy_ratio: float = 0.01,
    quad_epsabs: float = 1e-8,
    quad_epsrel: float = 1e-6,
) -> np.ndarray:
    """Apply the regular NLO coefficient with the ratio-scheme subtraction."""
    positive = {
        "momentum_gev": momentum_gev,
        "scale_gev": scale_gev,
        "eps": eps,
        "epsilon2": epsilon2,
        "quad_epsabs": quad_epsabs,
        "quad_epsrel": quad_epsrel,
    }
    for name, value in positive.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if not np.isfinite(skewness) or not np.isfinite(hierarchy_ratio):
        raise ValueError("skewness and hierarchy_ratio must be finite")
    coupling = _alphas_nloop(float(scale_gev))
    if not np.isfinite(coupling) or coupling <= 0.0:
        raise ValueError("scale_gev is outside the supported perturbative coupling domain")
    return _build_matrix(
        x_out,
        x_in,
        float(momentum_gev),
        float(scale_gev),
        0.0,
        float(skewness),
        float(eps),
        float(epsilon2),
        float(hierarchy_ratio),
        float(quad_epsabs),
        float(quad_epsrel),
    )


kernel.matching_structure = {
    "factorization": (
        r"F(x,\xi,t,\mu)=\int dy\,C^{-1}_{\rm ratio}(x,y,\xi,\mu/P_z)"
        r"\widetilde F_{\rm ratio}(y,\xi,t,P_z)+O(\alpha_s^2)."
    ),
    "result_noun": "light-cone GPD",
    "source_noun": "ratio-renormalized quasi-GPD",
    "notation": (
        "Ratio-scheme regular coefficient, with the same finite-window convolution and ordered "
        "epsilon2 regulator as the companion hybrid GPD kernel."
    ),
}
