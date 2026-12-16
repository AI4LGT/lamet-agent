"""Longitudinal kinematics shared by correlator analysis and Fourier reconstruction."""

import math


def _longitudinal_skewness(initial_pz: float, final_pz: float, *, required: bool = True) -> float | None:
    denominator = float(final_pz) + float(initial_pz)
    if denominator == 0.0 and not required:
        return None
    if not math.isfinite(denominator) or denominator == 0.0:
        raise ValueError("GPD skewness xi is undefined when final_pz + initial_pz is zero or nonfinite")
    xi = (float(initial_pz) - float(final_pz)) / denominator
    if not math.isfinite(xi):
        raise ValueError("longitudinal skewness xi must be finite")
    return xi
