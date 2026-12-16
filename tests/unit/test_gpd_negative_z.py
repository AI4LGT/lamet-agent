"""Regress same-flow reflection without changing the existing endpoint labels."""

import numpy as np
import pytest

from lamet_agent.data import EnsembleData
from lamet_agent.kernels.implementation import HBAR_C_GEV_FM
from lamet_agent.parallel import fourier_transform
from lamet_agent.stages.fourier_transform._inspection import _gpd_signed_pair


@pytest.mark.parametrize("label", ["barpsi_at_0", "mid_at_0", "psi_at_0"])
@pytest.mark.parametrize("delta", [-0.4, 0.0, 0.4])
@pytest.mark.parametrize("include_origin", [False, True])
def test_gpd_completion_preserves_positive_branch_and_real_fourier(label, delta, include_origin):
    z = np.round(np.arange(13) * 0.1, 12)
    if not include_origin:
        z = z[1:]
    primary = np.exp(-(z / 0.7) ** 2) * np.exp(-0.55j * z / HBAR_C_GEV_FM)
    # A compatible exchanged flow; both flows transform to real Gaussians.
    partner = np.exp(1j * delta * z / HBAR_C_GEV_FM) * primary
    primary = np.array([primary, 1.1 * primary])
    partner = np.array([partner, 1.1 * partner])
    if include_origin:
        # Independent imaginary origin noise must not survive odd completion.
        primary[:, 0] += 0.2j
        partner[:, 0] -= 0.4j
    def data(values):
        return EnsembleData(None, "bootstrap", list(values), ["z"], {"z": z.tolist()})

    result = _gpd_signed_pair(
        data(primary), data(partner), phase_transfer_gpd=label, delta_momentum_gev=delta,
    )
    values = np.asarray(result.values)
    signed_z = np.asarray(result.coords["z"])
    # Independent expectations for the ORIGINAL positive-z operations.
    if label == "mid_at_0":
        expected_positive = primary * np.exp(0.5j * delta * z / HBAR_C_GEV_FM)
    elif label == "psi_at_0":
        expected_positive = partner.conjugate()
    else:
        expected_positive = primary
    np.testing.assert_allclose(values[:, signed_z > 0], expected_positive[:, z > 0])
    np.testing.assert_allclose(values[:, signed_z < 0], expected_positive[:, z > 0][:, ::-1].conjugate())
    np.testing.assert_allclose(values[:, ::-1], values.conjugate())
    if include_origin:
        expected_origin = np.real(0.5 * (primary[:, 0] + partner[:, 0].conjugate()))
        np.testing.assert_allclose(values[:, signed_z == 0].ravel(), expected_origin)
    transformed = fourier_transform(
        result, [-0.7, -0.2, 0.0, 0.15, 0.6], momentum_gev=1.0, prefactor="pz_over_2pi",
    )
    np.testing.assert_allclose(np.imag(transformed.values), 0.0, atol=1e-14)
    assert result.attrs["signed_z_completion"] == "gpd_same_flow_conjugation"
    assert result.attrs["phase_transfer_gpd"] == label
    assert result.attrs["gpd_completion_mode"] == "paired_flow"


def test_pion_midpoint_averages_exchanged_flows_per_replica():
    z = np.array([0., 0.1, 0.2])
    phase = np.exp(0.2j * z / HBAR_C_GEV_FM)
    a = np.array([[1, 2+1j, 3-2j], [3, 1+2j, 1-1j]])
    b = np.array([[3, 4-2j, 2+1j], [5, 3-1j, 2-3j]])
    attrs = {"hadron": "pion", "polarization": "unpolarized"}
    p, q = [EnsembleData(None, "jackknife", list(v), ["z"], {"z": z.tolist()}, attrs=attrs)
            for v in (a / phase, b * phase)]
    mean = (a + b) / 2
    for primary, partner, delta in ((p, q, 0.4), (q, p, -0.4)):
        result = _gpd_signed_pair(primary, partner, phase_transfer_gpd="mid_at_0", delta_momentum_gev=delta)
        np.testing.assert_allclose(result.values, np.c_[mean[:, :0:-1].conj(), mean])


@pytest.mark.parametrize("xi,observable", [(0.0, "pdf"), (0.25, "gpd")])
def test_pion_gpd_nlo_matching_selects_the_hard_kernel_by_skewness(xi, observable):
    from lamet_agent.kernels import matching_kernel_id

    attrs = {"parton": "quark", "target_observable": "gpd", "gfix": "GI",
             "kernel_operator": "gt", "renormalization_scheme": "hybrid", "xi": xi}
    assert matching_kernel_id(attrs, order="nlo", resummation="") == f"quark_{observable}_gi_gt_hybrid_nlo"
