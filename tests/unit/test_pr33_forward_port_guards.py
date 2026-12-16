"""Regressions for PR #33 forward-ports across the current main contracts."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from lamet_agent.agent import ToolContext
from lamet_agent.data import EnsembleData, EnsembleInfo
from lamet_agent.kernels.implementation import HBAR_C_GEV_FM
from lamet_agent.stages._kinematics import _longitudinal_skewness
from lamet_agent.stages.fourier_transform._inspection import _rephase_measured_gpd, prepare
from lamet_agent.stages.fourier_transform.physics import _gpd_output_component
from lamet_agent.stages.matching._inspection import _context_kernel_parameters
from lamet_agent.stages.renormalization.physics import hybrid_ratio


def test_gpd_xi_uses_initial_minus_final_and_rejects_zero_average_momentum():
    with pytest.raises(ValueError, match="xi is undefined"):
        _longitudinal_skewness(1.0, -1.0)
    with pytest.raises(ValueError, match="xi is undefined"):
        _longitudinal_skewness(-1.0, 1.0, required=True)
    assert _longitudinal_skewness(-1.0, 1.0, required=False) is None
    assert _longitudinal_skewness(1.0, 3.0) == pytest.approx(-0.5)


@pytest.mark.parametrize(
    "components,xi,anchor_matches,selection,expected_error",
    [
        (["bare_me"], 0.0, True, "all", True),
        (["H", "E"], 0.1, True, "all", True),
        (["H", "E"], 0.0, False, "all", True),
        (["H", "E"], 0.0, True, "all", False),
        (["H", "E"], 0.0, True, "H", False),
        (["H", "E"], 0.0, True, "E", False),
    ],
)
def test_q200_phase_marker_requires_projected_xi_zero_and_paired_cases(
    components, xi, anchor_matches, selection, expected_error, tmp_path
):
    ensemble = EnsembleInfo("toy", "toy", 0.1, 0.1, 32, 64, 0.2)
    if components == ["bare_me"]:
        dims, coords, sample = ["z"], {"z": [0.0, 0.1, 0.2]}, np.ones(3, dtype=complex)
    else:
        dims, coords, sample = ["gpd", "z"], {"gpd": components, "z": [0.0, 0.1, 0.2]}, np.ones((2, 3), dtype=complex)
    q200_cases = [
        {"case": 1, "source": [2, 0, 3], "sink": [0, 0, 3]},
        {"case": 2, "source": [-2, 0, 3], "sink": [0, 0, 3]},
    ]
    if not anchor_matches:
        q200_cases.reverse()
    data = EnsembleData(
        ensemble,
        "bootstrap",
        [sample, sample.copy()],
        dims,
        coords,
        attrs={
            "coord_unit": "fm",
            "momentum_gev": 1.0,
            "Pz_gev": 100.0,
            "parton": "quark",
            "gfix": "GI",
            "polarization": "unpolarized",
            "hadron": "proton",
            "source_momentum": [2, 0, 3],
            "sink_momentum": [0, 0, 3],
            "xi": xi,
            "phase_convention": "Q200 PT z-direction symmetrization and selected-case averaging",
            "method": "lsqfit",
            "fitting_form": "NonBreit",
            "he_definition": "lorentz_invariant",
            "gpd_case_count": 2,
            "gpd_case_coverage": "selected_q200_subset",
            "gpd_case_momenta": json.dumps(q200_cases),
        },
    )
    context = ToolContext(
        {"metadata": {"sample_error_mode": "variance", "target_observable": "gpd", "parton": "quark"}},
        tmp_path / "manifest.json",
        "fourier_transform",
        "gpd",
        {
            "gpd_component": selection, "gpd_flavor": "all", "phase_transfer_gpd": "barpsi_at_0",
            "scheme_scan": {"sector": "full"},
        },
        {"input": data},
        {},
        {},
        tmp_path,
        np.random.default_rng(1),
    )

    if expected_error:
        with pytest.raises(ValueError, match="requires hermitian_partner"):
            prepare(context)
    else:
        output, _ = prepare(context)
        assert output.attrs["gpd_completion_mode"] == "q200_xi_zero_h_e"
        assert output.attrs["momentum_gev"] == output.attrs["Pz_gev"] == 3 * ensemble.k_s
        if selection != "all":
            assert output.dims == ["z"]
            assert output.attrs["gpd_component"] == selection


@pytest.mark.parametrize("hadron,has_t", [("pion", True), ("proton", False)])
def test_fourier_gpd_q2_fallback_uses_pion_mass_only_for_pion(tmp_path, hadron, has_t):
    ensemble = EnsembleInfo("toy", "toy", 0.093, 0.093, 32, 64, 0.26)
    data = EnsembleData(
        ensemble,
        "bootstrap",
        [np.ones(3, dtype=complex), np.ones(3, dtype=complex)],
        ["z"],
        {"z": [0.0, 0.093, 0.186]},
        attrs={
            "coord_unit": "fm", "parton": "quark", "gfix": "GI", "polarization": "unpolarized",
            "hadron": hadron, "source_momentum": "[0, 0, 2]", "sink_momentum": "[0, 0, 3]",
            "momentum_gev": 3 * ensemble.k_s,
            "phase_convention": "Q200 direction and case averaging",
        },
    )
    partner = EnsembleData(
        ensemble,
        "bootstrap",
        [np.ones(3, dtype=complex), np.ones(3, dtype=complex)],
        ["z"],
        {"z": [0.0, 0.093, 0.186]},
        attrs={
            "coord_unit": "fm", "momentum_gev": 2 * ensemble.k_s,
            "parton": "quark", "gfix": "GI", "polarization": "unpolarized",
            "hadron": hadron, "source_momentum": [0, 0, 3], "sink_momentum": [0, 0, 2],
        },
    )
    context = ToolContext(
        {"metadata": {"sample_error_mode": "variance", "target_observable": "gpd", "parton": "quark"}},
        tmp_path / "manifest.json",
        "fourier_transform",
        "gpd_q2",
        {"gpd_component": "all", "gpd_flavor": "all", "phase_transfer_gpd": "barpsi_at_0",
         "scheme_scan": {"sector": "full"}},
        {"input": data, "hermitian_partner": partner},
        {},
        {},
        tmp_path,
        np.random.default_rng(1),
    )

    prepared, _ = prepare(context)

    assert prepared.attrs["xi"] == pytest.approx(-0.2)
    if has_t:
        p_i = np.asarray([0.0, 0.0, 2.0]) * ensemble.k_s
        p_f = np.asarray([0.0, 0.0, 3.0]) * ensemble.k_s
        e_i = np.sqrt(ensemble.m_pi**2 + np.dot(p_i, p_i))
        e_f = np.sqrt(ensemble.m_pi**2 + np.dot(p_f, p_f))
        assert prepared.attrs["t_gev2"] == pytest.approx((e_f - e_i) ** 2 - ensemble.k_s**2)
        assert prepared.attrs["t_energy_source"] == "pion_dispersion"
    else:
        assert "t_gev2" not in prepared.attrs


@pytest.mark.parametrize(
    "source_phase,target_phase,phase_delta",
    [
        ("barpsi_at_0", "mid_at_0", 0.2),
        ("mid_at_0", "psi_at_0", 0.2),
        ("psi_at_0", "barpsi_at_0", -0.4),
    ],
)
def test_measured_signed_z_gpd_is_rephased_before_the_requested_label_is_written(
    source_phase, target_phase, phase_delta
):
    z = np.asarray([-0.3, -0.1, 0.0, 0.1, 0.3])
    source = np.exp(-np.abs(z)) * np.exp(0.2j * z / HBAR_C_GEV_FM)
    data = EnsembleData(
        None,
        "bootstrap",
        [source, 1.1 * source],
        ["z"],
        {"z": z.tolist()},
        attrs={"phase_transfer_gpd": source_phase},
    )
    data.array = data.array.assign_coords(resample=[11, 23])
    result = _rephase_measured_gpd(data, target_phase=target_phase, delta_momentum_gev=0.4)
    np.testing.assert_array_equal(result.array.coords["resample"], [11, 23])
    expected_phase = np.exp(phase_delta * 1j * z / HBAR_C_GEV_FM)
    np.testing.assert_allclose(result.values, np.asarray(data.values) * expected_phase)
    assert result.attrs["phase_transfer_gpd"] == target_phase


@pytest.mark.parametrize(
    "mode,sector,expected",
    [
        ("paired_flow", "valence", "both"),
        ("measured_signed_z", "full", "both"),
        ("measured_signed_z", "valence", "re"),
        ("single_flow", "full", "re"),
    ],
)
def test_gpd_output_projection_preserves_complex_full_measured_sector(mode, sector, expected):
    data = EnsembleData(
        None,
        "bootstrap",
        [np.asarray([1.0 + 2.0j])],
        ["z"],
        {"z": [0.0]},
        attrs={"gpd_completion_mode": mode},
    )
    assert _gpd_output_component(data, sector) == expected


def test_zero_skewness_pdf_fallback_drops_only_gpd_specific_kernel_controls():
    data = SimpleNamespace(attrs={"target_observable": "gpd", "xi": 0.0})
    values = {"skewness": 0.0, "epsilon2": 1e-5, "hierarchy_ratio": 0.01, "eps": 1e-8}
    assert _context_kernel_parameters(data, "quark_pdf_gi_gt_hybrid_nlo", values) == {"eps": 1e-8}
    with pytest.raises(ValueError, match="conflicts with the upstream xi"):
        _context_kernel_parameters(
            data,
            "quark_pdf_gi_gt_hybrid_nlo",
            {"skewness": 0.2, "epsilon2": 1e-5},
        )


def test_explicit_gpd_skewness_survives_missing_upstream_xi_and_conflicts_are_rejected():
    data = SimpleNamespace(attrs={"target_observable": "gpd"})
    assert _context_kernel_parameters(
        data,
        "quark_gpd_gi_gt_hybrid_nlo",
        {"skewness": 0.25, "epsilon2": 1e-5},
    ) == {"skewness": 0.25, "epsilon2": 1e-5}
    with pytest.raises(ValueError, match="conflicts with the upstream xi"):
        _context_kernel_parameters(
            SimpleNamespace(attrs={"target_observable": "gpd", "xi": 0.3}),
            "quark_gpd_gi_gt_hybrid_nlo",
            {"skewness": 0.25},
        )


def test_fixed_hybrid_denominator_requires_exact_target_z_coordinates():
    ensemble = EnsembleInfo("toy", "toy", 0.1, 0.1, 32, 64, 0.14)
    target = EnsembleData(
        ensemble,
        "bootstrap",
        [np.asarray([10.0, 20.0, 30.0]), np.asarray([12.0, 22.0, 32.0])],
        ["z"],
        {"z": [0.0, 0.1, 0.2]},
    )
    denominator = EnsembleData(
        ensemble,
        "bootstrap",
        [np.asarray([2.0, 4.0, 5.0]), np.asarray([2.0, 4.0, 5.0])],
        ["z"],
        {"z": [0.0, 0.15, 0.3]},
        attrs={"uncertainty_mode": "fixed"},
    )
    with pytest.raises(ValueError, match="Reference coordinates for 'z' do not cover target"):
        hybrid_ratio(target, denominator, zs_fm=0.1, delta_m_gev=0.0)


def test_fixed_hybrid_denominator_uses_aligned_central_values():
    ensemble = EnsembleInfo("toy", "toy", 0.1, 0.1, 32, 64, 0.14)
    z = [0.0, 0.1, 0.2]
    target = EnsembleData(
        ensemble,
        "bootstrap",
        [np.asarray([10.0, 20.0, 30.0]), np.asarray([12.0, 22.0, 32.0])],
        ["z"],
        {"z": z},
    )
    denominator = EnsembleData(
        ensemble,
        "bootstrap",
        [np.asarray([2.0, 4.0, 5.0]), np.asarray([2.0, 4.0, 5.0])],
        ["z"],
        {"z": z},
        attrs={"uncertainty_mode": "fixed"},
    )
    result = hybrid_ratio(target, denominator, zs_fm=0.1, delta_m_gev=0.0)
    np.testing.assert_allclose(result.values[:, 0], [5.0, 6.0])
    np.testing.assert_allclose(result.values[:, 1], [5.0, 5.5])
    np.testing.assert_allclose(result.values[:, 2], [7.5, 8.0])
