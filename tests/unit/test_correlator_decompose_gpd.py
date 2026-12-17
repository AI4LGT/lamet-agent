"""Public lsqfit and H/E decomposition tests for correlator analysis."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from lamet_agent.data import EnsembleData, EnsembleInfo
from lamet_agent.stages.correlator_analysis import physics


def test_gpd_i_phase_correction_uses_projector_convention() -> None:
    values = np.ones((1, len(physics.CHANNELS)), dtype=complex) * (1 + 2j)
    phased = physics.apply_i_phase(values, channel_axis=1)
    assert phased[0, physics.CHANNELS.index((4, "g0"))] == -2 + 1j
    assert phased[0, physics.CHANNELS.index((13, "g0"))] == 1 + 2j


def test_gpd_input_preserves_multiple_source_sink_separations():
    from lamet_agent.stages.correlator_analysis._gpd_input import gpd_three_points

    ensemble = EnsembleInfo("ETMC", "Q200", 0.093, 0.093, 32, 64, 0.26)
    records = []
    packed_records = {}
    for tsep in (10, 11):
        for projector, gamma in physics.CHANNELS:
            raw = np.arange(2 * (tsep + 1) * 2 * 8, dtype=float).reshape(2, tsep + 1, 2, 8)
            raw = raw + 1000 * len(packed_records) + 0.25
            record = EnsembleData(
                ensemble, "bootstrap", list(raw),
                ["tau", "z", "packed_component"],
                {"tau": list(range(tsep + 1)), "z": [0.0, 1.0], "packed_component": list(range(8))},
                attrs={
                    "correlator_type": "three_point", "gpd_case": 1,
                    "source_momentum": json.dumps((2, 0, 3)), "sink_momentum": json.dumps((0, 0, 3)),
                    "source_sink_separation": tsep, "projector": projector, "gamma": gamma,
                    "resample_id": "gpd-multi-tsep-test",
                },
            )
            records.append(record)
            packed_records[tsep, projector, gamma] = record

    packed_lanes = gpd_three_points(records, [0.0, 1.0])
    separated = []
    for tsep in (10, 11):
        for gamma in physics.GAMMAS:
            for flavor in ("u", "d"):
                for direction in ("plus", "minus"):
                    real_column, imag_column = physics.RAW_COLUMNS[(flavor, f"z{'+' if direction == 'plus' else '-'}")]
                    projections = []
                    for projector in physics.PROJECTORS:
                        packed = packed_records[tsep, projector, gamma].values
                        projections.append(packed[..., real_column] + 1j * packed[..., imag_column])
                    values = np.stack(projections, axis=1)[:, None, :, :, :]
                    separated.append(EnsembleData(
                        ensemble, "bootstrap", list(values),
                        ["stout", "projection", "tau", "z"],
                        {"stout": [0], "projection": list(physics.PROJECTORS),
                         "tau": list(range(tsep + 1)), "z": [0.0, 1.0]},
                        attrs={
                            "correlator_type": "three_point", "gpd_case": 1,
                            "source_momentum": json.dumps((2, 0, 3)), "sink_momentum": json.dumps((0, 0, 3)),
                            "source_sink_separation": tsep, "gamma": gamma,
                            "gpd_flavor": flavor, "gpd_direction": direction,
                            "resample_id": "gpd-multi-tsep-test",
                        },
                    ))
    separated_lanes = gpd_three_points(separated, [0.0, 1.0])
    assert separated_lanes.keys() == packed_lanes.keys()
    for key in packed_lanes:
        assert packed_lanes[key].coords == separated_lanes[key].coords
        np.testing.assert_array_equal(packed_lanes[key].values, separated_lanes[key].values)

    lane = packed_lanes[
        0, physics.FLAVORS.index("u-d"), physics.DIRECTIONS.index("z+")
    ]
    raw_10 = packed_records[10, physics.PROJECTORS[0], physics.GAMMAS[0]].values
    raw_11 = packed_records[11, physics.PROJECTORS[0], physics.GAMMAS[0]].values
    assert lane.coords["tsep"] == [10, 11]
    assert lane.coords["tau"] == list(range(12))
    np.testing.assert_allclose(
        lane.values[:, 0, 0, 0], raw_10[:, 0, 0, 4] - raw_10[:, 0, 0, 0]
        + 1j * (raw_10[:, 0, 0, 5] - raw_10[:, 0, 0, 1]),
    )
    np.testing.assert_array_equal(lane.values[:, 0, 11], 0.0)
    np.testing.assert_allclose(
        lane.values[:, 1, 11, 0], raw_11[:, 11, 0, 4] - raw_11[:, 11, 0, 0]
        + 1j * (raw_11[:, 11, 0, 5] - raw_11[:, 11, 0, 1]),
    )
    channel = physics.CHANNELS.index((physics.PROJECTORS[2], physics.GAMMAS[1]))
    lane = packed_lanes[channel, physics.FLAVORS.index("u+d"), physics.DIRECTIONS.index("z-")]
    raw = packed_records[10, physics.PROJECTORS[2], physics.GAMMAS[1]].values
    np.testing.assert_allclose(
        lane.values[1, 0, 2, 1], raw[1, 2, 1, 6] + raw[1, 2, 1, 2]
        + 1j * (raw[1, 2, 1, 7] + raw[1, 2, 1, 3]),
    )


@pytest.mark.parametrize("pz", [3, -3])
@pytest.mark.parametrize("amplitude_phase", [False, True])
def test_gpd_publish_decomposes_amplitudes_and_averages_signed_directions(monkeypatch, pz, amplitude_phase) -> None:
    from lamet_agent.stages.correlator_analysis import _publish

    ensemble = EnsembleInfo("ETMC", "Q200", 0.093, 0.093, 32, 64, 0.26)
    z = np.asarray([0.0, 1.0, 2.0])
    n_sample, n_flavor = 3, 1
    source, sink = (2, 0, pz), (0, 0, pz)
    attrs = {
        "correlator_type": "three_point",
        "gpd_case": 1,
        "source_momentum": json.dumps(source),
        "sink_momentum": json.dumps(sink),
        "source_sink_separation": 10,
        "resample_id": "gpd-publish-test",
        "units": json.dumps({"values": "dimensionless", "z": "lattice", "tau": "lattice"}),
    }
    template = EnsembleData(
        ensemble, "bootstrap", [np.zeros(len(z), dtype=complex) for _ in range(n_sample)],
        ["z"], {"z": z.tolist()}, attrs=attrs,
    )
    flavor = physics.FLAVORS.index("u-d")
    rng = np.random.default_rng(12)
    truth = rng.normal(size=(n_sample, n_flavor, len(physics.DIRECTIONS), len(z), 8))
    truth = truth + 1j * rng.normal(size=truth.shape)
    kin = physics.kinematics_gev(
        source, sink[2], lattice_spacing_fm=ensemble.a_s, spatial_extent=ensemble.L_s,
        nucleon_mass_lattice=0.5461241982,
    )
    projected = np.empty((n_sample, len(z), len(physics.DIRECTIONS), len(physics.CHANNELS)), dtype=complex)
    for z_index, z_value in enumerate(z):
        for direction, sign in enumerate((1.0, -1.0)):
            matrix = physics.coefficient_matrix(kin, sign * float(z_value))
            projected[:, z_index, direction, :] = truth[:, 0, direction, z_index, :] @ matrix.T
    lanes = {
        (channel, flavor, direction): SimpleNamespace(
            values=projected[:, :, direction, channel], attrs={}
        )
        for channel in range(len(physics.CHANNELS))
        for direction in range(len(physics.DIRECTIONS))
    }
    monkeypatch.setattr(_publish, "gpd_two_points", lambda *_args: (None, None))
    monkeypatch.setattr(_publish, "gpd_three_points", lambda *_args: lanes)

    def fitted_matrix(correlators, **kwargs):
        if kwargs.get("fit_samples") is False:
            return None, {"fits": []}
        return SimpleNamespace(values=correlators["three"].values), {"fits": [], "sample_failures": []}

    monkeypatch.setattr(_publish, "fit_matrix_element_samples", fitted_matrix)
    context = SimpleNamespace(
        manifest={"metadata": {"sample_error_mode": "variance", "resample_mode": "bootstrap"}},
        params={"component": "both"}, state={}, workers=1, _parallel=None, job_id="gpd-publish-test",
    )
    candidate = {
        "id": "known-amplitudes", "fit_scope": ["2pt+3pt_over_2pt"],
        "window": {"tmin": 3, "tmax": 10, "tau_min": 3}, "tsep_values": [10],
        "nstate": {"2pt": [1], "3pt_over_2pt": [1]}, "prior_width": 1.0,
        "correlator_rescale": 1.0,
    }
    settings = {
        "decompose_gpd": {
            "nucleon_mass_lattice": 0.5461241982, "flavors": ["u-d"],
            "i_phase_correction": False, "amplitude_phase": amplitude_phase,
        },
        "fitting_form": "NonBreit", "svdcut": 1e-8, "posterior_prior_error_scale": 3.0,
    }
    output, _, _ = _publish._apply_ordinary_candidate(
        context, candidate, settings=settings, correlators={"three": template},
    )

    # Project at signed z before averaging: the A6 term vanishes at z=0.
    amplitudes = truth[:, 0].conj() if amplitude_phase else truth[:, 0]
    h = amplitudes[..., 0]
    signed_z = np.stack([z, -z])
    e = -h + 2 * amplitudes[..., 4] + 2 * signed_z * (2 * np.pi * pz / ensemble.L_s) * amplitudes[..., 5]
    he = np.stack([h, e], axis=2)
    expected = 0.5 * (he[:, 0] + he[:, 1].conj())
    if pz < 0:
        expected = expected.conj()
    np.testing.assert_allclose(output.values[:, :, flavor], expected, rtol=1e-12, atol=1e-12)
    assert output.attrs["kernel_operator"] == "gt"
    assert "kernel_operator" not in template.attrs
    assert output.attrs["Pz_gev"] == pytest.approx(pz * ensemble.k_s, rel=1e-12)
    assert json.loads(output.attrs["units"]) == {"values": "dimensionless", "z": "fm"}


@pytest.mark.parametrize("packed", [False, True])
def test_gpd_preflight_filters_only_authored_tau_for_single_tsep(packed):
    from lamet_agent.stages.correlator_analysis._input import _finite_fit_configurations

    ensemble = EnsembleInfo("ETMC", "Q200", 0.093, 0.093, 32, 64, 0.26)
    coords = {"tau": list(range(9)), "z": [0, 1]}
    if packed:
        coords = {**coords, "packed_component": list(range(8))}
    else:
        coords = {"stout": [0], "projection": list(physics.PROJECTORS), **coords}
    dims = list(coords)
    values = np.ones((3, *(len(coordinates) for coordinates in coords.values())))
    by_tau = np.moveaxis(values, dims.index("tau") + 1, 1)
    by_tau[0, 1] = np.nan
    by_tau[1, 4] = np.nan
    params = {
        "fit_scope": ["2pt+3pt_over_2pt"],
        "decompose_gpd": {"nucleon_mass_lattice": 0.5},
        "pt3_windows": [{"tsep_ls": [8], "tau_cut": 3}],
    }
    data = EnsembleData(ensemble, "raw", list(values), dims, coords, attrs={"source_sink_separation": 8})
    np.testing.assert_array_equal(_finite_fit_configurations(data, params), [True, False, True])
    params["pt3_windows"] = [{"tsep_ls": [12], "tau_cut": 3}]
    np.testing.assert_array_equal(_finite_fit_configurations(data, params), [True, True, True])


def test_gpd_fit_reports_keep_sample_quality_for_each_lane(tmp_path):
    from lamet_agent.stages._reporting import StageReportRecord
    from lamet_agent.stages.correlator_analysis._diagnostics import write_fit_artifacts
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    lane_a = "case=1, projector=13, gamma=g0, u-d, z+"
    lane_b = "case=1, projector=13, gamma=g0, u-d, z-"
    fits = [
        {
            "gpd_lane": lane, "z": 0.0, "Q": q, "chi2_dof": chi2_dof,
            "sample_diagnostics": [{"sample": 0, "Q": q, "chi2_dof": chi2_dof}],
        }
        for lane, q, chi2_dof in ((lane_a, 0.7, 1.0), (lane_b, 0.001, 2.0))
    ]
    candidate = {
        "id": "matrix_001", "candidate_id": "matrix_001", "method": "lsqfit", "fit_scope": ["2pt+3pt_over_2pt"],
        "Q": 0.7, "chi2_dof": 1.0, "min_Q": 0.001, "worst_chi2_dof": 2.0,
    }
    result = write_fit_artifacts(
        job_id="gpd", selected=candidate, candidates=[candidate], preflight_fit={"fits": fits},
        application_fit={"fits": fits, "sample_failures": []}, application_rejections=[],
        artifact_directory=tmp_path, component="both", q_min=0.05,
    )
    assert result.sample_fit_quality["by_z"][f"0.0 {lane_a}"]["q_below_threshold"] == 0
    assert result.sample_fit_quality["by_z"][f"0.0 {lane_b}"]["q_below_threshold"] == 1
    for log_path in result.artifacts:
        log = (tmp_path / log_path).read_text()
        assert lane_a in log and lane_b in log
    ensemble = EnsembleInfo("ETMC", "Q200", 0.093, 0.093, 32, 64, 0.26)
    output = EnsembleData(
        ensemble, "bootstrap", list(np.ones((2, 2, 1, 2), dtype=complex)), ["gpd", "flavor", "z"],
        {"gpd": ["H", "E"], "flavor": ["u-d"], "z": [0.0, 0.093]},
        attrs={"target_observable": "gpd", "coord_unit": "fm", "xi": 0.0, "t_gev2": -0.4},
    )
    record = StageReportRecord(
        "gpd", {"analysis_method": "lsqfit", "fit_scope": candidate["fit_scope"]}, {}, output,
        {
            "result": "gpd_h_e", "artifacts": list(result.artifacts),
            "decisions": {"method": "lsqfit", "candidate_id": candidate["candidate_id"]},
            "diagnostics": {
                "candidates": [candidate], "selected_application_fit": result.application_fit,
                "sample_fit_quality": result.sample_fit_quality,
            },
        }, tmp_path,
    )
    report = write_stage_report(records=(record,), artifact_directory=tmp_path).read_text()
    assert "| min Q | worst chi2/dof |" in report
    assert " | 0.001 | 2 |" in report
    assert f"| {lane_a} | 0 | 0.7 | 1 | 1 | 0/1 |" in report
    assert f"| {lane_b} | 0 | 0.001 | 2 | 2 | 1/1 |" in report


def test_q200_identifiability_and_singular_constant_diagnostic():
    settings = dict(spatial_extent=32, nucleon_mass_lattice=0.5)
    for source, expected in [((0, 0, 3), [True, False]), ((2, 0, 3), [True, True])]:
        kin = physics.kinematics_gev(source, 3, lattice_spacing_fm=0.093, **settings)
        for z_lattice in (0.0, 1.0, 2.0, 8.0):
            matrix = physics.coefficient_matrix(kin, z_lattice)
            weights = np.stack(physics.he_coefficients(source, 3, z_lattice=z_lattice, **settings))
            identifiable, _ = physics.identifiable_combinations(matrix, weights)
            np.testing.assert_array_equal(identifiable, expected)
    common = np.random.default_rng(23).normal(0, 0.01, (64, 1))
    constant = np.broadcast_to(common, (64, 7))
    assert physics.constant_quality(common, "bootstrap") == (None, 0, False)
    assert physics.constant_quality(constant, "bootstrap") == (None, 0, False)
    assert physics.constant_quality(constant + np.arange(7) * 0.1, "bootstrap") == (None, 0, True)


def test_gpd_channel_coefficients_follow_linear_and_quadratic_z_factors():
    source = (2, 0, 3)
    kin = physics.kinematics_gev(
        source, 3, lattice_spacing_fm=0.093, spatial_extent=32, nucleon_mass_lattice=0.5461241982
    )
    ef, ei, p3, qz, mass = (kin[key] for key in ("Ef", "Ei", "P3", "Qz", "m"))
    common = (ef + mass) * (ei + mass) + p3 * (qz - p3)
    shape = 3 * qz * p3**2 - qz**2 * p3 + 2 * ef * (ei - ef) * p3 - (ei - mass) * (ef + mass) * qz
    z_unit = 0.093 / physics.HBAR_C_GEV_FM
    for z_lattice in (0.0, 1.0, 2.0, 8.0, -2.0):
        channel = physics.coefficient_matrix(kin, z_lattice)[physics.CHANNELS.index((13, "g3"))]
        np.testing.assert_allclose(channel[1], kin["K"] * (-common / (4 * mass) * z_lattice * z_unit))
        np.testing.assert_allclose(channel[6], kin["K"] * (shape / (4 * mass) * (z_lattice * z_unit) ** 2))


def test_gpd_signed_directions_flip_odd_z_coefficients_only():
    kin = physics.kinematics_gev(
        (2, 0, 3), 3, lattice_spacing_fm=0.093, spatial_extent=32, nucleon_mass_lattice=0.5461241982
    )
    positive = physics.coefficient_matrix(kin, 4.0)[physics.CHANNELS.index((13, "g3"))]
    negative = physics.coefficient_matrix(kin, -4.0)[physics.CHANNELS.index((13, "g3"))]
    np.testing.assert_allclose(positive[[0, 2, 4, 6]], negative[[0, 2, 4, 6]])
    np.testing.assert_allclose(positive[[1, 5, 7]], -negative[[1, 5, 7]])


@pytest.mark.parametrize(
    "key,value,manifest_parton",
    [
        ("gfix", "coulomb", "quark"),
        ("polarization", "helicity", "quark"),
        ("kernel_operator", "g5", "quark"),
        ("parton", "gluon", "quark"),
        (None, None, "gluon"),
    ],
)
def test_gpd_lsqfit_rejects_unsupported_physical_inputs(key, value, manifest_parton):
    from lamet_agent.stages.correlator_analysis import _fit_matrix

    three = SimpleNamespace(attrs={"correlator_type": "three_point"})
    if key is not None:
        three.attrs[key] = value
    context = SimpleNamespace(
        params={"decompose_gpd": {"nucleon_mass_lattice": 0.5}},
        state={"correlators": {"three": three}},
        manifest={"metadata": {"parton": manifest_parton}},
    )

    with pytest.raises(ValueError, match="GPD H/E decomposition"):
        _fit_matrix.run(context, tune_z_values=[0])


def test_gpd_lsqfit_rejects_unsupported_geometry_before_candidate_fitting(monkeypatch):
    from lamet_agent.stages.correlator_analysis import _fit_matrix

    three = SimpleNamespace(
        attrs={
            "correlator_type": "three_point",
            "gpd_case": 1,
            "source_momentum": "[2, 0, 3]",
            "sink_momentum": "[1, 0, 3]",
        }
    )
    context = SimpleNamespace(
        params={"decompose_gpd": {"flavors": ["u-d"]}},
        state={"correlators": {"three": three}},
        manifest={"metadata": {"parton": "quark"}},
    )
    monkeypatch.setattr(
        _fit_matrix,
        "fit_matrix_element_samples",
        lambda *args, **kwargs: pytest.fail("candidate fitter ran before the geometry guard"),
    )

    with pytest.raises(ValueError, match="outside the validated Q200"):
        _fit_matrix.run(context, tune_z_values=[0])


def test_gpd_he_projection_coordinates_match_lorentz_invariant_and_standard_formulas():
    source, sink_pz = (2, 0, 2), 3
    extent, mass = 32, 0.5461241982
    unit = 2 * np.pi / extent
    pi_z, pf_z = source[2] * unit, sink_pz * unit
    qx, qy = -source[0] * unit, -source[1] * unit
    ef = np.sqrt(mass**2 + pf_z**2)
    ei = np.sqrt(mass**2 + qx**2 + qy**2 + pi_z**2)
    ep, em, delta3 = ef + ei, ef - ei, pf_z - pi_z
    p0, p3 = ep / 2, (pf_z + pi_z) / 2
    skew_factor = 1 + delta3 / (2 * p3)
    for z_lattice in (0.0, 1.0, 2.0, 8.0):
        h_li, e_li = physics.he_coefficients(
            source, sink_pz, z_lattice=z_lattice, spatial_extent=extent,
            nucleon_mass_lattice=mass, definition="lorentz_invariant",
        )
        np.testing.assert_allclose(h_li[2], 2 * (pf_z - pi_z) / (pf_z + pi_z))
        np.testing.assert_allclose(e_li[5], z_lattice * (pf_z + pi_z))
        np.testing.assert_allclose(e_li[7], 2 * z_lattice * (pf_z - pi_z))

        h, e = physics.he_coefficients(
            source, sink_pz, z_lattice=z_lattice, spatial_extent=extent,
            nucleon_mass_lattice=mass, definition="standard",
        )
        dperp2 = qx**2 + qy**2
        expected_h4 = -(
            mass**2 * em * z_lattice / (2 * p0 * p3)
            - mass**2 * em * delta3 * z_lattice / (4 * p0 * p3**2 * skew_factor)
        )
        expected_h6 = (
            em**2 * z_lattice / (2 * p3)
            - em**2 * delta3 * z_lattice / (4 * p3**2 * skew_factor)
            - p0 * em * delta3 * z_lattice / (2 * p3**2 * skew_factor)
            - dperp2 * z_lattice / (2 * p3)
        )
        expected_h8 = (
            em**3 * z_lattice / (2 * p0 * p3)
            - em**3 * delta3 * z_lattice / (4 * p0 * p3**2 * skew_factor)
            - em**2 * delta3 * z_lattice / (2 * p3**2 * skew_factor)
            - dperp2 * em * z_lattice / (2 * p0 * p3)
        )
        expected_e4 = -(
            -mass**2 * em * z_lattice / (2 * p0 * p3)
            - (mass**2 * z_lattice / p3 - mass**2 * em * delta3 * z_lattice / (4 * p0 * p3**2))
            / skew_factor
        )
        expected_e6 = (
            -em**2 * z_lattice / (2 * p3)
            - (p0 * em * z_lattice / p3 - em**2 * delta3 * z_lattice / (4 * p3**2)) / skew_factor
            - (2 * z_lattice * p0**2 / p3 - p0 * em * delta3 * z_lattice / (2 * p3**2)) / skew_factor
            + dperp2 * z_lattice / (2 * p3)
        )
        expected_e8 = (
            -em**3 * z_lattice / (2 * p0 * p3)
            - (em**2 * z_lattice / p3 - em**3 * delta3 * z_lattice / (4 * p0 * p3**2)) / skew_factor
            - (2 * z_lattice * p0 * em / p3 - em**2 * delta3 * z_lattice / (2 * p3**2)) / skew_factor
            + dperp2 * em * z_lattice / (2 * p0 * p3)
        )
        np.testing.assert_allclose(h, [1, 0, em / p0, expected_h4, 0, expected_h6, 0, expected_h8])
        np.testing.assert_allclose(e, [-1, 0, -em / p0, expected_e4, 2, expected_e6, 0, expected_e8])


def test_gpd_candidate_selection_aggregates_quality_across_lanes(monkeypatch) -> None:
    from lamet_agent.stages.correlator_analysis import _fit_matrix

    three = SimpleNamespace(
        attrs={
            "correlator_type": "three_point",
            "gpd_case": 1,
            "source_momentum": "[2,0,3]",
            "sink_momentum": "[0,0,3]",
            "source_sink_separation": 10,
        },
        coords={"tsep": [10], "z": [0, 2]},
    )
    initial = SimpleNamespace(attrs={"correlator_type": "two_point"})
    final = SimpleNamespace(attrs={"correlator_type": "two_point"})
    lane_data = {
        (0, 0, 0): SimpleNamespace(coords={"tsep": [10], "z": [0, 2]}, lane="A"),
        (1, 0, 0): SimpleNamespace(coords={"tsep": [10], "z": [0, 2]}, lane="B"),
    }
    monkeypatch.setattr(_fit_matrix, "gpd_two_points", lambda *_args: (initial, final))
    monkeypatch.setattr(_fit_matrix, "gpd_three_points", lambda *_args: lane_data)

    def fit(correlators, **kwargs):
        lane = correlators["three"].lane
        tmin = kwargs["pt2_windows_non_forward"]["initial"]["tmin"]
        q = {
            ("A", 0): 0.90, ("B", 0): 0.80, ("A", 1): 0.92, ("B", 1): 0.88,
            ("A", 2): 0.70, ("B", 2): 0.60,
        }[(lane, tmin)]
        return None, {"Q": q, "chi2_dof": 2.0 - q, "n_data": 24, "n_params": 4}

    monkeypatch.setattr(_fit_matrix, "fit_matrix_element_samples", fit)
    context = SimpleNamespace(
        params={
            "decompose_gpd": {"flavors": ["u-d"]},
            "fitting_form": "NonBreit",
            "fit_scope": ["2pt+3pt_over_2pt"],
            "component": "both",
            "nstate": {"2pt": [1], "3pt_over_2pt": [1]},
            "prior_width": [1.0],
            "pt2_windows": [{"tmin": 2, "tmax": 8}],
            "pt2_windows_non_forward": [
                {"initial": {"tmin": 0, "tmax": 8}, "final": {"tmin": 0, "tmax": 8}},
                {"initial": {"tmin": 1, "tmax": 8}, "final": {"tmin": 1, "tmax": 8}},
            ],
            "pt3_windows": [{"tsep_ls": [10], "tau_cut": 2}],
            "q_min": 0.85,
            "svdcut": 1e-12,
            "posterior_prior_error_scale": 3.0,
            "sample_prior_mode": "center_posterior",
        },
        state={"correlators": {"three": three, "initial": initial, "final": final}, "correlator_rescale": 1.0},
        manifest={"metadata": {"sample_error_mode": "covariance", "target_observable": "gpd"}},
        workers=1,
        _parallel=None,
    )

    result = _fit_matrix.run(context, tune_z_values=[0, 2])
    candidates = context.state["matrix_element_candidates"]
    selected = next(item for item in candidates if item["id"] == result["metrics"]["recommended_candidate_id"])
    assert len(candidates) == 2
    assert selected["window"]["pt2_by_state"]["initial"]["tmin"] == 1
    assert selected["min_Q"] == 0.88
    assert selected["n_data"] == 24
    assert selected["n_params"] == 4
    assert selected["feasible_at_all_tune_z"] is True
    assert selected["quality_passed"] is True
    assert len(selected["tune_z_diagnostics"]["0.0"]) == 2
    assert len(selected["tune_z_diagnostics"]["2.0"]) == 2

    context.params["pt2_windows"] = []
    result = _fit_matrix.run(context, tune_z_values=[0, 2])
    assert result["metrics"]["candidate_count"] == 2


def test_gpd_fit_contract_uses_common_lsqfit_with_paired_windows():
    from copy import deepcopy
    from types import SimpleNamespace

    from lamet_agent.stages.correlator_analysis.contract import check_method_family

    params = {
        "analysis_method": "lsqfit",
        "fit_scope": ["2pt+3pt_over_2pt"],
        "nstate": {"2pt": [1, 2], "3pt_over_2pt": [1]},
        "decompose_gpd": {"nucleon_mass_lattice": 0.5},
        "fitting_form": "NonBreit",
        "model_average": False,
        "component": "both",
        "prior_width": [0.5, 1.0],
        "pt2_windows": [{"tmin": 2, "tmax": 12}, {"tmin": 3, "tmax": 12}],
        "pt3_windows": [
            {"tsep_ls": [10], "tau_cut": 2}, {"tsep_ls": [10], "tau_cut": 3},
        ],
        "pt2_windows_non_forward": [{
            "initial": {"tmin": 2, "tmax": 12}, "final": {"tmin": 3, "tmax": 12},
        }],
    }
    assert check_method_family(SimpleNamespace(params=params)) is None

    multiple_tseps = deepcopy(params)
    multiple_tseps["pt3_windows"][0]["tsep_ls"] = [10, 11]
    assert check_method_family(SimpleNamespace(params=multiple_tseps)) is None

    self_ratio = deepcopy(params)
    self_ratio["fit_scope"] = ["2pt+3pt_over_3pt"]
    self_ratio["nstate"] = {"2pt": [1], "3pt_over_3pt": [1]}
    assert check_method_family(SimpleNamespace(params=self_ratio)).path == "decompose_gpd"


def test_explicit_bootstrap_hash_records_the_draws():
    from lamet_agent.data import EnsembleData
    from lamet_agent.stages.correlator_analysis._input import resample_correlators

    data = EnsembleData(None, "raw", [[1.0], [2.0], [3.0]], ["t"], {"t": [0]})
    raw = {"configuration_ids": ["a", "b", "c"], "correlators": {"x": data}}
    kwargs = dict(mode="bootstrap", group="g", bin_size=1, n_boot=2, seed=23, tracked=True)
    indices = np.array([[0, 0, 1], [1, 2, 2]])
    actual = resample_correlators(raw, bootstrap_indices=indices, **kwargs)["x"]
    reverse = resample_correlators(raw, bootstrap_indices=indices[::-1], **kwargs)["x"]
    np.testing.assert_allclose(np.asarray(actual.values).ravel(), [4 / 3, 8 / 3])
    assert actual.attrs["bootstrap_indices_sha256"] != reverse.attrs["bootstrap_indices_sha256"]
    assert actual.attrs["resample_id"] != reverse.attrs["resample_id"]
