"""Focused tests for the primary GPD decomposition kernels in correlator analysis."""

from __future__ import annotations

import numpy as np

from lamet_agent.stages.correlator_analysis import physics


def test_gpd_ratio_plateau_and_phase_convention() -> None:
    tsep = 8
    source = np.exp(-0.4 * np.arange(16))[None, :]
    sink = np.exp(-0.3 * np.arange(16))[None, :]
    factor = physics.ratio_factor(source, sink, tsep)
    assert factor.shape == (1, tsep + 1)
    assert np.all(np.isfinite(factor))
    assert np.array_equal(physics.plateau_window(tsep, 2), np.arange(2, 7))
    values = np.ones((1, len(physics.CHANNELS)), dtype=complex) * (1 + 2j)
    phased = physics.apply_i_phase(values, channel_axis=1)
    assert phased[0, physics.CHANNELS.index((4, "g0"))] == -2 + 1j
    assert phased[0, physics.CHANNELS.index((13, "g0"))] == 1 + 2j


def test_gpd_amplitude_phase_uses_lattice_coordinates() -> None:
    amplitudes = np.ones((1, 2, 3, 1), dtype=complex)
    z_lattice = np.array([0.0, 2.0, 4.0])
    phased = physics.reference_amplitude_phase(amplitudes, z_lattice=z_lattice, q3=1, spatial_extent=8)
    expected = np.exp(-1j * np.array([1.0, -1.0])[None, :, None, None] * z_lattice[None, None, :, None] * np.pi / 8)
    np.testing.assert_allclose(phased, expected)


def test_gpd_amplitude_decomposition_returns_least_squares_solution() -> None:
    coefficients = np.eye(8)
    expected = np.arange(8.0).reshape(1, 8)
    np.testing.assert_allclose(physics.decompose(expected, coefficients), expected)
    rank_deficient = physics.decompose(np.arange(16.0).reshape(1, 16), np.ones((16, 8)))
    assert rank_deficient.shape == (1, 8)


def test_group_preflight_reorders_real_ids_before_finite_mask(tmp_path, monkeypatch) -> None:
    import json

    from lamet_agent.data import EnsembleData, EnsembleInfo
    from lamet_agent.stages.correlator_analysis import _input

    descriptor = tmp_path / "correlators.json"
    records = [
        {
            "id": "a",
            "correlator_type": "two_point",
            "selectors": {"resample_group": "g", "configuration_ids": ["c2", "c1", "c3"]},
            "source_momentum": [0, 0, 0],
            "sink_momentum": [0, 0, 0],
        },
        {
            "id": "b",
            "correlator_type": "two_point",
            "selectors": {"resample_group": "g", "configuration_ids": ["c1", "c3", "c2"]},
            "source_momentum": [0, 0, 0],
            "sink_momentum": [0, 0, 0],
        },
    ]
    descriptor.write_text(json.dumps({"correlators": records}), encoding="utf-8")
    ensemble = EnsembleInfo(series="s", id="e", a_s=0.1, a_t=0.1, L_s=8, L_t=16, m_pi=0.2)
    arrays = {
        "a": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        "b": np.array([[11.0, 12.0], [13.0, 14.0], [15.0, 16.0]]),
    }

    def load(_path, *, selected_ids):
        key = next(iter(selected_ids))
        item = EnsembleData(ensemble, "raw", list(arrays[key]), ["t"], {"t": [0, 1]}, attrs={}, name=key)
        return {"correlators": {key: item}}

    monkeypatch.setattr(_input, "load_descriptor", load)
    manifest = {
        "stages": {
            "correlator_analysis": {
                "defaults": {
                    "analysis_method": "gpd_decomposition",
                    "fit_scope": ["2pt"],
                    "pt2_windows": [{"tmin": 0, "tmax": 2}],
                },
                "jobs": [
                    {"id": key, "inputs": {"correlators": [{"json": str(descriptor), "id": key}]}} for key in ("a", "b")
                ],
            }
        },
        "metadata": {"bin_size": 1},
    }
    group = _input.prepare_resampling_groups(manifest, tmp_path)["g"]
    assert group["configuration_ids"] == ["c2", "c1", "c3"]
    assert group["excluded_indices"] == []

    legacy_manifest = {
        "stages": {
            "correlator_analysis": {
                "defaults": {
                    "analysis_method": "lsqfit",
                    "fit_scope": ["2pt"],
                    "pt2_windows": [{"tmin": 0, "tmax": 2}],
                },
                "jobs": [manifest["stages"]["correlator_analysis"]["jobs"][0]],
            }
        },
        "metadata": {"bin_size": 1},
    }
    legacy_group = _input.prepare_resampling_groups(legacy_manifest, tmp_path)["g"]
    assert legacy_group["configuration_ids"] == ["c2", "c1", "c3"]


def test_opt_in_gpd_workflow_publishes_physical_z_and_shared_samples(tmp_path, monkeypatch) -> None:
    import json
    from types import SimpleNamespace

    from lamet_agent.data import EnsembleData, EnsembleInfo
    from lamet_agent.stages.correlator_analysis import workflow

    ensemble = EnsembleInfo("s", "e", 0.093, 0.093, 32, 64, 0.5)
    rng = np.random.default_rng(7)
    samples, tsep, z_grid = 20, 10, [0, 2, 4]
    raw_data = {}
    momenta = set()
    for case in range(1, 9):
        x, y, z = (2, 0, 3)
        source = {
            1: (x, y, z),
            2: (-x, y, z),
            3: (y, x, z),
            4: (y, -x, z),
            5: (x, y, -z),
            6: (-x, y, -z),
            7: (y, x, -z),
            8: (y, -x, -z),
        }[case]
        sink = (0, 0, 3 if case <= 4 else -3)
        momenta.update((source, sink))
        for projector, gamma in physics.CHANNELS:
            identifier = f"c{case}_{projector}_{gamma}"
            raw_data[identifier] = EnsembleData(
                ensemble,
                "bootstrap",
                list(rng.normal(size=(samples, tsep + 1, len(z_grid), 8))),
                ["tau", "z", "packed_component"],
                {"tau": list(range(tsep + 1)), "z": z_grid, "packed_component": list(range(8))},
                attrs={
                    "correlator_type": "three_point",
                    "gpd_case": case,
                    "projector": projector,
                    "gamma": gamma,
                    "stout": 5,
                    "source_sink_separation": tsep,
                    "source_momentum": json.dumps(source),
                    "sink_momentum": json.dumps(sink),
                    "resample_group": "g",
                    "resample_id": "group-resample",
                    "replica_frame_id": "group-frame",
                    "resample_lineage": '{"g":"group-resample"}',
                    "configuration_ids": json.dumps([f"c{i}" for i in range(12)]),
                },
                name=identifier,
            )
    for momentum in momenta:
        identifier = "p" + "_".join(map(str, momentum))
        raw_data[identifier] = EnsembleData(
            ensemble,
            "bootstrap",
            list(np.exp(-0.3 * np.arange(16))[None, :] * rng.uniform(0.9, 1.1, (samples, 16))),
            ["t"],
            {"t": list(range(16))},
            attrs={
                "correlator_type": "two_point",
                "source_momentum": json.dumps(momentum),
                "sink_momentum": json.dumps(momentum),
                "resample_group": "g",
                "resample_id": "group-resample",
                "replica_frame_id": "group-frame",
                "resample_lineage": '{"g":"group-resample"}',
                "configuration_ids": json.dumps([f"c{i}" for i in range(12)]),
            },
            name=identifier,
        )
    state = {
        "correlator_tracked_resampling": True,
        "correlator_configuration_ids": [f"c{i}" for i in range(12)],
        "correlator_resample_group": "g",
    }
    context = SimpleNamespace(
        params={
            "analysis_method": "gpd_decomposition",
            "component": "both",
            "tsep": tsep,
            "tau_cut": 2,
            "decompose_gpd": {
                "nucleon_mass_lattice": 0.5,
                "flavors": ["u-d"],
                "i_phase_correction": True,
                "amplitude_phase": True,
                "he_definition": "lorentz_invariant",
            },
        },
        manifest={"metadata": {"resample_mode": "bootstrap", "sample_error_mode": "covariance", "parton": "quark"}},
        state=state,
        artifact_directory=tmp_path,
        stage_id="s",
        job_id="j",
        finished=None,
    )
    context.finish = lambda output, summary: setattr(context, "finished", (output, summary))
    monkeypatch.setattr(workflow, "ensure_correlators", lambda _context: raw_data)
    workflow.run(context, session=None)
    output, summary = context.finished
    assert output.dims == ["gpd", "flavor", "z"]
    assert output.coords["z"] == [0.0, 0.186, 0.372]
    assert output.attrs["coord_unit"] == "fm"
    assert json.loads(output.attrs["units"]) == {
        "values": "dimensionless",
        "gpd": "dimensionless",
        "flavor": "dimensionless",
        "z": "fm",
    }
    assert output.attrs["target_observable"] == "gpd"
    assert output.attrs["sample_error_mode"] == "covariance"
    assert output.attrs["resample_group"] == "g"
    assert summary["result"] == "gpd_h_e"
    assert summary["diagnostics"]["amplitude_rank_min"] == 8
    assert summary["diagnostics"]["plateau_tau_min"] == 2
    assert summary["diagnostics"]["plateau_tau_max"] == 8
    assert "H_u-d_z0_re_mean" in summary["diagnostics"]
    assert "H_u-d_z0_im_sdev" in summary["diagnostics"]
    assert summary["diagnostics"]["phase_check_computed"] is True
    assert summary["diagnostics"]["case_consistency_computed"] is True
    assert (tmp_path / "output.nc").is_file()

    context.params.update({
        "analysis_method": "lsqfit",
        "fitting_form": "NonBreit",
        "fit_scope": ["2pt+3pt_over_2pt"],
        "nstate": {"2pt": [1], "3pt_over_2pt": [1]},
        "prior_width": [1.0],
        "pt2_windows": [{"tmin": 0, "tmax": 8}],
        "pt3_windows": [{"tsep_ls": [tsep], "tau_cut": 2}],
        "svdcut": 1e-12,
        "posterior_prior_error_scale": 10.0,
        "sample_prior_mode": "center_posterior",
        "priors": {},
        "q_min": 0.9,
        "model_average": False,
        "component": "both",
        "pt2_windows_by_state": [],
        "decompose_gpd": {
            "nucleon_mass_lattice": 0.5,
            "flavors": ["u-d"],
            "i_phase_correction": True,
            "amplitude_phase": True,
            "he_definition": "lorentz_invariant",
        },
    })

    import lamet_agent.plotting as plotting

    fit_calls = []
    plot_labels = []
    original_errorline = plotting.errorline

    def capture_errorline(*args, **kwargs):
        plot_labels.append(kwargs.get("label"))
        return original_errorline(*args, **kwargs)

    monkeypatch.setattr(plotting, "errorline", capture_errorline)

    def fake_fit(_context, _source, _sink, _template, values, _z_coords, _tsep, tau_cut, *,
                 pt2_window, n_states, prior_width, fit_samples):
        assert _z_coords == (z_grid if fit_samples else _context.params.get("tune_z_values", z_grid))
        assert values.shape[-1] == len(_z_coords)
        fit_calls.append((fit_samples, n_states, prior_width, pt2_window, tau_cut))
        fitted = np.full((*values.shape[:4], values.shape[-1]), prior_width + pt2_window["tmin"] + tau_cut,
                         dtype=complex)
        score = 0.99 if prior_width == 1.0 and pt2_window["tmin"] == 0 and tau_cut == 2 else 0.1
        result = fitted if fit_samples else None
        return result, [{"min_Q": score, "max_chi2_dof": 1.0, "n_data": 100, "n_params": 8}]

    monkeypatch.setattr(workflow, "fit_projected_gpd", fake_fit)
    workflow.run(context, session=None)
    single_fit, _ = context.finished
    assert context.state["gpd_fit_selection"]["candidate_count"] == 1
    assert [call[0] for call in fit_calls].count(False) == 8
    assert [call[0] for call in fit_calls].count(True) == 8
    assert any(
        isinstance(label, str) and label.startswith("H, u-d, $Q^2=") and "$\\xi=" in label and "$a=" in label
        for label in plot_labels
    )
    assert any(
        isinstance(label, str) and label.startswith("E, u-d, $Q^2=") and "$\\xi=" in label and "$a=" in label
        for label in plot_labels
    )
    single_fit_values = np.asarray(single_fit.values).copy()

    fit_calls.clear()
    context.finished = None
    context.params["tune_z_values"] = [4, 2]
    context.params["nstate"] = {"2pt": [1, 2], "3pt_over_2pt": [1]}
    context.params["prior_width"] = [0.5, 1.0]
    context.params["pt2_windows"] = [{"tmin": 0, "tmax": 8}, {"tmin": 1, "tmax": 8}]
    context.params["pt3_windows"] = [
        {"tsep_ls": [tsep], "tau_cut": 1}, {"tsep_ls": [tsep], "tau_cut": 2},
    ]
    workflow.run(context, session=None)
    multiple_fit, multiple_summary = context.finished
    assert context.state["gpd_fit_selection"]["candidate_count"] == 16
    assert context.state["gpd_fit_selection"]["tune_z_values"] == [4, 2]
    assert [call[0] for call in fit_calls].count(False) == 16 * 8
    replica_calls = [call for call in fit_calls if call[0]]
    assert len(replica_calls) == 8
    assert all(
        (call[1], call[2], call[3], call[4]) == (
            {"2pt": 1, "3pt_over_2pt": 1}, 1.0, {"tmin": 0, "tmax": 8}, 2,
        )
        for call in replica_calls
    )
    assert context.state["gpd_fit_selection"]["parameters"] == {
        "nstate": {"2pt": 1, "3pt_over_2pt": 1},
        "prior_width": 1.0,
        "pt2_window": {"tmin": 0, "tmax": 8},
        "pt3_window": {"tsep_ls": [tsep], "tau_cut": 2},
    }
    np.testing.assert_allclose(multiple_fit.values, single_fit_values)
    assert multiple_summary["decisions"]["tsep"] == tsep


def test_q200_identifiability_and_singular_constant_diagnostic():
    settings = dict(spatial_extent=32, nucleon_mass_lattice=0.5)
    for source, expected in [((0, 0, 3), [True, False]), ((2, 0, 3), [True, True])]:
        matrix = physics.coefficient_matrix(physics.kinematics_gev(source, 3, lattice_spacing_fm=0.093, **settings))
        weights = np.stack(physics.he_coefficients(source, 3, **settings))
        identifiable, _ = physics.identifiable_combinations(matrix, weights)
        np.testing.assert_array_equal(identifiable, expected)
    common = np.random.default_rng(23).normal(0, 0.01, (64, 1))
    constant = np.broadcast_to(common, (64, 7))
    assert physics.constant_quality(common, "bootstrap") == (None, 0, False)
    assert physics.constant_quality(constant, "bootstrap") == (None, 0, False)
    assert physics.constant_quality(constant + np.arange(7) * 0.1, "bootstrap") == (None, 0, True)


def test_gpd_fit_contract_allows_same_tsep_candidates_and_rejects_other_scopes():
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
        "pt2_windows_by_state": [],
    }
    assert check_method_family(SimpleNamespace(params=params)) is None

    multiple_tseps = deepcopy(params)
    multiple_tseps["pt3_windows"][1]["tsep_ls"] = [11]
    assert check_method_family(SimpleNamespace(params=multiple_tseps)).path == "decompose_gpd"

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
