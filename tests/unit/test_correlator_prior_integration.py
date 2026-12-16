"""Verify authored priors survive fitting, conditioning, retries, and publication."""

from types import SimpleNamespace
import json

import gvar as gv
import numpy as np
import pytest

from lamet_agent.agent import ToolContext
from lamet_agent.data import EnsembleData, EnsembleInfo
from lamet_agent.stages.correlator_analysis import physics


def _correlators():
    ensemble = EnsembleInfo("toy", "toy", 0.1, 0.1, 32, 32, 0.2)
    times = np.arange(14)
    tseps = np.asarray([8, 10])
    tau = np.arange(11)
    rng = np.random.default_rng(881)
    c2, c3, qda = [], [], []
    for _ in range(16):
        energy, overlap = 0.3 + rng.normal(0, 0.002), 1.2 + rng.normal(0, 0.01)
        two = overlap**2 / (2 * energy) * (np.exp(-energy * times) + np.exp(-energy * (32 - times)))
        two += rng.normal(0, 1e-4, len(times))
        three = np.zeros((2, 11, 1))
        for i, tsep in enumerate(tseps):
            three[i, : tsep + 1, 0] = two[tsep] * (0.7 / (2 * energy) + rng.normal(0, 0.003, tsep + 1))
        c2.append(two)
        c3.append(three)
        qda.append((two * (0.6 + rng.normal(0, 0.003, len(times))))[:, None])
    attrs = {"source_momentum": "[1,0,0]", "sink_momentum": "[1,0,0]", "resample_id": "shared"}
    return {
        "c2": EnsembleData(
            ensemble, "bootstrap", c2, ["t"], {"t": times.tolist()}, attrs={**attrs, "correlator_type": "two_point"}
        ),
        "c3": EnsembleData(
            ensemble,
            "bootstrap",
            c3,
            ["tsep", "tau", "z"],
            {"tsep": tseps.tolist(), "tau": tau.tolist(), "z": [1]},
            attrs={**attrs, "correlator_type": "three_point"},
        ),
        "qda": EnsembleData(
            ensemble,
            "bootstrap",
            qda,
            ["t", "z"],
            {"t": times.tolist(), "z": [1]},
            attrs={**attrs, "correlator_type": "qda"},
        ),
    }


def _context(tmp_path, params, correlators):
    return ToolContext(
        {"metadata": {"workers": 1, "sample_error_mode": "variance"}},
        tmp_path / "manifest.json",
        "correlator_analysis",
        "prior_test",
        params,
        {},
        {},
        {"correlators": correlators, "correlator_rescale": 100.0},
        tmp_path,
        np.random.default_rng(4),
    )


def _settings(qda=False):
    scope = ["2pt+qda"] if qda else ["2pt+3pt"]
    return {
        "analysis_method": "lsqfit",
        "fit_scope": scope,
        "fitting_form": "Breit",
        "component": "re",
        "nstate": {"2pt": [1], "qda" if qda else "3pt": [1]},
        "pt2_windows": [{"tmin": 2, "tmax": 7}],
        "pt3_windows": [{"tsep_ls": [8, 10], "tau_cut": 2}],
        "prior_width": [2.0],
        "posterior_prior_error_scale": 4.0,
        "chained_prior_error_scale": 1.5,
        "sample_prior_mode": "original",
        "svdcut": 1e-8,
        "q_min": 0.0,
        "model_average": False,
        "priors": {"z0": "1.2(0.2)", "O00_re": "0.7(0.3)"},
    }


@pytest.mark.parametrize("qda", [False, True])
def test_authored_priors_reach_tuning_and_final_application_in_physical_units(tmp_path, monkeypatch, qda):
    from lamet_agent.stages.correlator_analysis import _fit_matrix, _fit_qda, _publish

    records = _correlators()
    records = {key: value for key, value in records.items() if key in (("c2", "qda") if qda else ("c2", "c3"))}
    settings = _settings(qda)
    context = _context(tmp_path, settings, records)
    calls = []
    actual = physics.nonlinear_fit

    def capture(data, fcn, prior, **kwargs):
        calls.append((gv.mean(prior), gv.sdev(prior), kwargs.get("sample_prior_scale")))
        return actual(data, fcn, prior, **kwargs)

    monkeypatch.setattr(physics, "nonlinear_fit", capture)
    (_fit_qda if qda else _fit_matrix).run(context, tune_z_values=[1])
    candidate = context.state["matrix_element_candidates"][0]
    apply = _publish._apply_qda_candidate if qda else _publish._apply_ordinary_candidate
    data, _, diagnostics = apply(context, candidate, settings=settings, correlators=records)
    assert data is not None
    scale = physics._qda_correlator_rescale(records["c2"].values[:, 2:7]) if qda else 100.0
    for means, widths, sample_scale in calls:
        assert means["z0"] == pytest.approx(1.2 * np.sqrt(scale))
        assert widths["z0"] == pytest.approx(0.2 * 2 * np.sqrt(scale))
        matrix_scale = np.sqrt(scale) if qda else 1.0
        assert means["O00_re"] == pytest.approx(0.7 * matrix_scale)
        assert widths["O00_re"] == pytest.approx(0.3 * 2 * matrix_scale)
        assert sample_scale is None
    recorded = diagnostics["fits"][0]["stages"][0]["effective_priors"]
    assert recorded["z0"]["sdev"] == pytest.approx(0.4 * np.sqrt(scale))
    assert diagnostics["sample_prior_mode"] == "original"


@pytest.mark.parametrize("chain_scale", [None, 1.5])
def test_chained_transfer_and_replica_widths_are_independent_of_prior_width(monkeypatch, chain_scale):
    records = {key: value for key, value in _correlators().items() if key != "qda"}
    calls = []
    actual = physics.nonlinear_fit

    def capture(data, fcn, prior, **kwargs):
        result = actual(data, fcn, prior, **kwargs)
        calls.append((prior, kwargs, result))
        return result

    monkeypatch.setattr(physics, "nonlinear_fit", capture)
    physics.fit_matrix_element_samples(
        records,
        fitting_form="Breit",
        fit_scope=["2pt", "3pt_over_2pt"],
        components="real",
        tmin=2,
        tmax=7,
        tsep_values=[8, 10],
        tau_min=2,
        n_states=1,
        prior_width=2.0,
        correlator_rescale=100.0,
        svdcut=1e-8,
        posterior_prior_error_scale=4.0,
        chained_prior_error_scale=chain_scale,
        workers=1,
        sample_error_mode="variance",
        priors={"z0": "1.2(0.2)"},
    )
    assert len(calls) == 2
    assert calls[0][1]["sample_prior_scale"] == 4.0  # never multiplied by prior_width again
    assert calls[1][1]["sample_prior_scale"] is None
    expected_scale = 4.0 if chain_scale is None else chain_scale
    assert gv.sdev(calls[1][0]["z0"]) == pytest.approx(gv.sdev(calls[0][2].p["z0"]) * expected_scale)
    for prior, posterior in zip(
        calls[1][1]["sample_priors"], physics._sample_posteriors_from_result(calls[0][2]), strict=True
    ):
        assert gv.mean(prior["z0"]) == pytest.approx(gv.mean(posterior["z0"]))
        assert gv.sdev(prior["z0"]) == pytest.approx(gv.sdev(posterior["z0"]) * expected_scale)


def test_nonbreit_overlap_conditioning_keeps_physical_matrix_prior():
    prior = physics.matrix_element_prior(
        1,
        form="NonBreit",
        scope=["2pt", "3pt"],
        components=("re",),
        width_scale=2.0,
        priors={
            "z0_i": "0.8(0.2)",
            "z0_f": "0.9(0.1)",
            "O00_re": "0.6(0.3)",
        },
        conditioning={"z0_i": 10.0, "z0_f": 10.0},
    )
    assert gv.mean(prior["z0_i"]) == 8.0
    assert gv.sdev(prior["z0_f"]) == 2.0
    assert gv.mean(prior["O00_re"]) == 0.6
    assert gv.sdev(prior["O00_re"]) == 0.6


def test_matrix_candidate_grid_preserves_paired_nonbreit_windows(tmp_path, monkeypatch):
    from lamet_agent.stages.correlator_analysis import _fit_matrix

    records = _correlators()
    settings = _settings()
    expected = {"initial": {"tmin": 2, "tmax": 7}, "final": {"tmin": 4, "tmax": 9}}
    settings.update(
        fitting_form="NonBreit",
        fit_scope=["2pt+3pt_over_2pt"],
        nstate={"2pt": [1], "3pt_over_2pt": [1]},
        pt2_windows_non_forward=[expected],
        tune_z_values=[1],
    )
    context = _context(tmp_path, settings, records)
    calls = []

    def capture(_correlators, **kwargs):
        calls.append(kwargs["pt2_windows_non_forward"])
        return None, {"Q": 0.8, "chi2_dof": 1.0, "n_data": 30, "n_params": 5, "logGBF": -2.0}

    monkeypatch.setattr(_fit_matrix, "fit_matrix_element_samples", capture)
    _fit_matrix.run(context, tune_z_values=[1])

    assert calls == [expected]
    assert context.state["matrix_element_candidates"][0]["window"]["pt2_by_state"] == expected


def test_gpd_preflight_reorders_values_by_configuration_id_and_rejects_mismatch(tmp_path, monkeypatch):
    import json

    from lamet_agent.data import EnsembleInfo
    from lamet_agent.stages.correlator_analysis import _input

    descriptor = tmp_path / "correlators.json"
    records = [
        {"id": "a", "correlator_type": "two_point",
         "selectors": {"resample_group": "g", "configuration_ids": ["c2", "c1", "c3"]},
         "source_momentum": [0, 0, 0], "sink_momentum": [0, 0, 0]},
        {"id": "b", "correlator_type": "two_point",
         "selectors": {"resample_group": "g", "configuration_ids": ["c1", "c3", "c2"]},
         "source_momentum": [0, 0, 0], "sink_momentum": [0, 0, 0]},
    ]
    descriptor.write_text(json.dumps({"correlators": records}), encoding="utf-8")
    ensemble = EnsembleInfo(series="s", id="e", a_s=0.1, a_t=0.1, L_s=8, L_t=16, m_pi=0.2)
    arrays = {
        "a": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        "b": np.array([[np.nan, 12.0], [13.0, 14.0], [15.0, 16.0]]),
    }

    def load(_path, *, selected_ids):
        selected_records = [record for record in records if record["id"] in selected_ids]
        return {
            "descriptor": {"ensemble": ensemble._asdict(), "configuration_count": 3, "correlators": selected_records},
            "configuration_ids": ["0", "1", "2"],
            "correlators": {
                key: EnsembleData(
                    ensemble, "raw", list(arrays[key]), ["t"], {"t": [0, 1]}, attrs={"resample_group": "g"}, name=key
                )
                for key in selected_ids
            },
        }

    seen = {}

    def capture_finite(data, _params):
        seen[data.name] = np.asarray(data.values).copy()
        return np.all(np.isfinite(data.values), axis=1)

    monkeypatch.setattr(_input, "load_descriptor", load)
    monkeypatch.setattr(_input, "_finite_fit_configurations", capture_finite)
    document = {
        "metadata": {"bin_size": 1},
        "stages": {"correlator_analysis": {"defaults": {
            "analysis_method": "lsqfit", "fit_scope": ["2pt"],
            "pt2_windows": [{"tmin": 0, "tmax": 2}],
            "pt2_windows_non_forward": [{
                "initial": {"tmin": 0, "tmax": 2}, "final": {"tmin": 0, "tmax": 2},
            }],
            "decompose_gpd": {"nucleon_mass_lattice": 0.5},
        }, "jobs": [{
            "id": key, "inputs": {"correlators": [{"json": str(descriptor), "id": key}]}
        } for key in ("a", "b")]}}
    }

    group = _input.prepare_resampling_groups(document, tmp_path)["g"]
    assert group["configuration_ids"] == ["c2", "c3"]
    assert group["excluded_indices"] == [1]
    np.testing.assert_array_equal(seen["a"], arrays["a"])
    np.testing.assert_array_equal(seen["b"], arrays["b"][[2, 0, 1]])
    context = SimpleNamespace(
        params={"decompose_gpd": {"nucleon_mass_lattice": 0.5}},
        state={"stage_shared": {"resampling_groups": {"g": group}}},
        inputs={"correlators": [{"json": descriptor, "id": key} for key in arrays]},
    )
    selected = _input.ensure_raw_correlators(context)
    assert context.state["correlator_configuration_ids"] == ["c2", "c3"]
    np.testing.assert_array_equal(selected["a"].values, arrays["a"][[0, 2]])
    np.testing.assert_array_equal(selected["b"].values, arrays["b"][[2, 1]])

    records[1]["selectors"]["configuration_ids"] = ["c4", "c3", "c2"]
    descriptor.write_text(json.dumps({"correlators": records}), encoding="utf-8")
    with pytest.raises(ValueError, match="inconsistent configuration ordering"):
        _input.prepare_resampling_groups(document, tmp_path)


def test_nonbreit_preflight_filters_common_and_state_specific_windows(tmp_path, monkeypatch):
    import json
    from lamet_agent.stages.correlator_analysis import _input

    sample = _correlators()
    data = {"i": sample["c2"], "f": sample["c2"].copy(), "three": sample["c3"]}
    data["f"].values[0, 2] = np.nan  # in the initial window only
    data["f"].values[1, 7] = np.nan  # in the final window
    data["i"].values[0, 7] = np.nan  # final-state window when this momentum is shared across cases
    data["reverse"] = sample["c3"].copy()
    source, sink = [0, 0, 2], [1, 0, 2]
    records = [
        {"id": key, "correlator_type": value.attrs["correlator_type"],
         "source_momentum": sink if key in ("f", "reverse") else source,
         "sink_momentum": source if key in ("i", "reverse") else sink, "selectors": {"resample_group": "shared"}}
        for key, value in data.items()
    ]
    (tmp_path / "c.json").write_text(json.dumps({"correlators": records}))
    monkeypatch.setattr(_input, "load_descriptor",
                        lambda path, selected_ids: {"correlators": {key: data[key] for key in selected_ids}})
    job = {"id": "test", "fitting_form": "NonBreit", "fit_scope": ["2pt+3pt"], "component": "re",
           "pt2_windows": [{"tmin": 2, "tmax": 5}],
           "pt2_windows_non_forward": [{"initial": {"tmin": 2, "tmax": 5}, "final": {"tmin": 6, "tmax": 9}}],
           "inputs": {"correlators": [{"json": "c.json", "id": key} for key in data]}}
    document = {"metadata": {"bin_size": 1}, "stages": {"correlator_analysis": {"jobs": [job]}}}
    assert _input.prepare_resampling_groups(document, tmp_path)["shared"]["excluded_indices"] == [0, 1]


def test_nonbreit_public_fit_rejects_misaligned_resample_ids():
    from copy import deepcopy

    records = _correlators()
    initial = deepcopy(records["c2"])
    final = deepcopy(records["c2"])
    three = deepcopy(records["c3"])
    initial.array.attrs.update(source_momentum="[1,0,0]", sink_momentum="[1,0,0]")
    final.array.attrs.update(source_momentum="[0,0,1]", sink_momentum="[0,0,1]", resample_id="other-draws")
    three.array.attrs.update(source_momentum="[1,0,0]", sink_momentum="[0,0,1]")

    with pytest.raises(ValueError, match="share one nonempty resample_id"):
        physics.fit_matrix_element_samples(
            {"initial": initial, "final": final, "three": three},
            fitting_form="NonBreit",
            fit_scope=["2pt+3pt_over_2pt"],
            components="both",
            tmin=2,
            tmax=7,
            pt2_windows_non_forward={"initial": {"tmin": 2, "tmax": 7}, "final": {"tmin": 2, "tmax": 7}},
            tsep_values=[8],
            tau_min=2,
            n_states={"2pt": 1, "3pt_over_2pt": 1},
            prior_width=1.0,
            correlator_rescale=100.0,
            svdcut=1e-8,
            posterior_prior_error_scale=4.0,
            sample_error_mode="variance",
            workers=1,
            fit_samples=False,
        )


def test_public_qda_wrapper_routes_authored_priors_and_sample_mode(monkeypatch):
    records = {key: value for key, value in _correlators().items() if key != "c3"}
    settings = _settings(True)
    calls = []
    actual = physics.nonlinear_fit

    def capture(*args, **kwargs):
        calls.append(kwargs["sample_prior_scale"])
        return actual(*args, **kwargs)

    monkeypatch.setattr(physics, "nonlinear_fit", capture)
    _, _, diagnostics = physics.matrix_element_samples(
        records,
        method="qda",
        tmin=2,
        tmax=7,
        tau_min=None,
        lsqfit=settings,
        fit_scope=["2pt+qda"],
        n_states=1,
        prior_width=2.0,
        tune_z=1,
        fit_samples=False,
        sample_error_mode="variance",
    )
    assert calls == [None]
    assert diagnostics["chained_prior_error_scale"] == 1.5
    effective = diagnostics["fits"][0]["stages"][0]["effective_priors"]
    assert effective["O00_re"]["sdev"] / effective["O00_re"]["mean"] == pytest.approx(0.6 / 0.7)


def _spectrum_settings():
    return {
        "analysis_method": "lsqfit",
        "fit_scope": ["2pt"],
        "fitting_form": "Breit",
        "component": "re",
        "nstate": {"2pt": [1]},
        "pt2_windows": [{"tmin": 2, "tmax": 7}],
        "q_min": 0.0,
        "prior_width": [2.0],
        "sample_prior_mode": "center_posterior",
        "posterior_prior_error_scale": 4.0,
        "priors": {"E0": "0.3(0.05)"},
        "model_average": False,
    }


def test_direct_spectrum_overrides_recommended_priors_and_persists_diagnostics(tmp_path, monkeypatch):
    from lamet_agent.stages.correlator_analysis import _fit_spectrum, _publish

    context = _context(tmp_path, _spectrum_settings(), {"c2": _correlators()["c2"]})
    calls = []
    actual = physics.nonlinear_fit

    def capture(*args, **kwargs):
        calls.append(kwargs["sample_prior_scale"])
        return actual(*args, **kwargs)

    monkeypatch.setattr(physics, "nonlinear_fit", capture)
    _fit_spectrum.run(
        context,
        tmin=2,
        tmax=7,
        n_states=1,
        prior_width=2.0,
        prior_means={"E0": 0.8, "z0": 1.2},
        prior_widths={"E0": 0.4, "z0": 0.2},
    )
    assert calls == [4.0]
    candidate = context.state["spectrum_candidates"][0]
    candidate["plot_artifact"] = "already-plotted.pdf"
    monkeypatch.setattr(ToolContext, "finish", lambda *args: None)
    _publish.run(context, candidate_id=candidate["id"])
    recorded = json.loads((tmp_path / "diagnostics/candidates.json").read_text())["candidates"][0]
    assert recorded["effective_priors"]["E0"] == {"mean": 0.3, "sdev": 0.1}
    assert recorded["effective_priors"]["z0"] == {"mean": 1.2, "sdev": 0.4}
    assert recorded["fit_priors"]["log(E0)"]["sdev"] == pytest.approx(1 / 3)
    assert recorded["sample_prior_mode"] == "center_posterior"
    assert recorded["nstate"] == {"2pt": 1}
    assert recorded["inactive_prior_overrides"] == []


def test_complete_spectrum_priors_bypass_model_for_full_authored_grid(tmp_path):
    from lamet_agent.stages.correlator_analysis.ask import initial

    params = _spectrum_settings()
    params.update(
        nstate={"2pt": [1, 2]}, prior_width=[1.0, 2.0], pt2_windows=[{"tmin": 2, "tmax": 7}, {"tmin": 3, "tmax": 8}]
    )
    params["priors"].update(z0="1.2(0.2)", E1="0.7(0.1)", z1="0.4(0.2)")
    params["priors"]["unused"] = "5.0(2.0)"
    context = _context(tmp_path, params, {})
    suggestion = initial(context, object())  # has no model methods: any model call fails
    assert len(suggestion["candidates"]) == 8
    assert {(item["tmin"], item["n_states"], item["prior_width"]) for item in suggestion["candidates"]} == {
        (time, count, width) for time in (2, 3) for count in (1, 2) for width in (1.0, 2.0)
    }
    assert context.state["fit_parameter_provenance"][0]["source"] == "manifest"


def test_authored_nonforward_window_and_tune_values_bypass_model():
    from types import SimpleNamespace

    from lamet_agent.stages.correlator_analysis.ask import initial

    pair = {"initial": {"tmin": 3, "tmax": 10}, "final": {"tmin": 3, "tmax": 10}}
    context = SimpleNamespace(
        params={
            "fit_scope": ["2pt+3pt_over_2pt"],
            "pt2_windows": None,
            "pt2_windows_non_forward": [pair],
            "pt3_windows": [{"tsep_ls": [10], "tau_cut": 3}],
            "tune_z_values": [2, 4, 8],
        },
        state={},
    )

    assert initial(context, object()) == {
        "pt2_windows": [],
        "pt3_windows": [{"tsep_ls": [10], "tau_cut": 3}],
        "tune_z_values": [2, 4, 8],
    }
    assert context.state["fit_parameter_provenance"][0]["source"] == "manifest"


def test_spectrum_recommendations_and_retries_scan_authored_widths(tmp_path, monkeypatch):
    from lamet_agent.stages.correlator_analysis import workflow

    settings = _spectrum_settings()
    settings.update(prior_width=[1.0, 2.0], q_min=0.05)
    context = _context(tmp_path, settings, {})
    session = SimpleNamespace(recommendation_calls=0, max_recommendation_calls=2)
    calls = []

    def recommend(context, session, *_args):
        session.recommendation_calls += 1
        return {
            "tmin": 1 + session.recommendation_calls,
            "tmax": 7,
            "n_states": 1,
            "prior_means": {"E0": 0.9, "z0": 1.2},
            "prior_widths": {"E0": 0.2, "z0": 0.3},
        }

    def fit(context, **kwargs):
        calls.append((kwargs["tmin"], kwargs["prior_width"], context.params["priors"]["E0"]))
        candidate = {
            "id": f"spectrum_{len(calls):03d}",
            "window": {"tmin": kwargs["tmin"], "tmax": 7},
            "Q": 0.01 if len(calls) <= 2 else 0.9,
            "chi2_dof": 1.0,
        }
        context.state.setdefault("spectrum_candidates", []).append(candidate)
        return {"metrics": candidate}

    monkeypatch.setattr(workflow, "inspect", lambda _: None)
    monkeypatch.setattr(workflow, "initial", recommend)
    monkeypatch.setattr(workflow, "revise", recommend)
    monkeypatch.setattr(workflow, "fit_spectrum", fit)
    monkeypatch.setattr(workflow, "publish", lambda *args, **kwargs: None)
    workflow.run(context, session)
    assert [(time, width) for time, width, _ in calls] == [(2, 1.0), (2, 2.0), (3, 1.0), (3, 2.0)]
    assert all(prior == "0.3(0.05)" for _, _, prior in calls)


@pytest.mark.parametrize(
    "override",
    [
        {"E0": {"mean": 0.3, "sdev": float("nan")}},
        {"E0": "0.3(0)"},
    ],
)
def test_direct_spectrum_rejects_invalid_width(override):
    source = _correlators()["c2"]
    with pytest.raises(ValueError):
        physics.fit_spectrum_samples(
            source.values[:, 2:7],
            np.arange(2, 7),
            1,
            extent=32,
            resample="bootstrap",
            prior_means={"E0": 0.3, "z0": 1.2},
            prior_widths={"E0": 0.1, "z0": 0.2},
            priors=override,
        )


def test_log_conditioning_preserves_default_prior_and_transforms_authored_mean():
    kwargs = dict(n_states=1, form="Breit", scope=["2pt"], components=("re",), width_scale=1.0)
    baseline = physics.matrix_element_prior(**kwargs)
    conditioned = physics.matrix_element_prior(**kwargs, conditioning={"log(E0)": 2.0})
    assert gv.mean(conditioned["log(E0)"]) == pytest.approx(gv.mean(baseline["log(E0)"]))
    assert gv.sdev(conditioned["log(E0)"]) == pytest.approx(gv.sdev(baseline["log(E0)"]))
    authored = physics.matrix_element_prior(
        **kwargs, conditioning={"log(E0)": 2.0}, priors={"log(E0)": "-1.0(0.2)"}
    )
    assert gv.mean(authored["log(E0)"]) == pytest.approx(-1.0 + np.log(2.0))
    assert gv.sdev(authored["log(E0)"]) == pytest.approx(0.2)


def test_public_qda_ignores_extra_priors_and_preserves_defaults():
    records = {key: value for key, value in _correlators().items() if key != "c3"}
    settings = _settings(True)
    settings["priors"] = {}
    kwargs = dict(
        method="qda", tmin=2, tmax=7, tau_min=None, lsqfit=settings,
        fit_scope=["2pt+qda"], n_states=1, tune_z=1, fit_samples=False, sample_error_mode="variance",
    )
    _, _, baseline = physics.matrix_element_samples(records, **kwargs)
    settings["priors"] = {
        "zprime0": "1.2(0.1)",
        "O01_re": "0.2(0.1)",
    }
    _, _, actual = physics.matrix_element_samples(records, **kwargs)
    stage = actual["fits"][0]["stages"][0]
    assert stage["inactive_prior_overrides"] == ["O01_re", "zprime0"]
    assert stage["effective_priors"] == baseline["fits"][0]["stages"][0]["effective_priors"]
    assert actual["Q"] == baseline["Q"]


def test_direct_python_spectrum_api_preserves_original_prior_default(monkeypatch):
    source = _correlators()["c2"]
    calls = []
    actual = physics.nonlinear_fit

    def capture(*args, **kwargs):
        calls.append(kwargs["sample_prior_scale"])
        return actual(*args, **kwargs)

    monkeypatch.setattr(physics, "nonlinear_fit", capture)
    _, diagnostics = physics.fit_spectrum_samples(
        source.values[:, 2:7],
        np.arange(2, 7),
        1,
        extent=32,
        resample="bootstrap",
        prior_means={"E0": 0.3, "z0": 1.2},
        prior_widths={"E0": 0.1, "z0": 0.2},
    )
    assert calls == [None]
    assert diagnostics["sample_prior_mode"] == "original"


def test_direct_spectrum_extra_parameters_leave_samples_and_default_priors_unchanged():
    source = _correlators()["c2"]
    kwargs = dict(extent=32, resample="bootstrap", prior_means={"E0": 0.3, "z0": 1.2},
                  prior_widths={"E0": 0.1, "z0": 0.2})
    baseline, base_fit = physics.fit_spectrum_samples(source.values[:, 2:7], np.arange(2, 7), 1, **kwargs)
    values, fit = physics.fit_spectrum_samples(
        source.values[:, 2:7], np.arange(2, 7), 1,
        priors={"E1": "0.7(0.1)", "unused": "9(1)"}, **kwargs,
    )
    np.testing.assert_array_equal(values, baseline)
    assert fit["effective_priors"] == base_fit["effective_priors"]
    assert fit["inactive_prior_overrides"] == ["E1", "unused"]
