from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lamet_agent.data import EnsembleData, EnsembleInfo
from lamet_agent.stages._reporting import StageReportRecord

_TEST_ENSEMBLE = EnsembleInfo("test", "a06", 0.06, 0.06, 64, 128, 0.13)


def test_correlator_report_labels_render_joint_and_chained_scopes() -> None:
    from lamet_agent.stages.correlator_analysis.reporting import _method_name

    assert _method_name("lsqfit", ["wf_over_2pt"]) == "qDA nonlocal/local ratio fit"
    assert _method_name("lsqfit", ["2pt+qda"]) == "2pt spectrum + raw qDA correlator fit"
    assert _method_name("lsqfit", ["2pt", "qda"]) == "2pt spectrum → raw qDA correlator fit"


def test_kinematic_plot_label_uses_explicit_observable_and_omits_x_axis_coordinate() -> None:
    from lamet_agent.stages._reporting import kinematic_series_label

    gpd_label = kinematic_series_label(
        {"target_observable": "gpd", "xi": 0.2, "t_gev2": -0.4}, spacing_fm=0.09
    )
    assert "$Q^2=0.40" in gpd_label and r"\xi=0.20" in gpd_label
    assert "Q^2" not in kinematic_series_label(
        {"target_observable": "gpd", "xi": 0.2, "t_gev2": -0.4}, spacing_fm=0.09, coordinate="Q2"
    )
    zero_momentum_reference = kinematic_series_label(
        {
            "target_observable": "gpd", "momentum_gev": 0.0, "t_gev2": 0.0, "xi": None,
        },
        spacing_fm=0.09,
    )
    assert "$P_z=0$ reference" in zero_momentum_reference and r"\xi$ undefined" in zero_momentum_reference
    non_gpd_label = kinematic_series_label(
        {"target_observable": "form_factor", "fitting_form": "NonBreit", "momentum_gev": 1.2},
        spacing_fm=0.09,
    )
    assert "$P=1.20" in non_gpd_label and "Q^2" not in non_gpd_label


def _data(*, attrs=None, values=None) -> EnsembleData:
    values = values or [[0.8, 1.0], [0.9, 1.1]]
    return EnsembleData(_TEST_ENSEMBLE, "bootstrap", values, ["x"], {"x": [-0.2, 0.2]}, attrs=attrs or {})


def _correlator_lsqfit_params() -> dict:
    return {
        "analysis_method": "lsqfit",
        "component": "re",
        "fit_scope": ["2pt+3pt"],
        "nstate": {"2pt": [2], "3pt": [2]},
        "fitting_form": "Breit",
        "pt2_windows": [{"tmin": 3, "tmax": 8}],
        "pt3_windows": [{"tsep_ls": [8], "tau_cut": 2}],
        "svdcut": 1e-6,
        "q_min": 0.05,
    }


def _correlator_dispersion_record(stage: Path, job_id: str, ensemble, momentum, energy_samples) -> StageReportRecord:
    output = EnsembleData(
        ensemble,
        "bootstrap",
        [[0.8, 0.7], [0.82, 0.72], [0.79, 0.69], [0.81, 0.71]],
        ["z"],
        {"z": [0, 1]},
        attrs={
            "momentum_gev": momentum,
            "sample_error_mode": "covariance",
            "resample_id": "shared",
        },
    )
    summary = {
        "result": "bare_matrix_element",
        "decisions": {"candidate_id": "matrix_001", "method": "lsqfit"},
        "diagnostics": {
            "Q": 0.8,
            "chi2_dof": 0.9,
            "candidates": [],
            "sample_fit_quality": {
                "Q": [0.9, 0.4, 0.01],
                "chi2_dof": [0.5, 1.0, 2.0],
                "n_successful": 3,
                "n_failed": 0,
            },
            "dispersion_energy": {"z": 0.0, "energy_unit": "lattice", "E0_samples": energy_samples},
        },
        "artifacts": ["output.nc"],
    }
    return _record(stage, job_id, params=_correlator_lsqfit_params(), output=output, summary=summary)


def _record(stage: Path, job_id: str, *, params, output, summary, inputs=None) -> StageReportRecord:
    directory = stage / job_id
    directory.mkdir(parents=True)
    for artifact in summary["artifacts"]:
        path = directory / artifact
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return StageReportRecord(job_id, params, inputs or {}, output, summary, directory)


def test_stage_report_hook_receives_all_completed_jobs(tmp_path: Path) -> None:
    from lamet_agent.agent import _write_stage_report

    stage_root = tmp_path / "stages"
    stage_source = stage_root / "toy" / "reporting.py"
    stage_source.parent.mkdir(parents=True)
    stage_source.write_text(
        "from pathlib import Path\n"
        "def write_stage_report(*, records, artifact_directory):\n"
        "    if len(records) != 2:\n"
        "        raise ValueError('report hook ran before every job completed')\n"
        "    path = artifact_directory / 'report.md'\n"
        "    path.write_text(','.join(record.job_id for record in records), encoding='utf-8')\n"
        "    return path\n",
        encoding="utf-8",
    )
    artifact_directory = tmp_path / "runs" / "01_toy"
    output = _data()
    summary = {"result": "toy", "artifacts": []}
    records = [
        _record(artifact_directory, "one", params={}, output=output, summary=summary),
        _record(artifact_directory, "two", params={}, output=output, summary=summary),
    ]

    path = _write_stage_report("toy", records, stage_root=stage_root)

    assert path is not None
    assert path.read_text(encoding="utf-8") == "one,two"


def test_correlator_stage_report_contains_method_candidates_and_artifacts(tmp_path: Path) -> None:
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    stage = tmp_path / "01_correlator_analysis"
    output = EnsembleData(
        _TEST_ENSEMBLE,
        "bootstrap",
        [[0.8, 1.0], [0.9, 1.1]],
        ["z"],
        {"z": [0, 1]},
        attrs={"momentum_gev": 2.0},
    )
    params = {
        "analysis_method": "lsqfit",
        "component": "re",
        "fit_scope": ["2pt+3pt"],
        "nstate": {"2pt": [2], "3pt": [2]},
        "fitting_form": "Breit",
        "pt2_windows": [{"tmin": 3, "tmax": 8}],
        "pt3_windows": [{"tsep_ls": [8], "tau_cut": 2}],
        "svdcut": 1e-6,
        "q_min": 0.05,
    }
    summary = {
        "result": "bare_matrix_element",
        "decisions": {"candidate_id": "matrix_001", "method": "lsqfit"},
        "diagnostics": {
            "Q": 0.8,
            "chi2_dof": 0.9,
            "candidates": [
                {
                    "candidate_id": "matrix_001",
                    "method": "lsqfit",
                    "fit_scope": ["2pt+3pt"],
                    "window": {"tmin": 3, "tmax": 8},
                    "tsep_values": [8],
                    "nstate": 2,
                    "Q": 0.8,
                    "chi2_dof": 0.9,
                    "quality_passed": True,
                    "numerical_failure": False,
                }
            ],
        },
        "artifacts": ["output.nc"],
    }
    path = write_stage_report(
        records=(_record(stage, "ca", params=params, output=output, summary=summary),), artifact_directory=stage
    )
    text = path.read_text(encoding="utf-8")
    assert "Correlator Analysis Stage Report" in text
    assert "matrix_001" not in text
    assert "| result |" not in text
    assert "2pt spectrum + raw 3pt correlator fit" in text
    assert "2pt window [3, 8)" in text
    assert "Selection Policy" in text
    assert "`model_average=true`" in text
    assert "| selected | averaged | weight |" in text
    assert "Per-tuning-z Fit Summary" in text
    assert "Analysis Settings" not in text
    assert "Runtime-resolved Defaults and Scale Inspection" not in text
    assert "Artifacts\n\n| job | artifact |" not in text
    assert "[output.nc](ca/output.nc)" in text


def test_correlator_gpd_report_uses_physical_z_coordinate(tmp_path: Path) -> None:
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    stage = tmp_path / "01_correlator_analysis"
    output = EnsembleData(
        _TEST_ENSEMBLE,
        "bootstrap",
        list(np.ones((2, 2, 2, 3), dtype=complex)),
        ["gpd", "flavor", "z"],
        {"gpd": ["H", "E"], "flavor": ["u-d", "u+d"], "z": [0.0, 0.1, 0.2]},
        attrs={
            "target_observable": "gpd",
            "sample_error_mode": "covariance",
            "xi": 0.0,
            "t_gev2": 0.0,
            "he_definition": "lorentz_invariant",
            "nucleon_mass_lattice": 0.5,
            "i_phase_correction": 1,
            "amplitude_phase": 0,
            "method": "lsqfit",
            "fitting_form": "NonBreit",
            "gpd_fit_candidate": "candidate-0",
        },
    )
    record = _record(
        stage,
        "gpd_raw",
        params={
            "analysis_method": "lsqfit",
            "fit_scope": ["2pt+3pt_over_2pt"],
            "decompose_gpd": {
                "nucleon_mass_lattice": 0.5,
                "flavors": ["u-d", "u+d"],
                "i_phase_correction": True,
                "amplitude_phase": False,
                "he_definition": "lorentz_invariant",
            },
        },
        output=output,
        summary={
            "result": "gpd_h_e",
            "decisions": {"method": "lsqfit", "candidate_id": "candidate-0"},
            "diagnostics": {},
            "artifacts": ["output.nc"],
        },
    )

    text = write_stage_report(records=(record,), artifact_directory=stage).read_text(encoding="utf-8")

    assert "3 points from $z=0$ to $z=0.2$" in text
    overview_svg = (stage / "plots" / "correlator_overview_real.svg").read_text(encoding="utf-8")
    assert "Re bare matrix element" in overview_svg
    assert "$H$" in overview_svg and "$E$" in overview_svg


@pytest.mark.parametrize("mode", ["original", "center_posterior"])
def test_correlator_report_distinguishes_authored_replica_and_chain_priors(tmp_path: Path, mode: str) -> None:
    from lamet_agent.stages.correlator_analysis.reporting import _prior_control_lines

    record = _record(
        tmp_path,
        "ca",
        output=_data(),
        summary={"artifacts": []},
        params={
            "fit_scope": ["2pt", "3pt_over_2pt"],
            "prior_width": [0.5, 1.0],
            "sample_prior_mode": mode,
            "posterior_prior_error_scale": 7.0,
            "chained_prior_error_scale": 1.0,
            "priors": {"log(E0)": "-0.9(0.3)"},
        },
    )
    text = "\n".join(_prior_control_lines(record))
    assert "| `log(E0)` | -0.9 | 0.3 |" in text
    assert "Chained posterior width factor: 1" in text
    assert "before width scaling and numerical conditioning" in text
    if mode == "original":
        assert "posterior replica widening is inactive" in text
        assert "Center-posterior replica width factor" not in text
    else:
        assert "Center-posterior replica width factor: 7" in text
    record.params.pop("chained_prior_error_scale")
    assert "Chained posterior width factor: 7" in "\n".join(_prior_control_lines(record))


def test_lanczos_report_uses_configuration_language_and_readable_provenance(tmp_path: Path) -> None:
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    stage = tmp_path / "01_correlator_analysis"
    output = EnsembleData(
        _TEST_ENSEMBLE,
        "jackknife",
        [[0.8 + 0.1j, 0.7 + 0.2j], [0.82 + 0.1j, 0.72 + 0.2j]],
        ["z"],
        {"z": [0, 1]},
        attrs={"momentum_gev": 0.0, "coord_unit": "lattice", "sample_error_mode": "covariance"},
    )
    summary = {
        "result": "bare_matrix_element",
        "decisions": {"method": "lanczos", "scope": "3pt_matrix"},
        "diagnostics": {
            "outer_samples": 109,
            "states": 2,
            "inspection": {
                "iterations": 2,
                "lanczos_t0": 4,
                "lanczos_time_step": 2,
                "point_usage": {"used_per_z": 4, "discarded_per_z": 29},
                "sampling_plan": {
                    "selected_tseps": [8, 10, 12],
                    "used_point_count": 4,
                    "total_point_count": 33,
                    "discarded_point_count": 29,
                },
            },
        },
        "artifacts": ["output.nc", "plots/result.pdf", "plots/result.svg", "diagnostics/lanczos.json"],
    }
    params = {
        "analysis_method": "lanczos",
        "component": "both",
        "nstate": [2],
        "scope": "3pt_matrix",
        "inner_samples": 200,
        "precision": 100,
    }
    record = _record(stage, "ca_p0", params=params, output=output, summary=summary)
    text = write_stage_report(records=(record,), artifact_directory=stage).read_text(encoding="utf-8")

    assert "| job | fit method | configuration | samples |" in text
    assert "Selected Configuration" in text
    assert "Fit/window" not in text
    assert "window not recorded" not in text
    assert "Source/sink separations: $t_{\\mathrm{sep}} = 8, 10, 12$" in text
    assert "Point usage: 4 of 33 available three-point (t_sep, tau) points per z retained; 29 omitted" in text
    assert "center Q" not in text
    assert "complete Krylov square" in text
    assert "T**2" not in text
    assert "Lanczos production uses nested resampling" in text
    assert "EnsembleInfo(" not in text


def test_correlator_report_renders_only_the_authored_kinematic_formula(tmp_path: Path) -> None:
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    def make_record(stage: Path, form: str) -> StageReportRecord:
        params = {
            **_correlator_lsqfit_params(),
            "fitting_form": form,
            "fit_scope": ["2pt+3pt_over_2pt"],
        }
        summary = {
            "result": "bare_matrix_element",
            "decisions": {"method": "lsqfit"},
            "diagnostics": {},
            "artifacts": ["output.nc"],
        }
        return _record(stage, form, params=params, output=_data(), summary=summary)

    breit_stage = tmp_path / "breit"
    breit = write_stage_report(records=(make_record(breit_stage, "Breit"),), artifact_directory=breit_stage).read_text(
        encoding="utf-8"
    )
    assert "The published Breit matrix element" in breit
    assert "R_{\\rm NB}" not in breit

    nonbreit_stage = tmp_path / "nonbreit"
    nonbreit = write_stage_report(
        records=(make_record(nonbreit_stage, "NonBreit"),), artifact_directory=nonbreit_stage
    ).read_text(encoding="utf-8")
    assert "R_{\\rm NB}" in nonbreit
    assert r"\frac{O_{00}(z)}{2\sqrt{E_{0,i}E_{0,f}}}" in nonbreit
    assert "E_{0,i}+E_{0,f}" not in nonbreit
    assert "The published Breit matrix element" not in nonbreit


def test_correlator_report_includes_per_z_sample_quality_statistics(tmp_path: Path) -> None:
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    output = _data()
    summary = {
        "result": "bare_matrix_element",
        "decisions": {"candidate_id": "matrix_001", "method": "lsqfit"},
        "diagnostics": {
            "Q": 0.8,
            "chi2_dof": 0.9,
            "candidates": [
                {
                    "candidate_id": "matrix_001",
                    "method": "lsqfit",
                    "fit_scope": ["2pt+3pt"],
                    "window": {"tmin": 3, "tmax": 8, "tau_min": 2},
                    "tsep_values": [8, 10],
                    "nstate": 2,
                }
            ],
            "selected_application_fit": {
                "fits": [
                    {"z": 0, "Q": 0.8, "chi2_dof": 0.9, "E0": 0.4, "E0_sdev": 0.01},
                ]
            },
            "sample_fit_quality": {
                "chi2_dof": [0.8, 1.0],
                "Q": [0.8, 0.01],
                "by_z": {
                    "0": {
                        "successful_samples": 100,
                        "attempted_samples": 100,
                        "numerical_failures": 0,
                        "q_below_threshold": 5,
                        "q_threshold": 0.05,
                        "median_chi2_dof": 0.9,
                    }
                },
            },
        },
        "artifacts": ["output.nc"],
    }
    stage = tmp_path / "01_correlator_analysis"
    text = write_stage_report(
        records=(_record(stage, "ca", params=_correlator_lsqfit_params(), output=output, summary=summary),),
        artifact_directory=stage,
    ).read_text(encoding="utf-8")
    assert "median sample chi2/dof" in text
    assert "5/100" in text
    assert "Q values below 0.05 are retained" in text
    assert "2pt window [3, 8); t_sep=8, 10; tau cut=2" in text


def test_correlator_report_limits_job_figures_to_first_middle_and_last_z(tmp_path: Path) -> None:
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    artifacts = ["output.nc"]
    for z_value in (1, 2, 3, 4):
        artifacts.append(f"fit_logs/plots/ca_joint_3pt_over_2pt_z{z_value}_sample0_pt3_ratio_re.pdf")
    summary = {
        "result": "bare_matrix_element",
        "decisions": {"method": "lsqfit"},
        "diagnostics": {},
        "artifacts": artifacts,
    }
    stage = tmp_path / "01_correlator_analysis"
    record = _record(stage, "ca", params=_correlator_lsqfit_params(), output=_data(), summary=summary)
    text = write_stage_report(records=(record,), artifact_directory=stage).read_text(encoding="utf-8")
    assert "_z1_sample0" in text
    assert "_z3_sample0" in text
    assert "_z4_sample0" in text
    assert "_z2_sample0" not in text
    assert "Representative full-z fit plots are shown for z = 1, 3, 4." in text


def test_correlator_fit_artifacts_write_logs_and_pdf_only(tmp_path: Path) -> None:
    from lamet_agent.stages.correlator_analysis._diagnostics import write_fit_artifacts

    def plot_payload(z_value: int) -> dict[str, object]:
        plots = []
        for component in ("re", "im"):
            plots.append(
                {
                    "kind": "pt3_ratio",
                    "component": component,
                    "series": [
                        {
                            "label": r"$t_{\mathrm{sep}}=8$",
                            "x": [2.0, 3.0],
                            "y": [0.8, 0.82],
                            "yerr": [0.03, 0.03],
                            "fit_x": [1.5, 3.5],
                            "fit_mean": [0.81, 0.81],
                            "fit_sdev": [0.02, 0.02],
                        }
                    ],
                    "plateau_mean": 0.81,
                    "plateau_sdev": 0.02,
                }
            )
        return {"z": z_value, "plots": plots}

    fits = []
    for z_value in (0, 1):
        fits.append(
            {
                "z": z_value,
                "Q": 0.8,
                "chi2": 4.0,
                "dof": 8.0,
                "chi2_dof": 0.5,
                "logGBF": 10.0,
                "n_failed_samples": 0,
                "sample_diagnostics": [
                    {"sample": 0, "Q": 0.8, "chi2": 4.0, "dof": 8.0, "chi2_dof": 0.5, "logGBF": 10.0}
                ],
                "sample0_plot": plot_payload(z_value),
                "E0_samples": [0.2, 0.21],
            }
        )
    selected = {
        "id": "matrix_001",
        "method": "lsqfit",
        "fit_scope": ["2pt+3pt"],
        "window": {"tmin": 3, "tmax": 8, "tau_min": 2},
        "nstate": 1,
        "prior_width": 1.0,
    }
    result = write_fit_artifacts(
        job_id="ca_p0",
        selected=selected,
        candidates=[selected],
        preflight_fit={"fits": fits},
        application_fit={"fits": fits, "sample_failures": []},
        application_rejections=[],
        artifact_directory=tmp_path,
        component="re",
        q_min=0.05,
    )
    assert len(result.artifacts) == 4
    assert len(list((tmp_path / "fit_logs" / "plots").glob("*.pdf"))) == 2
    assert not list((tmp_path / "fit_logs" / "plots").glob("*.svg"))
    assert "Good sample=0" in (tmp_path / "fit_logs" / "ca_p0_2pt_plus_3pt_samples.log").read_text()
    assert result.sample_fit_quality["Q"] == [0.8, 0.8]
    assert result.sample_fit_quality["by_z"]["0"] == {
        "successful_samples": 1,
        "attempted_samples": 1,
        "numerical_failures": 0,
        "q_below_threshold": 0,
        "q_threshold": 0.05,
        "median_chi2_dof": 0.5,
    }
    assert result.dispersion_energy["z"] == 0.0
    assert "sample_diagnostics" not in result.application_fit["fits"][0]
    assert "sample0_plot" not in result.application_fit["fits"][0]


def test_correlator_sample0_plot_restores_legacy_physical_labels(monkeypatch, tmp_path: Path) -> None:
    import lamet_agent.stages.correlator_analysis._diagnostics as diagnostics

    configured = {}
    line_labels = []
    band_labels = []
    monkeypatch.setattr(diagnostics, "start_plot", lambda: None)
    monkeypatch.setattr(diagnostics, "errorline", lambda *args, **kwargs: line_labels.append(kwargs.get("label")))
    monkeypatch.setattr(diagnostics, "errorband", lambda *args, **kwargs: band_labels.append(kwargs.get("label")))
    monkeypatch.setattr(diagnostics, "configure_plot", lambda **kwargs: configured.update(kwargs))
    monkeypatch.setattr(diagnostics, "save_figure", lambda *args: None)
    payload = {
        "kind": "pt3_ratio",
        "component": "re",
        "z": 0.0,
        "series": [
            {
                "label": r"$t_{\mathrm{sep}}=8\,a$",
                "x": [-2.0, -1.0, 0.0, 1.0, 2.0],
                "y": [0.80, 0.81, 0.82, 0.81, 0.80],
                "yerr": [0.02] * 5,
                "fit_x": [-2.5, 2.5],
                "fit_mean": [0.81, 0.81],
                "fit_sdev": [0.01, 0.01],
            }
        ],
        "plateau_mean": 0.81,
        "plateau_sdev": 0.01,
    }

    diagnostics._write_sample0_plot(
        tmp_path / "sample0.pdf",
        payload,
        job_id="ca_p0",
        kinematic_label=r"$Q^2=0.23\,\mathrm{GeV}^2$, $\xi=0.00$, $a=0.04\,\mathrm{fm}$",
    )

    assert configured["xlabel"] == diagnostics.TAU_CENTER_LABEL
    assert configured["ylabel"] == diagnostics.RATIO_REAL_LABEL
    assert configured["legend_below"] is True
    assert "$Q^2=0.23" in configured["title"]
    assert all("Q^2" not in label for label in [*line_labels, *band_labels] if label)
    assert line_labels == [r"$t_{\mathrm{sep}}=8\,a$"]
    low, high = configured["ylim"]
    data_min = 0.80 - 0.02
    data_max = 0.82 + 0.02
    assert low < data_min < data_max < high
    assert (data_max - data_min) / (high - low) > 0.45
    assert (high - data_max) > (data_min - low)
    assert diagnostics._sample0_plot_labels("fh", "im") == (
        diagnostics.TSEP_LABEL,
        diagnostics.FH_IMAG_LABEL,
    )
    assert diagnostics._sample0_plot_labels("qda_ratio", "re") == (
        diagnostics.QDA_TIME_LABEL,
        diagnostics.QDA_RATIO_REAL_LABEL,
    )


def test_correlator_sample0_plot_draws_bands_only_on_fit_region(monkeypatch, tmp_path: Path) -> None:
    import lamet_agent.stages.correlator_analysis._diagnostics as diagnostics

    bands = []
    monkeypatch.setattr(diagnostics, "start_plot", lambda: None)
    monkeypatch.setattr(diagnostics, "errorline", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        diagnostics, "errorband", lambda x, values, **kwargs: bands.append((list(x), kwargs.get("label")))
    )
    monkeypatch.setattr(diagnostics, "configure_plot", lambda **kwargs: None)
    monkeypatch.setattr(diagnostics, "save_figure", lambda *args: None)
    payload = {
        "kind": "qda_ratio",
        "component": "im",
        "z": 5.0,
        "series": [
            {
                "label": "qDA ratio",
                "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                "y": [0.1] * 8,
                "yerr": [0.02] * 8,
                "fit_x": [3.5, 6.5],
                "fit_mean": [0.81, 0.81],
                "fit_sdev": [0.01, 0.01],
            }
        ],
        "plateau_mean": 0.81,
        "plateau_sdev": 0.01,
    }

    diagnostics._write_sample0_plot(tmp_path / "sample0.pdf", payload, job_id="ca_a06m130_pz6")

    assert bands == [([3.5, 6.5], None), ([3.5, 6.5], "Sample-0 fit matrix element")]


def test_correlator_stage_report_writes_quality_and_physical_dispersion_plots(tmp_path: Path) -> None:
    from lamet_agent.plotting import COLOR_CYCLE
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    stage = tmp_path / "01_correlator_analysis"
    ensemble = EnsembleInfo("HISQ", "HISQa060_X", 0.06, 0.06, 48, 64, 0.3)
    records = [
        _correlator_dispersion_record(stage, "ca_p0", ensemble, 0.0, [0.090, 0.092, 0.089, 0.091]),
        _correlator_dispersion_record(stage, "ca_p5", ensemble, 2.15, [0.690, 0.700, 0.680, 0.695]),
    ]
    report = write_stage_report(records=tuple(records), artifact_directory=stage)
    text = report.read_text(encoding="utf-8")
    assert "## Sample Fit Quality" in text
    assert "sample_fit_quality_Q" not in text
    for stem in ("sample_fit_quality_chi2", "dispersion_relation"):
        assert (stage / "plots" / f"{stem}.pdf").is_file()
        assert (stage / "plots" / f"{stem}.svg").is_file()
    chi2_svg = (stage / "plots" / "sample_fit_quality_chi2.svg").read_text(encoding="utf-8")
    assert r"$\chi^2/\mathrm{d.o.f.}$" in chi2_svg
    assert "Per-sample fit" not in chi2_svg
    assert COLOR_CYCLE[3].lower() in chi2_svg.lower()
    assert "fill" in chi2_svg.lower()
    dispersion_svg = (stage / "plots" / "dispersion_relation.svg").read_text(encoding="utf-8")
    assert "Dispersion relation" in dispersion_svg
    assert "E^2=p^2" in dispersion_svg
    assert "mathrm{GeV}" in dispersion_svg
    assert "FillBetween" not in dispersion_svg
    assert "2 momenta and the dispersion model has 3 parameters" in text
    overview_svg = (stage / "plots" / "correlator_overview.svg").read_text(encoding="utf-8")
    assert "bare matrix element" in overview_svg
    assert "bare_matrix_element" not in overview_svg


def test_sample_chi2_histogram_xlim_covers_finite_values(tmp_path: Path, monkeypatch) -> None:
    import lamet_agent.plotting as plotting
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    captured: list[dict] = []
    original = plotting.configure_plot

    def capture(**kwargs):
        captured.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(plotting, "configure_plot", capture)
    stage = tmp_path / "01_correlator_analysis"
    ensemble = EnsembleInfo("HISQ", "HISQa060_X", 0.06, 0.06, 48, 64, 0.3)
    record = _correlator_dispersion_record(stage, "ca_p0", ensemble, 0.0, [0.090, 0.092, 0.089, 0.091])
    record.summary["diagnostics"]["sample_fit_quality"]["chi2_dof"] = [0.5, 1.2, 100.0]
    write_stage_report(records=(record,), artifact_directory=stage)
    chi2_calls = [item for item in captured if "chi" in str(item.get("xlabel", ""))]
    assert chi2_calls
    assert chi2_calls[0]["xlim"][1] >= 100.0


def test_correlator_dispersion_fit_requires_more_momenta_than_parameters(tmp_path: Path, monkeypatch) -> None:
    import gvar as gv

    import lamet_agent.plotting as plotting
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    band_widths: list[float] = []
    original_errorband = plotting.errorband

    def capture_errorband(x, values, **kwargs):
        band_widths.append(float(np.max(gv.sdev(values))))
        return original_errorband(x, values, **kwargs)

    monkeypatch.setattr(plotting, "errorband", capture_errorband)
    stage = tmp_path / "01_correlator_analysis"
    ensemble = EnsembleInfo("HISQ", "HISQa060_X", 0.06, 0.06, 48, 64, 0.3)
    records = [
        _correlator_dispersion_record(stage, job_id, ensemble, momentum, samples)
        for job_id, momentum, samples in (
            ("ca_p0", 0.0, [0.090, 0.092, 0.089, 0.091]),
            ("ca_p2", 0.86, [0.280, 0.285, 0.275, 0.282]),
            ("ca_p4", 1.72, [0.530, 0.540, 0.520, 0.535]),
            ("ca_p5", 2.15, [0.690, 0.700, 0.680, 0.695]),
        )
    ]
    report = write_stage_report(records=tuple(records), artifact_directory=stage)
    text = report.read_text(encoding="utf-8")
    svg = (stage / "plots" / "dispersion_relation.svg").read_text(encoding="utf-8")
    assert "FillBetween" in svg
    assert "fit band was omitted" not in text
    assert band_widths
    assert all(width < 1.0 for width in band_widths)


@pytest.mark.parametrize("conflict", [False, True])
def test_dispersion_priors_are_combined_across_jobs_and_conflicts_are_reported(tmp_path, monkeypatch, conflict):
    import lsqfit

    from lamet_agent.stages._priors import prior_diagnostics
    from lamet_agent.stages.correlator_analysis.reporting import _dispersion_lines

    ensemble = EnsembleInfo("HISQ", "HISQa060_X", 0.06, 0.06, 48, 64, 0.3)
    records = [
        _correlator_dispersion_record(tmp_path, f"p{index}", ensemble, momentum, samples)
        for index, (momentum, samples) in enumerate(
            [
                (0.0, [0.090, 0.092, 0.089, 0.091]),
                (0.86, [0.280, 0.285, 0.275, 0.282]),
                (1.72, [0.530, 0.540, 0.520, 0.535]),
                (2.15, [0.690, 0.700, 0.680, 0.695]),
            ]
        )
    ]
    records[0].params["priors"] = {"k2": "1.1(0.1)", "unused": "9(1)"}
    records[1].params["priors"] = {"k2": "0.9(0.1)" if conflict else "1.10(10)"}
    calls = []
    actual = lsqfit.nonlinear_fit

    class CaptureFit(actual):
        def __init__(self, *args, **kwargs):
            calls.append(prior_diagnostics(kwargs["prior"])["effective_priors"])
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(lsqfit, "nonlinear_fit", CaptureFit)
    text = "\n".join(_dispersion_lines(tuple(records), tmp_path))
    if conflict:
        assert not calls
        assert "conflicting dispersion prior" in text
    else:
        assert len(calls) == 1
        assert set(calls[0]) == {"m2", "k2", "k3"}
        assert calls[0]["k2"] == {"mean": 1.1, "sdev": 0.1}
        assert calls[0]["k3"] == {"mean": 0.0, "sdev": 10.0}
        assert "dispersion effective priors" in text


@pytest.mark.parametrize("second_spacing", [0.06, 0.06000000000001, 0.09])
def test_renormalization_discrete_effect_requires_distinct_spacings(tmp_path: Path, second_spacing: float) -> None:
    from lamet_agent.stages.renormalization.reporting import _grouped_overlay_lines

    records = []
    for job_id, scheme, spacing in [("rn_p4_re", "hybrid", 0.06), ("rn_p4_im", "msbar", second_spacing)]:
        output = EnsembleData(
            EnsembleInfo("test", job_id, spacing, spacing, 64, 128, 0.13),
            "bootstrap",
            [[0.8 + 0.1j, 0.7 + 0.2j], [0.9 + 0.2j, 0.8 + 0.3j]],
            ["z"],
            {"z": [0, 1]},
            attrs={"momentum": "PX4PY4PZ0"},
        )
        records.append(
            _record(
                tmp_path,
                job_id,
                params={"type": "apply", "scheme": scheme},
                output=output,
                summary={"artifacts": []},
            )
        )

    text = "\n".join(_grouped_overlay_lines(tuple(records), tmp_path))

    expected = second_spacing == 0.09
    assert ("Fixed momentum: lattice-spacing dependence" in text) == expected
    for component in ("real", "imag"):
        for extension in ("svg", "pdf"):
            filename = f"discrete_effect_px4py4pz0_{component}.{extension}"
            assert (filename in text) == expected
            assert (tmp_path / "plots" / filename).is_file() == expected
    if not expected:
        assert "renormalized_a0p06fm" in text


def test_renormalization_stage_report_contains_scheme_formula(tmp_path: Path) -> None:
    from lamet_agent.stages.renormalization.reporting import write_stage_report

    stage = tmp_path / "02_renormalization"
    output = EnsembleData(
        _TEST_ENSEMBLE,
        "bootstrap",
        [[1.0, 0.8], [1.0, 0.9]],
        ["z"],
        {"z": [0.0, 0.1]},
        attrs={"coord_unit": "fm"},
    )
    params = {
        "strategy": "external_denominator",
        "type": "apply",
        "normalization": True,
        "scheme": "hybrid",
        "zs_fm": 0.1,
        "m0_gev": 0.0,
        "delta_m_gev": 0.2,
    }
    summary = {
        "result": "renormalized_matrix_element",
        "decisions": {},
        "diagnostics": {"dims": ["z"]},
        "artifacts": ["output.nc"],
    }
    path = write_stage_report(
        records=(_record(stage, "rn", params=params, output=output, summary=summary),), artifact_directory=stage
    )
    text = path.read_text(encoding="utf-8")
    assert "External denominator (hybrid prescription)" in text
    assert "h_s^R(z)" in text
    assert "| result |" not in text
    assert "external_denominator" not in text
    assert "strategy" not in text
    assert "Field Definitions" not in text
    assert "Parameters and Provenance" not in text
    assert "| job | artifact |" not in text


def test_renormalization_report_combines_wilson_and_residual_zo_sections(tmp_path: Path) -> None:
    from lamet_agent.stages.renormalization.reporting import write_stage_report

    stage = tmp_path / "02_renormalization"
    output = EnsembleData(_TEST_ENSEMBLE, "bootstrap", [[1.0], [1.1]], ["z"], {"z": [0.1]})
    wilson = _record(
        stage,
        "wilson_fit",
        params={"strategy": "wilson_loop", "type": "fit"},
        output=output,
        summary={"diagnostics": {"Q": 0.7, "configuration_count": 100}, "artifacts": []},
    )
    zo = _record(
        stage,
        "zo_fit",
        params={"strategy": "tmd_zo", "type": "fit"},
        output=output,
        summary={
            "diagnostics": {
                "scale_factors": [1.0],
                "Z_O": [1.02],
                "statistical_errors": [0.01],
                "scale_envelope": 0.02,
                "points_fm": [[0.0, 0.16], [0.08, 0.24]],
                "window_diagnostic": {"automatic_plateau_validation": False},
                "settings": {"mu": 2.0},
            },
            "artifacts": [],
        },
    )
    text = write_stage_report(records=(wilson, zo), artifact_directory=stage).read_text(encoding="utf-8")

    assert "## Wilson-loop prescription" in text
    assert "## Residual TMD Z_O" in text
    assert "wilson_fit" in text and "zo_fit" in text


def test_renormalization_report_uses_physical_labels_and_fit_figures(tmp_path: Path) -> None:
    from lamet_agent.stages.renormalization.reporting import write_stage_report

    stage = tmp_path / "02_renormalization"
    output = EnsembleData(
        _TEST_ENSEMBLE,
        "bootstrap",
        [np.ones((2, 3)), np.ones((2, 3))],
        ["a", "z"],
        {"a": [0.06, 0.12], "z": [0.05, 0.1, 0.15]},
        attrs={"coord_unit": "fm"},
    )
    plot_stems = ("factor", "fit_lnM_vs_inv_a", "fit_mR_zmsbar", "fit_m_over_zR", "fit_f1")
    artifacts = ["output.nc", "diagnostics/self_renormalization.json"]
    for stem in plot_stems:
        artifacts.extend([f"plots/{stem}.pdf", f"plots/{stem}.svg"])
    summary = {
        "result": "renormalization_factor",
        "decisions": {},
        "diagnostics": {
            "z_range_fm": [0.05, 0.15],
            "lattice_spacing_range_fm": [0.06, 0.12],
            "reference_sample_count": 100,
            "fit_quality": {
                "reference": {"chi2_dof": 1.1, "Q": 0.42},
                "m0_matching": {"chi2_dof": 0.8, "Q": 0.73},
            },
        },
        "artifacts": artifacts,
    }
    params = {
        "strategy": "self_renormalization",
        "type": "fit",
        "normalization": False,
        "scheme": "msbar",
    }
    record = _record(stage, "rn_zr_fit", params=params, output=output, summary=summary)
    text = write_stage_report(records=(record,), artifact_directory=stage).read_text(encoding="utf-8")

    assert "Self-renormalization (MSbar prescription)" in text
    assert "Reference fit quality" in text
    assert "chi2/dof=1.1, Q=0.42" in text
    assert "fit versus" in text
    assert "rn_zr_fit/plots/factor.svg" in text
    assert "rn_zr_fit/plots/factor.pdf" in text
    assert "rn_zr_fit/plots/fit_lnM_vs_inv_a.svg" in text
    assert "rn_zr_fit/plots/fit_m_over_zR.svg" in text
    assert "rn_zr_fit/plots/fit_mR_zmsbar.svg" not in text
    assert "rn_zr_fit/plots/fit_f1.svg" not in text
    assert "renormalization_factor" not in text
    assert "| job | artifact |" not in text


@pytest.mark.parametrize("multichannel", [False, True])
def test_fourier_stage_report_contains_tail_and_selection(tmp_path: Path, multichannel: bool) -> None:
    from lamet_agent.stages.fourier_transform.reporting import write_stage_report

    stage = tmp_path / "03_fourier_transform"
    output = EnsembleData(
        _TEST_ENSEMBLE,
        "bootstrap",
        [[0.8 + 0.1j, 1.0 + 0.2j], [0.9 + 0.12j, 1.1 + 0.18j]],
        ["x"],
        {"x": [-0.2, 0.2]},
        attrs={
            "momentum_gev": 1.72,
            "longitudinal_direction": "[0,0,1]",
            "gfix": "GI",
            "parton": "quark",
            "sector": "full",
            "component": "both",
            "output_scale": 1.0,
            "target_observable": "da",
            "selected_range": json.dumps([0.2, 0.4]),
            "phase_transfer_da": "true",
            "sample_error_mode": "covariance",
        },
    )
    params = {
        "quasi_y_ls": [-0.2, 0.2],
        "zmin_fm": [0.2],
        "zmax_fm": [0.4],
        "zmax_ext_fm": 1.0,
        "smooth": "linear",
        "tail_window_step_offset": 0,
        "scheme_scan": {
            "sector": "full",
            "order": ["LA", "NLA"],
            "posterior_prior_error_scale": [2.0],
            "model_average": True,
        },
    }
    diagnostics = {
        "selected_range_label": "zmin_0p2_zmax_0p4",
        "selected_fit_model_labels": ["gi_nla_NLA"],
        "fit_model_weights": [1.0],
        "selected_Q": 0.8,
        "selected_chi2_dof": 0.9,
        "range_candidate_count": 1,
        "model_candidate_count": 2,
        "fallback_no_q_passing": True,
    }
    summary = {
        "result": "quasi_distribution",
        "decisions": {},
        "diagnostics": diagnostics,
        "artifacts": ["output.nc", "diagnostics/candidates.json", "diagnostics/ranges.json"],
    }
    if multichannel:
        diagnostics["channel_count"] = 2
    record = _record(stage, "ft", params=params, output=output, summary=summary)
    (record.artifact_directory / "diagnostics" / "candidates.json").write_text(
        json.dumps(
            [
                {
                    "label": "gi_nla_NLA",
                    "model_id": "gi_nla",
                    "z_min_fm": 0.2,
                    "z_max_fm": 0.4,
                    "order": "NLA",
                    "prior_width": 2.0,
                    "parameter_mean": {"A2": 1.0, "Lambda": 0.3},
                    "parameter_sdev": {"A2": 0.1, "Lambda": 0.05},
                    "Q": 0.8,
                    "chi2_dof": 0.9,
                    "model_weight": 1.0,
                    "selected": True,
                }
            ]
        ),
        encoding="utf-8",
    )
    (record.artifact_directory / "diagnostics" / "ranges.json").write_text(
        json.dumps(
            [
                {
                    "model_id": "gi_nla",
                    "z_min_fm": 0.2,
                    "z_max_fm": 0.4,
                    "fit_success": True,
                    "Q": 0.8,
                    "chi2_dof": 0.9,
                    "logGBF": 2.0,
                    "selected": True,
                }
            ]
        ),
        encoding="utf-8",
    )
    path = write_stage_report(records=(record,), artifact_directory=stage)
    text = path.read_text(encoding="utf-8")
    assert "Large-Distance Extrapolation" in text
    assert "gi_nla_NLA" in text
    assert "Range and Fit-model Candidates" in text
    assert "Projection and Field Definitions" in text
    assert "Tail posterior parameters" in text
    assert "Range-selection fits" in text
    if multichannel:
        assert "at least one GPD channel did not reach `q_min`" in text
        assert "after the allowed recommendation attempts" not in text
    else:
        assert "ATTENTION: no center model passed `q_min`" in text
    real_svg = (stage / "plots" / "fourier_overview_real.svg").read_text(encoding="utf-8")
    imag_svg = (stage / "plots" / "fourier_overview_imag.svg").read_text(encoding="utf-8")
    assert "FillBetweenPolyCollection" in real_svg
    assert "FillBetweenPolyCollection" in imag_svg
    assert r"$\mathrm{Re}\,\tilde q(x)$" in real_svg
    assert r"$\mathrm{Im}\,\tilde q(x)$" in imag_svg
    assert r"$x$" in real_svg
    assert r"$P_z=1.72\,\mathrm{GeV}$" in real_svg
    assert r"$P_z=1.72\,\mathrm{GeV}$" in imag_svg
    assert r"$a=0.06\,\mathrm{fm}$" in real_svg
    assert r"$a=0.06\,\mathrm{fm}$" in imag_svg
    assert "quasi distribution" not in real_svg
    assert "ft" not in real_svg


def test_overlay_groups_are_even_and_capped() -> None:
    from lamet_agent.stages._reporting import overlay_groups

    assert overlay_groups(list(range(6))) == [list(range(6))]
    assert overlay_groups(list(range(7))) == [list(range(4)), list(range(4, 7))]
    assert overlay_groups(list(range(9))) == [list(range(5)), list(range(5, 9))]
    assert overlay_groups(list(range(20))) == [
        list(range(5)),
        list(range(5, 10)),
        list(range(10, 15)),
        list(range(15, 20)),
    ]
    assert overlay_groups(list(range(27))) == [
        list(range(6)),
        list(range(6, 12)),
        list(range(12, 17)),
        list(range(17, 22)),
        list(range(22, 27)),
    ]
    assert all(len(group) <= 6 for group in overlay_groups(list(range(27))))


def test_stage_overlay_splits_crowded_series_into_even_figures(tmp_path: Path) -> None:
    from lamet_agent.stages._reporting import stage_overlay_lines

    records = tuple(
        StageReportRecord(
            f"job_{index}",
            {},
            {},
            _data(attrs={"momentum_gev": 1.0 + 0.05 * index, "sample_error_mode": "covariance"}),
            {"result": "overlay", "artifacts": ["output.nc"]},
            tmp_path / f"job_{index}",
        )
        for index in range(9)
    )

    lines = stage_overlay_lines(
        records,
        tmp_path,
        coordinate="x",
        stem="renormalization_overview",
        xlabel=r"$x$",
        ylabel="overlay",
        band=True,
    )
    text = "".join(lines)
    first = (tmp_path / "plots" / "renormalization_overview_1.svg").read_text(encoding="utf-8")
    second = (tmp_path / "plots" / "renormalization_overview_2.svg").read_text(encoding="utf-8")

    assert "renormalization_overview_1.svg" in text
    assert "renormalization_overview_2.svg" in text
    assert "renormalization_overview_1.pdf" in text
    assert not (tmp_path / "plots" / "renormalization_overview.svg").exists()
    for index in range(9):
        label = rf"$P={1.0 + 0.05 * index:.2f}\,\mathrm{{GeV}}$"
        assert (label in first) == (index < 5)
        assert (label in second) == (index >= 5)
    assert r"$x$" in first
    assert "overlay" in first


def test_gpd_correlator_overview_scales_physical_z_to_lattice_units(tmp_path: Path, monkeypatch) -> None:
    from lamet_agent import plotting
    from lamet_agent.stages._reporting import stage_overlay_lines

    output = EnsembleData(
        _TEST_ENSEMBLE,
        "bootstrap",
        [[1.0, 2.0, 3.0], [1.1, 2.1, 3.1]],
        ["z"],
        {"z": [0.0, 0.06, 0.12]},
        attrs={"target_observable": "gpd", "coord_unit": "fm", "sample_error_mode": "covariance"},
    )
    record = StageReportRecord("gpd", {}, {}, output, {"result": "gpd", "artifacts": ["output.nc"]}, tmp_path)
    plotted_x = []
    original = plotting.errorline
    monkeypatch.setattr(
        plotting,
        "errorline",
        lambda x, *args, **kwargs: (plotted_x.append(np.asarray(x).copy()), original(x, *args, **kwargs)),
    )
    stage_overlay_lines(
        (record,), tmp_path, coordinate="z", stem="correlator_overview", xlabel=r"$z~/~a$", ylabel="bare",
        scale_gpd_z_by_spacing=True,
    )
    np.testing.assert_allclose(plotted_x[0], [0.0, 1.0, 2.0])
    stage_overlay_lines(
        (record,), tmp_path, coordinate="z", stem="renormalization_overview", xlabel=r"$z$ [fm]", ylabel="bare"
    )
    np.testing.assert_allclose(plotted_x[1], [0.0, 0.06, 0.12])


def test_gpd_correlator_report_separates_transfer_and_moves_legend_below(tmp_path: Path, monkeypatch) -> None:
    from lamet_agent import plotting
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    stage = tmp_path / "01_correlator_analysis"
    layouts = []
    configure_plot = plotting.configure_plot

    def capture_layout(**kwargs):
        if kwargs.get("ylabel") == "Re bare matrix element":
            layouts.append(kwargs)
        configure_plot(**kwargs)

    monkeypatch.setattr(plotting, "configure_plot", capture_layout)
    records = []
    for job_id, t_gev2 in (("gpd_forward", 0.0), ("gpd_nonforward", -0.4)):
        output = EnsembleData(
            _TEST_ENSEMBLE,
            "bootstrap",
            [[0.8, 0.7, 0.6], [0.82, 0.72, 0.62]],
            ["z"],
            {"z": [0.0, 1.0, 2.0]},
            attrs={
                "target_observable": "gpd",
                "coord_unit": "lattice",
                "sample_error_mode": "covariance",
                "xi": 0.0,
                "t_gev2": t_gev2,
            },
        )
        summary = {"result": "bare_matrix_element", "artifacts": ["output.nc"]}
        records.append(_record(stage, job_id, params={}, output=output, summary=summary))

    text = write_stage_report(records=tuple(records), artifact_directory=stage).read_text(encoding="utf-8")

    assert "correlator_overview_q2_zero.svg" in text
    assert "correlator_overview_q2_nonzero.svg" in text
    assert len(layouts) == 2
    assert all(layout["legend_below"] for layout in layouts)
    assert "ca_" not in (stage / "plots" / "correlator_overview_q2_nonzero.svg").read_text(encoding="utf-8")


def test_stage_overlay_separates_zero_transfer_gpd_reference(tmp_path: Path) -> None:
    from lamet_agent.stages._reporting import stage_overlay_lines

    records = tuple(
        StageReportRecord(
            job_id,
            {},
            {},
            _data(attrs={
                "sample_error_mode": "covariance",
                "target_observable": "gpd",
                "momentum_gev": 1.2,
                "t_gev2": t_value,
                "xi": 0.0,
            }),
            {"result": "gpd", "artifacts": ["output.nc"]},
            tmp_path / job_id,
        )
        for job_id, t_value in (("forward", 0.0), ("nonforward", -0.4))
    )

    lines = stage_overlay_lines(
        records,
        tmp_path,
        coordinate="x",
        stem="fourier_overview",
        xlabel=r"$x$",
        ylabel="quasi GPD",
        band=True,
        separate_zero_transfer=True,
    )

    assert "$Q^2=0$" in "".join(lines)
    assert "fourier_overview_q2_zero.svg" in "".join(lines)
    assert "fourier_overview_q2_nonzero.svg" in "".join(lines)
    assert (tmp_path / "plots" / "fourier_overview_q2_zero.pdf").is_file()
    assert (tmp_path / "plots" / "fourier_overview_q2_nonzero.pdf").is_file()


def test_gpd_stage_overlay_groups_by_expanded_channel_count(tmp_path: Path, monkeypatch) -> None:
    from lamet_agent import plotting
    from lamet_agent.stages._reporting import stage_overlay_lines

    records = tuple(
        StageReportRecord(
            f"gpd_{index}",
            {},
            {},
            EnsembleData(
                _TEST_ENSEMBLE,
                "bootstrap",
                [np.ones((2, 2, 2)) * sample for sample in (1.0, 1.1)],
                ["gpd", "flavor", "x"],
                {"gpd": ["H", "E"], "flavor": ["u-d", "u+d"], "x": [-1.0, 0.0]},
                attrs={
                    "sample_error_mode": "covariance", "target_observable": "gpd", "momentum_gev": 1.0,
                    "t_gev2": -0.4, "xi": 0.0,
                },
            ),
            {"result": "gpd", "artifacts": ["output.nc"]},
            tmp_path / f"gpd_{index}",
        )
        for index in range(4)
    )
    curve_count = 0
    page_counts = []

    def record_curve(*_args, **_kwargs):
        nonlocal curve_count
        curve_count += 1

    def record_page(*_paths):
        nonlocal curve_count
        page_counts.append(curve_count)
        curve_count = 0

    monkeypatch.setattr(plotting, "start_plot", lambda: None)
    monkeypatch.setattr(plotting, "errorline", record_curve)
    monkeypatch.setattr(plotting, "configure_plot", lambda **_kwargs: None)
    monkeypatch.setattr(plotting, "save_figure", record_page)

    stage_overlay_lines(
        records, tmp_path, coordinate="x", stem="gpd_overview", xlabel=r"$x$", ylabel="matrix element",
    )

    assert page_counts == [4, 4, 4, 4]


def test_gpd_stage_overlay_hides_unfitted_zero_imaginary_component(tmp_path: Path, monkeypatch) -> None:
    from lamet_agent import plotting
    from lamet_agent.stages._reporting import stage_overlay_lines

    output = EnsembleData(
        _TEST_ENSEMBLE,
        "bootstrap",
        [np.asarray([1.0, 2.0, 3.0], dtype=complex) * (sample + 1) for sample in (1.0, 1.1)],
        ["z"],
        {"z": [0.0, 1.0, 2.0]},
        attrs={
            "target_observable": "gpd", "fitting_component": "re", "coord_unit": "lattice",
            "sample_error_mode": "covariance", "momentum_gev": 1.2, "t_gev2": 0.0, "xi": 0.0,
        },
    )
    record = StageReportRecord("pion", {}, {}, output, {"result": "gpd", "artifacts": ["output.nc"]}, tmp_path)
    curves = []
    layouts = []
    monkeypatch.setattr(plotting, "start_plot", lambda: None)
    monkeypatch.setattr(plotting, "errorline", lambda x, y, **kwargs: curves.append((x, y, kwargs["label"])))
    monkeypatch.setattr(plotting, "configure_plot", lambda **kwargs: layouts.append(kwargs))
    monkeypatch.setattr(plotting, "save_figure", lambda *_paths: None)

    lines = stage_overlay_lines(
        (record,), tmp_path, coordinate="z", stem="renormalization_overview", xlabel=r"$z$ [fm]",
        ylabel="Renormalized matrix element",
    )

    assert len(curves) == 1
    assert layouts[0]["ylabel"].startswith("Re ")
    assert "renormalization_overview_imag.pdf" not in "".join(lines)


def test_gpd_stage_overlay_keeps_nonzero_derived_imaginary_component(tmp_path: Path, monkeypatch) -> None:
    from lamet_agent import plotting
    from lamet_agent.stages._reporting import stage_overlay_lines

    output = EnsembleData(
        _TEST_ENSEMBLE,
        "bootstrap",
        [np.asarray([1.0, 2.0, 3.0], dtype=complex) * (sample + 0.2j) for sample in (1.0, 1.1)],
        ["z"],
        {"z": [0.0, 1.0, 2.0]},
        attrs={
            "target_observable": "gpd", "fitting_component": "re", "coord_unit": "lattice",
            "sample_error_mode": "covariance", "momentum_gev": 1.2, "t_gev2": 0.0, "xi": 0.0,
        },
    )
    record = StageReportRecord("pion", {}, {}, output, {"result": "gpd", "artifacts": ["output.nc"]}, tmp_path)
    curves = []
    layouts = []
    monkeypatch.setattr(plotting, "start_plot", lambda: None)
    monkeypatch.setattr(plotting, "errorline", lambda x, y, **kwargs: curves.append((x, y, kwargs["label"])))
    monkeypatch.setattr(plotting, "configure_plot", lambda **kwargs: layouts.append(kwargs))
    monkeypatch.setattr(plotting, "save_figure", lambda *_paths: None)

    stage_overlay_lines(
        (record,), tmp_path, coordinate="z", stem="renormalization_overview", xlabel=r"$z$ [fm]",
        ylabel="Renormalized matrix element",
    )

    assert len(curves) == 2
    assert [layout["ylabel"] for layout in layouts] == [
        "Re Renormalized matrix element", "Im Renormalized matrix element"
    ]


def test_gpd_stage_overlay_prefers_downstream_output_component(tmp_path: Path, monkeypatch) -> None:
    from lamet_agent import plotting
    from lamet_agent.stages._reporting import stage_overlay_lines

    output = EnsembleData(
        _TEST_ENSEMBLE,
        "bootstrap",
        [np.asarray([1.0, 2.0, 3.0], dtype=complex) * (sample + 1) for sample in (1.0, 1.1)],
        ["x"],
        {"x": [-0.5, 0.0, 0.5]},
        attrs={
            "target_observable": "gpd", "fitting_component": "re", "output_component": "both",
            "sample_error_mode": "covariance", "momentum_gev": 1.2, "t_gev2": 0.0, "xi": 0.0,
        },
    )
    record = StageReportRecord("pion", {}, {}, output, {"result": "gpd", "artifacts": ["output.nc"]}, tmp_path)
    curves = []
    layouts = []
    monkeypatch.setattr(plotting, "start_plot", lambda: None)
    monkeypatch.setattr(plotting, "errorline", lambda x, y, **kwargs: curves.append((x, y, kwargs["label"])))
    monkeypatch.setattr(plotting, "configure_plot", lambda **kwargs: layouts.append(kwargs))
    monkeypatch.setattr(plotting, "save_figure", lambda *_paths: None)

    lines = stage_overlay_lines(
        (record,), tmp_path, coordinate="x", stem="fourier_overview", xlabel=r"$x$",
        ylabel="quasi GPD",
    )

    assert len(curves) == 2
    assert [layout["ylabel"] for layout in layouts] == ["Re quasi GPD", "Im quasi GPD"]
    assert "fourier_overview_real.pdf" in "".join(lines)
    assert "fourier_overview_imag.pdf" in "".join(lines)

    output.array.attrs["output_component"] = "re"
    imag = output.copy()
    imag.array.data *= 1j
    imag.array.attrs.update(output_component="im", t_gev2=-0.4, momentum_gev=1.8)
    other = StageReportRecord("nonzero", {}, {}, imag, record.summary, tmp_path)
    layouts.clear()
    curves.clear()
    lines = stage_overlay_lines(
        (record, other), tmp_path, coordinate="x", stem="fourier_overview", xlabel=r"$x$",
        ylabel="quasi GPD", separate_zero_transfer=True,
    )
    assert len(curves) == len(layouts) == 2
    assert "$P_z=1.20" in curves[0][2] and "$P_z=1.80" in curves[1][2]
    assert "fourier_overview_q2_zero_real.pdf" in "".join(lines)
    assert "fourier_overview_q2_nonzero_imag.pdf" in "".join(lines)


def test_matching_stage_report_embeds_shipped_kernel_document(tmp_path: Path) -> None:
    from lamet_agent.stages.matching.reporting import write_stage_report

    stage = tmp_path / "04_matching"
    quasi = _data(
        attrs={"momentum_gev": 2.0, "output_scale": 1.0, "source_component": "both", "output_component": "both"}
    )
    quasi = EnsembleData(
        None,
        "bootstrap",
        [np.asarray(sample) + 0.2j * np.asarray(sample) for sample in quasi.values],
        ["x"],
        {"x": quasi.coords["x"]},
        attrs={
            "momentum_gev": 2.0,
            "output_scale": 1.0,
            "source_component": "both",
            "output_component": "both",
        },
    )
    output = _data(
        attrs={
            "momentum_gev": 2.0,
            "output_scale": 1.0,
            "source_component": "both",
            "output_component": "both",
            "kernel_id": "quark_da_gi_gzg5_ratio_nlo",
            "renormalization_scheme": "ratio",
        },
        values=[[0.7, 0.9], [0.8, 1.0]],
    )
    params = {
        "order": "nlo",
        "resummation": "",
        "mu": 2.0,
        "kernel_parameters": {},
    }
    summary = {
        "result": "matched_distribution",
        "decisions": {},
        "diagnostics": {"matrix_shape": [2, 2]},
        "artifacts": ["output.nc"],
    }
    records = tuple(
        _record(stage, job_id, params=params, inputs={"quasi": quasi}, output=output, summary=summary)
        for job_id in (
            "mt_nlo_pdf_qx0qy0qz1",
            "mt_nlo_gpd_qx0qy0qz1",
            "mt_nnlo_rgr_lrr_pdf_qx0qy0qz1",
        )
    )
    path = write_stage_report(
        records=records,
        artifact_directory=stage,
    )
    text = path.read_text(encoding="utf-8")
    assert "quark_da_gi_gzg5_ratio_nlo" in text
    assert text.startswith("# Matching Stage Report\n")
    assert "Relative change" in text
    assert "Kernel-id and Field Definitions" in text
    assert "Matching Scheme" in text
    assert "Matching Formula and Literature Consistency Check" in text
    assert "V_{qq,p}" in text
    assert "No discrepancies found" in text
    overview_svg = (stage / "plots" / "matching_overview.svg").read_text(encoding="utf-8")
    assert "FillBetweenPolyCollection" in overview_svg
    assert r"$x$" in overview_svg
    assert "QX0QY" not in overview_svg


def test_ri_mom_report_labels_subtraction_and_target_scales(tmp_path: Path) -> None:
    from lamet_agent.stages.matching.reporting import write_stage_report

    quasi = _data(
        attrs={
            "momentum_gev": 2.0,
            "output_scale": 1.0,
            "source_component": "both",
            "output_component": "both",
            "target_observable": "gpd",
            "xi": 0.0,
            "renormalization_scheme": "ri_mom",
        }
    )
    output = _data(
        attrs={
            "momentum_gev": 2.0,
            "output_scale": 1.0,
            "source_component": "both",
            "output_component": "both",
            "kernel_id": "quark_gpd_gi_gt_ri_mom_nlo",
            "renormalization_scheme": "msbar",
            "input_renormalization_scheme": "ri_mom",
            "output_renormalization_scheme": "msbar",
            "ri_mom_projector": "pslash",
            "lattice_spacing_fm": 0.1,
        }
    )
    params = {
        "order": "nlo",
        "resummation": "",
        "mu": 2.0,
        "kernel_parameters": {"mu_r_lattice": 1.5, "pz_r_lattice": 1.0, "inversion": "first_order"},
    }
    path = write_stage_report(
        records=(
            _record(
                tmp_path / "04_matching",
                "ri_match",
                params=params,
                inputs={"quasi": quasi},
                output=output,
                summary={"diagnostics": {}, "artifacts": ["output.nc"]},
            ),
        ),
        artifact_directory=tmp_path / "04_matching",
    )
    report = path.read_text(encoding="utf-8")
    assert "RI'/MOM subtraction point" in report
    assert "$a\\mu_R=1.5$" in report
    assert "$\\mu_R=2.9599$ GeV" in report
    assert "MSbar target scale | 2 GeV" in report


@pytest.mark.parametrize("named_priors", [False, True])
def test_extrapolation_stage_report_contains_model_and_budget(tmp_path: Path, named_priors: bool) -> None:
    from lamet_agent.stages.extrapolation.reporting import write_stage_report

    stage = tmp_path / "05_extrapolation"
    provenance = {
        "momentum_gev": 2.0,
        "kernel_id": "GI_gzg5_DA_ratio_NLO",
    }
    source = _data(attrs=provenance)
    output = _data(
        attrs={
            "extrapolation_terms": "a,inv_p2",
            "x_independent_terms": json.dumps(["a"]),
            "x_dependent_terms": json.dumps(["inv_p2"]),
        }
    )
    fit_params = {
        "x_independent_terms": ["a"],
        "x_dependent_terms": ["inv_p2"],
        "x_covariance": False,
        "priors": {"h0": "0.8(0.2)"} if named_priors else "0.0(3.0)",
        "posterior_prior_error_scale": 3.0,
        "pdep_gev": [1.5, 2.0, 2.5],
    }
    params = {"operation": "fit", **fit_params}
    momentum_dependence = {
        f"{momentum:g}": {
            "momentum_gev": momentum,
            "mean": [0.8 + 0.1 / momentum**2, 1.0 + 0.2 / momentum**2],
            "sdev": [0.05, 0.05],
        }
        for momentum in fit_params["pdep_gev"]
    }
    comparison = {
        "candidates": [
            {
                "Q": 0.8,
                "chi2_dof": 0.9,
                "x_fit_quality": [
                    {"x": 0.28, "Q": 0.11, "chi2_dof": 1.1},
                    {"x": 0.52, "Q": 0.22, "chi2_dof": 1.2},
                    {"x": 0.68, "Q": 0.33, "chi2_dof": 1.3},
                ],
                "n_failed_samples": 0,
                "parameter_mean": {"h0": [0.8, 1.0], "a": 0.2, "inv_p2": [0.1, 0.2]},
                "parameter_sdev": {"h0": [0.05, 0.05], "a": 0.03, "inv_p2": [0.02, 0.02]},
                "momentum_dependence": momentum_dependence,
            }
        ]
    }
    fit_summary = {
        "result": "physical_distribution",
        "decisions": {},
        "diagnostics": comparison,
        "artifacts": ["output.nc"],
    }
    budget_summary = {
        "result": "systematics_budget",
        "decisions": {"systematics_groups": {"main": 0}},
        "diagnostics": {"sources": ["lamet_scale"], "point_count": 2},
        "artifacts": ["output.nc", "diagnostics/systematics_budget.json"],
    }
    fit_record = _record(
        stage, "fit", params=params, inputs={"distributions": [source]}, output=output, summary=fit_summary
    )
    budget_record = _record(
        stage,
        "budget",
        params={
            "operation": "systematics_budget",
            "systematics_groups": {"main": 0},
            "systematics_prescription": "variant_envelope_quadrature",
        },
        output=output,
        summary=budget_summary,
    )
    (budget_record.artifact_directory / "diagnostics" / "systematics_budget.json").write_text(
        json.dumps({"lamet_scale": [0.1, 0.2], "total_systematic_error": [0.2, 0.3], "total_error": [0.3, 0.4]}),
        encoding="utf-8",
    )
    records = (fit_record, budget_record)
    path = write_stage_report(records=records, artifact_directory=stage)
    text = path.read_text(encoding="utf-8")
    assert "c_{a}" in text
    assert "Systematics Budget" in text
    assert "Input Coverage" in text
    assert "maximum absolute size" in text
    assert "Momentum Dependence" in text
    assert "pdep_gev" in text
    assert "$Q$ ($x=0.3$)" in text
    assert "0.11 (grid x=0.28)" in text
    assert "0.33 (grid x=0.68)" in text
    overview_svg = (stage / "plots" / "extrapolation_overview.svg").read_text(encoding="utf-8")
    assert "FillBetweenPolyCollection" in overview_svg
    assert "Errorbar" not in overview_svg
    assert r"$x$" in overview_svg


def test_correlator_stage_report_uses_one_legend_for_q2_vector(tmp_path: Path) -> None:
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    stage = tmp_path / "01_correlator_analysis"
    output = EnsembleData(
        _TEST_ENSEMBLE,
        "bootstrap",
        [[0.8, 0.7, 0.6], [0.82, 0.72, 0.62]],
        ["Q2"],
        {"Q2": [0.1, 0.2, 0.3]},
        attrs={"sample_error_mode": "covariance"},
    )
    params = _correlator_lsqfit_params()
    summary = {
        "result": "bare_matrix_element",
        "decisions": {"method": "scan"},
        "diagnostics": {},
        "artifacts": ["output.nc"],
    }
    record = _record(stage, "ff_scan", params=params, output=output, summary=summary)

    text = write_stage_report(records=(record,), artifact_directory=stage).read_text(encoding="utf-8")
    svg = (stage / "plots" / "local_observable.svg").read_text(encoding="utf-8")

    assert "local_observable.svg" in text
    assert "Q^2" in svg
    assert svg.count("ff_scan") == 1


def test_correlator_stage_report_uses_one_legend_for_pz_vector(tmp_path: Path) -> None:
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    stage = tmp_path / "01_correlator_analysis"
    output = EnsembleData(
        _TEST_ENSEMBLE,
        "bootstrap",
        [[0.2, 0.4], [0.22, 0.42]],
        ["Pz"],
        {"Pz": [1.0, 2.0]},
        attrs={"sample_error_mode": "covariance"},
    )
    params = _correlator_lsqfit_params()
    summary = {
        "result": "bare_matrix_element",
        "decisions": {"method": "scan"},
        "diagnostics": {},
        "artifacts": ["output.nc"],
    }
    record = _record(stage, "mom_scan", params=params, output=output, summary=summary)

    text = write_stage_report(records=(record,), artifact_directory=stage).read_text(encoding="utf-8")
    svg = (stage / "plots" / "local_observable.svg").read_text(encoding="utf-8")

    assert "local_observable.svg" in text
    assert "P_z" in svg
    assert svg.count("mom_scan") == 1


def test_pdf_stage_report_keeps_one_series_per_pz_job(tmp_path: Path) -> None:
    from lamet_agent.stages.correlator_analysis.reporting import write_stage_report

    stage = tmp_path / "01_correlator_analysis"
    params = _correlator_lsqfit_params()
    records = []
    for job_id, scale in (("pdf_pz4", 0.8), ("pdf_pz5", 1.0)):
        output = EnsembleData(
            _TEST_ENSEMBLE,
            "bootstrap",
            [[scale, scale * 0.9, scale * 0.8], [scale * 1.01, scale * 0.91, scale * 0.81]],
            ["z"],
            {"z": [0, 1, 2]},
            attrs={"sample_error_mode": "covariance"},
        )
        summary = {
            "result": "bare_matrix_element",
            "decisions": {"method": "lsqfit"},
            "diagnostics": {},
            "artifacts": ["output.nc"],
        }
        records.append(_record(stage, job_id, params=params, output=output, summary=summary))

    text = write_stage_report(records=tuple(records), artifact_directory=stage).read_text(encoding="utf-8")
    svg = (stage / "plots" / "correlator_overview.svg").read_text(encoding="utf-8")

    assert "correlator_overview.svg" in text
    assert "local_observable.svg" not in text
    assert svg.count("pdf_pz4") == 1
    assert svg.count("pdf_pz5") == 1
