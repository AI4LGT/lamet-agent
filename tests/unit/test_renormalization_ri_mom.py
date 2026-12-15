"""RI/MOM external-factor application in the renormalization stage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lamet_agent.agent import ToolContext
from lamet_agent.data import EnsembleData, EnsembleInfo
from lamet_agent.manifest import Manifest
from lamet_agent.stages.renormalization._apply import run as apply_renormalization
from lamet_agent.stages.renormalization import _plotting


def _write_table(path: Path, count: int) -> np.ndarray:
    z_over_a = np.arange(count)
    factors = 0.7 + 0.2 * z_over_a - 0.05j * z_over_a
    order = np.arange(count)[::-1]
    np.savetxt(
        path,
        np.column_stack(
            [
                np.full(count, 3.8082),
                z_over_a[order],
                factors.real[order],
                factors.imag[order],
                np.full(count, 1e-3),
                np.full(count, 1e-3),
            ]
        ),
        fmt="%.6f",
    )
    return factors


@pytest.mark.parametrize("strategy", ["external_denominator", "external_factor"])
def test_ri_mom_external_factor_aliases_multiply_and_keep_provenance(
    tmp_path: Path, monkeypatch, strategy: str
) -> None:
    factors = _write_table(tmp_path / "z.dat", 3)
    bare_values = np.arange(24, dtype=float).reshape(4, 2, 3) + 1j
    bare = EnsembleData(
        EnsembleInfo("toy", "toy", 0.1, 0.1, 32, 32, 0.2),
        "bootstrap",
        list(bare_values),
        ["flavor", "z"],
        {"flavor": ["u", "d"], "z": [0.0, 0.1, 0.2]},
        attrs={"coord_unit": "fm", "sample_error_mode": "variance"},
    )
    artifact_directory = tmp_path / "artifacts"
    artifact_directory.mkdir()

    def render(*args, **kwargs):
        plot_directory = kwargs["directory"]
        plot_directory.mkdir(parents=True, exist_ok=True)
        (plot_directory / "result.pdf").write_bytes(b"test")
        return "result", "test plot"

    monkeypatch.setattr("lamet_agent.stages.renormalization._apply.render_result", render)
    context = ToolContext(
        {"metadata": {"sample_error_mode": "variance"}},
        tmp_path / "manifest.json",
        "renormalization",
        "ri_job",
        {"strategy": strategy, "scheme": "ri_mom", "type": "apply", "normalization": False,
         "mu_r_lattice": 1.95145938007, "pz_r_lattice": 1.0471975512},
        {"target": bare, "z_factor": {"file": str(tmp_path / "z.dat")}},
        {},
        {"aligned_inputs": {"target": bare}},
        artifact_directory,
        np.random.default_rng(1),
    )
    apply_renormalization(context)
    result = context.output
    assert result.resample == bare.resample
    assert result.ensemble == bare.ensemble
    assert result.coords["z"] == bare.coords["z"]
    np.testing.assert_allclose(np.asarray(result.values), np.conj(bare_values) * factors, rtol=1e-12)
    assert result.attrs["z_factor_file"].endswith("z.dat")
    assert result.attrs["z_factor_scale"] == 3.8082
    assert result.attrs["renormalization_scheme"] == "ri_mom"
    assert result.attrs["strategy"] == "external_factor"
    assert result.attrs["ri_mom_projector"] == "pslash"
    assert result.attrs["mu_r_lattice"] == 1.95145938007
    assert result.attrs["renormalization_uncertainty"] == "Z uncertainties not propagated"
    units = json.loads(result.attrs["units"])
    assert units["flavor"] == "dimensionless"
    assert units["z"] == "fm"


def test_ri_mom_external_denominator_rejects_unmatched_z(tmp_path: Path) -> None:
    table = tmp_path / "z.dat"
    _write_table(table, 3)
    bare = EnsembleData(
        EnsembleInfo("toy", "toy", 0.1, 0.1, 32, 32, 0.2),
        "bootstrap",
        [np.ones((2, 3), dtype=complex) for _ in range(4)],
        ["flavor", "z"],
        {"flavor": ["u", "d"], "z": [0.0, 0.1, 0.3]},
        attrs={"coord_unit": "fm", "sample_error_mode": "variance"},
    )
    artifact_directory = tmp_path / "artifacts"
    artifact_directory.mkdir()
    context = ToolContext(
        {"metadata": {"sample_error_mode": "variance"}},
        tmp_path / "manifest.json",
        "renormalization",
        "ri_job",
        {"strategy": "external_denominator", "scheme": "ri_mom", "type": "apply", "normalization": False,
         "mu_r_lattice": 1.95145938007, "pz_r_lattice": 1.0471975512},
        {"target": bare, "z_factor": {"file": str(table)}},
        {},
        {"aligned_inputs": {"target": bare}},
        artifact_directory,
        np.random.default_rng(1),
    )

    with pytest.raises(ValueError, match="each RI/MOM target z/a must match exactly one row"):
        apply_renormalization(context)


@pytest.mark.parametrize("strategy", ["external_denominator", "external_factor"])
def test_ri_mom_inspection_keeps_text_z_factor_out_of_netcdf_alignment(tmp_path: Path, strategy: str) -> None:
    from lamet_agent.stages.renormalization._inspection import run as inspect_renormalization

    bare = EnsembleData(
        EnsembleInfo("toy", "toy", 0.1, 0.1, 32, 32, 0.2),
        "bootstrap",
        [np.ones((2, 3), dtype=complex) for _ in range(4)],
        ["flavor", "z"],
        {"flavor": ["u", "d"], "z": [0.0, 0.1, 0.2]},
        attrs={"coord_unit": "fm", "sample_error_mode": "variance"},
    )
    table = tmp_path / "z.dat"
    _write_table(table, 3)
    context = ToolContext(
        {"metadata": {"sample_error_mode": "variance"}},
        tmp_path / "manifest.json",
        "renormalization",
        "ri_job",
        {"strategy": strategy, "scheme": "ri_mom"},
        {"target": bare, "z_factor": table},
        {},
        {},
        tmp_path / "artifacts",
        np.random.default_rng(1),
    )

    result = inspect_renormalization(context)

    assert context.state["aligned_inputs"]["target"] is bare
    assert "z_factor" not in context.state["aligned_inputs"]
    assert result["metrics"]["target"][0]["dims"] == bare.dims


@pytest.mark.parametrize("strategy", ["external_denominator", "external_factor"])
def test_manifest_normalizes_external_factor_alias_before_contract_and_job_build(
    tmp_path: Path, strategy: str
) -> None:
    source = tmp_path / "target.nc"
    source.touch()
    manifest = Manifest(
        tmp_path / "manifest.json",
        {
            "metadata": {
                "run_id": "toy",
                "root_directory": str(tmp_path),
                "artifacts_directory": "runs",
                "random_seed": 1,
                "workers": 1,
                "target_observable": "pdf",
                "resample_mode": "jackknife",
                "sample_error_mode": "covariance",
                "bin_size": 1,
            },
            "stages": {
                "renormalization": {
                    "jobs": [
                        {
                            "id": "renorm",
                            "strategy": strategy,
                            "scheme": "ratio",
                            "normalization": False,
                            "inputs": {"target": {"file": str(source)}, "denominator": 2.0},
                        }
                    ]
                }
            },
        },
    )

    assert manifest.document["stages"]["renormalization"]["jobs"][0]["strategy"] == "external_factor"
    assert manifest.validate() == []
    assert manifest.jobs[0].params["strategy"] == "external_factor"


def test_external_factor_ratio_divides_by_ordinary_denominator(tmp_path: Path, monkeypatch) -> None:
    target = EnsembleData(
        EnsembleInfo("toy", "toy", 0.1, 0.1, 32, 32, 0.2),
        "bootstrap",
        [np.array([2.0 + 1j, 6.0 - 2j]) for _ in range(4)],
        ["z"],
        {"z": [0.0, 0.1]},
        attrs={"coord_unit": "fm", "sample_error_mode": "variance"},
    )
    denominator = EnsembleData(
        target.ensemble,
        target.resample,
        [np.array([2.0, 3.0]) for _ in range(4)],
        ["z"],
        {"z": [0.0, 0.1]},
        attrs={"coord_unit": "fm", "sample_error_mode": "variance"},
    )
    artifact_directory = tmp_path / "artifacts"
    artifact_directory.mkdir()

    def render(*args, **kwargs):
        plot_directory = kwargs["directory"]
        plot_directory.mkdir(parents=True, exist_ok=True)
        (plot_directory / "result.pdf").write_bytes(b"test")
        return "result", "test plot"

    monkeypatch.setattr("lamet_agent.stages.renormalization._apply.render_result", render)
    context = ToolContext(
        {"metadata": {"sample_error_mode": "variance"}},
        tmp_path / "manifest.json",
        "renormalization",
        "ratio_job",
        {"strategy": "external_factor", "scheme": "ratio", "type": "apply", "normalization": False},
        {"target": "target.nc", "denominator": "denominator.nc"},
        {},
        {"aligned_inputs": {"target": target, "denominator": denominator}},
        artifact_directory,
        np.random.default_rng(1),
    )

    apply_renormalization(context)

    np.testing.assert_allclose(np.asarray(context.output.values), np.array([[1.0 + 0.5j, 2.0 - (2.0 / 3.0) * 1j]] * 4))
    assert context.output.attrs["strategy"] == "external_factor"


def test_multidimensional_ri_mom_plot_selects_gpd_and_flavor_components(tmp_path: Path, monkeypatch) -> None:
    data = EnsembleData(
        EnsembleInfo("toy", "toy", 0.1, 0.1, 32, 32, 0.2),
        "bootstrap",
        [np.ones((2, 2, 3), dtype=complex) * (sample + 1j) for sample in range(4)],
        ["gpd", "flavor", "z"],
        {"gpd": ["H", "E"], "flavor": ["u-d", "u+d"], "z": [0.0, 0.1, 0.2]},
        attrs={
            "coord_unit": "fm", "sample_error_mode": "variance", "renormalization_scheme": "ri_mom",
            "target_observable": "gpd", "xi": 0.0, "t_gev2": 0.0,
        },
    )
    curves = []
    layouts = []
    monkeypatch.setattr(_plotting, "start_plot", lambda: None)
    monkeypatch.setattr(_plotting, "errorline", lambda x, y, **kwargs: curves.append((x, y, kwargs["label"])))
    monkeypatch.setattr(_plotting, "hline", lambda *args, **kwargs: None)
    monkeypatch.setattr(_plotting, "configure_plot", lambda **kwargs: layouts.append(kwargs))
    monkeypatch.setattr(_plotting, "save_figure", lambda *paths: None)

    assert _plotting.render_result(data, directory=tmp_path, stem="result") == ("result", "Renormalized matrix element")
    assert len(curves) == 8
    assert all(len(x) == 3 and np.asarray(y).shape == (3,) for x, y, _ in curves)
    labels = [label for _, _, label in curves]
    assert any("gpd=H" in label and "flavor=u-d" in label and "Re" in label for label in labels)
    assert any("gpd=E" in label and "flavor=u+d" in label and "Im" in label for label in labels)
    assert layouts == [{
        "xlabel": _plotting.Z_FM_LABEL,
        "ylabel": _plotting.RENORMALIZED_MATRIX_ELEMENT_LABELS["both"],
        "legend": True,
        "legend_below": True,
        "title": r"$Q^2=0.00\,\mathrm{GeV}^2$, $\xi=0.00$, $a=0.10\,\mathrm{fm}$",
    }]
    assert all("Q^2=" not in label and r"\xi=" not in label for label in labels)


def test_ri_mom_plot_hides_unfitted_zero_gpd_component(tmp_path: Path, monkeypatch) -> None:
    data = EnsembleData(
        EnsembleInfo("toy", "toy", 0.1, 0.1, 32, 32, 0.2),
        "bootstrap",
        [np.ones((1, 1, 3), dtype=complex) * (sample + 1) for sample in range(4)],
        ["gpd", "flavor", "z"],
        {"gpd": ["H"], "flavor": ["u-d"], "z": [0.0, 0.1, 0.2]},
        attrs={
            "coord_unit": "fm", "sample_error_mode": "variance", "renormalization_scheme": "ri_mom",
            "target_observable": "gpd", "fitting_component": "re", "xi": 0.0, "t_gev2": 0.0,
        },
    )
    curves = []
    layouts = []
    monkeypatch.setattr(_plotting, "start_plot", lambda: None)
    monkeypatch.setattr(_plotting, "errorline", lambda x, y, **kwargs: curves.append((x, y, kwargs["label"])))
    monkeypatch.setattr(_plotting, "hline", lambda *args, **kwargs: None)
    monkeypatch.setattr(_plotting, "configure_plot", lambda **kwargs: layouts.append(kwargs))
    monkeypatch.setattr(_plotting, "save_figure", lambda *paths: None)

    _plotting.render_result(data, directory=tmp_path, stem="result")

    assert len(curves) == 1
    assert curves[0][2].endswith(", Re")
    assert layouts[0]["ylabel"] == _plotting.RENORMALIZED_MATRIX_ELEMENT_LABELS["real"]


def test_ri_mom_plot_keeps_nonzero_derived_gpd_imaginary_component(tmp_path: Path, monkeypatch) -> None:
    data = EnsembleData(
        EnsembleInfo("toy", "toy", 0.1, 0.1, 32, 32, 0.2),
        "bootstrap",
        [np.ones((1, 1, 3), dtype=complex) * (sample + 0.2j) for sample in range(4)],
        ["gpd", "flavor", "z"],
        {"gpd": ["H"], "flavor": ["u-d"], "z": [0.0, 0.1, 0.2]},
        attrs={
            "coord_unit": "fm", "sample_error_mode": "variance", "renormalization_scheme": "ri_mom",
            "target_observable": "gpd", "fitting_component": "re", "xi": 0.0, "t_gev2": 0.0,
        },
    )
    curves = []
    layouts = []
    monkeypatch.setattr(_plotting, "start_plot", lambda: None)
    monkeypatch.setattr(_plotting, "errorline", lambda x, y, **kwargs: curves.append((x, y, kwargs["label"])))
    monkeypatch.setattr(_plotting, "hline", lambda *args, **kwargs: None)
    monkeypatch.setattr(_plotting, "configure_plot", lambda **kwargs: layouts.append(kwargs))
    monkeypatch.setattr(_plotting, "save_figure", lambda *paths: None)

    _plotting.render_result(data, directory=tmp_path, stem="result")

    assert len(curves) == 2
    assert [curve[2] for curve in curves] == ["gpd=H, flavor=u-d, Re", "gpd=H, flavor=u-d, Im"]
    assert layouts[0]["ylabel"] == _plotting.RENORMALIZED_MATRIX_ELEMENT_LABELS["both"]
