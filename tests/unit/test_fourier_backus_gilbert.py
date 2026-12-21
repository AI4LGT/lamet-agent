import numpy as np
import pytest
from scipy.integrate import quad

from lamet_agent.contract import CheckContext
from lamet_agent.data import EnsembleData, EnsembleInfo
from lamet_agent.kernels.implementation import HBAR_C_GEV_FM
from lamet_agent.stages.matching.physics import select_output_component
from lamet_agent.stages.fourier_transform.contract import check_fourier_ranges
from lamet_agent.stages.fourier_transform.physics import backus_gilbert_transform


def bg_data(z):
    ensemble = EnsembleInfo("test", "a", 0.1, 0.1, 32, 64, 0.3)
    values = [np.exp(-np.asarray(z) * 0.4) * (1 + 0.01 * i) + 0.03j * np.asarray(z) for i in range(4)]
    return EnsembleData(
        ensemble,
        "bootstrap",
        values,
        ["z"],
        {"z": list(z)},
        attrs={"coord_unit": "fm", "momentum_gev": 1.2, "sample_error_mode": "variance"},
    )


def test_backus_gilbert_uses_physical_phase_and_keeps_provenance():
    result, diagnostics = backus_gilbert_transform(bg_data([0.0, 0.1, 0.2, 0.3]), [-0.2, 0.0, 0.2])
    assert result.dims == ["x"]
    assert result.attrs["momentum_gev"] == 1.2
    assert result.attrs["fourier_method"] == "backus_gilbert"
    assert result.attrs["coord_unit"] == "dimensionless"
    assert result.attrs["source_component"] == "both"
    assert result.attrs["output_component"] == "both"
    assert result.attrs["z_lattice_integer_compatibility"] == 1
    assert diagnostics["n_z"] == 4
    assert np.all(np.isfinite(result.values))
    assert select_output_component(result) is result


def test_backus_gilbert_output_serializes_netcdf(tmp_path):
    result, _ = backus_gilbert_transform(bg_data([0.0, 0.1, 0.2, 0.3]), [-0.2, 0.0, 0.2])
    output = tmp_path / "bg.nc"

    result.to_netcdf(output)
    restored = EnsembleData.from_netcdf(output)

    assert restored.attrs["z_lattice_integer_compatibility"] == 1


def test_backus_gilbert_zmax_uses_only_the_requested_lattice_separations():
    data = bg_data([0.0, 0.1, 0.2, 0.3])
    limited, diagnostics = backus_gilbert_transform(data, [-0.2, 0.0, 0.2], zmax=2)
    reference, _ = backus_gilbert_transform(bg_data([0.0, 0.1, 0.2]), [-0.2, 0.0, 0.2])
    np.testing.assert_allclose(limited.values, reference.values)
    assert limited.attrs["bg_zmax_lattice"] == 2.0
    assert limited.attrs["bg_zmax_effective_lattice"] == 2.0
    assert diagnostics["n_z_input"] == 4
    assert diagnostics["n_z"] == 3


def test_backus_gilbert_records_requested_and_effective_zmax():
    result, diagnostics = backus_gilbert_transform(bg_data([0.0, 0.1, 0.2, 0.3]), [-0.2, 0.0, 0.2], zmax=9)
    assert result.attrs["bg_zmax_lattice"] == 9.0
    assert np.isclose(result.attrs["bg_zmax_effective_lattice"], 3.0)
    assert diagnostics["zmax_lattice"] == 9.0
    assert np.isclose(diagnostics["zmax_effective_lattice"], 3.0)


def test_backus_gilbert_contract_rejects_x_outside_kernel_support():
    context = CheckContext(
        manifest={},
        stage_id="fourier_transform",
        job_id="bg",
        params={
            "method": "backus_gilbert",
            "quasi_y_ls": [-1.01, 0.0, 1.0],
            "xc_bg": 1.0,
        },
        inputs={},
    )
    issue = check_fourier_ranges(context)
    assert issue is not None
    assert issue.path == "xc_bg"


def test_backus_gilbert_contract_accepts_pr_q200_x_support_boundary():
    context = CheckContext(
        manifest={},
        stage_id="fourier_transform",
        job_id="bg",
        params={
            "method": "backus_gilbert",
            "quasi_y_ls": {"start": -1.505, "stop": 1.495, "num": 301},
            "xc_bg": 1.505,
        },
        inputs={},
    )
    issue = check_fourier_ranges(context)
    assert issue is None


def test_backus_gilbert_x_boundary_uses_zero_padded_reference_row(monkeypatch):
    monkeypatch.setattr(np.linalg, "solve", lambda _matrix, rhs: np.ones_like(rhs))
    result, _ = backus_gilbert_transform(
        bg_data([0.0, 0.1, 0.2, 0.3]), [-1.505, -1.5, 1.5, 1.505], xc=1.505, rho=0.001
    )
    assert result.coords["x"] == [-1.505, -1.5, 1.5, 1.505]
    assert np.all(np.isfinite(result.values))
    np.testing.assert_allclose(result.values[:, [0, 3]], 0.5 * result.values[:, [1, 2]])


def test_backus_gilbert_preserves_non_z_gpd_dimensions_and_coordinates():
    ensemble = EnsembleInfo("test", "a", 0.1, 0.1, 32, 64, 0.3)
    z = [0.0, 0.1, 0.2, 0.3]
    coords = {"gpd": [-0.2, 0.2], "case": [0, 1], "flavor": ["u", "d"], "z": z}
    values = [np.ones((2, 2, 2, 4), dtype=complex) * (1 + i * 0.1) for i in range(3)]
    data = EnsembleData(
        ensemble,
        "bootstrap",
        values,
        ["gpd", "case", "flavor", "z"],
        coords,
        attrs={"coord_unit": "fm", "momentum_gev": 1.2},
    )
    result, diagnostics = backus_gilbert_transform(data, [-0.1, 0.0, 0.1])
    assert result.dims == ["gpd", "case", "flavor", "x"]
    assert result.coords == {"gpd": [-0.2, 0.2], "case": [0, 1], "flavor": ["u", "d"], "x": [-0.1, 0.0, 0.1]}
    assert result.values.shape == (3, 2, 2, 2, 3)
    assert diagnostics["n_z"] == 4


def test_backus_gilbert_x_zero_keeps_reference_half_grid_index(monkeypatch):
    monkeypatch.setattr(np.linalg, "solve", lambda _matrix, rhs: np.ones_like(rhs))
    data = bg_data([0.0, 0.1, 0.2, 0.3])
    result, _ = backus_gilbert_transform(data, [0.0])
    nu = 1.2 * np.asarray(data.coords["z"]) / HBAR_C_GEV_FM
    u_cos = np.asarray([quad(lambda y: np.cos(n * y), 0.0, 3.0)[0] for n in nu])
    u_sin = np.asarray([quad(lambda y: np.sin(n * y), 0.0, 3.0)[0] for n in nu])
    a_cos = np.ones_like(u_cos) / np.dot(np.ones_like(u_cos), u_cos)
    a_sin = np.ones_like(u_sin) / np.dot(np.ones_like(u_sin), u_sin)
    values = np.asarray(data.values)
    expected = np.sum(0.5 * values.real * a_cos - 0.5 * values.imag * a_sin, axis=-1)
    np.testing.assert_allclose(result.values[:, 0], expected, rtol=1e-12, atol=1e-14)


def test_bg_rejects_fractional_coordinates_before_reconstructing():
    import pytest

    with pytest.raises(ValueError, match="consecutive integer"):
        backus_gilbert_transform(bg_data([0, 0.15, 0.25]), [-0.1, 0.1])


@pytest.mark.parametrize("final_mode, dtype", [(2, float), (3, np.float64), (3, np.float32)])
def test_gpd_bg_plot_uses_shared_kinematic_label(tmp_path, monkeypatch, final_mode, dtype):
    import json

    from lamet_agent.agent import ToolContext
    from lamet_agent.data import EnsembleData, EnsembleInfo
    from lamet_agent.stages.fourier_transform import workflow
    import lamet_agent.plotting as plotting

    ensemble = EnsembleInfo("toy", "toy", 0.1, 0.1, 32, 64, 0.2)
    z = [0.0, 0.1, 0.2]
    pz = 0.5 * (2 + final_mode) * ensemble.k_s
    xi = (2 - final_mode) / (2 + final_mode)
    initial_energy = np.sqrt(ensemble.m_pi**2 + (2 * ensemble.k_s) ** 2)
    final_energy = np.sqrt(ensemble.m_pi**2 + (final_mode * ensemble.k_s) ** 2)
    t_gev2 = dtype((final_energy - initial_energy) ** 2 - ((final_mode - 2) * ensemble.k_s) ** 2)
    source = EnsembleData(
        ensemble,
        "bootstrap",
        [np.ones((1, 1, len(z)), dtype=complex) for _ in range(3)],
        ["gpd", "flavor", "z"],
        {"gpd": ["H"], "flavor": ["u-d"], "z": z},
        attrs={
            "coord_unit": "fm",
            "source_momentum": json.dumps([0, 0, 2]),
            "sink_momentum": json.dumps([0, 0, final_mode]),
            "momentum_gev": pz,
            "Pz_gev": 100.0,
            "phase_transfer_gpd": "barpsi_at_0",
            "t_gev2": t_gev2,
            "target_observable": "gpd",
            "source_component": "both",
        },
    )
    captured = {}

    def transform(data, x, **_kwargs):
        captured["data"] = data
        output = EnsembleData(
            data.ensemble,
            data.resample,
            [np.ones((1, 1, len(x))) for _ in range(3)],
            ["gpd", "flavor", "x"],
            {"gpd": ["H"], "flavor": ["u-d"], "x": list(x)},
            attrs={
                **data.attrs,
                "output_component": "both",
                "momentum_gev": data.attrs["momentum_gev"],
                "bg_phase": "x*Pz[GeV]*z[fm]/hbarc",
                "bg_zmax_lattice": 2.0,
                "bg_zmax_effective_lattice": 2.0,
                "bg_xc": 1.0,
                "bg_rho": 0.001,
            },
        )
        return output, {"resolution_spread_mean": 0.1}

    monkeypatch.setattr(workflow, "backus_gilbert_transform", transform)
    curves = []
    layouts = []
    monkeypatch.setattr(plotting, "start_plot", lambda: None)
    monkeypatch.setattr(plotting, "errorband", lambda x, y, **kwargs: curves.append((x, kwargs["label"])))
    monkeypatch.setattr(plotting, "series_color", lambda index: f"c{index}")
    monkeypatch.setattr(plotting, "configure_plot", lambda **kwargs: layouts.append(kwargs))
    monkeypatch.setattr(plotting, "save_figure", lambda *paths: None)
    context = ToolContext(
        {"metadata": {"target_observable": "gpd", "sample_error_mode": "variance"}},
        tmp_path / "manifest.json",
        "fourier_transform",
        "gpd_bg",
        {
            "method": "backus_gilbert",
            "phase_transfer_gpd": "barpsi_at_0",
            "gpd_component": "all",
            "gpd_flavor": "all",
            "quasi_y_ls": [-0.2, 0.0, 0.2],
            "zmax": 2,
            "xc_bg": 1.0,
            "rho": 0.001,
        },
        {"input": source},
        {},
        {},
        tmp_path,
        np.random.default_rng(1),
    )
    context.finish = lambda output, summary: captured.update(output=output, summary=summary)

    workflow.run(context, None)

    assert source.attrs["Pz_gev"] == 100.0
    assert captured["data"].coords["z"] == z
    assert captured["data"].attrs["momentum_gev"] == pytest.approx(pz)
    assert captured["data"].attrs["Pz_gev"] == pytest.approx(pz)
    assert captured["data"].attrs["xi"] == pytest.approx(xi)
    assert captured["data"].attrs["t_gev2"] == t_gev2
    assert len(curves) == 2 and curves[1][1] is None
    np.testing.assert_array_equal(curves[0][0], [-0.2])
    np.testing.assert_array_equal(curves[1][0], [0.0, 0.2])
    assert "BG" in curves[0][1] and "Re" in curves[0][1] and "Im" in curves[0][1]
    assert layouts == [{
        "xlabel": r"$x$",
        "ylabel": "quasi-GPD",
        "legend": True,
        "legend_below": True,
        "title": rf"$Q^2={format(-t_gev2, '.3g') if t_gev2 else '0.00'}\,\mathrm{{GeV}}^2$, $\xi={xi:.2f}$, $a=0.10\,\mathrm{{fm}}$",
    }]
