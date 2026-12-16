from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from lamet_agent.data import EnsembleData, EnsembleInfo
from lamet_agent.kernels import load_kernel, matching_kernel_id
from lamet_agent.stages._reporting import StageReportRecord
from lamet_agent.stages.matching._inspection import _context_kernel_parameters
from lamet_agent.stages.matching.contract import _kernel_parameter_issues
from lamet_agent.stages.matching.reporting import _diagnostics, write_stage_report
from lamet_agent.stages.renormalization.reporting import _prescription_label


KERNEL_ID = "quark_gpd_gi_gt_ri_mom_nlo"


def _attrs(**overrides):
    return {
        "parton": "quark",
        "target_observable": "gpd",
        "gfix": "gi",
        "kernel_operator": "gt",
        "renormalization_scheme": "ri_mom",
        "xi": 0.0,
        **overrides,
    }


def _kernel_args():
    return {
        "momentum_gev": 1.2,
        "scale_gev": 2.0,
        "lattice_spacing_fm": 0.094,
        "alpha_s": 0.4044,
        "mu_r_lattice": 1.95145938007,
        "pz_r_lattice": 1.0471975512,
    }


def test_resolver_selects_ri_mom_kernel_from_scheme():
    assert matching_kernel_id(_attrs(), order="nlo") == KERNEL_ID


@pytest.mark.parametrize("scheme", ["ri_mom", "hybrid"])
@pytest.mark.parametrize("polarization", ["helicity", "transversity"])
def test_resolver_rejects_unsupported_polarized_gpd_kernels(scheme, polarization):
    with pytest.raises(ValueError, match="unpolarized vector data only"):
        matching_kernel_id(_attrs(renormalization_scheme=scheme, polarization=polarization), order="nlo")


@pytest.mark.parametrize(("order", "resummation"), [("nnlo", ""), ("nlo", "rgr")])
def test_resolver_rejects_unsupported_ri_mom_order_and_resummation(order, resummation):
    with pytest.raises(ValueError, match="RI/MOM GPD matching supports"):
        matching_kernel_id(_attrs(), order=order, resummation=resummation)


@pytest.mark.parametrize(
    "attrs",
    [
        _attrs(xi=0.1),
        _attrs(target_observable="pdf"),
        _attrs(gfix="cg"),
        _attrs(kernel_operator="g0"),
    ],
)
def test_resolver_rejects_ri_mom_outside_zero_xi_gpd_support(attrs):
    with pytest.raises(ValueError, match="quark GI gamma-t inputs at xi=0 only"):
        matching_kernel_id(attrs, order="nlo")


@pytest.mark.parametrize("mode", ["inverse", "first_order"])
def test_full_grid_plus_prescription_is_kept_before_output_row_selection(mode):
    kernel = load_kernel(KERNEL_ID)
    x_in = np.linspace(-1.0, 1.0, 40)
    args = _kernel_args()
    full = kernel(x_in, x_in, inversion=mode, **args)
    selected_x = x_in[7:33]
    selected = kernel(selected_x, x_in, inversion=mode, **args)
    np.testing.assert_allclose(selected, full[7:33], rtol=0.0, atol=1e-13)

    exterior = (np.abs(x_in) >= 0.5).astype(float)
    interior = np.abs(selected_x) < 0.5
    assert np.max(np.abs((selected @ exterior)[interior])) > 1e-4
    np.testing.assert_allclose(selected @ exterior, (full @ exterior)[7:33], atol=1e-13)
    matching = np.linalg.inv(full) if mode == "inverse" else 2 * np.eye(len(x_in)) - full
    np.testing.assert_allclose(matching.sum(axis=0), np.ones(len(x_in)), rtol=0.0, atol=2e-12)


def test_first_order_is_i_minus_c_and_scale_is_converted_from_gev_and_fm():
    kernel = load_kernel(KERNEL_ID)
    x = np.linspace(-1.0, 1.0, 40)
    inverse = kernel(x, x, **_kernel_args())
    first_order = kernel(x, x, inversion="first_order", **_kernel_args())
    matching = np.linalg.inv(inverse)
    np.testing.assert_allclose(first_order, 2.0 * np.eye(len(x)) - matching, rtol=0.0, atol=2e-12)

    changed = kernel(x, x, scale_gev=4.0, **{k: v for k, v in _kernel_args().items() if k != "scale_gev"})
    assert not np.allclose(inverse, changed)


def test_grid_and_ri_scale_domain_are_enforced():
    kernel = load_kernel(KERNEL_ID)
    with pytest.raises(ValueError, match="both signs"):
        kernel(np.array([0.25, 0.75]), np.array([0.25, 0.75]), **_kernel_args())
    with pytest.raises(ValueError, match="x=0"):
        kernel(np.array([-1.0, 0.0, 1.0]), np.array([-1.0, 0.0, 1.0]), **_kernel_args())
    with pytest.raises(ValueError, match="r=.*> 1"):
        kernel(
            np.array([-1.0, 1.0]),
            np.array([-1.0, 1.0]),
            mu_r_lattice=0.5,
            pz_r_lattice=1.0,
            **{k: v for k, v in _kernel_args().items() if k not in {"mu_r_lattice", "pz_r_lattice"}},
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        kernel(np.array([-1.0, 1.0]), np.array([1.0, -1.0]), **_kernel_args())


def test_ri_mom_inspection_validates_and_binds_subtraction_point():
    scales = {"mu_r_lattice": 1.95145938007, "pz_r_lattice": 1.0471975512}
    zero_xi = SimpleNamespace(attrs=_attrs(ri_mom_projector="pslash", **scales))
    assert _context_kernel_parameters(zero_xi, KERNEL_ID, {}) == scales
    assert _context_kernel_parameters(zero_xi, KERNEL_ID, {"skewness": 0.0}) == scales
    with pytest.raises(ValueError, match="xi=0"):
        _context_kernel_parameters(zero_xi, KERNEL_ID, {"skewness": 0.1})
    with pytest.raises(ValueError, match="conflicts"):
        _context_kernel_parameters(zero_xi, KERNEL_ID, {"mu_r_lattice": 2.0})
    zero_xi.attrs["ri_mom_projector"] = "gamma-t"
    with pytest.raises(ValueError, match="pslash"):
        _context_kernel_parameters(zero_xi, KERNEL_ID, {})


@pytest.mark.parametrize(
    ("scheme", "channel", "projection", "accepted"),
    [
        ("hybrid", "valence", "post_ft_signed_y", True),
        ("hybrid", "full", "", False),
        ("hybrid", "valence", "full_complex", False),
        ("ri_mom", "u-d", "", True),
        ("ri_mom", "u-d", "post_ft_signed_y", False),
        ("ri_mom", ["u-d", "u+d"], "", False),
        ("ri_mom", "u+d", "", False),
    ],
)
def test_gpd_scalar_matching_requires_projected_valence_or_isovector_channel(
    monkeypatch, tmp_path, scheme, channel, projection, accepted
):
    from lamet_agent.agent import ToolContext
    from lamet_agent.stages.matching import _inspection

    if scheme == "hybrid":
        attrs = _attrs(
            renormalization_scheme=scheme,
            zs_fm=0.1,
            sector=channel,
            gpd_projection_mode=projection,
        )
        dims, coords = ["x"], {"x": [-0.75, -0.25, 0.25, 0.75]}

        def kernel(
            x_out: np.ndarray,
            x_in: np.ndarray,
            *,
            momentum_gev: float,
            scale_gev: float,
            zs_fm: float,
        ) -> np.ndarray:
            return None

    else:
        attrs = _attrs(
            renormalization_scheme=scheme,
            gpd_projection_mode=projection,
            ri_mom_projector="pslash",
            mu_r_lattice=1.95145938007,
            pz_r_lattice=1.0471975512,
        )
        flavors = channel if isinstance(channel, list) else [channel]
        dims, coords = ["gpd", "flavor", "x"], {
            "gpd": ["H", "E"],
            "flavor": flavors,
            "x": [-0.75, -0.25, 0.25, 0.75],
        }

        def kernel(
            x_out: np.ndarray,
            x_in: np.ndarray,
            *,
            momentum_gev: float,
            scale_gev: float,
            mu_r_lattice: float,
            pz_r_lattice: float,
        ) -> np.ndarray:
            return None

    attrs.update(
        source_component="re",
        output_component="re",
        momentum_gev=1.2,
    )
    values = np.ones((2, 4)) if scheme == "hybrid" else np.ones((2, 2, len(coords["flavor"]), 4))
    data = EnsembleData(None, "bootstrap", list(values), dims, coords, attrs=attrs)
    context = ToolContext(
        {"metadata": {"workers": 1}},
        tmp_path / "manifest.json",
        "perturbative_matching",
        "match",
        {"order": "nlo", "mu": 2.0, "lc_x_ls": coords["x"], "kernel_parameters": {}},
        {"quasi": data},
        {},
        {},
        tmp_path,
        np.random.default_rng(1),
    )
    monkeypatch.setattr(_inspection, "load_kernel", lambda *args, **kwargs: kernel)
    monkeypatch.setattr(_inspection, "load_kernel_document", lambda *args, **kwargs: "formula")

    if accepted:
        _inspection.run(context)
        assert context.params["kernel_id"] == (
            "quark_gpd_gi_gt_ri_mom_nlo" if scheme == "ri_mom" else "quark_pdf_gi_gt_hybrid_nlo"
        )
    else:
        reason = "full signed distribution" if scheme == "ri_mom" else "upstream valence projection or flavor='u-d'"
        with pytest.raises(ValueError, match=reason):
            _inspection.run(context)


def test_matching_inspection_accepts_sliced_isovector_gpd_flavor(monkeypatch, tmp_path):
    from lamet_agent.agent import ToolContext
    from lamet_agent.stages.matching import _apply, _inspection

    attrs = _attrs(
        ri_mom_projector="pslash",
        mu_r_lattice=1.95145938007,
        pz_r_lattice=1.0471975512,
        gpd_flavor="u-d",
        source_component="re",
        output_component="re",
        momentum_gev=1.2,
    )
    quasi = EnsembleData(
        EnsembleInfo("synthetic", "a09", 0.09, 0.09, 64, 128, 0.14),
        "bootstrap",
        [np.ones((2, 4)), np.ones((2, 4))],
        ["gpd", "x"],
        {"gpd": ["H", "E"], "x": [-0.75, -0.25, 0.25, 0.75]},
        attrs=attrs,
    )

    def kernel(
        x_out: np.ndarray,
        x_in: np.ndarray,
        *,
        momentum_gev: float,
        scale_gev: float,
        mu_r_lattice: float,
        pz_r_lattice: float,
        lattice_spacing_fm: float,
    ) -> np.ndarray:
        assert lattice_spacing_fm == quasi.ensemble.a_s
        assert momentum_gev == 1.2 and scale_gev == 2.0
        return np.eye(len(x_out), len(x_in))

    monkeypatch.setattr(_inspection, "load_kernel", lambda *args, **kwargs: kernel)
    monkeypatch.setattr(_inspection, "load_kernel_document", lambda *args, **kwargs: "formula")
    context = ToolContext(
        {"metadata": {"workers": 1, "sample_error_mode": "variance"}},
        tmp_path / "manifest.json",
        "perturbative_matching",
        "match",
        {
            "order": "nlo", "mu": 2.0, "lc_x_ls": quasi.coords["x"],
            "kernel_parameters": {"lattice_spacing_fm": 0.1, "momentum_gev": 1.9, "scale_gev": 3.0},
        },
        {"quasi": quasi},
        {},
        {},
        tmp_path,
        np.random.default_rng(1),
    )

    _inspection.run(context)
    assert context.params["kernel_id"] == KERNEL_ID
    _apply.run(context)
    assert context.output.attrs["lattice_spacing_fm"] == quasi.ensemble.a_s
    assert "lattice_spacing_fm" not in json.loads(context.output.attrs["kernel_parameters"])


def test_kernel_uses_the_existing_signature_contract():
    kernel = load_kernel(KERNEL_ID)
    parameters = {
        "alpha_s": 0.4044,
        "mu_r_lattice": 1.95145938007,
        "pz_r_lattice": 1.0471975512,
        "inversion": "first_order",
        "lattice_spacing_fm": 0.094,
    }
    assert not _kernel_parameter_issues(kernel, parameters)


@pytest.mark.parametrize(
    ("scheme", "kernel_id", "xi"),
    [("ri_mom", KERNEL_ID, 0.0), ("ratio", "quark_gpd_gi_gt_ratio_nlo", 0.2),
     ("hybrid", "quark_pdf_gi_gt_hybrid_nlo", 0.0)],
)
def test_gpd_multidimensional_output_is_reported_without_collapsing_components(tmp_path, scheme, kernel_id, xi):
    x = np.linspace(-1.0, 1.0, 8)
    values = np.ones((2, 2, 1, len(x)))
    attrs = {
        "kernel_id": kernel_id,
        "renormalization_scheme": scheme,
        "momentum_gev": 1.2,
        "xi": xi,
        "target_observable": "gpd",
        "source_component": "re",
        "output_component": "re",
        "sample_error_mode": "variance",
    }
    quasi = EnsembleData(
        None,
        "bootstrap",
        list(values),
        ["gpd", "flavor", "x"],
        {"gpd": ["H", "E"], "flavor": ["u-d"], "x": list(x)},
        attrs=attrs,
    )
    matched_attrs = dict(attrs)
    if scheme == "ri_mom":
        matched_attrs.update(
            renormalization_scheme="msbar",
            input_renormalization_scheme="ri_mom",
            output_renormalization_scheme="msbar",
        )
    matched = EnsembleData(
        None,
        "bootstrap",
        list(values),
        ["gpd", "flavor", "x"],
        {"gpd": ["H", "E"], "flavor": ["u-d"], "x": list(x)},
        attrs=matched_attrs,
    )
    item = StageReportRecord(
        "gpd_match",
        {"mu": 2.0, "order": "nlo", "kernel_parameters": {}},
        {"quasi": quasi},
        matched,
        {"artifacts": []},
        tmp_path,
    )

    assert _diagnostics(item) == (None, None, None)
    text = write_stage_report(records=(item,), artifact_directory=tmp_path).read_text(encoding="utf-8")
    if scheme == "ri_mom":
        assert "RI'/MOM pslash projector" in text
        assert "input renormalization scheme | `ri_mom`" in text
        assert "output renormalization scheme | `msbar`" in text
    if scheme == "hybrid":
        assert "use the existing quark-PDF coefficient" in text
    assert "quasi partial integral | matched partial integral" in text
    assert "| n/a | n/a | n/a |" in text
    assert "retained by channel" in text


@pytest.mark.parametrize("window", [{"start": -0.25, "stop": 0.75}, [0.1], [0.1, 0.2]])
def test_matching_plot_slices_gpd_flavor_and_preserves_non_x_units(tmp_path, monkeypatch, window):
    from lamet_agent.agent import ToolContext
    from lamet_agent.stages.matching import _apply

    x = [-0.75, -0.25, 0.25, 0.75]
    values = np.arange(2 * 2 * 2 * len(x), dtype=float).reshape(2, 2, 2, len(x))
    quasi = EnsembleData(
        None,
        "bootstrap",
        list(values),
        ["gpd", "flavor", "x"],
        {"gpd": ["H", "E"], "flavor": ["u-d", "u+d"], "x": x},
        attrs={
            "renormalization_scheme": "ratio",
            "momentum_gev": 1.2,
            "target_observable": "gpd",
            "source_component": "re",
            "output_component": "re",
            "xi": 0.0,
            "t_gev2": -0.4,
            "sample_error_mode": "variance",
            "units": json.dumps(
                {
                    "values": "dimensionless",
                    "gpd": "dimensionless",
                    "flavor": "dimensionless",
                    "x": "dimensionless",
                    "z": "fm",
                }
            ),
        },
        name="gpd_h_e",
    )
    curves = []
    layouts = []
    kernel_grids = []
    monkeypatch.setattr(_apply, "start_plot", lambda: None)
    monkeypatch.setattr(_apply, "hline", lambda *args, **kwargs: None)
    for draw in ("errorband", "errorline"):
        monkeypatch.setattr(
            _apply, draw, lambda x_values, y_values, **kwargs: curves.append((kwargs["label"], x_values, y_values))
        )
    monkeypatch.setattr(_apply, "configure_plot", lambda **kwargs: layouts.append(kwargs))
    monkeypatch.setattr(_apply, "save_figure", lambda *paths: None)
    context = ToolContext(
        {"metadata": {"sample_error_mode": "variance"}},
        tmp_path / "manifest.json",
        "matching",
        "gpd_match",
        {
            "kernel_id": "identity", "order": "nlo", "resummation": "", "mu": 2.0,
            "lc_x_ls": window, "kernel_parameters": {},
        },
        {},
        {},
        {
            "kernel": lambda x_out, x_in, *, momentum_gev, scale_gev: kernel_grids.append((x_out, x_in))
            or np.eye(len(x_out), len(x_in)),
            "quasi": quasi,
        },
        tmp_path,
        np.random.default_rng(1),
    )

    def finish(output, summary):
        context.output = output
        context.summary = summary

    context.finish = finish

    _apply.run(context)

    expected_x = [-0.25, 0.25, 0.75] if isinstance(window, dict) else window
    assert len(curves) == (8 if isinstance(window, dict) else 4)
    assert all(
        np.asarray(x_values).shape == (len(expected_x),) and np.asarray(y_values).shape == (len(expected_x),)
        for _, x_values, y_values in curves
    )
    np.testing.assert_array_equal(kernel_grids[0][0], expected_x)
    np.testing.assert_array_equal(kernel_grids[0][1], x)
    assert layouts[0]["xlim"] == pytest.approx(
        (expected_x[0], expected_x[-1]) if len(expected_x) > 1 else (0.09, 0.11)
    )
    assert layouts[0]["legend_below"] is True
    assert "$Q^2=0.40" in layouts[0]["title"]
    assert any("gpd=H" in label and "flavor=u-d" in label for label, _, _ in curves)
    assert any("gpd=E" in label and "flavor=u+d" in label for label, _, _ in curves)
    assert all("Q^2" not in label and r"\xi=" not in label for label, _, _ in curves)
    units = json.loads(context.output.attrs["units"])
    assert units == {"values": "dimensionless", "gpd": "dimensionless", "flavor": "dimensionless", "x": "dimensionless"}


def test_ri_mom_external_factor_report_is_not_called_a_denominator():
    ri_mom = SimpleNamespace(params={"strategy": "external_factor", "scheme": "ri_mom"})
    ratio = SimpleNamespace(params={"strategy": "external_factor", "scheme": "ratio"})
    assert _prescription_label(ri_mom) == "External RI'/MOM Z(z) factor"
    assert _prescription_label(ratio) == "External denominator, ratio"
