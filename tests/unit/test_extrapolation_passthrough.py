"""Single-ensemble handoff through the standard extrapolation stage."""

from pathlib import Path

import numpy as np

from lamet_agent.agent import ToolContext
from lamet_agent.contract import CheckContext
from lamet_agent.data import EnsembleData, EnsembleInfo
from lamet_agent.stages.extrapolation.contract import check_extrapolation_relations
from lamet_agent.stages.extrapolation.workflow import run


def test_not_performed_requires_exactly_one_distribution():
    context = CheckContext(
        {},
        "extrapolation",
        "single_ensemble",
        {"operation": "not_performed"},
        {"distributions": ["first", "second"]},
    )

    issue = check_extrapolation_relations(context)

    assert issue is not None
    assert issue.path == "distributions"
    assert "exactly one" in issue.message


def test_not_performed_preserves_samples_through_extrapolation_stage(tmp_path: Path):
    values = [np.asarray([1.0 + 2.0j, 3.0 - 4.0j]), np.asarray([2.0 + 1.0j, 4.0 - 3.0j])]
    data = EnsembleData(
        EnsembleInfo("test", "single", 0.09, 0.09, 64, 64, 0.14),
        "bootstrap",
        values,
        ["x"],
        {"x": [-0.5, 0.5]},
        attrs={"momentum_gev": 2.0, "renormalization_scheme": "ri_mom"},
    )
    artifact_directory = tmp_path / "extrapolation"
    artifact_directory.mkdir()
    context = ToolContext(
        {"metadata": {"sample_error_mode": "covariance", "workers": 1}},
        tmp_path / "manifest.json",
        "extrapolation",
        "single_ensemble",
        {"operation": "not_performed"},
        {"distributions": [data]},
        {},
        {},
        artifact_directory,
        np.random.default_rng(1),
    )

    run(context, None)

    np.testing.assert_array_equal(context.output.values, data.values)
    assert context.output.coords == data.coords
    assert context.output.attrs["extrapolation_status"] == "not_performed"
    assert context.summary["result"] == "single_ensemble_passthrough"
    assert context.summary["diagnostics"]["extrapolation_performed"] is False
    assert (artifact_directory / "output.nc").is_file()
    assert (artifact_directory / "diagnostics" / "extrapolation.json").is_file()
