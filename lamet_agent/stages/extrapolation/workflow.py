"""Deterministic reference extrapolation workflows."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

import numpy as np

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.data import EnsembleData
from lamet_agent.stages.extrapolation._fit import run as fit
from lamet_agent.stages.extrapolation._inspection import run as inspect
from lamet_agent.stages.extrapolation._publish import run as publish
from lamet_agent.stages.extrapolation._systematics_budget import run as publish_budget
from lamet_agent.stages.extrapolation.physics import load_data


def select_single_candidate(candidates: Sequence[Mapping[str, Any]]) -> tuple[Any, dict[str, Any]]:
    """Return the sole fitted candidate and its unit-weight comparison record."""
    if len(candidates) != 1:
        raise ValueError("the reference extrapolation requires exactly one fitted candidate")
    candidate = candidates[0]
    spread = np.zeros_like(np.asarray(candidate["data"].mean, dtype=float))
    comparison = {
        "candidate_ids": [candidate["id"]],
        "criterion": "single_authored_model",
        "weights": [1.0],
        "between_model_sdev": spread.tolist(),
        "statistical_source": "reference sample-level fit",
        "stability_sigma": 0.0,
        "candidates": [
            {
                "candidate_id": candidate["id"],
                "terms": candidate["terms"],
                "excluded_ensembles": candidate["excluded_ensembles"],
                "chi2": candidate["chi2"],
                "dof": candidate["dof"],
                "chi2_dof": candidate["chi2_dof"],
                "Q": candidate["Q"],
                "x_fit_quality": candidate.get("x_fit_quality", []),
                "aic": candidate["aic"],
                "parameter_mean": candidate["parameter_mean"],
                "parameter_sdev": candidate["parameter_sdev"],
                "momentum_dependence": candidate["momentum_dependence"],
                "effective_priors": candidate.get("effective_priors", {}),
                "inactive_prior_overrides": candidate.get("inactive_prior_overrides", []),
                "weight": 1.0,
            }
        ],
    }
    return candidate["data"], comparison


def run(context: ToolContext, _session: LlmSession) -> None:
    """Execute a fixed reference model or authored systematics budget."""
    if context.params["operation"] == "systematics_budget":
        publish_budget(context)
        return
    if context.params["operation"] == "not_performed":
        data = load_data(context.inputs["distributions"][0])
        attrs = dict(data.attrs)
        attrs["extrapolation_status"] = "not_performed"
        attrs["extrapolation_reason"] = "single_ensemble_no_continuum_or_infinite_momentum_limit"
        output = EnsembleData(
            data.ensemble,
            data.resample,
            [sample for sample in data.values],
            list(data.dims),
            dict(data.coords),
            attrs=attrs,
            name=data.name,
        )
        output.to_netcdf(context.artifact_directory / "output.nc")
        (context.artifact_directory / "diagnostics").mkdir(exist_ok=True)
        diagnostics = {
            "status": "not_performed",
            "extrapolation_performed": False,
            "ensemble_count": 1,
            "reason": "single_ensemble_no_continuum_or_infinite_momentum_limit",
        }
        (context.artifact_directory / "diagnostics" / "extrapolation.json").write_text(
            json.dumps(diagnostics, indent=2), encoding="utf-8"
        )
        context.state["extrapolation_result"] = output
        context.finish(output, {
            "stage_id": context.stage_id,
            "job_id": context.job_id,
            "result": "single_ensemble_passthrough",
            "decisions": {"operation": "not_performed"},
            "diagnostics": diagnostics,
            "artifacts": ["output.nc", "diagnostics/extrapolation.json"],
        })
        return
    inspect(context)
    fit(context, excluded_ensembles=[])
    selected, comparison = select_single_candidate(context.state.get("extrapolation_candidates", []))
    context.state["extrapolation_selected_data"] = selected
    context.state["extrapolation_comparison"] = comparison
    publish(context)


__all__ = ["run", "select_single_candidate"]
