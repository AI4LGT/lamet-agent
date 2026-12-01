"""Request the plateau window used for every ratio of one GPD decomposition job."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.stages.gpd_decomposition._inspection import candidates, prepare
from lamet_agent.structured import annotation_schema, validate_value


class PlateauWindowSuggestion(TypedDict):
    """Selected symmetric cut and a short physical justification."""

    tau_cut: int
    rationale: str


def recommend(context: ToolContext, session: LlmSession) -> PlateauWindowSuggestion:
    """Return one ``tau_cut`` restricted to the candidates present in the evidence."""
    prompt = Path(__file__).with_name("prompt.md").read_text(encoding="utf-8").strip()
    allowed = candidates(prepare(context).tsep)
    schema, _nullable = annotation_schema(PlateauWindowSuggestion)
    schema["properties"]["tau_cut"]["enum"] = allowed
    schema["properties"]["rationale"]["maxLength"] = 1500
    request = {
        "task": "gpd_ratio_plateau_window",
        "requested_fields": ["tau_cut", "rationale"],
        "allowed_tau_cut": allowed,
    }
    response = session.complete(
        label="GPD plateau-window recommendation",
        user_message=json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
        response_schema={"name": "gpd_plateau_window_recommendation", "schema": schema},
        ask_prompt_key="gpd_plateau_window_ask",
        ask_prompt=prompt,
    )
    if response.structured is None:
        raise RuntimeError("GPD plateau-window recommendation returned no structured response")
    result = dict(response.structured)
    validate_value(PlateauWindowSuggestion, result, "gpd_plateau_window_recommendation")
    if result["tau_cut"] not in allowed:
        raise ValueError(f"tau_cut must be one of {allowed}")
    context.state.setdefault("plateau_window_provenance", []).append(dict(result))
    return result


__all__ = ["PlateauWindowSuggestion", "recommend"]
