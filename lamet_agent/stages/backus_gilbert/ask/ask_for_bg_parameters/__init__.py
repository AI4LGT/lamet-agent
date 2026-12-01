"""Request zmax, xc_bg and rho for one Backus-Gilbert job."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.stages.backus_gilbert._inspection import prepare
from lamet_agent.structured import annotation_schema, validate_value


class BgParameterSuggestion(TypedDict):
    """Selected Backus-Gilbert parameters and a short justification."""

    zmax: int
    xc_bg: float
    rho: float
    rationale: str


def recommend(context: ToolContext, session: LlmSession) -> BgParameterSuggestion:
    prompt = Path(__file__).with_name("prompt.md").read_text(encoding="utf-8").strip()
    prepared = prepare(context)
    schema, _nullable = annotation_schema(BgParameterSuggestion)
    schema["properties"]["zmax"]["enum"] = prepared.zmax_candidates
    schema["properties"]["xc_bg"]["enum"] = prepared.xc_candidates
    schema["properties"]["rho"]["enum"] = prepared.rho_candidates
    schema["properties"]["rationale"]["maxLength"] = 1500
    request = {
        "task": "backus_gilbert_parameters",
        "requested_fields": ["zmax", "xc_bg", "rho", "rationale"],
        "allowed": {"zmax": prepared.zmax_candidates, "xc_bg": prepared.xc_candidates,
                    "rho": prepared.rho_candidates},
    }
    response = session.complete(
        label="Backus-Gilbert parameter recommendation",
        user_message=json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
        response_schema={"name": "backus_gilbert_parameter_recommendation", "schema": schema},
        ask_prompt_key="backus_gilbert_parameter_ask",
        ask_prompt=prompt,
    )
    if response.structured is None:
        raise RuntimeError("Backus-Gilbert parameter recommendation returned no structured response")
    result = dict(response.structured)
    validate_value(BgParameterSuggestion, result, "backus_gilbert_parameter_recommendation")
    if result["zmax"] not in prepared.zmax_candidates:
        raise ValueError(f"zmax must be one of {prepared.zmax_candidates}")
    if float(result["xc_bg"]) not in prepared.xc_candidates or float(result["rho"]) not in prepared.rho_candidates:
        raise ValueError("xc_bg and rho must be chosen from the listed candidates")
    context.state.setdefault("bg_parameter_provenance", []).append(dict(result))
    return result


__all__ = ["BgParameterSuggestion", "recommend"]
