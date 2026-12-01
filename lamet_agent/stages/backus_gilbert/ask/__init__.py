"""Shared evidence and the parameter null hooks for Backus-Gilbert jobs."""

from __future__ import annotations

from typing import Any

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.stages.backus_gilbert._inspection import evidence, prepare

_CONTEXT_KEY = "backus_gilbert_scan"
_CACHE_KEY = "backus_gilbert_suggestion"


def ensure(context: ToolContext, session: LlmSession) -> None:
    """Add the parameter-scan evidence to this job's session exactly once."""
    if session.has_context(_CONTEXT_KEY):
        return
    session.add_context(_CONTEXT_KEY, evidence(prepare(context)))


def initial(context: ToolContext, session: LlmSession) -> dict[str, Any]:
    """One cached recommendation shared by the three hooks."""
    cached = context.state.get(_CACHE_KEY)
    if isinstance(cached, dict):
        return cached
    from .ask_for_bg_parameters import recommend

    result = dict(recommend(context, session))
    context.state[_CACHE_KEY] = result
    return result


def zmax(context: ToolContext, session: LlmSession) -> int:
    return int(initial(context, session)["zmax"])


def xc_bg(context: ToolContext, session: LlmSession) -> float:
    return float(initial(context, session)["xc_bg"])


def rho(context: ToolContext, session: LlmSession) -> float:
    return float(initial(context, session)["rho"])


__all__ = ["ensure", "initial", "rho", "xc_bg", "zmax"]
