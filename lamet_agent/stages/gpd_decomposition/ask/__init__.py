"""Shared evidence and the plateau-window null hook for GPD decomposition jobs."""

from __future__ import annotations

from typing import Any

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.stages.gpd_decomposition._inspection import evidence, prepare

_CONTEXT_KEY = "gpd_plateau_ratio_data"
_CACHE_KEY = "gpd_plateau_window_suggestion"


def ensure(context: ToolContext, session: LlmSession) -> None:
    """Add the ratio and window-quality evidence to this job's session exactly once."""
    if session.has_context(_CONTEXT_KEY):
        return
    session.add_context(_CONTEXT_KEY, evidence(prepare(context)))


def initial(context: ToolContext, session: LlmSession) -> dict[str, Any]:
    """Return one cached plateau-window recommendation."""
    cached = context.state.get(_CACHE_KEY)
    if isinstance(cached, dict):
        return cached
    from .ask_for_plateau_window import recommend

    result = dict(recommend(context, session))
    context.state[_CACHE_KEY] = result
    return result


def tau_cut(context: ToolContext, session: LlmSession) -> int:
    """Null hook for ``tau_cut``."""
    return int(initial(context, session)["tau_cut"])


__all__ = ["ensure", "initial", "tau_cut"]
