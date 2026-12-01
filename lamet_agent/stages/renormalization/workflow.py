"""Deterministic renormalization job workflow."""

from __future__ import annotations

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.stages.renormalization._apply import run as apply
from lamet_agent.stages.renormalization._fit import run as fit
from lamet_agent.stages.renormalization._inspection import run as inspect


def run(context: ToolContext, _session: LlmSession) -> None:
    """Inspect and execute one explicit fit or apply job without LLM orchestration."""
    if context.params["strategy"] == "ri_mom":
        from lamet_agent.stages.renormalization._ri_mom import run as apply_ri_mom

        apply_ri_mom(context)
        return
    if context.params["strategy"] == "tmd_ratio":
        from lamet_agent.stages.renormalization._tmd import run as apply_tmd

        apply_tmd(context)
        return
    inspect(context)
    (fit if context.params["type"] == "fit" else apply)(context)


__all__ = ["run"]
