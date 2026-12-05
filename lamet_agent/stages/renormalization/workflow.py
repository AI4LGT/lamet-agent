"""Deterministic renormalization job workflow."""

from __future__ import annotations

from lamet_agent.agent import LlmSession, ToolContext
from lamet_agent.stages.renormalization._apply import run as apply
from lamet_agent.stages.renormalization._fit import run as fit
from lamet_agent.stages.renormalization._inspection import run as inspect


def run(context: ToolContext, _session: LlmSession) -> None:
    """Inspect and execute one explicit fit or apply job without LLM orchestration."""
    if context.params["strategy"] == "tmd_zo":
        from lamet_agent.stages.renormalization._zo import run as zo

        zo(context)
        return
    if context.params["strategy"] == "wilson_loop":
        from lamet_agent.stages.renormalization._wilson import run as wilson

        wilson(context)
        return
    if context.params["strategy"] == "tmd_ratio":
        from lamet_agent.stages.renormalization._tmd import run as apply_tmd

        apply_tmd(context)
        return
    inspect(context)
    if context.params["strategy"] == "single_spacing_self_renormalization":
        from lamet_agent.stages.renormalization._single_spacing import run as single_spacing

        single_spacing(context)
        return
    (fit if context.params["type"] == "fit" else apply)(context)


__all__ = ["run"]
