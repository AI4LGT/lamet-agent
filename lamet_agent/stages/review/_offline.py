"""Publish the standard Review artifacts using local numerical evidence."""

from __future__ import annotations

import json

from lamet_agent.agent import ToolContext
from lamet_agent.stages.review.tools.write_review import run as write_review


def run(context: ToolContext) -> None:
    bundle = context.state["review_bundle"]
    consistency = context.state["consistency"]
    chinese = context.params["report_language"] == "ch"
    counts = ", ".join(f"{name} = {value}" for name, value in consistency["counts"].items())
    routes = " → ".join(item["stage_id"] for item in bundle["stage_reports"])
    metrics = [
        (job_id, name, value)
        for job_id, summary in bundle["review_summaries"].items()
        if summary.get("stage_id") == "correlator_analysis"
        and summary.get("physical_metadata", {}).get("target_observable") == "gpd"
        for name, value in summary.get("fit_quality", {}).items()
        if name in ("candidate_min_Q", "candidate_q_min", "candidate_quality_passed", "n_failed_samples")
    ]
    coverage = ""
    if metrics:
        label = "GPD 关联函数拟合质量" if chinese else "GPD correlator fit quality"
        rows = [f"**{label}**", "", "| Job | Diagnostic | Value |", "| --- | --- | ---: |"]
        rows.extend(f"| `{job}` | `{name}` | {value} |" for job, name, value in metrics)
        coverage = "\n".join(rows) + "\n\n"
    selection = {"max_papers": context.params["max_papers"], "selected": []}
    (context.artifact_directory / "literature_selection.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )
    context.state.update(selected_papers=[], literature_artifacts=[])
    write_review(
        context,
        title="离线数值 Review" if chinese else "Offline numerical Review",
        scope_and_provenance=(
            "本地生成的数值产物与运行溯源。" if chinese else "Locally generated results and provenance."
        ),
        workflow_summary=routes,
        data_and_parameter_coverage=coverage,
        consistency_analysis=f"{counts}\n\n[`consistency.json`](consistency.json)",
        physical_analysis=(
            "物理量和参数见各阶段报告。" if chinese else "See the stage reports for observables and parameters."
        ),
        systematics_and_limitations=(
            "覆盖范围以各阶段报告中的拟合和系统误差设置为准。" if chinese
            else "The stage reports record the fit and systematic coverage."
        ),
        literature_comparison=(
            "此模式只汇总运行中的数值证据。" if chinese else "This mode summarizes numerical run evidence."
        ),
        conclusion=("离线 Review 已生成。" if chinese else "The numerical Review is complete."),
    )
