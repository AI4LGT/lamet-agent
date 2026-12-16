"""Assemble compact final-value evidence and the complete upstream bundle for Review."""

from __future__ import annotations

import hashlib
import json
import math
import os
from numbers import Real
from pathlib import Path

from lamet_agent.agent import ToolContext
from lamet_agent.data import EnsembleData


_QUALITY_JOB_LIMIT = 20


def _fit_quality_aggregate(job_ids, summaries):
    """Expose all-job fit evidence without duplicating selected numerical grids."""
    counts = {"center_fit_count": 0, "Q_below_0_05": 0, "application_fit_job_count": 0,
              "selected_fit_only_job_count": 0, "jobs_without_center_fit_Q": 0,
              "candidate_count": 0, "candidate_quality_failed_count": 0,
              "selected_candidate_quality_failed_job_count": 0}
    poor, failures, missing_failures = [], [], []
    candidate_failures, selected_candidate_failures = [], []
    minimum, minimum_job = None, None
    reported_failures = 0
    failure_jobs_counted = 0
    for job_id in job_ids:
        summary = summaries.get(job_id, {})
        application = summary.get("tmd_diagnostics", {})
        quality = summary.get("fit_quality", {})
        candidate_quality = quality.get("candidates", [])
        if isinstance(candidate_quality, list):
            counts["candidate_count"] += len(candidate_quality)
            for candidate in candidate_quality:
                if isinstance(candidate, dict) and candidate.get("quality_passed") is False:
                    counts["candidate_quality_failed_count"] += 1
                    candidate_failures.append(
                        (job_id, candidate.get("candidate_id"), candidate.get("min_Q"),
                         quality.get("candidate_q_min"))
                    )
        if quality.get("candidate_quality_passed") is False:
            counts["selected_candidate_quality_failed_job_count"] += 1
            selected_candidate_failures.append(job_id)
        if application.get("center_fit_count", 0):
            count = application["center_fit_count"]
            low = application["Q_below_0_05"]
            q = application["minimum_Q"]
            failed = application.get("n_failed_samples")
            counts["application_fit_job_count"] += 1
        else:
            q = quality.get("Q")
            count = 1
            low = int(isinstance(q, Real) and q < 0.05)
            failed = quality.get("n_failed_samples")
            if failed is None:
                diagnostics = summary.get("diagnostics", {})
                failed = diagnostics.get("n_failed_samples")
                if failed is None:
                    failed = diagnostics.get("sample_fit_quality", {}).get("n_failed")
            if isinstance(q, Real) and math.isfinite(q):
                counts["selected_fit_only_job_count"] += 1
        if failed is not None:
            failure_jobs_counted += 1
            reported_failures += failed
            if failed:
                failures.append((failed, job_id))
        if not isinstance(q, Real) or not math.isfinite(q):
            counts["jobs_without_center_fit_Q"] += 1
            continue
        counts["center_fit_count"] += count
        counts["Q_below_0_05"] += low
        if minimum is None or q < minimum:
            minimum, minimum_job = q, job_id
        if low:
            poor.append((q, job_id))
        if failed is None:
            missing_failures.append(job_id)
    poor_ids = [job_id for _, job_id in sorted(poor)]
    failure_ids = [job_id for _, job_id in sorted(failures, key=lambda item: (-item[0], item[1]))]
    return {
        "scope": "All jobs in this stage, including jobs outside the representative curve selection. "
                 "Application counts cover all reported final center fits; generic jobs with only a selected-fit Q "
                 "contribute one fit. Q_below_0_05 uses the fixed 0.05 threshold; candidate quality_passed uses "
                 "each job's authored q_min. Candidate scan failures and sample-fit failures are reported separately. "
                 "Missing Q or failure counts are not zeroes.",
        "job_count": len(job_ids),
        "jobs_with_review_summary": sum(job_id in summaries for job_id in job_ids),
        **counts,
        "minimum_Q": minimum,
        "minimum_Q_job_id": minimum_job,
        "poor_Q_job_count": len(poor_ids),
        "poor_Q_job_ids": poor_ids[:_QUALITY_JOB_LIMIT],
        "poor_Q_job_ids_omitted": max(len(poor_ids) - _QUALITY_JOB_LIMIT, 0),
        "candidate_quality_failure_candidates": [
            {"job_id": job_id, "candidate_id": candidate_id, "min_Q": q, "q_min": q_min}
            for job_id, candidate_id, q, q_min in candidate_failures[:_QUALITY_JOB_LIMIT]
        ],
        "candidate_quality_failure_candidates_omitted": max(len(candidate_failures) - _QUALITY_JOB_LIMIT, 0),
        "selected_candidate_quality_failure_job_ids": selected_candidate_failures[:_QUALITY_JOB_LIMIT],
        "selected_candidate_quality_failure_job_ids_omitted": max(
            len(selected_candidate_failures) - _QUALITY_JOB_LIMIT, 0
        ),
        "n_failed_samples": reported_failures if failure_jobs_counted else None,
        "sample_failure_count_scope": "Reported sample-fit failures summed across jobs; not unique replicas.",
        "jobs_with_failure_count": failure_jobs_counted,
        "jobs_missing_failure_count": len(missing_failures),
        "sample_failure_job_count": len(failure_ids),
        "sample_failure_job_ids": failure_ids[:_QUALITY_JOB_LIMIT],
        "sample_failure_job_ids_omitted": max(len(failure_ids) - _QUALITY_JOB_LIMIT, 0),
    }


def _summary(value):
    if isinstance(value, Path):
        if value.suffix.lower() == ".nc":
            value = EnsembleData.from_netcdf(value)
        else:
            return {"type": "Path", "value": str(value)}
    if isinstance(value, EnsembleData):
        return {
            "type": "EnsembleData",
            "name": value.name,
            "dims": list(value.dims),
            "coords": {
                key: [item.item() if hasattr(item, "item") else item for item in values]
                for key, values in value.coords.items()
            },
            "n_sample": value.n_sample,
            "resample": value.resample,
            "replica_order_digest": hashlib.sha256(
                json.dumps(value.array.coords["resample"].values.tolist()).encode()
            ).hexdigest(),
            "ensemble": None if value.ensemble is None else value.ensemble._asdict(),
            "attrs": json.loads(
                json.dumps(
                    value.attrs,
                    default=lambda item: item.item() if hasattr(item, "item") else str(item),
                )
            ),
        }
    return {"type": type(value).__name__, "value": str(value)}


def run(context: ToolContext) -> dict[str, object]:
    """Write one review bundle containing every preceding report and selected result."""
    results = context.inputs["results"]
    stages = context.manifest["stages"]
    review_job = next(job for job in stages[context.stage_id]["jobs"] if job["id"] == context.job_id)
    authored_sources = review_job["inputs"]["results"]
    artifact_base = context.artifact_directory.parent.parent
    jobs: dict[str, dict[str, object]] = {}
    stage_reports = []
    review_summaries = {}
    provenance_summaries = {}
    runtime_records = context.runtime_records

    first = context.manifest["metadata"].get("first_stage_index", 1)
    for stage_index, (stage_id, block) in enumerate(stages.items(), start=first):
        if stage_id == context.stage_id:
            break
        stage_directory = artifact_base / f"{stage_index:02d}_{stage_id}"
        stage_report = stage_directory / "report.md"
        stage_reports.append(
            {
                "stage_id": stage_id,
                "path": Path(os.path.relpath(stage_report, context.artifact_directory)).as_posix(),
                "available": stage_report.is_file(),
                "sha256": hashlib.sha256(stage_report.read_bytes()).hexdigest() if stage_report.is_file() else None,
                "text": stage_report.read_text(encoding="utf-8") if stage_report.is_file() else "",
            }
        )
        for job in block["jobs"]:
            job_id = job["id"]
            job_directory = stage_directory / job_id
            runtime = runtime_records.get(job_id)
            if runtime is not None:
                review_summary = runtime.get("review_summary")
                runtime_directory = runtime.get("artifact_directory")
                if isinstance(runtime_directory, Path):
                    job_directory = runtime_directory
            else:
                review_summary_path = job_directory / "review_summary.json"
                review_summary = (
                    json.loads(review_summary_path.read_text(encoding="utf-8"))
                    if review_summary_path.is_file()
                    else None
                )
            jobs[job_id] = {
                "job_id": job_id,
                "stage_id": stage_id,
                "stage_index": stage_index,
                "inputs": job["inputs"],
                "params": {key: value for key, value in job.items() if key not in {"id", "inputs"}},
                "artifact_directory": Path(os.path.relpath(job_directory, context.artifact_directory)).as_posix(),
            }
            if review_summary is not None:
                review_summaries[job_id] = review_summary
            if runtime is not None and isinstance(runtime.get("output"), EnsembleData):
                provenance = _summary(runtime["output"])
                provenance.update({"job_id": job_id, "stage_id": stage_id})
                # Audit upstream edges without sending every numerical grid to the model.
                provenance["attrs"] = {
                    key: value for key, value in provenance["attrs"].items()
                    if key in {
                        "hadron", "kernel_operator", "parton", "target_observable", "observable",
                        "polarization", "gfix", "coord_unit", "momentum_gev", "initial_momentum_gev",
                        "final_momentum_gev", "t_gev2", "xi", "renormalization_scheme", "kernel_id",
                        "input_renormalization_scheme", "output_renormalization_scheme",
                        "resample_id", "resample_lineage", "replica_frame_id", "bT_fm", "units",
                        "jackknife_groups", "jackknife_layout", "central_estimator",
                    }
                }
                provenance_summaries[job_id] = provenance
        stage_reports[-1]["fit_quality"] = _fit_quality_aggregate(
            [job["id"] for job in block["jobs"]], review_summaries
        )

    summaries = []
    for index, value in enumerate(results):
        item = _summary(value)
        source = authored_sources[index]
        if isinstance(source, str):
            item.update({"job_id": source, "stage_id": jobs[source]["stage_id"]})
        else:
            item.update({"job_id": None, "stage_id": "external", "source": source})
        item["review_summary"] = review_summaries.get(source) if isinstance(source, str) else None
        summaries.append(item)

    bundle = {
        "run_id": context.manifest["metadata"]["run_id"],
        "review_job_id": context.job_id,
        "manifest_path": str(context.manifest_path),
        "stage_reports": stage_reports,
        "review_summaries": review_summaries,
        "provenance_summaries": provenance_summaries,
        "results": summaries,
        "jobs": jobs,
    }
    (context.artifact_directory / "review_bundle.json").write_text(
        json.dumps(bundle, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8"
    )
    context.state["result_summary"] = summaries
    context.state["review_bundle"] = bundle
    response_summaries = [
        item.get("review_summary", item)
        for item in summaries
    ]
    return {
        "summary": f"inspected {len(summaries)} results and collected {len(stage_reports)} stage reports",
        "metrics": {
            "result_count": len(summaries),
            "stage_report_count": len(stage_reports),
            "missing_stage_reports": [item["stage_id"] for item in stage_reports if not item["available"]],
        },
        "reports": [
            {"stage_id": item["stage_id"], "path": item["path"], "available": item["available"],
             "fit_quality": item["fit_quality"]}
            for item in stage_reports
        ],
        "results": response_summaries,
        "state_keys": ["result_summary", "review_bundle"],
        "artifacts": ["review_bundle.json"],
    }
