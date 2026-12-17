"""Ordered stage/job harness, lazy tool discovery, and prompt composition."""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import inspect
import json
import re
import shutil
import os
from datetime import datetime
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Literal, Mapping, Sequence, get_args, get_origin, get_type_hints

import numpy as np

from .llm import (
    InvalidResponseError, LlmBackend, Message, OfflineBackend, ResponseContract, _receive_response,
)
from .manifest import Job, Manifest, _load_stage_contract, load_manifest
from .parallel._pool import _ParallelPool
from .stages._reporting import StageReportRecord
from .structured import annotation_schema, json_compatible, validate_value
from .ui import PlainUi, create_ui, current_ui, use_ui
from .contract import (
    CheckContext,
    Issue,
    _apply_recommended_defaults,
    _unresolved_null_hooks,
    evaluate_checks,
    evaluate_rules,
)


_MAX_ASSISTANT_TURNS = 40
_LLM_TRANSCRIPT_FILENAME = "llm_transcript.md"
_SAFE_TOOL = re.compile(r"^[a-z][a-z0-9_]*$")
_WORKFLOW_STAGES = frozenset(
    {
        "correlator_analysis", "renormalization", "fourier_transform",
        "matching", "extrapolation", "soft_analysis",
    }
)


def _resolve_progress_mode(mode: str, *, has_systematics: bool) -> str:
    """Resolve automatic progress display from the authored manifest shape."""
    if mode not in {"auto", "stage", "job", "none"}:
        raise ValueError("progress mode must be auto, stage, job, or none")
    if mode == "auto":
        return "stage" if has_systematics else "job"
    return mode


def _emit_progress(message: str = "", *, style: str | None = None) -> None:
    """Route one immediately visible runtime progress event through the active UI."""
    current_ui().log(message, style=style)


def _message_payload(message: Message) -> dict[str, Any]:
    """Return the complete backend-neutral representation of one message."""
    payload: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_call_id is not None:
        payload["tool_call_id"] = message.tool_call_id
    if message.calls:
        payload["tool_calls"] = [
            {"id": call.id, "name": call.name, "arguments": dict(call.arguments)} for call in message.calls
        ]
    return payload


def _write_transcript_header(
    path: Path,
) -> None:
    """Create one append-only document containing only LLM exchanges."""
    path.write_text("# LLM communications\n", encoding="utf-8")


def _append_transcript(path: Path, title: str, payload: Any) -> None:
    """Append one exact JSON payload as a Markdown transcript section."""
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(
            f"\n## {title}\n\n```json\n" + json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n```\n"
        )


def _format_token_usage(usage: Mapping[str, int] | None) -> str:
    """Format weighted token-usage estimates in thousands of tokens."""
    if not usage:
        return "usage unavailable"
    input_tokens = max(int(usage.get("input_tokens", 0)), 0)
    cached_tokens = min(max(int(usage.get("cached_input_tokens", 0)), 0), input_tokens)
    uncached_tokens = input_tokens - cached_tokens
    output_tokens = max(int(usage.get("output_tokens", 0)), 0)
    estimated = 0.1 * cached_tokens + uncached_tokens + 5.0 * output_tokens

    def in_k(tokens: int | float) -> str:
        return f"{tokens / 1000:.2f}K"

    details = [
        f"input: {input_tokens}",
        f"cached input: {cached_tokens}",
        f"output: {output_tokens}",
    ]
    if "reasoning_output_tokens" in usage:
        details.append(f"reasoning: {max(int(usage['reasoning_output_tokens']), 0)}")
    return f"LLM usage: {in_k(estimated)} ({', '.join(details)})"


def _compact_review_diagnostics(value: Any) -> dict[str, Any]:
    """Keep only scalar or short final-fit diagnostics for Review."""
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, Mapping):
            continue
        if isinstance(item, list):
            if len(item) > 12 or any(isinstance(child, (Mapping, list)) for child in item):
                continue
        result[str(key)] = item
    return result


_REVIEW_PLOT_POINTS = 60
_FIT_QUALITY_KEYS = ("Q", "chi2", "dof", "chi2_dof", "aic", "logGBF")


def _review_fit_quality(
    stage_id: str, summary: Mapping[str, Any], *, q_min: Any = None
) -> dict[str, Any]:
    """Return compact selected-fit, candidate, and sample-failure evidence."""
    if stage_id in {"matching", "soft_analysis"}:
        return {"status": "not_applicable"}
    diagnostics = summary.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        return {"status": "not_available"}
    values = {key: diagnostics[key] for key in _FIT_QUALITY_KEYS if key in diagnostics}
    aliases = {
        "selected_Q": "Q",
        "selected_chi2": "chi2",
        "selected_dof": "dof",
        "selected_chi2_dof": "chi2_dof",
        "selected_aic": "aic",
        "selected_logGBF": "logGBF",
    }
    for source, target in aliases.items():
        if source in diagnostics:
            values[target] = diagnostics[source]
    candidates = diagnostics.get("candidates")
    if isinstance(candidates, list):
        candidate_quality = [
            {
                key: value
                for key, value in (
                    ("candidate_id", candidate.get("candidate_id", candidate.get("id"))),
                    ("min_Q", candidate.get("min_Q")),
                    ("quality_passed", candidate.get("quality_passed")),
                    ("numerical_failure", candidate.get("numerical_failure")),
                )
                if value is not None
            }
            for candidate in candidates
            if isinstance(candidate, Mapping)
            and (candidate.get("min_Q") is not None or candidate.get("quality_passed") is not None)
        ]
        if candidate_quality:
            values["candidates"] = candidate_quality
            values["candidate_count"] = len(candidate_quality)
            values["candidate_quality_failed_count"] = sum(
                candidate.get("quality_passed") is False for candidate in candidate_quality
            )
            if q_min is not None:
                values["candidate_q_min"] = q_min
        candidate_id = summary.get("decisions", {}).get("candidate_id")
        selected = next(
            (
                candidate
                for candidate in candidates
                if isinstance(candidate, Mapping)
                and candidate_id is not None
                and candidate.get("candidate_id", candidate.get("id")) == candidate_id
            ),
            candidates[0] if len(candidates) == 1 and isinstance(candidates[0], Mapping) else None,
        )
        if isinstance(selected, Mapping):
            values.update({key: selected[key] for key in _FIT_QUALITY_KEYS if key in selected})
            if "min_Q" in selected:
                values["candidate_min_Q"] = selected["min_Q"]
            if "quality_passed" in selected:
                values["candidate_quality_passed"] = selected["quality_passed"]
            if "min_Q" in selected or "quality_passed" in selected:
                values["selected_candidate_id"] = selected.get("candidate_id", selected.get("id"))
    sample_quality = diagnostics.get("sample_fit_quality")
    if isinstance(sample_quality, Mapping) and "n_failed" in sample_quality:
        values["n_failed_samples"] = sample_quality["n_failed"]
    return {"status": "available", **values} if values else {"status": "not_available"}


def _review_output_summary(output: Any, mode: str, *, max_points: int | None) -> dict[str, Any]:
    """Summarize the plotted output at bounded or full coordinate resolution."""
    from .data import format_gvar

    selected = output
    if "component" in selected.dims and "real" in selected.coords.get("component", []):
        selected = selected.at("component", "real")
    plot_dim = next(
        (name for name in ("x", "z", "bT", "state") if name in selected.dims),
        selected.dims[-1] if selected.dims else None,
    )
    original_count = len(selected.coords[plot_dim]) if plot_dim is not None else 1
    if max_points is not None and original_count > max_points:
        indices = np.rint(np.linspace(0, original_count - 1, max_points)).astype(int)
        coordinates = [selected.coords[plot_dim][index] for index in indices]
        selected = selected.at(plot_dim, coordinates)
        method = "uniform_plot_indices"
    else:
        method = "full_resolution"
    record = {
        "name": selected.name,
        "dims": selected.dims,
        "coords": {
            dim: [round(float(item), 12) if isinstance(item, (int, float)) else item for item in values]
            for dim, values in selected.coords.items()
        },
        "n_sample": selected.n_sample,
        "resample": selected.resample,
        "sampling": {
            "dimension": plot_dim,
            "method": method,
            "original_points": original_count,
            "sent_points": len(selected.coords[plot_dim]) if plot_dim is not None else 1,
            "full_resolution_available": True,
        },
        "center_error": {},
    }
    if selected.ensemble is not None:
        record["ensemble"] = selected.ensemble._asdict()
    if np.iscomplexobj(selected.values):
        record["center_error"] = {
            "real": format_gvar(selected.real.average(mode)),
            "imag": format_gvar(selected.imag.average(mode)),
        }
    else:
        record["center_error"] = {"value": format_gvar(selected.average(mode))}
    return record


def _review_summary(context: ToolContext, summary: Mapping[str, Any]) -> dict[str, Any]:
    """Build the compact per-job evidence record consumed by Review."""
    record: dict[str, Any] = {
        "stage_id": context.stage_id,
        "job_id": context.job_id,
        "result": summary.get("result"),
        "decisions": summary.get("decisions", {}),
        "diagnostics": _compact_review_diagnostics(summary.get("diagnostics", {})),
        "fit_quality": _review_fit_quality(
            context.stage_id, summary, q_min=context.params.get("q_min")
        ),
    }
    output = context.output
    if output is None or output.__class__.__name__ != "EnsembleData":
        return record
    mode = str(context.manifest["metadata"]["sample_error_mode"])
    record["output"] = _review_output_summary(output, mode, max_points=_REVIEW_PLOT_POINTS)
    selected_attrs = {
        key: output.attrs[key]
        for key in (
            "target_observable",
            "observable",
            "hadron",
            "parton",
            "polarization",
            "gfix",
            "momentum_gev",
            "initial_momentum",
            "final_momentum",
            "initial_momentum_gev",
            "final_momentum_gev",
            "delta_momentum_gev",
            "xi",
            "t_gev2",
            "sector",
            "tail_family",
            "power_coordinate_unit",
            "cg_power_applied",
            "renormalization_scheme",
            "kernel_id",
            "phase_transfer_gpd",
            "hermitian_partner_id",
            "gpd_completion_mode",
            "coord_unit",
            "bT_fm",
            "longitudinal_direction",
            "longitudinal_spacing_fm",
            "phase_rotation_applied",
            "order",
            "resummation",
            "mu",
            "alpha_s",
            "flavor_factor",
            "p_ref_gev",
            "zeta_gev2",
        )
        if key in output.attrs
    }
    if selected_attrs:
        record["physical_metadata"] = selected_attrs
    if (
        context.manifest["metadata"].get("target_observable") == "tmd"
        or output.attrs.get("target_observable") == "tmd"
    ):
        diagnostics = summary.get("diagnostics", {})
        application = diagnostics.get("selected_application_fit", diagnostics)
        fits = application.get("fits", [])
        evidence = {}
        if fits:
            evidence.update({
                "center_fit_count": len(fits),
                "Q_below_0_05": sum(fit["Q"] < 0.05 for fit in fits),
                "minimum_Q": min(fit["Q"] for fit in fits),
                "n_failed_samples": application.get("n_failed_samples"),
            })
        if "replica_distribution" in diagnostics:
            evidence["replica_distribution"] = diagnostics["replica_distribution"]
        momenta = [
            momentum for row in diagnostics.get("bT_records", []) for momentum in row.get("momenta", [])
        ]
        if momenta:
            evidence.update({
                "max_quadrature_relative_change": max(row["quadrature_max_relative_change"] for row in momenta),
                "max_quadrature_change_over_stat_error": max(
                    row["quadrature_change_over_stat_error"] or 0 for row in momenta
                ),
                "minimum_endpoint_Q": min(row["endpoint_fit"]["Q"] for row in momenta),
                "momentum_consistency": [
                    {"bT_fm": row["bT_fm"], **row["correlated_average"]["momentum_consistency"]}
                    for row in diagnostics["bT_records"] if "correlated_average" in row
                ],
            })
        if evidence:
            record["tmd_diagnostics"] = evidence
    return record


@dataclass
class LlmSession:
    """One generic recorded LLM channel bound to a job transcript."""

    backend: LlmBackend
    transcript_path: Path | None
    history: list[Message] = field(default_factory=list)
    calls: int = 0
    max_recommendation_calls: int = 2
    recommendation_calls: int = 0
    _context_keys: set[str] = field(default_factory=set, repr=False)
    _pending_context: list[dict[str, Any]] = field(default_factory=list, repr=False)
    _system_prompt_keys: set[str] = field(default_factory=set, repr=False)
    _initializer: Callable[[LlmSession], None] | None = field(default=None, repr=False, kw_only=True)

    def has_system_prompt(self, key: str) -> bool:
        """Return whether one named ask prompt is already present in history."""
        return key in self._system_prompt_keys

    def add_system_prompt(self, key: str, content: str) -> None:
        """Append one nonempty system prompt to this job's ask history exactly once."""
        if not isinstance(key, str) or not key:
            raise ValueError("LLM system-prompt key must be a nonempty string")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("LLM system prompt must be nonempty")
        if key in self._system_prompt_keys:
            return
        self._system_prompt_keys.add(key)
        self.history.append(Message("system", content.strip()))

    def has_context(self, key: str) -> bool:
        """Return whether one named context is pending or already in message history."""
        return key in self._context_keys

    def add_context(self, key: str, content: Mapping[str, Any]) -> None:
        """Queue one named context for inclusion in the next user message."""
        if not isinstance(key, str) or not key:
            raise ValueError("LLM context key must be a nonempty string")
        if key in self._context_keys:
            return
        self._context_keys.add(key)
        self._pending_context.append({"key": key, "content": json_compatible(dict(content))})

    def complete(
        self,
        *,
        label: str,
        messages: list[Message] | None = None,
        user_message: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_schema: Mapping[str, Any] | None = None,
        prompt_digest: str | None = None,
        ask_prompt_key: str | None = None,
        ask_prompt: str | None = None,
        max_response_attempts: int = 3,
    ) -> Any:
        """Request one valid response, feeding decoding errors back for bounded resends."""
        if max_response_attempts < 1:
            raise ValueError("max_response_attempts must be positive")
        if (messages is None) == (user_message is None):
            raise ValueError("complete requires exactly one of messages or user_message")
        if (ask_prompt_key is None) != (ask_prompt is None):
            raise ValueError("ask_prompt_key and ask_prompt must be provided together")
        if user_message is not None and self._initializer is not None:
            self._initializer(self)
        if ask_prompt_key is not None and ask_prompt is not None:
            self.add_system_prompt(ask_prompt_key, ask_prompt)
        if messages is not None and self._pending_context:
            raise RuntimeError("pending LLM context requires a user_message completion")
        if response_schema is not None:
            if self.recommendation_calls >= self.max_recommendation_calls:
                raise RuntimeError(
                    f"parameter recommendation limit exceeded: used {self.recommendation_calls}, "
                    f"allowed {self.max_recommendation_calls}"
                )
            self.recommendation_calls += 1
        retain_history = user_message is not None
        combined_user_message = user_message
        if user_message is not None and self._pending_context:
            try:
                request_content = json.loads(user_message)
            except json.JSONDecodeError:
                request_content = user_message
            combined_user_message = json.dumps(
                {"context": self._pending_context, "request": request_content},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        request_messages = (
            [*self.history, Message("user", combined_user_message)]
            if combined_user_message is not None
            else list(messages or [])
        )
        tool_schemas = [] if tools is None else tools
        contract = ResponseContract(tool_schemas, response_schema)
        if prompt_digest is None:
            system_prefix = []
            for message in request_messages:
                if message.role != "system":
                    break
                system_prefix.append(_message_payload(message))
            digest_payload = json.dumps(
                {
                    "system_prefix": system_prefix,
                    "tools": tool_schemas,
                    "response_schema": response_schema,
                    "backend": self.backend.identity,
                },
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            prompt_digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()
        for attempt in range(max_response_attempts):
            self.calls += 1
            started = time.monotonic()
            if self.transcript_path is not None:
                _append_transcript(
                    self.transcript_path,
                    f"{label}, request {self.calls}: sent to LLM",
                    {
                        "messages": [_message_payload(message) for message in request_messages],
                        "tools": tool_schemas,
                        "response_schema": response_schema,
                    },
                )
            _emit_progress(f"Reasoning: {label} ({self.backend.identity})...", style="llm")
            try:
                with _receive_response():
                    response = self.backend.complete(
                        messages=request_messages,
                        tools=tool_schemas,
                        prompt_digest=prompt_digest,
                        response_schema=response_schema,
                    )
                contract.validate(response)
                break
            except InvalidResponseError as exc:
                feedback = {
                    "error": str(exc),
                    "invalid_response": exc.raw_response,
                    "request": (
                        exc.recovery_reason
                        + "Resend the complete response to the original request, correcting this error "
                        "and following the required response schema. Do not send a fragment or a patch. "
                        "No tool from the rejected response was executed."
                    ),
                }
                if self.transcript_path is not None:
                    _append_transcript(self.transcript_path, f"{label}: rejected response", {
                        **feedback, "request_number": self.calls, "failure_type": type(exc).__name__,
                        "elapsed_seconds": time.monotonic() - started,
                    })
                if attempt + 1 == max_response_attempts:
                    raise InvalidResponseError(
                        f"Missing or invalid LLM response after {max_response_attempts} attempts: {exc}",
                        exc.raw_response,
                    ) from exc
                _emit_progress("Missing or invalid LLM response; requesting a complete resend.", style="attention")
                request_messages.append(Message("user", json.dumps(feedback, ensure_ascii=False)))
            except Exception as exc:
                if self.transcript_path is not None:
                    _append_transcript(self.transcript_path, f"{label}: request failed", {
                        "request_number": self.calls, "failure_type": type(exc).__name__, "error": str(exc),
                        "elapsed_seconds": time.monotonic() - started,
                    })
                raise
        _emit_progress(f"{_format_token_usage(response.usage)}.", style="llm")
        assistant_message = Message("assistant", response.text, tool_calls=response.calls)
        received_payload = _message_payload(assistant_message)
        received_payload["elapsed_seconds"] = time.monotonic() - started
        if response.raw_response is not None:
            received_payload["raw_response"] = response.raw_response
        if response.structured is not None:
            received_payload["structured"] = response.structured
        if response.usage:
            received_payload["usage"] = dict(response.usage)
        if self.transcript_path is not None:
            _append_transcript(
                self.transcript_path,
                f"{label}, request {self.calls}: received from LLM",
                received_payload,
            )
        if retain_history:
            self.history.extend([*request_messages[len(self.history):], assistant_message])
            self._pending_context.clear()
        return response


@dataclass
class ToolContext:
    """Mutable state and terminal fields for one isolated job."""

    manifest: Mapping[str, Any]
    manifest_path: Path
    stage_id: str
    job_id: str
    params: dict[str, Any]
    inputs: Mapping[str, Any]
    input_summaries: Mapping[str, Any]
    state: dict[str, Any]
    artifact_directory: Path
    rng: np.random.Generator
    output: Any | None = None
    summary: dict[str, Any] | None = None
    _param_rules: tuple[Any, ...] = field(default=(), repr=False)
    _checks: tuple[Callable[..., Any], ...] = field(default=(), repr=False)
    _parallel: _ParallelPool | None = field(default=None, repr=False)
    runtime_records: Mapping[str, Mapping[str, Any]] = field(default_factory=dict, kw_only=True, repr=False)

    @property
    def workers(self) -> int:
        """Return the validated run-level sample-fit parallelism."""
        return int(self.manifest["metadata"]["workers"])

    def finish(self, output: Any, summary: dict[str, Any]) -> None:
        """Set one terminal result after validating the shared summary envelope."""
        if self.output is not None or self.summary is not None:
            raise RuntimeError("context.finish() may only be called once")
        if not isinstance(summary, dict):
            raise TypeError("finish summary must be an object")
        required = {"stage_id", "job_id", "result", "decisions", "diagnostics", "artifacts"}
        if set(summary) != required:
            raise ValueError(f"finish summary keys must be exactly {sorted(required)}")
        if summary["stage_id"] != self.stage_id or summary["job_id"] != self.job_id:
            raise ValueError("finish summary identifies a different stage or job")
        if (
            not isinstance(summary["result"], str)
            or not isinstance(summary["decisions"], dict)
            or not isinstance(summary["diagnostics"], dict)
            or not isinstance(summary["artifacts"], list)
        ):
            raise TypeError("finish summary has invalid envelope types")
        for artifact in summary["artifacts"]:
            if not isinstance(artifact, str) or Path(artifact).is_absolute() or ".." in Path(artifact).parts:
                raise ValueError("finish artifact paths must be relative to the job cell")
            if not (self.artifact_directory / artifact).is_file():
                raise FileNotFoundError(f"declared artifact does not exist: {artifact}")
        self.output = output
        self.summary = dict(summary)

    def _resolve_null_hook(self, path: str, value: Any) -> None:
        """Atomically set and validate one runtime-resolved dependency."""
        unresolved = {
            rule.path: rule
            for rule in _unresolved_null_hooks(
                self.params,
                self._param_rules,
                root_document=self.manifest,
            )
        }
        if path not in unresolved:
            raise ValueError(f"{path!r} does not have an unresolved null hook")
        parts = path.split(".")
        previous_params = copy.deepcopy(self.params)
        parent: dict[str, Any] = self.params
        for segment in parts[:-1]:
            child = parent.get(segment)
            if not isinstance(child, dict):
                raise ValueError(f"null-hook parent {'.'.join(parts[:-1])!r} is not an object")
            parent = child
        child_name = parts[-1]
        parent[child_name] = copy.deepcopy(value)
        applied_defaults = _apply_recommended_defaults(
            self.params,
            self._param_rules,
            root_document=self.manifest,
        )
        rule_issues = evaluate_rules(
            self.params,
            self._param_rules,
            complete=True,
            root_document=self.manifest,
        )
        remaining = frozenset(
            rule.path
            for rule in _unresolved_null_hooks(
                self.params,
                self._param_rules,
                root_document=self.manifest,
            )
        )
        check_issues = []
        if not rule_issues:
            check_issues = evaluate_checks(
                self._checks,
                CheckContext(
                    self.manifest,
                    self.stage_id,
                    self.job_id,
                    self.params,
                    self.inputs,
                    remaining,
                ),
            )
        issues = [*rule_issues, *check_issues]
        if issues:
            self.params.clear()
            self.params.update(previous_params)
            detail = "; ".join(f"{issue.path}: {issue.message}" for issue in issues)
            raise ValueError(f"invalid null-hook value for {path}: {detail}")
        if applied_defaults:
            defaults = self.state.setdefault("recommended_defaults", {})
            defaults.update(applied_defaults)
        resolved = self.state.setdefault("resolved_null_hooks", {})
        resolved[path] = copy.deepcopy(value)


@dataclass(frozen=True)
class _Tool:
    name: str
    run: Any
    prompt: str
    schema: dict[str, Any]


def _stage_path(stage_id: str, stage_root: str | Path | None) -> Path:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", stage_id):
        raise ValueError(f"Invalid stage id '{stage_id}'")
    return (
        Path(stage_root).expanduser().resolve() if stage_root is not None else Path(__file__).parent / "stages"
    ) / stage_id


def _load_tool_module(stage_id: str, tool_directory: Path) -> ModuleType:
    digest = hashlib.sha256(str(tool_directory.resolve()).encode("utf-8")).hexdigest()
    module_name = f"_lamet_agent_tool_{stage_id}_{tool_directory.name}_{digest}"
    init_path = tool_directory / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        module_name, init_path, submodule_search_locations=[str(tool_directory)]
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load tool '{tool_directory.name}'")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_stage_ask(stage_id: str, stage_root: str | Path | None) -> ModuleType:
    """Import one stage ask package directly without tool discovery."""
    if stage_root is None:
        return importlib.import_module(f"lamet_agent.stages.{stage_id}.ask")
    directory = _stage_path(stage_id, stage_root) / "ask"
    init_path = directory / "__init__.py"
    if not init_path.is_file():
        raise ValueError(f"Stage '{stage_id}' has no ask package")
    digest = hashlib.sha256(str(directory.resolve()).encode("utf-8")).hexdigest()
    module_name = f"_lamet_agent_ask_{stage_id}_{digest}"
    spec = importlib.util.spec_from_file_location(module_name, init_path, submodule_search_locations=[str(directory)])
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load ask package for stage '{stage_id}'")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ensure_stage_ask(
    context: ToolContext,
    session: LlmSession,
    stage_root: str | Path | None,
) -> None:
    """Invoke one stage's idempotent ask initializer without scanning for tools."""
    module = _load_stage_ask(context.stage_id, stage_root)
    ensure = getattr(module, "ensure", None)
    if not callable(ensure):
        raise TypeError(f"Stage '{context.stage_id}' ask package must export callable ensure")
    ensure(context, session)


def _tool_schema(name: str, function: Any) -> dict[str, Any]:
    signature = inspect.signature(function)
    hints = get_type_hints(function)
    parameters: dict[str, Any] = {}
    required: list[str] = []
    entries = list(signature.parameters.values())
    if (
        not entries
        or entries[0].name != "context"
        or entries[0].kind not in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
    ):
        raise TypeError("tool run() must start with a context parameter")
    for parameter in entries:
        if parameter.name == "context":
            continue
        if parameter.kind is not inspect.Parameter.KEYWORD_ONLY:
            raise TypeError("model-visible tool arguments must be keyword-only")
        if parameter.name.startswith("_"):
            raise TypeError("model-visible tool arguments cannot be private")
        annotation = hints.get(parameter.name, parameter.annotation)
        schema, nullable = annotation_schema(annotation)
        parameters[parameter.name] = schema
        if parameter.default is inspect.Parameter.empty:
            required.append(parameter.name)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Call stage tool {name}; follow its system-prompt tool guidance.",
            "parameters": {
                "type": "object",
                "properties": parameters,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _discover_tools(stage_id: str, *, stage_root: str | Path | None = None) -> list[_Tool]:
    """Discover immediate public tool directories for one entered stage."""
    tools_directory = _stage_path(stage_id, stage_root) / "tools"
    if not tools_directory.is_dir():
        raise ValueError(f"Stage '{stage_id}' has no tools directory")
    discovered: list[_Tool] = []
    for directory in sorted(tools_directory.iterdir(), key=lambda path: path.name):
        if not directory.is_dir() or directory.name.startswith("_"):
            continue
        if not _SAFE_TOOL.fullmatch(directory.name):
            raise ValueError(f"Tool directory '{directory.name}' is not a safe public tool name")
        init_path = directory / "__init__.py"
        prompt_path = directory / "prompt.md"
        if not init_path.exists() and not prompt_path.exists():
            continue
        if not init_path.is_file():
            raise ValueError(f"Tool '{directory.name}' requires an __init__.py")
        if not prompt_path.is_file() or not prompt_path.read_text(encoding="utf-8").strip():
            raise ValueError(f"Tool '{directory.name}' requires a nonempty prompt.md")
        module = _load_tool_module(stage_id, directory)
        function = getattr(module, "run", None)
        if not callable(function):
            raise TypeError(f"Tool '{directory.name}' must export callable run")
        discovered.append(
            _Tool(
                directory.name,
                function,
                prompt_path.read_text(encoding="utf-8").strip(),
                _tool_schema(directory.name, function),
            )
        )
    return discovered


def _load_stage_reporter(stage_id: str, stage_root: str | Path | None) -> Callable[..., Path] | None:
    """Load an optional stage-owned deterministic reporting hook."""
    path = _stage_path(stage_id, stage_root) / "reporting.py"
    if not path.exists():
        return None
    if not path.is_file():
        raise ValueError(f"Stage '{stage_id}' reporting.py is not a file")
    digest = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()
    spec = importlib.util.spec_from_file_location(f"_lamet_agent_reporting_{stage_id}_{digest}", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load reporting hook for stage '{stage_id}'")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    writer = getattr(module, "write_stage_report", None)
    if not callable(writer):
        raise TypeError(f"Stage '{stage_id}' reporting.py must export write_stage_report")
    return writer


def _write_stage_report(
    stage_id: str,
    records: list[StageReportRecord],
    *,
    stage_root: str | Path | None,
) -> Path | None:
    """Invoke one stage reporter after every job in that stage has finished."""
    if not records:
        raise ValueError(f"Stage '{stage_id}' has no completed jobs to report")
    writer = _load_stage_reporter(stage_id, stage_root)
    if writer is None:
        return None
    artifact_directory = records[0].artifact_directory.parent
    if any(record.artifact_directory.parent != artifact_directory for record in records):
        raise ValueError(f"Stage '{stage_id}' jobs do not share one artifact directory")
    result = writer(records=tuple(records), artifact_directory=artifact_directory)
    if not isinstance(result, Path):
        raise TypeError(f"Stage '{stage_id}' reporter must return pathlib.Path")
    resolved = result.resolve()
    if resolved != (artifact_directory / "report.md").resolve() or not resolved.is_file():
        raise ValueError(f"Stage '{stage_id}' reporter must create its canonical report.md")
    return resolved


def _summarize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _summarize(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _summarize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_summarize(item) for item in value]
    if isinstance(value, tuple):
        return [_summarize(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if value.__class__.__name__ == "EnsembleData":
        return {
            "type": "EnsembleData",
            "dims": list(value.dims),
            "n_sample": int(value.n_sample),
            "name": value.name,
            "attrs": _summarize(value.attrs),
        }
    return {"type": type(value).__name__}


def _read_stage_prompt(stage_id: str, stage_root: str | Path | None) -> str:
    prompt_path = _stage_path(stage_id, stage_root) / "prompt.md"
    if not prompt_path.is_file() or not prompt_path.read_text(encoding="utf-8").strip():
        raise ValueError(f"Stage '{stage_id}' requires a nonempty prompt.md")
    return prompt_path.read_text(encoding="utf-8").strip()


def _build_static_prompt(
    *,
    job: Job,
    tools: list[_Tool],
    stage_root: str | Path | None,
    backend_identity: str,
) -> tuple[str, str]:
    """Compose the immutable job prefix and its stable digest."""
    policy_path = Path(__file__).with_name("agent_prompt.md")
    policy = policy_path.read_text(encoding="utf-8").strip()
    stage_prompt = _read_stage_prompt(job.stage_id, stage_root)
    contract = _load_stage_contract(job.stage_id, stage_root)
    guidance_lines = []
    for rule in [*contract.PARAM_RULES, *contract.INPUT_RULES]:
        if hasattr(rule, "physics"):
            path = getattr(rule, "path", "")
            expected = getattr(rule, "expected", None)
            choices = get_args(expected) if get_origin(expected) is Literal else ()
            choice_text = f" Choices: {', '.join(repr(choice) for choice in choices)}." if choices else ""
            guidance_lines.append(f"- `{path}`: {rule.physics}{choice_text}")
    guidance = "\n".join(guidance_lines)
    tool_text = "\n\n".join(f"## Tool: {tool.name}\n{tool.prompt}" for tool in tools)
    static = "\n\n".join(
        [
            policy,
            f"# Stage: {job.stage_id}\n{stage_prompt}",
            f"# Physical contract guidance\n{guidance or 'Use the validated effective parameters supplied below.'}",
            f"# Available tools\n{tool_text}",
        ]
    )
    digest_payload = "\0".join(
        [
            static,
            json.dumps([tool.schema for tool in tools], sort_keys=True, separators=(",", ":"), ensure_ascii=False),
            backend_identity,
        ]
    )
    return static, hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()


def _observation(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("stage tools must return an observation object")
    if "summary" not in value or not isinstance(value["summary"], str):
        raise ValueError("stage tool observation requires a string summary")
    return json_compatible(dict(value))


def _resolve_runtime_null_hooks(
    *,
    context: ToolContext,
    contract: ModuleType,
    session: LlmSession,
) -> None:
    """Apply static defaults, then run unresolved dependency hooks in order."""
    context._param_rules = tuple(contract.PARAM_RULES)
    context._checks = tuple(contract.CHECKS)
    applied_defaults = _apply_recommended_defaults(
        context.params,
        context._param_rules,
        root_document=context.manifest,
    )
    if applied_defaults:
        context.state["recommended_defaults"] = applied_defaults
    while True:
        unresolved = _unresolved_null_hooks(
            context.params,
            context._param_rules,
            root_document=context.manifest,
        )
        if not unresolved:
            return
        rule = unresolved[0]
        hook = rule.null_hook
        if hook is None:
            raise RuntimeError(f"unresolved dependency {rule.path} has no null hook")
        previous_calls = session.calls
        value = hook(context, session)
        context._resolve_null_hook(rule.path, value)
        provenance = context.state.setdefault("null_hook_provenance", {})
        provenance[rule.path] = {
            "backend": session.backend.identity,
            "hook": hook.__name__,
            "llm_requests": session.calls - previous_calls,
            "value": copy.deepcopy(value),
        }


def _invoke(tool: _Tool, context: ToolContext, arguments: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(arguments, Mapping):
        raise TypeError("tool arguments must be an object")
    signature = inspect.signature(tool.run)
    hints = get_type_hints(tool.run)
    visible_parameters = [parameter for parameter in signature.parameters.values() if parameter.name != "context"]
    visible = {parameter.name for parameter in visible_parameters}
    unknown = set(arguments) - visible
    if unknown and visible:
        raise ValueError(f"unknown arguments for tool '{tool.name}': {sorted(unknown)}")
    ignored = sorted(unknown)
    arguments = {key: value for key, value in arguments.items() if key in visible}
    missing = [
        parameter.name
        for parameter in visible_parameters
        if parameter.default is inspect.Parameter.empty and parameter.name not in arguments
    ]
    if missing:
        raise ValueError(f"missing arguments for tool '{tool.name}': {missing}")
    for parameter in visible_parameters:
        if parameter.name in arguments:
            validate_value(hints.get(parameter.name, parameter.annotation), arguments[parameter.name], parameter.name)
    observation = _observation(tool.run(context, **dict(arguments)))
    if ignored:
        observation["ignored_arguments"] = ignored
    return observation


def _run_conversation(
    *,
    session: LlmSession,
    messages: list[Message],
    tool_schemas: list[dict[str, Any]],
    tool_names: set[str],
    prompt_digest: str,
    label: str,
    invoke_call: Callable[[str, Mapping[str, Any]], Mapping[str, Any]],
    handle_text: Callable[[str], str | None],
    is_terminal: Callable[[], bool],
    max_turns: int | None,
    max_tool_steps: int | None,
) -> tuple[int, int]:
    """Run the single shared assistant/tool/user loop for framework extensions."""
    if tool_names != {schema["function"]["name"] for schema in tool_schemas}:
        raise ValueError("conversation tool schemas must match its executable tools")
    tool_steps = 0
    initial_calls = session.calls
    turn = 0
    while max_turns is None or session.calls - initial_calls < max_turns:
        turn += 1
        remaining_calls = 3 if max_turns is None else max_turns - (session.calls - initial_calls)
        response = session.complete(
            label=f"{label} turn {turn}",
            messages=messages,
            tools=tool_schemas,
            prompt_digest=prompt_digest,
            max_response_attempts=min(3, remaining_calls),
        )
        calls = response.calls
        messages.append(Message("assistant", response.text, tool_calls=calls))
        if calls:
            for call in calls:
                tool_steps += 1
                if max_tool_steps is not None and tool_steps > max_tool_steps:
                    raise RuntimeError(f"{label} exceeded {max_tool_steps} tool steps")
                observation = invoke_call(call.name, call.arguments)
                messages.append(
                    Message(
                        "tool",
                        json.dumps(observation, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
                        tool_call_id=call.id,
                    )
                )
                if is_terminal():
                    return turn, tool_steps
            continue
        reply = handle_text(response.text.strip())
        if is_terminal():
            return turn, tool_steps
        if not isinstance(reply, str) or not reply.strip():
            raise RuntimeError(f"{label} returned neither a tool call nor a user-facing question")
        messages.append(Message("user", reply.strip()))
    raise RuntimeError(f"{label} exceeded {max_turns} LLM turns")


@dataclass
class _AgentSession:
    """One ordered run with fresh state and conversation per job."""

    backend: LlmBackend
    ui: PlainUi = field(default_factory=create_ui)
    stage_root: str | Path | None = None
    max_tool_steps: int = _MAX_ASSISTANT_TURNS
    progress_mode: Literal["auto", "stage", "job", "none"] = "auto"
    _outputs: dict[str, Any] = field(default_factory=dict, init=False)
    _summaries: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)
    _review_summaries: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)
    _stage_bundles: dict[str, tuple[list[_Tool], str, str]] = field(default_factory=dict, init=False)

    def validate_manifest(self, manifest: Manifest, *, show_banner: bool = False) -> list[Issue]:
        """Validate through the shared UI, optionally initializing its presentation."""
        with use_ui(self.ui):
            if show_banner:
                self.ui.start()
            self.ui.set_phase("validate")
            return manifest.validate(stage_root=self.stage_root)

    @staticmethod
    def _finish_context(context: ToolContext, *, llm_turns: int) -> tuple[Any, dict[str, Any]]:
        if context.summary is None or context.output is None:
            raise RuntimeError(f"job '{context.job_id}' deterministic workflow did not finish")
        remaining = _unresolved_null_hooks(
            context.params,
            context._param_rules,
            root_document=context.manifest,
        )
        if remaining:
            paths = [rule.path for rule in remaining]
            raise RuntimeError(f"job '{context.job_id}' finished with unresolved null hooks: {paths}")
        (context.artifact_directory / "summary.json").write_text(
            json.dumps(context.summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        return context.output, context.summary

    def _run_context(
        self,
        context: ToolContext,
        tools: list[_Tool],
        static_prompt: str,
        digest: str,
    ) -> tuple[Any, dict[str, Any]]:
        transcript_path = context.artifact_directory / _LLM_TRANSCRIPT_FILENAME
        _write_transcript_header(transcript_path)
        history = [Message("system", static_prompt)] if static_prompt else []
        retry_limit = int(context.manifest["metadata"]["parameter_recommendation_retries"])
        llm_session = LlmSession(
            self.backend,
            transcript_path,
            history=history,
            max_recommendation_calls=1 + retry_limit,
            _initializer=(
                (lambda session: _ensure_stage_ask(context, session, self.stage_root))
                if context.stage_id in _WORKFLOW_STAGES
                else None
            ),
        )
        contract = _load_stage_contract(context.stage_id, self.stage_root)
        _resolve_runtime_null_hooks(
            context=context,
            contract=contract,
            session=llm_session,
        )
        if context.stage_id == "review":
            from .stages.review._check_consistency import run as run_consistency
            from .stages.review._inspect_results import run as inspect_results
            from .stages.review._list_literature import run as list_literature

            inspected = inspect_results(context)
            run_consistency(context)
            if isinstance(self.backend, OfflineBackend):
                from .stages.review._offline import run as run_offline_review

                run_offline_review(context)
                return self._finish_context(context, llm_turns=0)
            literature = list_literature(context)
            context.state["review_preflight"] = {
                "results": inspected.get("results", []),
                "reports": inspected.get("reports", []),
                "consistency": copy.deepcopy(context.state["consistency"]),
                "literature_candidates": literature.get("candidates", []),
            }
        if context.stage_id in _WORKFLOW_STAGES:
            workflow = importlib.import_module(f"lamet_agent.stages.{context.stage_id}.workflow")
            workflow.run(context, llm_session)
            return self._finish_context(context, llm_turns=llm_session.calls)

        dynamic_job = {
            "stage_id": context.stage_id,
            "job_id": context.job_id,
            "params": _summarize(context.params),
            "artifact_directory": str(context.artifact_directory),
        }
        if context.stage_id == "review":
            dynamic_job["review_context"] = context.state["review_preflight"]
        else:
            dynamic_job["inputs"] = _summarize(context.inputs)
            dynamic_job["input_summaries"] = _summarize(context.input_summaries)
        messages = [
            Message("system", static_prompt),
            Message(
                "user",
                "Begin by inspecting the supplied inputs and follow the stage decision policy.\n\n"
                + json.dumps(dynamic_job, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
            ),
        ]
        tool_schemas = [tool.schema for tool in tools]
        tool_map = {tool.name: tool for tool in tools}

        def invoke_call(name: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
            _emit_progress(f"Executing: {name}...", style="running")
            try:
                observation = _invoke(tool_map[name], context, arguments)
            except Exception:
                _emit_progress(f"Execution failed: {name}.", style="attention")
                raise
            return observation

        def reject_text(_text: str) -> str | None:
            raise RuntimeError(f"job '{context.job_id}' returned no tool call")

        _run_conversation(
            session=llm_session,
            messages=messages,
            tool_schemas=tool_schemas,
            tool_names=set(tool_map),
            prompt_digest=digest,
            label=f"{context.stage_id}/{context.job_id}",
            invoke_call=invoke_call,
            handle_text=reject_text,
            is_terminal=lambda: context.summary is not None,
            max_turns=self.max_tool_steps,
            max_tool_steps=self.max_tool_steps,
        )
        if context.summary is None or context.output is None:
            raise RuntimeError(f"job '{context.job_id}' did not call a terminal tool")
        remaining = _unresolved_null_hooks(
            context.params,
            context._param_rules,
            root_document=context.manifest,
        )
        if remaining:
            paths = [rule.path for rule in remaining]
            raise RuntimeError(f"job '{context.job_id}' finished with unresolved null hooks: {paths}")
        (context.artifact_directory / "summary.json").write_text(
            json.dumps(context.summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        return context.output, context.summary

    def plan_manifest(
        self,
        manifest_path: str | Path,
        *,
        output_path: str | Path | None = None,
        in_place: bool = False,
        run_after: bool = False,
        plan_log_dir: str | Path | None = None,
        tui: Any | None = None,
    ) -> Path | None:
        """Run the Plan extension within the same active UI and conversation framework."""
        selected_ui = tui or self.ui
        with use_ui(selected_ui):
            if hasattr(selected_ui, "start"):
                selected_ui.start()
            if hasattr(selected_ui, "set_phase"):
                selected_ui.set_phase("plan")
            return self._plan_manifest(
                manifest_path,
                output_path=output_path,
                in_place=in_place,
                run_after=run_after,
                plan_log_dir=plan_log_dir,
                tui=selected_ui,
            )

    def _plan_manifest(
        self,
        manifest_path: str | Path,
        *,
        output_path: str | Path | None = None,
        in_place: bool = False,
        run_after: bool = False,
        plan_log_dir: str | Path | None = None,
        tui: Any | None = None,
    ) -> Path | None:
        """Repair and confirm one authored manifest through the shared agent loop."""
        from .plan.state import PlanState
        from .plan.tools import planning_controller_prompt, planning_tool_schemas, run_planning_tool

        source = Path(manifest_path).expanduser().resolve()
        if output_path is not None and in_place:
            raise ValueError("output_path and in_place are mutually exclusive")
        manifest = load_manifest(source)
        if in_place:
            target = source
        elif output_path is not None:
            target = Path(output_path).expanduser().resolve()
        else:
            answer = tui.ask_output_path(source).strip()
            entered = Path(answer).expanduser() if answer else source
            target = (entered if entered.is_absolute() else source.parent / entered).resolve()
        if target.parent != source.parent:
            raise ValueError(
                "planned output must remain beside the source manifest so relative paths keep their meaning"
            )
        if target.is_dir():
            raise ValueError("planned output must name a file, not a directory")
        overwrites_source = target == source or (target.exists() and target.samefile(source))
        if overwrites_source and not tui.confirm(f"Save in place and overwrite the original manifest {source}?"):
            return None
        state = PlanState(source, target, copy.deepcopy(manifest.document), copy.deepcopy(manifest.document))
        state.refresh()
        initial_revision: str | None = None

        def review_plan() -> bool | str | None:
            return tui.review_manifest(state, run_after=run_after)

        if not state.issues:
            decision = review_plan()
            if decision is True:
                return source if target == source else state.save()
            if not isinstance(decision, str) or not decision.strip():
                return None
            initial_revision = decision.strip()

        system_prompt = planning_controller_prompt()
        tool_schemas = planning_tool_schemas()
        initial = json.dumps(
            {
                "task": "Complete this authored manifest through conversation with the user.",
                "manifest_path": str(source),
                "output_path": str(target),
                "manifest": state.candidate,
                "issue_count": len(state.issues),
                "issues": state.packets,
            },
            separators=(",", ":"),
            ensure_ascii=False,
        )
        messages = [Message("system", system_prompt), Message("user", initial)]
        if initial_revision is not None:
            messages.append(Message("user", initial_revision))
        digest = hashlib.sha256(
            json.dumps(
                {"system": system_prompt, "tools": tool_schemas, "backend": self.backend.identity},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        transcript_path = None
        if plan_log_dir is not None:
            transcript_root = Path(plan_log_dir).expanduser().resolve()
            transcript_root.mkdir(parents=True, exist_ok=True)
            name = f"{source.stem}-{datetime.now():%Y%m%d-%H%M%S-%f}"
            index = 0
            while True:
                transcript_directory = transcript_root / (name if index == 0 else f"{name}-{index}")
                try:
                    transcript_directory.mkdir()
                    break
                except FileExistsError:
                    index += 1
            transcript_path = transcript_directory / _LLM_TRANSCRIPT_FILENAME
            _write_transcript_header(transcript_path)
            tui.log(f"Plan transcript: {os.path.relpath(transcript_path)}")
        llm_session = LlmSession(self.backend, transcript_path)
        terminal: dict[str, Any] = {}

        def invoke_call(name: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
            observation = run_planning_tool(state, name, arguments)
            if name == "apply_manifest_patch" and observation.get("ok"):
                tui.show_patch(observation.get("edits", []), state)
            if name == "finish_plan" and observation.get("ready"):
                raw_changes = observation.get("changes")
                terminal.update(
                    {
                        "ready": True,
                        "summary": str(observation.get("summary") or "Plan is ready."),
                        "changes": [str(item) for item in raw_changes] if isinstance(raw_changes, list) else [],
                    }
                )
            if name == "cancel_plan" and observation.get("cancelled"):
                terminal["cancelled"] = True
            return observation

        def handle_text(text: str) -> str:
            return tui.ask(text, state, placeholder="Answer the question or describe a change…")

        while True:
            terminal.clear()
            _run_conversation(
                session=llm_session,
                messages=messages,
                tool_schemas=tool_schemas,
                tool_names={schema["function"]["name"] for schema in tool_schemas},
                prompt_digest=digest,
                label="plan",
                invoke_call=invoke_call,
                handle_text=handle_text,
                is_terminal=lambda: bool(terminal),
                max_turns=None,
                max_tool_steps=None,
            )
            if terminal.get("cancelled"):
                tui.write("Planning cancelled; run mode was not started.")
                return None
            if terminal.get("ready"):
                tui.write("\n● Proposed plan")
                tui.write(terminal["summary"])
                for change in terminal["changes"]:
                    tui.write(f"- {change}")
                decision = review_plan()
                if decision is True:
                    saved = state.save()
                    tui.write(f"Saved {saved}")
                    return saved
                if isinstance(decision, str) and decision.strip():
                    messages.append(Message("user", decision.strip()))
                    continue
                return None

    def run_manifest(self, manifest: Manifest) -> dict[str, Any]:
        """Run one manifest within the session UI and close session resources."""
        with use_ui(self.ui):
            try:
                return self._run_manifest(manifest)
            finally:
                self.close()

    @staticmethod
    def _artifact_root(jobs: Sequence[Job]) -> Path:
        if not jobs:
            raise ValueError("manifest has no jobs")
        return jobs[0].artifact_directory.parents[1]

    @staticmethod
    def _assert_safe_artifact_root(path: Path, manifest: Manifest) -> None:
        resolved = path.resolve()
        forbidden = {
            Path("/").resolve(),
            Path.home().resolve(),
            manifest.path.parent.resolve(),
            manifest.root_directory.resolve(),
        }
        if resolved in forbidden or len(resolved.parts) < 3:
            raise ValueError(f"refusing to overwrite unsafe artifacts directory: {resolved}")
        if path.is_symlink():
            raise ValueError(f"refusing to overwrite symlinked artifacts directory: {path}")

    def _prepare_artifact_directory(self, manifest: Manifest) -> tuple[list[Job], Path]:
        """Resolve an empty/new artifact root or ask before replacing nonempty output."""
        while True:
            jobs = list(manifest.jobs)
            root = self._artifact_root(jobs)
            if root.exists() and not root.is_dir():
                raise ValueError(f"artifacts_directory is not a directory: {root}")
            nonempty = root.is_dir() and next(root.iterdir(), None) is not None
            if not nonempty:
                return jobs, root
            self.ui.warning(f"artifacts directory is not empty: {root}")
            if self.ui.confirm(f"Overwrite all contents of {root}?"):
                self._assert_safe_artifact_root(root, manifest)
                shutil.rmtree(root)
                return jobs, root
            replacement = self.ui.ask(
                "Enter a new artifacts_directory path (relative to metadata.root_directory or absolute):",
                placeholder="Enter an artifacts directory path…",
            ).strip()
            if not replacement:
                self.ui.log("A nonempty artifacts path is required.", level="error")
                continue
            manifest.document["metadata"]["artifacts_directory"] = replacement
            manifest.jobs = ()
            issues = manifest.validate(stage_root=self.stage_root)
            if issues:
                detail = "\n".join(f"{issue.path}: {issue.message}" for issue in issues)
                raise ValueError("new artifacts path made the manifest invalid:\n" + detail)

    def _run_manifest(self, manifest: Manifest) -> dict[str, Any]:
        """Validate and run one already-loaded manifest in authored order."""
        if not isinstance(manifest, Manifest):
            raise TypeError("run_manifest requires a loaded Manifest")
        self.ui.start()
        self.ui.set_phase("run")
        self._outputs.clear()
        self._summaries.clear()
        self._review_summaries.clear()
        self._stage_bundles.clear()
        issues = manifest.validate(stage_root=self.stage_root)
        if issues:
            raise ValueError("\n".join(f"{issue.path}: {issue.message}" for issue in issues))
        jobs, artifact_root = self._prepare_artifact_directory(manifest)
        document = manifest.document
        jobs_by_stage = manifest.jobs_by_stage
        progress_mode = _resolve_progress_mode(self.progress_mode, has_systematics=manifest.has_systematics)
        jobs_by_id = {job.job_id: job for job in jobs}
        artifact_root.mkdir(parents=True, exist_ok=True)
        (artifact_root / "resolved_manifest.json").write_text(
            json.dumps(document, indent=2, sort_keys=True), encoding="utf-8"
        )
        manifest_file = manifest.path
        metadata = document["metadata"]
        stage_ids = [str(stage_id) for stage_id in document["stages"]]
        _emit_progress(f"Run: {metadata['run_id']}  backend={self.backend.identity}")
        _emit_progress(f"Stages: {', '.join(stage_ids)}")
        _emit_progress("")
        stage_reports: dict[str, str] = {}
        stage_records: list[StageReportRecord] = []
        stage_shared: dict[str, Any] = {}
        stage_progress = None
        parallel = _ParallelPool(int(metadata["workers"]))
        try:
            for job in jobs:
                stage_id = job.stage_id
                stage_jobs = jobs_by_stage.get(stage_id)
                if not stage_jobs:
                    raise ValueError(f"Stage '{stage_id}' has no indexed jobs")
                if job is stage_jobs[0]:
                    stage_shared = {}
                    if stage_records:
                        raise RuntimeError("stage report records leaked across a stage boundary")
                    _emit_progress("")
                    _emit_progress(f"Stage: {stage_id}")
                    if progress_mode == "stage":
                        stage_progress = self.ui.start_progress(stage_id, total=len(stage_jobs), unit="job")
                self.ui.set_running_job(stage_id, job.job_id)
                _emit_progress(f"Job: {stage_id}/{job.job_id}")
                job.artifact_directory.mkdir(parents=True, exist_ok=False)
                resolved_inputs: dict[str, Any] = {}
                input_summaries: dict[str, Any] = {}
                for role, source in job.inputs.items():
                    resolved_inputs[role], input_summaries[role] = manifest._resolve_source(
                        source,
                        outputs=self._outputs,
                        summaries=self._summaries,
                    )
                seed_sequence = np.random.SeedSequence(
                    [int(metadata["random_seed"]), job.stage_index - 1, job.job_index]
                )
                context = ToolContext(
                    document,
                    manifest_file,
                    stage_id,
                    job.job_id,
                    copy.deepcopy(dict(job.params)),
                    resolved_inputs,
                    input_summaries,
                    {"show_job_progress": progress_mode == "job", "stage_shared": stage_shared},
                    job.artifact_directory,
                    np.random.default_rng(seed_sequence),
                    _parallel=parallel,
                    runtime_records={
                        job_id: {
                            "output": self._outputs[job_id],
                            "summary": self._summaries[job_id],
                            "review_summary": self._review_summaries[job_id],
                            "artifact_directory": jobs_by_id[job_id].artifact_directory,
                        }
                        for job_id in self._outputs
                    },
                )
                bundle = self._stage_bundles.get(stage_id)
                if bundle is None:
                    offline_review = stage_id == "review" and isinstance(self.backend, OfflineBackend)
                    if stage_id in _WORKFLOW_STAGES or offline_review:
                        tools, static_prompt, digest = [], "", ""
                    else:
                        tools = _discover_tools(stage_id, stage_root=self.stage_root)
                        static_prompt, digest = _build_static_prompt(
                            job=job,
                            tools=tools,
                            stage_root=self.stage_root,
                            backend_identity=self.backend.identity,
                        )
                    self._stage_bundles[stage_id] = (tools, static_prompt, digest)
                else:
                    tools, static_prompt, digest = bundle
                output, summary = self._run_context(context, tools, static_prompt, digest)
                summary = copy.deepcopy(summary)
                (context.artifact_directory / "summary.json").write_text(
                    json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
                )
                self._outputs[job.job_id] = output
                self._summaries[job.job_id] = summary
                self._review_summaries[job.job_id] = _review_summary(context, summary)
                stage_records.append(
                    StageReportRecord(
                        job_id=job.job_id,
                        params=copy.deepcopy(context.params),
                        inputs=dict(context.inputs),
                        output=output,
                        summary=copy.deepcopy(summary),
                        artifact_directory=job.artifact_directory,
                    )
                )
                if stage_progress is not None:
                    self.ui.advance_progress(stage_progress)
                if job is stage_jobs[-1]:
                    _emit_progress(f"Writing stage report: {stage_id}...")
                    report = _write_stage_report(stage_id, stage_records, stage_root=self.stage_root)
                    if report is not None:
                        stage_reports[stage_id] = str(report)
                    _emit_progress(f"Stage {stage_id} finished.")
                    stage_records = []
                    if stage_progress is not None:
                        self.ui.finish_progress(stage_progress)
                        stage_progress = None
            if stage_records:
                raise RuntimeError("final stage did not reach its indexed report boundary")
        finally:
            if stage_progress is not None:
                self.ui.finish_progress(stage_progress, success=False)
            parallel.close()
        _emit_progress("=" * 60)
        _emit_progress(f"Agent run complete ({len(jobs)} job(s)).")
        _emit_progress("=" * 60)
        return {"outputs": dict(self._outputs), "summaries": dict(self._summaries), "stage_reports": stage_reports}

    def close(self) -> None:
        """Close the shared backend and UI; repeated calls are safe."""
        close_backend = getattr(self.backend, "close", None)
        if callable(close_backend):
            close_backend()
        self.ui.close()


def create_session(
    backend: LlmBackend,
    *,
    ui: PlainUi | None = None,
    progress_mode: Literal["auto", "stage", "job", "none"] = "auto",
) -> _AgentSession:
    """Create an isolated workflow session for one resolved LLM backend."""
    return _AgentSession(backend, ui=ui or create_ui(), progress_mode=progress_mode)


__all__ = [
    "ToolContext",
    "create_session",
]
