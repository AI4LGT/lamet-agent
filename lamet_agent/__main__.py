"""Run the LaMET Agent CLI.

Purpose: validate, plan, or execute one JSON manifest.
Inputs: a manifest path plus command-specific output/provider options.
Outputs: deterministic issue text, a completed manifest, or a JSON run summary.
Example: ``python -m lamet_agent validate examples/pion_pdf_gi_manifest.json``.
"""

from __future__ import annotations

import argparse
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Sequence

from .agent import create_session
from .cs_kernel import build_manifest as build_cs_kernel
from .contract import Issue
from .llm import OfflineBackend, create_backend
from .manifest import Manifest, load_manifest
from .ui import PlainUi, create_ui, use_ui


ANALYSES = {"CS_kernel": build_cs_kernel}


def _render_issues(issues: Sequence[Issue]) -> str:
    """Render validation issues for CLI output."""
    return "\n".join(f"{issue.path}: {issue.message} ({issue.physics})" for issue in issues)


def _validate(path: Path) -> tuple[Manifest, list[Issue]]:
    manifest = load_manifest(path)
    return manifest, manifest.validate()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lamet-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate", help="validate one JSON manifest")
    validate.add_argument("manifest", type=Path)
    plan = subparsers.add_parser("plan", help="complete an incomplete manifest through an interactive LLM TUI")
    plan.add_argument("manifest", type=Path)
    plan.add_argument("--provider", required=True, help="registered provider or OpenAI-compatible API URL")
    plan.add_argument("--model", help="model ID; prompts for selection if omitted or unavailable")
    plan.add_argument("--api-key-file", type=Path, help="API key file for API providers")
    plan.add_argument(
        "--output", type=Path, help="output path; prompts for a filename if neither output nor in-place is set"
    )
    plan.add_argument("--in-place", action="store_true", help="overwrite the input manifest after explicit acceptance")
    run = subparsers.add_parser("run", help="execute one validated manifest")
    run.add_argument("manifest", type=Path)
    execution = run.add_mutually_exclusive_group(required=True)
    execution.add_argument("--provider", help="registered agent CLI/API provider or OpenAI-compatible API URL")
    execution.add_argument("--offline", action="store_true", help="run authored jobs and deterministic Review locally")
    run.add_argument("--model", help="model ID; prompts for selection if omitted or unavailable")
    run.add_argument(
        "--api-key-file", type=Path, help="API key file; required for a custom URL, optional for registered APIs"
    )
    run.add_argument(
        "--progress",
        choices=("auto", "stage", "job", "none"),
        default="auto",
        help="progress granularity; auto uses stage progress when systematics are declared, otherwise job progress",
    )
    for command in (plan, run):
        command.add_argument(
            "--plan-log-dir", type=Path,
            help="save Plan LLM transcripts in this directory (disabled by default)",
        )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch one CLI command and return its process status."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "run" and args.offline and (args.model or args.api_key_file or args.plan_log_dir):
        parser.error("--offline cannot be combined with --model, --api-key-file, or --plan-log-dir")
    cli_ui = create_ui()
    with use_ui(cli_ui):
        try:
            cli_ui.start()
            return _dispatch(args, cli_ui)
        finally:
            cli_ui.close()


def _dispatch(args: argparse.Namespace, cli_ui: PlainUi) -> int:
    try:
        document = json.loads(args.manifest.read_text(encoding="utf-8"))
        analysis = document.get("analysis") if isinstance(document, dict) else None
        if analysis is not None:
            if not isinstance(analysis, str) or analysis not in ANALYSES:
                raise ValueError(f"Unknown registered analysis: {analysis}")
            if args.command == "validate":
                with TemporaryDirectory(dir=args.manifest.resolve().parent) as temporary:
                    prepared = ANALYSES[analysis](document, args.manifest.resolve(), work_directory=Path(temporary))
                    issues = prepared.validate()
                message = _render_issues(issues) if issues else f"{analysis} raw inputs and four-stage graph are valid"
                cli_ui.log(message)
                return int(bool(issues))
            if args.command != "run":
                raise ValueError(f"Use validate or run for the {analysis} analysis recipe")
            prepared = ANALYSES[analysis](document, args.manifest.resolve())
            issues = prepared.validate()
            if issues:
                raise ValueError(_render_issues(issues))
            args.manifest = prepared.path
            cli_ui.log(f"{analysis} pipeline: {prepared.path}")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        cli_ui.log(str(exc), level="error")
        return 2
    if args.command == "validate":
        cli_ui.set_phase("validate")
        try:
            _, issues = _validate(args.manifest)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            cli_ui.log(str(exc), level="error")
            return 2
        if issues:
            cli_ui.log(_render_issues(issues))
            return 1
        cli_ui.log("manifest is valid")
        return 0
    if args.command == "plan":
        backend = None
        session = None
        try:
            backend = create_backend(args.provider, args.model, args.api_key_file, select_model=cli_ui.select_model)
            session = create_session(backend, ui=cli_ui)
            planned_path = session.plan_manifest(
                args.manifest,
                output_path=args.output,
                in_place=args.in_place,
                plan_log_dir=args.plan_log_dir,
            )
            if planned_path is None:
                return 1
            manifest = load_manifest(planned_path)
            issues = manifest.validate()
            if issues:
                raise ValueError("accepted plan is not valid:\n" + _render_issues(issues))
            session.ui.log(f"manifest written: {planned_path}")
            return 0
        except (EOFError, OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
            (session.ui if session is not None else cli_ui).log(str(exc), level="error")
            return 2
        finally:
            if session is not None:
                session.close()
            else:
                close_backend = getattr(backend, "close", None)
                if callable(close_backend):
                    close_backend()
    backend = None
    session = None
    try:
        manifest = load_manifest(args.manifest)
        backend = (
            OfflineBackend() if args.offline
            else create_backend(args.provider, args.model, args.api_key_file, select_model=cli_ui.select_model)
        )
        session = create_session(backend, ui=cli_ui, progress_mode=args.progress)
        issues = session.validate_manifest(manifest)
        if issues:
            if args.offline:
                cli_ui.log(_render_issues(issues), level="error")
                return 1
            planned_path = session.plan_manifest(args.manifest, run_after=True, plan_log_dir=args.plan_log_dir)
            if planned_path is None:
                return 1
            manifest = load_manifest(planned_path)
            planned_issues = manifest.validate()
            if planned_issues:
                raise ValueError("accepted plan is not valid:\n" + _render_issues(planned_issues))
        result = session.run_manifest(manifest)
        session.ui.log(json.dumps({"status": "completed", "jobs": sorted(result["summaries"])}, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        (session.ui if session is not None else cli_ui).log(str(exc), level="error")
        return 1
    finally:
        if session is not None:
            session.close()
        else:
            close_backend = getattr(backend, "close", None)
            if callable(close_backend):
                close_backend()


if __name__ == "__main__":
    raise SystemExit(main())
