"""Run-lifecycle commands: report readiness, then reclaim disk."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Annotated, Any, NoReturn

import typer

from .._report_formats import CleanupFormat, RunStatusFormat
from ..logging import logger
from ..path_safety import resolve_existing_path
from ._app import CLI_PATH_ERRORS, app, exit_on_error

if TYPE_CHECKING:
    from ..cleanup_run import CleanupOptions


def _resolve_run_status_run_dir(run_dir: str) -> str:
    # Keep RuntimeError in the controlled boundary for platforms whose user-home
    # expansion can raise it; POSIX normally leaves an unknown `~user` unresolved,
    # which becomes FileNotFoundError during strict resolution.
    try:
        return str(resolve_existing_path(run_dir, must_be_dir=True))
    except CLI_PATH_ERRORS as e:
        exit_on_error(e)


def _resolve_optional_merged_dir(merged_dir: str | None) -> str | None:
    """Resolve --merged-dir, or keep the raw path when it is not exported yet."""
    if merged_dir is None:
        return None
    try:
        resolved = resolve_existing_path(merged_dir)
    except FileNotFoundError:
        # A merged model that has not been exported yet is a legitimate
        # "not ready" answer, so report it as absent instead of failing.
        return merged_dir
    except CLI_PATH_ERRORS as e:
        exit_on_error(e)
    if not resolved.is_dir():
        # Something exists there but it is not an exported merge. run-status
        # reports that as absent too; failing here would be the odd one out.
        return merged_dir
    return str(resolved)


def _emit_run_status(report: dict[str, Any], output_format: RunStatusFormat) -> None:
    # stdout, not the logger: the JSON report is meant to be piped into jq.
    from ..run_status import format_run_status_table

    if output_format == RunStatusFormat.table:
        typer.echo(format_run_status_table(report))
        return
    typer.echo(json.dumps(report, indent=2))


@app.command()
def run_status(
    run_dir: str = typer.Argument(..., help="Run directory to inspect (adapters/<run_name>)"),
    merged_dir: str | None = typer.Option(
        None, "--merged-dir", help="Merged model directory (defaults to merged/<run_name>)"
    ),
    output_format: Annotated[
        RunStatusFormat, typer.Option("--format", help="Report format")
    ] = RunStatusFormat.json,
    allow_unsafe_serialization: bool = typer.Option(
        False, help="Accept legacy .bin adapter artifacts"
    ),
):
    """Report resume/export readiness for a training run directory."""

    from ..run_status import build_run_status

    # Validate first so bad paths still exit 1, then pass the original
    # argument so build_run_status can keep the logical adapters/<run>
    # path for conventional merged/<run_name> discovery.
    _resolve_run_status_run_dir(run_dir)
    safe_merged_dir = _resolve_optional_merged_dir(merged_dir)
    try:
        report = build_run_status(
            run_dir,
            merged_dir=safe_merged_dir,
            allow_unsafe=allow_unsafe_serialization,
        )
    except (ValueError, OSError) as e:
        # Inspection walks the run directory, so a permission or I/O failure can
        # surface here rather than at path resolution. Report it the same way as
        # a bad path — a logged error and exit 1 — instead of a raw traceback.
        exit_on_error(e)
    _emit_run_status(report, output_format)


@contextmanager
def _quiet_logger(quiet: bool):
    """Silence the shared logger while a single JSON document is produced.

    The logger renders to stdout, so anything logged from any depth — a sizing
    warning, a hashing error raised up through `write_artifact_index` — lands in
    the middle of the payload and stops it parsing. Everything an operator needs
    is already in the report, so the whole run is muted rather than chasing each
    call site that might log.
    """
    if not quiet:
        yield
        return
    previous = logger.level
    logger.setLevel(logging.CRITICAL + 1)
    try:
        yield
    finally:
        logger.setLevel(previous)


def _emit_cleanup(report: dict[str, Any], output_format: CleanupFormat) -> None:
    # Same split as run-status: the machine-readable payload goes to stdout so
    # it can be piped, while the operator account goes through the logger.
    from ..cleanup_run import format_cleanup_table

    if output_format == CleanupFormat.table:
        typer.echo(format_cleanup_table(report))
        return
    typer.echo(json.dumps(report, indent=2))


def _cleanup_merged_dir(merged_dir: str | None) -> str | None:
    """Resolve --merged-dir without exiting, so JSON mode can stay parseable."""
    if merged_dir is None:
        return None
    try:
        resolved = resolve_existing_path(merged_dir)
    except FileNotFoundError:
        return merged_dir
    if resolved.is_dir():
        return str(resolved)
    return merged_dir


def _fail_cleanup(exc: BaseException, *, quiet: bool) -> NoReturn:
    """JSON mode emits a document; table mode uses the shared log-and-exit path."""
    if quiet:
        typer.echo(json.dumps({"error": str(exc)}))
        raise typer.Exit(code=1)
    exit_on_error(exc)


def _run_cleanup(run_dir: str, options: CleanupOptions, *, dry_run: bool) -> dict[str, Any]:
    # Resolve here so a missing path is the same error in both formats,
    # but do not go through exit_on_error until after the quiet scope:
    # that helper logs via RichHandler on stdout and would break JSON.
    from ..cleanup_run import execute_cleanup, plan_cleanup

    resolve_existing_path(run_dir, must_be_dir=True)
    plan = plan_cleanup(run_dir, options)
    if dry_run:
        return plan
    return execute_cleanup(plan)


def _finish_cleanup(report: dict[str, Any], output_format: CleanupFormat) -> None:
    from ..cleanup_run import log_cleanup

    if output_format is not CleanupFormat.json:
        log_cleanup(report)
    _emit_cleanup(report, output_format)
    if report["failed"]:
        raise typer.Exit(code=1)


@app.command()
def cleanup_run(
    run_dir: str = typer.Argument(..., help="Run directory to prune (adapters/<run_name>)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="List candidates and exit"),
    keep_latest: int = typer.Option(0, help="Keep the N newest valid checkpoints"),
    force: bool = typer.Option(False, "--force", help="Prune even when no final artifact exists"),
    merged_dir: str | None = typer.Option(
        None, "--merged-dir", help="Merged model directory (defaults to merged/<run_name>)"
    ),
    output_format: Annotated[
        CleanupFormat, typer.Option("--format", help="Report format")
    ] = CleanupFormat.table,
    allow_unsafe_serialization: bool = typer.Option(
        False, help="Accept legacy .bin adapter artifacts"
    ),
):
    """Remove checkpoint directories from a run that has already been exported."""

    from ..cleanup_run import CleanupOptions

    quiet = output_format == CleanupFormat.json
    try:
        with _quiet_logger(quiet):
            report = _run_cleanup(
                run_dir,
                CleanupOptions(
                    keep_latest=keep_latest,
                    allow_unsafe=allow_unsafe_serialization,
                    force=force,
                    merged_dir=_cleanup_merged_dir(merged_dir),
                ),
                dry_run=dry_run,
            )
    except CLI_PATH_ERRORS as e:
        # plan_cleanup re-resolves the run directory, so it can raise anything
        # resolve_existing_path raises — RuntimeError on a symlink loop included.
        _fail_cleanup(e, quiet=quiet)
    _finish_cleanup(report, output_format)
