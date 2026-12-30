"""Shared Typer application and command error handling."""

from typing import NoReturn

import typer

from ..logging import logger

app = typer.Typer(help="Agoge Forger CLI")

# What a path resolution or a filesystem inspection can raise. `resolve_existing_path`
# raises ValueError for empty/traversal/wrong-type paths and propagates whatever
# `Path.resolve(strict=True)` raises, RuntimeError on a symlink loop included.
CLI_PATH_ERRORS = (FileNotFoundError, ValueError, NotADirectoryError, OSError, RuntimeError)


def exit_on_error(exc: BaseException) -> NoReturn:
    """Log a failure and stop the CLI with exit 1 rather than a raw traceback."""
    logger.error(str(exc))
    raise typer.Exit(code=1)
