"""Agoge Forger's flat Typer command line."""

# ruff: noqa: I001
# Import the command declarations in the established help listing order.
from ._app import app

# pylint: disable=unused-import
from . import env  # noqa: F401
from . import train  # noqa: F401
from . import export  # noqa: F401
from . import eval as eval_commands  # noqa: F401
from . import runs  # noqa: F401
from . import release  # noqa: F401
from . import data  # noqa: F401
from . import completion_data  # noqa: F401
from . import consumer  # noqa: F401
# pylint: enable=unused-import

__all__ = ["app"]
