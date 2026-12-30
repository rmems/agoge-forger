"""Report output choices shared with CLI option declarations."""

from enum import Enum


class RunStatusFormat(str, Enum):
    """Supported `agoge run-status --format` renderings."""

    json = "json"
    table = "table"


class CleanupFormat(str, Enum):
    """Supported `agoge cleanup-run --format` renderings."""

    json = "json"
    table = "table"


class BundleVerifyFormat(str, Enum):
    """Supported `agoge verify-bundle --format` renderings."""

    json = "json"
    table = "table"
