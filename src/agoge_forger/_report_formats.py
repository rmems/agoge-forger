"""Report output choices shared with CLI option declarations."""

from enum import Enum


class BundleVerifyFormat(str, Enum):
    """Supported `agoge verify-bundle --format` renderings."""

    json = "json"
    table = "table"
