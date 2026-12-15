"""Exceptions raised by the package.

Problems with input tables, model bundles and context data raise subclasses of :class:`DarkFleetError`. Invalid
arguments to the array functions in :mod:`dark_fleet.decision` raise ``ValueError``.
"""

from __future__ import annotations


class DarkFleetError(Exception):
    """Base class for every error raised by ``dark_fleet``."""


class ModelNotFoundError(DarkFleetError):
    """The model bundle directory or one of its files does not exist."""


class ModelIntegrityError(DarkFleetError):
    """A bundle file is missing from the manifest or its SHA-256 checksum does not match."""


class SchemaError(DarkFleetError):
    """An input table does not match the expected schema.

    ``problems`` lists every issue found, not only the first one.
    """

    def __init__(self, message: str, problems: list[str] | None = None):
        self.problems = list(problems or [])
        detail = "".join(f"\n  - {p}" for p in self.problems[:20])
        more = f"\n  ... and {len(self.problems) - 20} more" if len(self.problems) > 20 else ""
        super().__init__(message + detail + more)


class MissingContextError(DarkFleetError):
    """Feature extraction needs a context table or reference pool that was not supplied."""
