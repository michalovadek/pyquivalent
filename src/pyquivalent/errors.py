"""Errors shared across stages."""

from __future__ import annotations


class InfraError(Exception):
    """A network or service outage, or a machine missing a tool: retried by CI, never
    published."""

    def __init__(self, message: str, log: str = "") -> None:
        super().__init__(message)
        self.log = log
