"""Errors shared across stages."""

from __future__ import annotations


class InfraError(Exception):
    """A network or service outage, or a machine missing a tool: retried by CI, never
    published."""
