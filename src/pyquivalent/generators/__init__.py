"""Seeded data generators. Output is byte-identical for a given generator, recipe and seed."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from . import cross_section, panel
from .recipe import CROSS_SECTION, PANEL, Generated, RecipeError

GENERATORS: dict[str, Callable[..., Generated]] = {
    CROSS_SECTION: cross_section.generate,
    PANEL: panel.generate,
}


def generate(generator: str, params: Any, size: int, seed: int) -> Generated:
    """Generate data for ``generator`` (e.g. ``"panel/v1"``) from a recipe, size and seed."""
    if generator not in GENERATORS:
        raise RecipeError(f"unknown generator {generator!r}; available: {', '.join(GENERATORS)}")
    return GENERATORS[generator](params, size, seed)


__all__ = ["GENERATORS", "Generated", "RecipeError", "generate"]
