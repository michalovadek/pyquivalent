"""pyquivalent: run two implementations on identical data; record agreement and speed."""

from importlib.metadata import version

# The version is set in pyproject.toml only.
__version__ = version("pyquivalent")

__all__ = ["__version__"]
