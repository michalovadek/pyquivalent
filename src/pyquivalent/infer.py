"""Infer the packages a piece of R or Python code needs."""

from __future__ import annotations

import ast
import re
import sys

R_BASE = frozenset(
    {
        "base", "stats", "utils", "methods", "graphics", "grDevices", "datasets",
        "tools", "parallel", "grid", "splines", "stats4", "tcltk", "compiler",
    }
)  # fmt: skip

PY_DISTRIBUTIONS = {
    "sklearn": "scikit-learn",
    "skimage": "scikit-image",
    "PIL": "pillow",
    "yaml": "pyyaml",
    "cv2": "opencv-python",
    "bs4": "beautifulsoup4",
}  # any other import is its own distribution name

_NAME = r"[A-Za-z][A-Za-z0-9.]*"
_R_CALL = re.compile(
    rf"\b(?:library|require|requireNamespace)\s*\(\s*(?:character\.only\s*=\s*(?:TRUE|T)\s*,\s*)?"
    rf"(?:\"({_NAME})\"|'({_NAME})'|({_NAME}))"
)
_R_NS = re.compile(rf"(?<![A-Za-z0-9._])({_NAME})\s*:::?\s*[A-Za-z.`\"'%]")
_R_COMMENT = re.compile(r"#[^\n]*")


def r_packages(code: str) -> list[str]:
    """Packages used via library/require/requireNamespace and ``pkg::f``, in order of first use."""
    # Comments are stripped crudely (a '#' inside a string loses the rest of that line).
    code = _R_COMMENT.sub("", code)
    found: list[tuple[int, str]] = []
    for m in _R_CALL.finditer(code):
        found.append((m.start(), next(g for g in m.groups() if g)))
    for m in _R_NS.finditer(code):
        found.append((m.start(), m.group(1)))
    found.sort()
    return [n for n in dict.fromkeys(n for _, n in found) if n not in R_BASE]


def python_packages(code: str) -> list[str]:
    """The distributions of all modules the code imports, inside functions too, without the
    standard library, in order of first import."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    mods: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [(node.lineno, node.col_offset, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.append((node.lineno, node.col_offset, node.module))
    out = []
    for _, _, name in sorted(mods):
        top = name.split(".")[0]
        if top in sys.stdlib_module_names:
            continue
        out.append(PY_DISTRIBUTIONS.get(top, top))
    return list(dict.fromkeys(out))
