"""The package imports its own modules relative to deeprank_ab, also inside functions."""

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[2] / "src" / "deeprank_ab"


def test_no_top_level_imports_of_project_modules():
    local = {p.stem for p in PKG.rglob("*.py") if "ANARCI" not in p.parts}
    local |= {"tools", "src", "scripts", "anarci"}
    bad = []
    for f in PKG.rglob("*.py"):
        if "ANARCI" in f.parts:  # vendored code, not changed
            continue
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            bad += [f"{f.name}:{node.lineno} {n}" for n in names if n.split(".")[0] in local]
    assert bad == []
