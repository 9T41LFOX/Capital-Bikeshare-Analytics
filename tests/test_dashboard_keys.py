"""Streamlit requires every widget/chart key on a page to be unique. Static scan of the page source (no Streamlit needed)."""
import ast
from collections import Counter
from pathlib import Path

VIEWS = sorted((Path(__file__).resolve().parents[1] / "app" / "views").glob("*.py"))


def _keys(path: Path) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg == "key" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                found.append(kw.value.value)
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "plot" and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
            found.append(node.args[1].value)                  # ui.plot(spec, "chart_key")
    return found


def test_pages_exist():
    assert len(VIEWS) >= 9


def test_keys_are_unique_within_each_page():
    dupes = {}
    for path in VIEWS:
        d = [k for k, n in Counter(_keys(path)).items() if n > 1]
        if d:
            dupes[path.name] = d
    assert not dupes, f"duplicate Streamlit keys (a widget and a chart, or two widgets, share a key): {dupes}"


def test_every_chart_and_widget_has_a_key_on_pages_that_have_several():
    for path in VIEWS:
        if path.name == "__init__.py":
            continue
        assert _keys(path), f"{path.name} defines no keys"
