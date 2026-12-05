"""A small verification framework: each check recomputes something independently and compares it with a saved result."""
from __future__ import annotations

import datetime as dt
import json
import math
import platform
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Callable


class SkipCheck(Exception):
    """Raised by a check that cannot run in this environment (for example when Streamlit is not installed)."""


@dataclass
class Result:
    category: str
    name: str
    status: str            # PASS | FAIL | SKIP
    expected: str = ""
    actual: str = ""
    detail: str = ""


def fmt(x) -> str:
    return f"{x:.6g}" if isinstance(x, float) else str(x)


def close(a: float, b: float, tol: float = 1e-6, rel: float = 1e-9) -> bool:
    """True when two numbers agree within an absolute tolerance or a relative tolerance (use tol=0 for tiny p-values)."""
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= max(tol, rel * max(abs(a), abs(b)))


class Verifier:
    def __init__(self) -> None:
        self.results: list[Result] = []

    def run(self, category: str, name: str, fn: Callable[[], tuple[bool, object, object, str]]) -> None:
        """Run one check. fn returns (passed, independent value, saved value, note). Exceptions become FAIL (missing file, bug, tampering)."""
        try:
            ok, expected, actual, detail = fn()
            self.results.append(Result(category, name, "PASS" if ok else "FAIL", fmt(expected), fmt(actual), detail))
        except SkipCheck as exc:
            self.results.append(Result(category, name, "SKIP", detail=str(exc)))
        except FileNotFoundError as exc:
            self.results.append(Result(category, name, "FAIL", detail=f"missing file: {exc}"))
        except Exception as exc:  # noqa: BLE001
            self.results.append(Result(category, name, "FAIL", detail=f"{type(exc).__name__}: {exc}"))

    def compare(self, category: str, name: str, expected_fn: Callable[[], float], actual_fn: Callable[[], float], tol: float = 1e-6, note: str = "", rel: float = 1e-9) -> None:
        def _f():
            e, a = float(expected_fn()), float(actual_fn())
            return close(e, a, tol, rel), e, a, note
        self.run(category, name, _f)

    @property
    def passed(self) -> int:
        return sum(r.status == "PASS" for r in self.results)

    @property
    def failed(self) -> int:
        return sum(r.status == "FAIL" for r in self.results)

    @property
    def skipped(self) -> int:
        return sum(r.status == "SKIP" for r in self.results)

    def by_category(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for r in self.results:
            out.setdefault(r.category, {"PASS": 0, "FAIL": 0, "SKIP": 0})[r.status] += 1
        return out

    def extend(self, other: "Verifier") -> None:
        self.results.extend(other.results)


def environment_info() -> dict[str, str]:
    pkgs = {}
    for name in ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "streamlit", "plotly", "matplotlib", "pytest"]:
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = "not installed"
    return {"python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}", **pkgs}


def render_markdown(v: Verifier, root: Path) -> str:
    L = ["# Verification Report\n",
         f"*Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `python main.py verify`. Every check recomputes a result independently "
         "(raw CSV files, plain Python, NumPy, pandas, SciPy) and compares it with what the pipeline saved.*\n",
         f"**Result: {v.passed} passed, {v.failed} failed, {v.skipped} skipped** ({len(v.results)} checks)\n",
         "## Summary by category\n", "| Category | Passed | Failed | Skipped |", "|---|---|---|---|"]
    L += [f"| {cat} | {c['PASS']} | {c['FAIL']} | {c['SKIP']} |" for cat, c in v.by_category().items()]
    L += ["", "## Environment\n", "| Item | Version |", "|---|---|"] + [f"| {k} | {val} |" for k, val in environment_info().items()]
    manifest = root / "data" / "raw" / "checksums.json"
    if manifest.exists():
        L += ["", "## Raw data fingerprints (SHA-256)\n", "| File | SHA-256 |", "|---|---|"]
        L += [f"| {n} | `{i['sha256']}` |" for n, i in json.loads(manifest.read_text()).items()]
    L += ["", "## All checks\n", "| Status | Category | Check | Independent value | Saved value | Note |", "|---|---|---|---|---|---|"]
    for r in sorted(v.results, key=lambda r: {"FAIL": 0, "SKIP": 1, "PASS": 2}[r.status]):
        L.append(f"| {r.status} | {r.category} | {r.name} | {r.expected} | {r.actual} | {r.detail} |")
    return "\n".join(L) + "\n"


def write_report(v: Verifier, root: Path) -> tuple[Path, Path]:
    (root / "reports" / "metrics").mkdir(parents=True, exist_ok=True)
    md, js = root / "reports" / "verification_report.md", root / "reports" / "metrics" / "verification_report.json"
    md.write_text(render_markdown(v, root), encoding="utf-8")
    js.write_text(json.dumps({"passed": v.passed, "failed": v.failed, "skipped": v.skipped, "environment": environment_info(), "checks": [asdict(r) for r in v.results]}, indent=2), encoding="utf-8")
    return md, js
