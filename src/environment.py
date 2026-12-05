"""Environment verification: Python version and required package versions."""
from __future__ import annotations

import importlib
import platform
import sys
from dataclasses import dataclass
from importlib import metadata

from packaging.version import InvalidVersion, Version

# import name -> distribution (PyPI) name
REQUIRED_PACKAGES: dict[str, str] = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "plotly": "plotly",
    "statsmodels": "statsmodels",
    "sklearn": "scikit-learn",
    "streamlit": "streamlit",
    "pyarrow": "pyarrow",
    "joblib": "joblib",
    "ipykernel": "ipykernel",
    "nbformat": "nbformat",
    "pytest": "pytest",
    "packaging": "packaging",
}

# Lower bounds that were verified to ship CPython 3.15 Windows wheels (Phase 0).
MIN_VERSIONS: dict[str, str] = {
    "numpy": "2.5.3",
    "statsmodels": "0.15.0",
    "scikit-learn": "1.9.1",
    "pyarrow": "26.0.0",
}

MIN_PYTHON: tuple[int, int] = (3, 14)


@dataclass(frozen=True)
class PackageStatus:
    import_name: str
    dist_name: str
    version: str | None
    importable: bool
    meets_minimum: bool
    detail: str

    @property
    def ok(self) -> bool:
        return self.importable and self.meets_minimum


def check_package(import_name: str, dist_name: str) -> PackageStatus:
    """Check that a package is installed, importable and recent enough."""
    try:
        version = metadata.version(dist_name)
    except metadata.PackageNotFoundError:
        return PackageStatus(import_name, dist_name, None, False, False, "not installed")

    try:
        importlib.import_module(import_name)
    except Exception as exc:  # noqa: BLE001 - any import failure is reportable
        return PackageStatus(import_name, dist_name, version, False, False,
                             f"import failed: {type(exc).__name__}: {exc}")

    minimum = MIN_VERSIONS.get(dist_name)
    if minimum is not None:
        try:
            if Version(version) < Version(minimum):
                return PackageStatus(import_name, dist_name, version, True, False,
                                     f"older than verified minimum {minimum}")
        except InvalidVersion:
            return PackageStatus(import_name, dist_name, version, True, False,
                                 "unparseable version string")
    return PackageStatus(import_name, dist_name, version, True, True, "ok")


def check_all() -> list[PackageStatus]:
    return [check_package(i, d) for i, d in REQUIRED_PACKAGES.items()]


def python_ok() -> bool:
    return sys.version_info[:2] >= MIN_PYTHON


def describe_python() -> str:
    return f"Python {platform.python_version()} ({platform.system()} {platform.machine()})"


def find_prereleases() -> list[tuple[str, str]]:
    """Return (name, version) for every installed distribution that is an
    alpha/beta/rc/dev build - including transitive dependencies.

    The project policy forbids pre-release builds. pip can pick one silently when
    a dependency's own specifier contains a pre-release marker (e.g. ``>=1.17.0rc1``).
    """
    found: list[tuple[str, str]] = []
    for dist in metadata.distributions():
        name = dist.metadata["Name"] or "<unknown>"
        try:
            if Version(dist.version).is_prerelease:
                found.append((name, dist.version))
        except InvalidVersion:
            found.append((name, f"{dist.version} (unparseable)"))
    return sorted(set(found), key=lambda item: item[0].lower())
