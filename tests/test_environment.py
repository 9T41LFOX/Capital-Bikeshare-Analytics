import pytest

from src import environment as env


def test_python_version_supported():
    assert env.python_ok(), f"Python >= {env.MIN_PYTHON} required, got {env.describe_python()}"


@pytest.mark.parametrize("import_name,dist_name", list(env.REQUIRED_PACKAGES.items()))
def test_package_installed_and_importable(import_name, dist_name):
    status = env.check_package(import_name, dist_name)
    assert status.ok, f"{dist_name}: {status.detail}"


def test_no_prerelease_packages_installed():
    assert env.find_prereleases() == [], "pre-release builds installed: " + str(env.find_prereleases())
