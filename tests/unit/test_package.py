import re
from importlib.metadata import PackageNotFoundError, version

import pytest

import custom_grid_env


def test_version_is_read_from_package_metadata():
    # Documented in docs/*/installation.md as the installation check.
    try:
        expected = version("custom_grid_env")
    except PackageNotFoundError:
        pytest.skip("custom_grid_env is not installed")

    assert custom_grid_env.__version__ == expected
    assert re.fullmatch(r"\d+\.\d+\.\d+.*", custom_grid_env.__version__)
