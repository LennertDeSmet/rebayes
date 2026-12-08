"""Every public subpackage imports on its own, in a fresh interpreter."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "rebayes.formal",
        "rebayes.formal.symbol",
        "rebayes.core.algebras",
        "rebayes.families",
    ],
)
def test_subpackage_imports_first(module):
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
