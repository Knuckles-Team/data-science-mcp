"""The kernel sandbox starts without the tool modules (CONN-DATA-SCIENCE-MCP-R017).

Each sandbox interpreter starts inside a time limit, so what it imports is part
of the limit. These check what is loaded, not how long it takes.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.spec("CONN-DATA-SCIENCE-MCP-R017")

#: The module each sandbox role imports.
SANDBOX_ROLES = ("_runner", "_worker", "_candidate_worker")

#: Imports that only serving or training needs.
SERVING = ("scion_sdk", "fastmcp", "data_science_mcp.mcp", "data_science_mcp.ml_engine")

#: Modules a caller may import first; the package root no longer orders them.
FIRST_IMPORTS = (
    "data_science_mcp.mcp_server",
    "data_science_mcp.ml_engine",
    "data_science_mcp.mcp.mcp_quant",
    "data_science_mcp.mcp.mcp_trainers",
    "data_science_mcp.mcp.mcp_training_data",
    "data_science_mcp.mcp.mcp_data_engine",
    "data_science_mcp.mcp.mcp_deep_delegate",
    "data_science_mcp.auth",
    "data_science_mcp.training_pipeline",
)


def _fresh_interpreter(code: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.mark.parametrize("role", SANDBOX_ROLES)
def test_a_sandbox_interpreter_loads_no_serving_module(role):
    loaded = _fresh_interpreter(
        f"import sys, data_science_mcp.kernels.{role}; print('\\n'.join(sys.modules))"
    ).split()

    assert f"data_science_mcp.kernels.{role}" in loaded
    assert [
        name
        for name in loaded
        if any(name == top or name.startswith(f"{top}.") for top in SERVING)
    ] == []


@pytest.mark.parametrize("module", FIRST_IMPORTS)
def test_a_module_imports_on_its_own(module):
    _fresh_interpreter(f"import {module}")


def test_the_package_still_serves_its_connector():
    out = _fresh_interpreter(
        "from data_science_mcp import connector; print(type(connector).__name__)"
    )

    assert out.strip() == "Connector"
