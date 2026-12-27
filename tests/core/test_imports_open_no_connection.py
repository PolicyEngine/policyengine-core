"""Importing any module of core opens no network connection.

Rule core.quality.no-network-at-import
(docs/engineering/skills/rules-registry.md#cores-own-code). One new process
imports every module, so that each module's own code runs once, with the
functions that look up a host or connect to one refused.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "tests" / "fixtures" / "imports_in_a_new_process.py"
PROOF_FIXTURES = REPO_ROOT / "rules" / "fixtures" / "core.quality.no-network-at-import"


def imports_of(package: str, folder: Path) -> dict[str, Any]:
    """Import the modules of ``package``, found in ``folder``, in a new process."""
    finished = subprocess.run(
        [sys.executable, SCRIPT, package],
        cwd=folder,
        env={**os.environ, "PYTHONPATH": str(folder)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert finished.returncode == 0, finished.stderr
    return json.loads(finished.stdout.splitlines()[-1])


def test_importing_core_opens_no_connection():
    imports = imports_of("policyengine_core", REPO_ROOT)
    assert "policyengine_core.simulations.simulation" in imports["imported"]
    assert "policyengine_core.tools.hugging_face" in imports["imported"]
    assert imports["refused"] == [], (
        "importing core opens a connection: open it in the function that needs it"
    )


def test_rule_proof_no_network_at_import(tmp_path):
    package = tmp_path / "example_package"
    package.mkdir()
    (package / "__init__.py").touch()
    for case in ("accepted", "rejected"):
        fixture = PROOF_FIXTURES / f"{case}_module.txt"
        (package / f"{case}.py").write_text(fixture.read_text(encoding="utf-8"))
    assert imports_of("example_package", tmp_path) == {
        "imported": [
            "example_package",
            "example_package.accepted",
            "example_package.rejected",
        ],
        "refused": [
            "example_package.rejected calls socket.getaddrinfo for 'example.com'",
            "example_package.rejected calls socket.gethostbyname for 'example.com'",
            "example_package.rejected calls socket.gethostbyname_ex for 'example.com'",
            "example_package.rejected calls socket.gethostbyaddr for 'example.com'",
            "example_package.rejected calls socket.getaddrinfo for 'example.com'",
            "example_package.rejected calls socket.sendto for ('192.0.2.1', 443)",
            "example_package.rejected calls socket.connect for ('192.0.2.1', 443)",
            "example_package.rejected calls socket.connect_ex for ('192.0.2.1', 443)",
        ],
    }
