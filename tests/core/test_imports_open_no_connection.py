"""Importing any module of core opens no network connection.

Rule core.quality.no-network-at-import
(docs/engineering/skills/rules-registry.md#cores-own-code). One new process
imports every module, so that each module's own code runs once, with the
functions that look up a host or connect to one refused.
"""

from __future__ import annotations

import json
import os
import socket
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


def modules_of(package: Path) -> set[str]:
    """Return the names of the modules in a package's folder."""
    files = (path.relative_to(package.parent) for path in package.rglob("*.py"))
    return {
        ".".join(path.with_suffix("").parts).removesuffix(".__init__") for path in files
    }


def test_importing_core_opens_no_connection():
    imports = imports_of("policyengine_core", REPO_ROOT)
    assert imports["refused"] == [], (
        "importing core opens a connection: open it in the function that needs it"
    )
    assert modules_of(REPO_ROOT / "policyengine_core") - set(imports["imported"]) == {
        # Its folder has no __init__.py, and only pytest reads it.
        "policyengine_core.country_template.tests.test_microsimulation"
    }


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
            f"example_package.rejected: {attempt}"
            for attempt in (
                "socket.getaddrinfo 'example.com'",
                "socket.gethostbyname 'example.com'",
                "socket.gethostbyname 'example.com'",
                "socket.gethostbyaddr 'example.com'",
                "socket.getaddrinfo 'example.com'",
                "socket.getnameinfo ('192.0.2.1', 443)",
                "socket.sendto ('192.0.2.1', 443)",
                "socket.connect ('192.0.2.1', 443)",
                "socket.connect ('192.0.2.1', 443)",
                "socket.connect ('connect.invalid', 443)",
                "socket.connect ('connect-ex.invalid', 443)",
                "socket.sendto ('sendto.invalid', 443)",
                *(
                    ["socket.sendmsg ('sendmsg.invalid', 443)"]
                    if hasattr(socket.socket, "sendmsg")
                    else []
                ),
                "socket.getaddrinfo 'example.org'",
            )
        ],
    }
