"""A new import between core's packages needs an entry in pyproject.toml.

Rule core.quality.package-imports. pyproject.toml's Import Linter contract
lists, under ignored_imports, which of core's packages import which others.
make quality-check runs lint-imports, which fails on an import between two
packages that the list doesn't hold, and on an entry that matches no import.

These tests run the Makefile's lint-imports command with the contract's own
settings on small packages named policyengine_core, each with its own
ignored_imports, so they don't change when core's imports do.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PYPROJECT = REPO / "pyproject.toml"
MAKEFILE = REPO / "Makefile"
FIXTURES = REPO / "rules" / "fixtures" / "core.quality.package-imports"
CONTRACT = "package-imports"
IGNORED_IMPORTS = re.compile(
    rf'^(id = "{CONTRACT}"\n.*?)^ignored_imports = \[\n.*?^\]\n',
    re.DOTALL | re.MULTILINE,
)
LINT_IMPORTS = re.compile(
    r"^\tuv run --frozen --all-extras lint-imports (.+)$", re.MULTILINE
)
PERIODS_TO_SIMULATIONS = (
    "policyengine_core.periods.** -> policyengine_core.simulations.**"
)


def _package(fixture: str) -> tuple[dict[str, str], list[str]]:
    """Return a fixture's modules, by path, and the entries of its contract."""
    described = tomllib.loads((FIXTURES / fixture).read_text(encoding="utf-8"))
    return described["modules"], described["ignored_imports"]


def _lint_imports(
    directory: Path, modules: dict[str, str], ignored_imports: list[str]
) -> tuple[int, str]:
    """Add ``modules`` to ``directory`` and run lint-imports there.

    The arguments are the Makefile's, and only the package-imports contract is
    checked: pyproject.toml's, with ``ignored_imports`` in place of its entries.
    Returns the exit code and the output, its rows joined, because lint-imports
    wraps them.
    """
    arguments = LINT_IMPORTS.findall(MAKEFILE.read_text(encoding="utf-8"))
    assert len(arguments) == 1, "the Makefile runs lint-imports once"
    for name, source in modules.items():
        module = directory / name
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text(source, encoding="utf-8")
    settings, contracts = IGNORED_IMPORTS.subn(
        lambda contract: (
            f"{contract[1]}ignored_imports = {json.dumps(ignored_imports)}\n"
        ),
        PYPROJECT.read_text(encoding="utf-8"),
    )
    assert contracts == 1, f"pyproject.toml has no contract {CONTRACT}, or several"
    (directory / "pyproject.toml").write_text(settings, encoding="utf-8")
    command = shutil.which("lint-imports", path=str(Path(sys.executable).parent))
    assert command, "the dev environment has no lint-imports"
    result = subprocess.run(
        [command, *shlex.split(arguments[0]), "--contract", CONTRACT],
        cwd=directory,
        # The output is read as UTF-8, which Windows doesn't write by default.
        # TTY_COMPATIBLE=0 keeps colour codes out of it, whatever FORCE_COLOR
        # says, and COLUMNS keeps a module's name on one row.
        env={
            **os.environ,
            "PYTHONUTF8": "1",
            "TTY_COMPATIBLE": "0",
            "COLUMNS": "200",
        },
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    return result.returncode, " ".join((result.stdout + result.stderr).split())


def test_rule_proof_package_imports(tmp_path: Path):
    rejected_code, rejected = _lint_imports(
        tmp_path / "rejected", *_package("rejected.toml")
    )
    accepted_code, accepted = _lint_imports(
        tmp_path / "accepted", *_package("accepted.toml")
    )

    assert rejected_code == 1, rejected
    # The message names both packages, the module, the import and its row, and
    # where an entry goes.
    assert (
        "policyengine_core.periods is not allowed to import "
        "policyengine_core.simulations: "
        "- policyengine_core.periods.default_period -> "
        "policyengine_core.simulations.simulation (l.1)"
    ) in rejected
    assert "add an entry" in rejected
    assert accepted_code == 0, accepted
    assert "Contracts: 1 kept, 0 broken." in accepted


def test_an_entry_allows_a_new_import(tmp_path: Path):
    modules, entries = _package("rejected.toml")

    code, output = _lint_imports(tmp_path, modules, [*entries, PERIODS_TO_SIMULATIONS])

    assert code == 0, output
    assert "Contracts: 1 kept, 0 broken." in output


def test_an_entry_that_matches_no_import_fails(tmp_path: Path):
    modules, entries = _package("accepted.toml")

    code, output = _lint_imports(tmp_path, modules, [*entries, PERIODS_TO_SIMULATIONS])

    assert code == 1, output
    assert f"No matches for ignored import {PERIODS_TO_SIMULATIONS}." in output


@pytest.mark.parametrize(
    ("module", "source", "importer", "imported"),
    [
        pytest.param(
            "policyengine_core/periods/helpers.py",
            "def helper():\n    from policyengine_core import simulations\n",
            "policyengine_core.periods",
            "policyengine_core.simulations",
            id="inside a function",
        ),
        pytest.param(
            "policyengine_core/periods/helpers.py",
            "from typing import TYPE_CHECKING\n\n"
            "if TYPE_CHECKING:\n    from policyengine_core import simulations\n",
            "policyengine_core.periods",
            "policyengine_core.simulations",
            id="for annotations only",
        ),
        pytest.param(
            "policyengine_core/new_package/__init__.py",
            "from policyengine_core import periods\n",
            "policyengine_core.new_package",
            "policyengine_core.periods",
            id="from a new package",
        ),
    ],
)
def test_the_contract_finds_every_kind_of_import(
    tmp_path: Path, module: str, source: str, importer: str, imported: str
):
    modules, entries = _package("accepted.toml")

    code, output = _lint_imports(tmp_path, {**modules, module: source}, entries)

    assert code == 1, output
    assert f"{importer} is not allowed to import {imported}:" in output


def test_an_import_through_the_top_level_package_counts(tmp_path: Path):
    # policyengine_core/__init__.py imports from its own packages, so a module
    # that imports a name from policyengine_core imports those packages too.
    modules, entries = _package("accepted.toml")
    modules["policyengine_core/__init__.py"] = (
        "from policyengine_core.simulations.simulation import Simulation\n"
    )
    modules["policyengine_core/periods/helpers.py"] = (
        "from policyengine_core import Simulation\n"
    )

    code, output = _lint_imports(tmp_path, modules, entries)

    assert code == 1, output
    assert (
        "policyengine_core.periods is not allowed to import "
        "policyengine_core.simulations:"
    ) in output


def test_a_new_module_can_change_what_an_unchanged_import_needs(tmp_path: Path):
    # simulation.py's import names periods/__init__.py until the pull request
    # adds a module of the imported name, so the pull request needs an entry
    # for periods.**, though simulation.py itself doesn't change.
    entry = "policyengine_core.simulations.** -> policyengine_core.periods"
    modules = {
        "policyengine_core/__init__.py": "",
        "policyengine_core/periods/__init__.py": "def instant(): ...\n",
        "policyengine_core/simulations/__init__.py": "",
        "policyengine_core/simulations/simulation.py": (
            "from policyengine_core.periods import instant\n"
        ),
    }
    code_before, output_before = _lint_imports(tmp_path, modules, [entry])

    new_module = {"policyengine_core/periods/instant.py": "def instant(): ...\n"}
    code, output = _lint_imports(tmp_path, new_module, [f"{entry}.**"])

    assert code_before == 0, output_before
    assert code == 0, output
    assert "Contracts: 1 kept, 0 broken." in output
