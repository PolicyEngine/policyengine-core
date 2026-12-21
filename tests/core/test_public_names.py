"""The snapshot of core's public names: scripts/public_names.py.

``policyengine_core/_public_names/public_names.json`` lists the names of core's
public modules and the public members of their classes. The first test fails
when the file and the code differ (rule core.quality.public-names-snapshot);
the others test the collector on small packages written for the test.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from policyengine_core._public_names import PUBLIC_NAMES_FILE, read_public_names
from scripts import public_names

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from types import ModuleType

    WritePackage = Callable[[str, dict[str, str]], ModuleType]

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "public_names.py"


@pytest.fixture
def write_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[WritePackage]:
    """Return a function that writes a package's files and imports the package.

    The package's modules leave sys.modules when the test ends.
    """
    monkeypatch.syspath_prepend(str(tmp_path))
    written: list[str] = []

    def write(package: str, files: dict[str, str]) -> ModuleType:
        for relative_name, source in files.items():
            file_path = tmp_path / package / relative_name
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(textwrap.dedent(source), encoding="utf-8")
        importlib.invalidate_caches()
        written.append(package)
        return importlib.import_module(package)

    yield write
    for module_name in list(sys.modules):
        if any(public_names.in_package(module_name, package) for package in written):
            del sys.modules[module_name]


def test_public_names_file_matches_the_code():
    relative_file = PUBLIC_NAMES_FILE.relative_to(ROOT).as_posix()
    assert PUBLIC_NAMES_FILE.is_file(), (
        f"{relative_file} is missing: run make public-names and commit it."
    )
    # A fresh interpreter imports only the public modules, so another test's
    # change to a core class can't reach the names.
    collected = subprocess.run(
        [sys.executable, str(SCRIPT), "--print"],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    assert collected.returncode == 0, collected.stderr

    found = public_names.differences(read_public_names(), json.loads(collected.stdout))

    assert found == [], (
        f"The public names in the code differ from {relative_file}:\n"
        + "\n".join(found)
        + "\nIf the change is intended, run make public-names and commit the file."
    )


def test_members_of_private_bases_are_listed(write_package):
    package = write_package(
        "sample_members",
        {
            "__init__.py": """
                import collections

                from sample_members._calculation import _Calculation


                class Simulation(_Calculation, collections.UserDict):
                    def run(self):
                        setattr(self, "result", 1)
                        self._step = 0
            """,
            "_calculation.py": """
                class _Calculation:
                    rate: float
                    limit = 3

                    def __init__(self):
                        self.populations = {}
                        self._cache = {}

                    def calculate(self):
                        self.branches, (self.count, *self.rest) = {}, (0, 1)
                        for self.position in range(2):
                            pass

                    @property
                    def total(self):
                        return 0

                    @classmethod
                    def build(cls):
                        cls.registry = {}
                        return cls()

                    @staticmethod
                    def helper(value):
                        value.ignored = 1
                        return value
            """,
        },
    )

    members = public_names.class_members(package.Simulation, package="sample_members")

    # UserDict's members, such as data and copy, are another library's.
    assert members == [
        "branches",
        "build",
        "calculate",
        "count",
        "helper",
        "limit",
        "populations",
        "position",
        "rate",
        "registry",
        "rest",
        "result",
        "run",
        "total",
    ]


def test_names_without_all_leave_out_submodules(write_package):
    package = write_package(
        "sample_names",
        {
            "__init__.py": """
                import json

                import sample_names.formulas
                from sample_names import formulas as formula_module
                from sample_names._helpers import _hidden, Visible
                from sample_names.formulas import where

                LIMIT = 3
            """,
            "_helpers.py": """
                class Visible:
                    pass


                def _hidden():
                    pass
            """,
            "formulas.py": """
                def where(condition):
                    return condition
            """,
        },
    )

    names = public_names.module_names(package, package="sample_names")

    # json is another library's module, which from sample_names import * gives.
    assert names == ["LIMIT", "Visible", "json", "where"]


def test_names_with_all_are_its_names(write_package):
    package = write_package(
        "sample_declared",
        {
            "__init__.py": """
                import json

                __all__ = ["where", "LIMIT"]

                LIMIT = 3
                OTHER = 4


                def where(condition):
                    return condition
            """,
        },
    )

    assert public_names.module_names(package, package="sample_declared") == [
        "LIMIT",
        "where",
    ]


def test_difference_names_the_class_and_member():
    recorded = {
        "modules": {
            "policyengine_core": ["Simulation"],
            "policyengine_core.model_api": ["select", "where"],
        },
        "classes": {
            "Holder": ["get_array"],
            "Simulation": ["calculate", "populations"],
        },
    }
    current = {
        "modules": {
            "policyengine_core": ["Simulation"],
            "policyengine_core.model_api": ["switch", "where"],
        },
        "classes": {
            "Simulation": ["calculate", "calculate_add"],
            "Variable": ["label"],
        },
    }

    assert public_names.differences(recorded, current) == [
        "added: policyengine_core.model_api.switch",
        "removed: policyengine_core.model_api.select",
        "removed class: Holder",
        "added: Simulation.calculate_add",
        "removed: Simulation.populations",
        "added class: Variable",
    ]
    assert public_names.differences(current, current) == []
