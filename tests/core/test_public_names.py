"""The snapshot of core's public names: scripts/public_names.py.

``policyengine_core/_public_names/public_names.json`` lists the names of core's
public modules, the public members of their classes, and the recorded
deprecated names that are still public. The first test fails when the file
and the code differ (rule core.quality.public-names-snapshot). The next four
check that the names come from this checkout's code: the environment the
first test gives the collector, and the collector's refusal to run from
another checkout or folder, which it explains also for a copy of core older
than the record of deprecated names. The others test the collector on small
packages written for the test, and how a difference is named.
"""

from __future__ import annotations

import importlib
import json
import os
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


def collect_in_new_process(environment: dict[str, str] | None = None) -> dict:
    """Return the names the collector finds in a new Python process.

    A fresh interpreter imports only the public modules, so another test's
    change to a core class can't reach the names. The checkout comes first on
    its PYTHONPATH, and PYTHONSAFEPATH, which would keep ``python -m`` from
    adding the working directory, is left out, so the process imports this
    checkout's core, whatever copy the environment has installed.
    """
    environment = dict(os.environ if environment is None else environment)
    environment.pop("PYTHONSAFEPATH", None)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), environment.get("PYTHONPATH")])
    )
    collected = subprocess.run(
        [sys.executable, "-m", "scripts.public_names", "--print"],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
        env=environment,
    )
    assert collected.returncode == 0, collected.stderr
    return json.loads(collected.stdout)


def test_public_names_file_matches_the_code():
    relative_file = PUBLIC_NAMES_FILE.relative_to(ROOT).as_posix()
    assert PUBLIC_NAMES_FILE.is_file(), (
        f"{relative_file} is missing: run {public_names.REGENERATE_COMMAND} "
        "and commit it."
    )

    found = public_names.differences(read_public_names(), collect_in_new_process())

    assert found == [], (
        f"The public names in the code differ from {relative_file}:\n"
        + "\n".join(found)
        + f"\nIf the change is intended, run {public_names.REGENERATE_COMMAND} "
        "and commit the file."
    )


@pytest.mark.parametrize("safe_path", [False, True], ids=["default", "safe-path"])
def test_the_check_collects_the_checkouts_names(tmp_path, safe_path):
    """The first test's collector process reads this checkout's core.

    The test compares the names with this checkout's file, so they must come
    from this checkout's code, not from another copy of core that the
    interpreter's environment or PYTHONPATH holds, also when the caller sets
    PYTHONSAFEPATH, which would stop Python from putting the working directory
    on sys.path: collect_in_new_process gives the collector an environment in
    which it does.
    """
    elsewhere = tmp_path / "policyengine_core"
    (elsewhere / "_public_names").mkdir(parents=True)
    # It declares __all__, as a public module must, so the collector would
    # list Elsewhere if it read this copy.
    (elsewhere / "__init__.py").write_text(
        '__all__ = ["Elsewhere"]\nElsewhere = 1\n', encoding="utf-8"
    )
    (elsewhere / "_public_names" / "__init__.py").write_text(
        textwrap.dedent(
            """
            from pathlib import Path

            PUBLIC_MODULES = ("policyengine_core",)
            PUBLIC_NAMES_FILE = Path(__file__).parent / "public_names.json"
            """
        ),
        encoding="utf-8",
    )

    environment = {**os.environ, "PYTHONPATH": str(tmp_path)}
    if safe_path:
        environment["PYTHONSAFEPATH"] = "1"

    names = collect_in_new_process(environment)

    assert "Simulation" in names["modules"]["policyengine_core"]
    assert "Elsewhere" not in names["modules"]["policyengine_core"]


def test_the_collector_refuses_another_copy_of_core(tmp_path, monkeypatch, capsys):
    """It stops when the core it imported isn't the one in its own checkout.

    Its names would then describe other code than the file it writes or the
    test compares.
    """
    monkeypatch.setattr(public_names, "CHECKOUT", tmp_path.resolve())
    # It runs from the root of the stand-in checkout, so only the core it
    # imported is out of place.
    monkeypatch.chdir(tmp_path)

    exit_status = public_names.main(["--print"])

    assert exit_status == 2
    error = capsys.readouterr().err
    assert str(tmp_path.resolve() / "policyengine_core") in error
    assert str(ROOT / "policyengine_core") in error


def test_the_collector_refuses_to_run_outside_its_checkout(
    tmp_path, monkeypatch, capsys
):
    """It stops when run from a folder other than its checkout's root.

    Run as python -m from another folder, it would import scripts.public_names
    and core from whatever copy the environment has installed, both from the
    same other checkout, so the location check alone would pass.
    """
    monkeypatch.chdir(tmp_path)

    exit_status = public_names.main(["--print"])

    assert exit_status == 2
    error = capsys.readouterr().err
    assert str(Path.cwd().resolve()) in error
    assert str(ROOT) in error


def test_the_collector_explains_a_copy_of_core_without_the_record(tmp_path):
    """It names the other copy of core it imported, even one without the record.

    A copy of core from before the record of deprecated names has the
    snapshot but not the record's modules. The collector reads the record
    only when it collects, so it still says which copy it imported and stops
    with exit status 2, rather than with an ImportError when it loads.
    """
    other_core = tmp_path / "policyengine_core"
    (other_core / "_public_names").mkdir(parents=True)
    (other_core / "__init__.py").write_text("", encoding="utf-8")
    (other_core / "_public_names" / "__init__.py").write_text(
        textwrap.dedent(
            """
            from pathlib import Path

            PUBLIC_MODULES = ("policyengine_core",)
            PUBLIC_NAMES_FILE = Path(__file__).parent / "public_names.json"
            """
        ),
        encoding="utf-8",
    )
    # PYTHONSAFEPATH keeps the checkout's root off sys.path, so the other
    # copy comes first and this checkout's scripts come from PYTHONPATH.
    environment = {
        **os.environ,
        "PYTHONSAFEPATH": "1",
        "PYTHONPATH": os.pathsep.join([str(tmp_path), str(ROOT)]),
    }

    collected = subprocess.run(
        [sys.executable, "-m", "scripts.public_names", "--print"],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
        env=environment,
    )

    assert collected.returncode == 2, collected.stderr
    assert str(other_core.resolve()) in collected.stderr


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


MARKED_MEMBERS = {
    "__init__.py": """
        import functools

        from policyengine_core._public_names.internal import internal


        class _Stored:
            @internal
            def is_stored(self):
                return True

            @internal
            def replaced(self):
                return True

            def read(self):
                return 1


        class Population(_Stored):
            @property
            @internal
            def count(self):
                return 1

            @functools.cached_property
            @internal
            def ids(self):
                return []

            @staticmethod
            @internal
            def helper():
                return 1

            @classmethod
            @internal
            def build(cls):
                return cls()

            @internal
            def _hidden(self):
                return 1

            def replaced(self):
                return False


        class Entity:
            pass
    """
}


def test_marked_members_are_listed_apart(write_package):
    """An unmarked method that replaces a marked one is public, as Python finds it."""
    split_members = getattr(public_names, "split_members", None)
    assert split_members is not None, "the collector doesn't tell marked members"
    package = write_package("sample_marked", MARKED_MEMBERS)
    members = {
        "Entity": package.Entity,
        "Population": package.Population,
    }

    public, core_internal = split_members(members, package="sample_marked")

    assert public == {"Entity": [], "Population": ["read", "replaced"]}
    assert core_internal == {
        "Population": ["build", "count", "helper", "ids", "is_stored"]
    }


def test_a_mark_on_a_name_that_another_public_class_has_is_refused(monkeypatch):
    """Another package's call of the public one would be reported.

    ``check-usage`` can't always tell which class an object has.
    """
    variable = importlib.import_module("policyengine_core.country_api").Variable
    monkeypatch.setattr(
        variable.default_array, "__core_internal__", True, raising=False
    )

    with pytest.raises(
        ValueError, match=r"Variable\.default_array .*Holder\.default_array"
    ):
        public_names.collect()


def test_a_public_module_without_all_is_refused(write_package):
    package = write_package(
        "sample_undeclared",
        {
            "__init__.py": """
                import json

                LIMIT = 3
            """,
        },
    )

    with pytest.raises(ValueError, match=r"sample_undeclared must declare __all__"):
        public_names.module_names(package)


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

    assert public_names.module_names(package) == [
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


def test_difference_names_the_core_internal_names():
    """A member that gets the mark leaves the public names for the marked ones."""
    recorded = {
        "modules": {},
        "classes": {"Holder": ["fits_definition", "get_array"], "Variable": []},
        "core_internal": {"Variable": ["parse_boolean_input"]},
    }
    current = {
        **recorded,
        "classes": {"Holder": ["get_array"], "Variable": []},
        "core_internal": {"Holder": ["fits_definition"]},
    }

    assert public_names.differences(recorded, current) == [
        "removed: Holder.fits_definition",
        "added core-internal: Holder.fits_definition",
        "removed core-internal: Variable.parse_boolean_input",
    ]
    assert public_names.differences(current, current) == []


def test_difference_names_the_deprecated_names():
    """A recorded deprecated name that the file adds or drops is named."""
    recorded = {
        "modules": {"policyengine_core": ["Simulation"]},
        "classes": {"Simulation": ["calc", "df"]},
        "deprecated": ["policyengine_core.Simulation.calc"],
    }
    current = {
        **recorded,
        "deprecated": ["policyengine_core.Simulation.df"],
    }

    assert public_names.differences(recorded, current) == [
        "added deprecated: policyengine_core.Simulation.df",
        "removed deprecated: policyengine_core.Simulation.calc",
    ]
    assert public_names.differences(current, current) == []
