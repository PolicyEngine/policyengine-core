"""Tests for ``policyengine-core check-usage``.

``tests/fixtures/usage_check`` holds two small country packages: one that uses core
in each way that core doesn't support, and one that uses only what it supports. The
other tests write the package that they check. The command parses a package's files
and never imports them, so none of these packages can run.
"""

import shutil
import sys
from pathlib import Path

import pytest

from policyengine_core.scripts import policyengine_command

EXAMPLES = Path(__file__).parents[2] / "fixtures" / "usage_check"
CORE = Path(policyengine_command.__file__).parents[1]
NO_FINDING = 0
FINDINGS = 1
USAGE_ERROR = 2


@pytest.fixture
def check_usage(monkeypatch, capsys):
    """Run the command as a shell does, and return its exit code and its output."""

    def run(folder, *options):
        arguments = ["policyengine-core", "check-usage", str(folder), *options]
        monkeypatch.setattr(sys, "argv", arguments)
        with pytest.raises(SystemExit) as stopped:
            policyengine_command.main()
        return stopped.value.code, capsys.readouterr()

    return run


@pytest.fixture
def entries(tmp_path, check_usage):
    """Write a package of the files given, and return what is reported for a kind."""

    def report(kind, files):
        folder = write_package(tmp_path / "country", files)
        exit_code, output = check_usage(folder)
        assert output.err == ""
        found = entries_by_kind(output.out)
        assert exit_code == (FINDINGS if any(found.values()) else NO_FINDING)
        return found[kind]

    return report


def write_package(folder, files):
    """Write a package's files, given by path."""
    for name, text in {"__init__.py": "", **files}.items():
        file = folder / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    return folder


def entries_by_kind(output):
    """Return the rows under each heading, and check the number that it gives."""
    found = {}
    for section in output.strip().split("\n\n"):
        heading, *rows = section.splitlines()
        kind, count = heading.split(": ")
        assert count == f"{len(rows)} finding{'' if len(rows) == 1 else 's'}"
        assert rows == sorted(rows)
        found[kind] = rows
    return found


# --- the two example packages -----------------------------------------------


def test_private_names_are_reported(check_usage):
    exit_code, output = check_usage(EXAMPLES / "with_findings")

    assert exit_code == FINDINGS
    assert entries_by_kind(output.out)["private-names"] == [
        (
            "with_findings/saved_values.py :: <module> :: "
            "from policyengine_core.simulations.simulation import _latest_input_key"
        ),
        "with_findings/saved_values.py :: is_saved :: simulation._fast_cache",
    ]


def test_assignments_are_reported(check_usage):
    exit_code, output = check_usage(EXAMPLES / "with_findings")

    assert exit_code == FINDINGS
    assert entries_by_kind(output.out)["assignments"] == [
        "with_findings/start_up.py :: install :: Simulation.default_input_period"
    ]


def test_overrides_are_reported(check_usage):
    exit_code, output = check_usage(EXAMPLES / "with_findings")

    assert exit_code == FINDINGS
    assert entries_by_kind(output.out)["overrides"] == [
        (
            "with_findings/simulation.py :: CountrySimulation.set_input :: "
            "Simulation.set_input"
        )
    ]


def test_supported_use_is_not_reported(check_usage):
    exit_code, output = check_usage(EXAMPLES / "without_findings")

    assert exit_code == NO_FINDING
    assert output.out == (
        "private-names: 0 findings\n\nassignments: 0 findings\n\n"
        "overrides: 0 findings\n"
    )


def test_tests_are_reported_only_when_included(check_usage):
    entry = "with_findings/tests/helpers.py :: stored_values :: simulation._fast_cache"

    _, without_tests = check_usage(EXAMPLES / "with_findings")
    _, with_tests = check_usage(EXAMPLES / "with_findings", "--include-tests")

    assert entry not in without_tests.out
    assert entry in entries_by_kind(with_tests.out)["private-names"]


def test_entries_do_not_change_when_lines_move(tmp_path, check_usage):
    moved = tmp_path / "with_findings"
    shutil.copytree(EXAMPLES / "with_findings", moved)
    for file in moved.rglob("*.py"):
        text = file.read_text(encoding="utf-8")
        file.write_text(
            "# A new first row.\n\n" + text.replace("\n    ", "\n\n    # New.\n    "),
            encoding="utf-8",
        )

    _, before = check_usage(EXAMPLES / "with_findings")
    _, after = check_usage(moved)

    assert before.out.startswith("private-names: 2 findings\n")
    assert after.out == before.out


# --- private names ----------------------------------------------------------

SIMULATION_IMPORT = "from policyengine_core.simulations import Simulation\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "import policyengine_core._public_names",
            ["<module> :: import policyengine_core._public_names"],
            id="import-of-private-module",
        ),
        pytest.param(
            "from policyengine_core._public_names import read_public_names",
            [
                (
                    "<module> :: "
                    "from policyengine_core._public_names import read_public_names"
                )
            ],
            id="import-from-private-module",
        ),
        pytest.param(
            "import policyengine_core.simulations.simulation as core\n"
            "def latest(holder):\n"
            "    return core._latest_input_key(holder)\n",
            ["latest :: core._latest_input_key"],
            id="private-function-of-renamed-module",
        ),
        pytest.param(
            "def saved(simulation):\n"
            "    return getattr(simulation, '_fast_cache', None)\n",
            ["saved :: getattr(simulation, '_fast_cache', None)"],
            id="getattr",
        ),
        pytest.param(
            "def empty(simulation):\n"
            "    setattr(simulation, '_fast_cache', {'a long': 'value'})\n",
            ["empty :: setattr(simulation, '_fast_cache', ...)"],
            id="setattr-without-its-value",
        ),
        pytest.param(
            "def empty(simulation):\n"
            "    for name in ('_fast_cache', 'step_timings'):\n"
            "        delattr(simulation, name)\n",
            ["empty :: delattr(simulation, name)"],
            id="names-from-a-loop",
        ),
        pytest.param(
            "NAMES = ['_fast_cache']\n"
            "def saved(simulation):\n"
            "    return [getattr(simulation, name) for name in NAMES]\n",
            ["saved :: getattr(simulation, name)"],
            id="names-from-a-module-constant",
        ),
        pytest.param(
            "def empty(simulation):\n"
            "    simulation.__dict__['_fast_cache'] = {}\n"
            "    vars(simulation).pop('_fast_cache')\n"
            "    return '_fast_cache' in vars(simulation)\n",
            [
                "empty :: '_fast_cache' in vars(simulation)",
                "empty :: simulation.__dict__['_fast_cache']",
                "empty :: vars(simulation).pop('_fast_cache')",
            ],
            id="attributes-by-name",
        ),
        pytest.param(
            "class Reader:\n"
            "    class Inner:\n"
            "        def read(self, simulation):\n"
            "            return (lambda: simulation._fast_cache)()\n",
            ["Reader.Inner.read :: simulation._fast_cache"],
            id="function-around-a-lambda",
        ),
        pytest.param(
            "import numpy as np\nrows = np._fast_cache\ntext = 'a'._fast_cache\n",
            [],
            id="another-library",
        ),
        pytest.param(
            "class Table:\n"
            "    def __init__(self):\n"
            "        self._fast_cache = {}\n"
            "def saved(table):\n"
            "    return table._fast_cache\n",
            [],
            id="name-the-package-defines",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class Table:\n"
            "    def __init__(self):\n"
            "        self._fast_cache = {}\n"
            "def saved(simulation: Simulation | None):\n"
            "    return simulation._fast_cache\n",
            ["saved :: simulation._fast_cache"],
            id="annotation-tells-it-is-cores",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountrySimulation(Simulation):\n"
            "    def __init__(self):\n"
            "        self._fast_cache = {}\n"
            "        self._country_rows = {}\n",
            ["CountrySimulation.__init__ :: self._fast_cache"],
            id="attribute-that-a-subclass-sets",
        ),
        pytest.param(
            "from typing import Optional\n" + SIMULATION_IMPORT + "class Table:\n"
            "    _fast_cache = {}\n"
            "def saved(simulation: Optional['Simulation']):\n"
            "    return simulation._fast_cache\n",
            ["saved :: simulation._fast_cache"],
            id="quoted-inside-an-annotation",
        ),
        pytest.param(
            "class Table:\n"
            "    def _calculate(self):\n"
            "        return 1\n"
            "class LongTable(Table):\n"
            "    def _calculate(self):\n"
            "        return super()._calculate()\n",
            [],
            id="method-of-the-packages-own-base",
        ),
    ],
)
def test_private_names(entries, source, expected):
    found = entries("private-names", {"module.py": source})

    assert found == [f"country/module.py :: {entry}" for entry in expected]


def test_core_class_is_followed_across_files(entries):
    found = entries(
        "private-names",
        {
            "base.py": "from policyengine_core.simulations import Simulation as Core\n"
            "class Base(Core):\n    pass\n",
            "__init__.py": "from .base import *\n",
            "table.py": "class Table:\n    _fast_cache = {}\n",
            "model.py": "from country import Base\n"
            "class Model(Base):\n"
            "    def saved(self):\n"
            "        return self._fast_cache\n",
        },
    )

    assert found == ["country/model.py :: Model.saved :: self._fast_cache"]


# --- assignments ------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "from policyengine_core.simulations import Simulation as Core\n"
            "Same = Core\n"
            "Same.trace = True\n",
            ["<module> :: Same.trace"],
            id="renamed-class",
        ),
        pytest.param(
            SIMULATION_IMPORT + "def patch(name, function):\n"
            "    setattr(Simulation, name, function)\n"
            "    del Simulation.clone\n",
            ["patch :: Simulation.clone", "patch :: setattr(Simulation, name, ...)"],
            id="setattr-and-del",
        ),
        pytest.param(
            "from policyengine_core.tools import simulation_dumper\n"
            "def install(restore):\n"
            "    simulation_dumper.restore_simulation = restore\n",
            ["install :: simulation_dumper.restore_simulation"],
            id="function-of-a-core-module",
        ),
        pytest.param(
            SIMULATION_IMPORT + "def install(simulation_class, function):\n"
            "    simulation_class.clone = function\n"
            "def install_all(function):\n"
            "    install(Simulation, function)\n",
            ["install :: simulation_class.clone"],
            id="class-given-to-a-function",
        ),
        pytest.param(
            SIMULATION_IMPORT + "def install_all(function):\n"
            "    def install(simulation_class):\n"
            "        simulation_class.clone = function\n"
            "    install(simulation_class=Simulation)\n",
            ["install_all.install :: simulation_class.clone"],
            id="class-given-to-an-inner-function",
        ),
        pytest.param(
            "from policyengine_core import country_api\n"
            "CLASSES = (country_api.Simulation, country_api.Microsimulation)\n"
            "for simulation_class in CLASSES:\n"
            "    simulation_class.trace = True\n",
            ["<module> :: simulation_class.trace"],
            id="classes-from-a-loop",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountrySimulation(Simulation):\n"
            "    pass\n"
            "def install(simulation, function):\n"
            "    CountrySimulation.rate = 1\n"
            "    simulation.trace = True\n"
            "    function.calls = 0\n",
            [],
            id="class-of-the-package-and-objects",
        ),
    ],
)
def test_assignments(entries, source, expected):
    found = entries("assignments", {"module.py": source})

    assert found == [f"country/module.py :: {entry}" for entry in expected]


# --- overrides --------------------------------------------------------------

SYSTEM_IMPORT = "from policyengine_core.taxbenefitsystems import TaxBenefitSystem\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            SIMULATION_IMPORT + "class Clones:\n"
            "    def clone(self):\n"
            "        return super().clone()\n"
            "class CountrySimulation(Clones, Simulation):\n"
            "    pass\n",
            ["Clones.clone :: Simulation.clone"],
            id="class-listed-before-cores",
        ),
        pytest.param(
            "class Loads:\n"
            "    def load_extension(self, extension):\n"
            "        super().load_extension(extension)\n"
            "    def clone(self):\n"
            "        return self\n"
            "def system_class(system):\n"
            "    return type('Loading', (Loads, type(system)), {})\n",
            [
                "Loads.clone :: TaxBenefitSystem.clone",
                "Loads.load_extension :: TaxBenefitSystem.load_extension",
            ],
            id="class-joined-to-cores-when-run",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountrySimulation(Simulation):\n"
            "    @property\n"
            "    def _fast_cache(self):\n"
            "        return {}\n"
            "    @_fast_cache.setter\n"
            "    def _fast_cache(self, value):\n"
            "        pass\n",
            ["CountrySimulation._fast_cache :: Simulation._fast_cache"],
            id="property-for-a-private-attribute",
        ),
        pytest.param(
            SIMULATION_IMPORT + "def slower_clone(self):\n"
            "    return self\n"
            "class CountrySimulation(Simulation):\n"
            "    clone = slower_clone\n",
            ["CountrySimulation.clone :: Simulation.clone"],
            id="method-defined-outside-the-class",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountrySimulation(Simulation):\n"
            "    clone = lambda self: self\n",
            ["CountrySimulation.clone :: Simulation.clone"],
            id="method-that-is-a-lambda",
        ),
        pytest.param(
            SYSTEM_IMPORT + "class CountryTaxBenefitSystem(TaxBenefitSystem):\n"
            "    variables_dir = 'variables'\n"
            "    def preprocess_situation(self, situation):\n"
            "        return situation\n",
            [],
            id="class-attribute-and-allowed-method",
        ),
        pytest.param(
            "class Rows(dict):\n"
            "    def clone(self):\n"
            "        return super().copy()\n"
            "class Named:\n"
            "    def __init__(self):\n"
            "        super().__init__()\n",
            [],
            id="classes-that-are-not-cores",
        ),
    ],
)
def test_overrides(entries, source, expected):
    found = entries("overrides", {"module.py": source})

    assert found == [f"country/module.py :: {entry}" for entry in expected]


# --- what is read -----------------------------------------------------------


def test_the_package_is_not_imported(entries):
    found = entries("private-names", {"__init__.py": "raise SystemExit(5)\n"})

    assert found == []


def test_relative_folder_is_printed_as_given(tmp_path, monkeypatch, check_usage):
    write_package(
        tmp_path / "models" / "country",
        {"module.py": "def saved(simulation):\n    simulation._fast_cache\n"},
    )
    monkeypatch.chdir(tmp_path)

    _, output = check_usage("models/country")

    assert entries_by_kind(output.out)["private-names"] == [
        "models/country/module.py :: saved :: simulation._fast_cache"
    ]


def test_file_ending_in_test_is_not_a_test(entries):
    found = entries(
        "private-names",
        {
            "income_test.py": "def meets(simulation):\n    simulation._fast_cache\n",
            "test_income.py": "def meets(simulation):\n    simulation._fast_cache\n",
        },
    )

    assert found == ["country/income_test.py :: meets :: simulation._fast_cache"]


@pytest.mark.parametrize(
    ("files", "folder", "message"),
    [
        pytest.param({}, "missing", "missing isn't a folder", id="no-folder"),
        pytest.param(
            {"module.py": ""},
            "country/module.py",
            "module.py isn't a folder",
            id="a-file",
        ),
        pytest.param(
            {"data/rates.txt": ""},
            "country/data",
            "data holds no Python file to check",
            id="no-python-file",
        ),
        pytest.param(
            {"module.py": "def broken(:\n"},
            "country",
            "can't read country/module.py: ",
            id="a-file-that-is-not-python",
        ),
        pytest.param(
            {"module.py": "rows = table" + ".next()" * 500 + "._fast_cache\n"},
            "country",
            "maximum recursion depth exceeded",
            id="an-expression-too-deep-to-follow",
        ),
    ],
)
def test_usage_errors(tmp_path, check_usage, files, folder, message):
    write_package(tmp_path / "country", files)

    exit_code, output = check_usage(tmp_path / folder)

    assert exit_code == USAGE_ERROR
    assert output.err.startswith("policyengine-core check-usage: ")
    assert message in output.err
    assert output.out == ""


def test_cores_own_code_is_a_usage_error(check_usage):
    exit_code, output = check_usage(CORE / "simulations")

    assert exit_code == USAGE_ERROR
    assert "simulations is policyengine_core's own code" in output.err
