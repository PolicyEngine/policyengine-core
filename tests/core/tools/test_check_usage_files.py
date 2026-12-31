"""Tests for the files that ``policyengine-core check-usage`` reads, and its errors.

What it reports is tested in ``test_check_usage.py``.
"""

import errno
import io
import os
import sys
from pathlib import Path

import pytest

import policyengine_core
from policyengine_core.scripts import policyengine_command
from policyengine_core.tools._usage_check.core_names import CoreNames
from policyengine_core.tools._usage_check.package import Package
from tests.fixtures.check_usage_command import (
    FINDINGS,
    NO_FINDING,
    SIMULATION_IMPORT,
    USAGE_ERROR,
    check_usage,
    write_package,
)

CORE = Path(policyengine_core.__file__).parent
READ = "def saved(simulation):\n    return simulation._fast_cache\n"
STAND_IN = (
    "class StandIn:\n"
    "    _fast_cache = {}\n"
    "    def saved(self, simulation):\n"
    "        return simulation._fast_cache\n"
)


def check(tmp_path, files):
    """Run the command on a package of the files given."""
    return check_usage(write_package(tmp_path / "country", files))


def test_the_package_is_not_imported(tmp_path):
    result = check(tmp_path, {"__init__.py": "raise SystemExit(5)\n"})

    assert result.entries["private-names"] == []


def test_relative_folder_is_printed_as_given(tmp_path, monkeypatch):
    write_package(
        tmp_path / "models" / "country",
        {"module.py": READ},
    )
    monkeypatch.chdir(tmp_path)

    result = check_usage("models/country")

    assert result.entries["private-names"] == [
        "models/country/module.py :: saved :: simulation._fast_cache"
    ]


def test_file_ending_in_test_is_not_a_test(tmp_path):
    result = check(
        tmp_path,
        {
            "income_test.py": READ,
            "test_income.py": READ,
        },
    )

    assert result.entries["private-names"] == [
        "country/income_test.py :: saved :: simulation._fast_cache"
    ]


def test_example_country_is_checked_as_a_package():
    override = (
        "CountryTaxBenefitSystem.structural_reform_report :: "
        "TaxBenefitSystem.structural_reform_report"
    )

    result = check_usage(CORE / "country_template")

    found = result.entries
    # The example country still imports from core's other modules.
    del found["deprecated"]
    assert found == {
        "private-names": [],
        "core-internal": [],
        "assignments": [],
        "overrides": [f"country_template/__init__.py :: {override}"],
    }


def test_classes_of_the_tests_hide_nothing_outside_their_file(tmp_path):
    folder = write_package(
        tmp_path / "country",
        {"module.py": READ, "tests/stand_in.py": STAND_IN, "tests/other.py": READ},
    )

    without_tests = check_usage(folder)
    with_tests = check_usage(folder, "--include-tests")

    in_module = "country/module.py :: saved :: simulation._fast_cache"
    in_tests = "country/tests/other.py :: saved :: simulation._fast_cache"
    assert without_tests.entries["private-names"] == [in_module]
    assert with_tests.entries["private-names"] == [in_module, in_tests]


def test_folder_inside_a_package_gives_the_packages_entries(tmp_path):
    write_package(
        tmp_path / "country",
        {
            "api.py": "from policyengine_core.country_api import Simulation, Variable\n"
            "class Table:\n"
            "    _fast_cache = {}\n",
            "variables/income.py": "from country.api import *\n"
            "class income(Variable):\n"
            "    def __init__(self):\n"
            "        self.table._fast_cache = 1\n"
            "Simulation.clone = 3\n",
        },
    )

    whole = check_usage(tmp_path / "country")
    inside = check_usage(tmp_path / "country" / "variables")

    assert inside.entries == {
        "private-names": [],
        "core-internal": [],
        "assignments": ["variables/income.py :: <module> :: Simulation.clone"],
        "overrides": ["variables/income.py :: income.__init__ :: Variable.__init__"],
        "deprecated": [],
    }
    assert whole.out == inside.out.replace("variables/", "country/variables/")


PACKAGE_WITH_A_REFORM = {
    "api.py": SIMULATION_IMPORT + "class Table:\n    _fast_cache = {}\n",
    "reforms/rate/__init__.py": "",
    "reforms/rate/rate.py": "from country.api import Simulation\n"
    "Simulation.clone = 3\n"
    "def saved(table):\n"
    "    return table._fast_cache\n",
}


def test_package_is_found_above_a_folder_without_an_init_file(tmp_path):
    folder = write_package(tmp_path / "country", PACKAGE_WITH_A_REFORM)

    result = check_usage(folder / "reforms" / "rate")

    assert result.entries == {
        "private-names": [],
        "core-internal": [],
        "assignments": ["rate/rate.py :: <module> :: Simulation.clone"],
        "overrides": [],
        "deprecated": [],
    }


def test_repository_is_not_a_package(tmp_path):
    repository = write_package(tmp_path / "repository", {"pyproject.toml": ""})
    folder = write_package(repository / "country", PACKAGE_WITH_A_REFORM)

    result = check_usage(folder)

    assert result.entries["assignments"] == [
        "country/reforms/rate/rate.py :: <module> :: Simulation.clone"
    ]


def test_module_named_setup_does_not_make_a_repository(tmp_path):
    folder = write_package(
        tmp_path / "country",
        {**PACKAGE_WITH_A_REFORM, "setup.py": "", "reforms/rate/setup.py": ""},
    )

    whole = check_usage(folder)
    inside = check_usage(folder / "reforms" / "rate")

    assert whole.entries["assignments"] == [
        "country/reforms/rate/rate.py :: <module> :: Simulation.clone"
    ]
    assert inside.entries["assignments"] == [
        "rate/rate.py :: <module> :: Simulation.clone"
    ]


def test_installed_package_is_found(tmp_path):
    libraries = write_package(
        tmp_path / "site-packages", {"other/template.py": "not Python"}
    )
    folder = write_package(libraries / "country", PACKAGE_WITH_A_REFORM)

    result = check_usage(folder)

    assert result.entries["assignments"] == [
        "country/reforms/rate/rate.py :: <module> :: Simulation.clone"
    ]


def test_package_inside_a_tests_package_is_found(tmp_path):
    tests = write_package(tmp_path / "tests", {})
    folder = write_package(
        tests / "country",
        {
            "api.py": SIMULATION_IMPORT,
            "variables/__init__.py": "",
            "variables/income.py": "from ..api import Simulation\n"
            "Simulation.clone = 3\n",
        },
    )

    result = check_usage(folder / "variables")

    assert result.entries["assignments"] == [
        "variables/income.py :: <module> :: Simulation.clone"
    ]


def test_class_that_is_imported_from_the_tests_is_followed(tmp_path):
    folder = write_package(
        tmp_path / "country",
        {
            "module.py": READ,
            "demo.py": "from country.tests.small import SmallSimulation\n"
            "def demo():\n"
            "    simulation = SmallSimulation()\n"
            "    simulation._fast_cache = {}\n",
            "tests/small.py": "from policyengine_core import Simulation\n"
            "class SmallSimulation(Simulation):\n"
            "    pass\n",
        },
    )

    without_tests = check_usage(folder)
    with_tests = check_usage(folder, "--include-tests")

    assert without_tests.entries["private-names"] == [
        "country/demo.py :: demo :: simulation._fast_cache",
        "country/module.py :: saved :: simulation._fast_cache",
    ]
    assert with_tests.out == without_tests.out


def test_cores_own_classes_hide_nothing_in_the_example_country():
    package = Package.read(
        CORE / "country_template", CoreNames.installed(), include_tests=False
    )

    assert not package.owns("_fast_cache", package.checked[0])


def test_error_outside_the_folder_names_the_file(tmp_path):
    folder = write_package(
        tmp_path / "country", {"broken.py": "def broken(:\n", "variables/x.py": ""}
    )

    result = check_usage(folder / "variables")

    assert result.exit_code == USAGE_ERROR
    assert "can't read country/broken.py: " in result.err


def test_folder_that_cannot_be_opened_is_a_usage_error(tmp_path, monkeypatch):
    folder = write_package(tmp_path / "country", {"variables/income.py": READ})
    scandir = os.scandir

    def refuse(place="."):
        if Path(place).name == "variables":
            raise PermissionError(errno.EACCES, "Permission denied", str(place))
        return scandir(place)

    monkeypatch.setattr(os, "scandir", refuse)

    result = check_usage(folder)

    assert result.exit_code == USAGE_ERROR
    assert "variables: Permission denied" in result.err


def test_names_are_followed_in_a_folder_that_is_not_a_package(tmp_path):
    write_package(
        tmp_path / "work" / "country", {"base.py": SIMULATION_IMPORT, "x.py": ""}
    )
    (tmp_path / "work" / "script.py").write_text(
        "from country.base import Simulation\nSimulation.clone = 1\n",
        encoding="utf-8",
    )

    result = check_usage(tmp_path / "work")

    assert result.entries["assignments"] == [
        "work/script.py :: <module> :: Simulation.clone"
    ]


def test_hidden_files_and_environments_are_not_read(tmp_path):
    folder = write_package(
        tmp_path / "country",
        {"._module.py": "\0", ".cache/module.py": READ, "venv/module.py": READ},
    )
    (folder / "venv" / "pyvenv.cfg").write_text("", encoding="utf-8")

    result = check_usage(folder)

    assert result.exit_code == NO_FINDING


def test_text_that_the_output_cannot_hold_is_escaped(tmp_path, monkeypatch):
    folder = write_package(
        tmp_path / "country",
        {"module.py": "def f(x):\n    return getattr(x, '_fast_cache', '\u2192')\n"},
    )
    output = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setattr(sys, "argv", ["policyengine-core", "check-usage", str(folder)])

    with pytest.raises(SystemExit) as stopped:
        policyengine_command.main()

    output.flush()
    assert stopped.value.code == FINDINGS
    assert b"getattr(x, '_fast_cache', '\\u2192')" in output.buffer.getvalue()


def test_what_is_too_deep_to_follow_is_unknown(tmp_path):
    steps = "".join(f"x{each + 1} = x{each}.next()\n" for each in range(400))

    result = check(tmp_path, {"module.py": f"{steps}x400._fast_cache\n"})

    assert result.entries["private-names"] == [
        "country/module.py :: <module> :: x400._fast_cache"
    ]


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
            "data holds no Python or parameter file to check",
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
            "can't read country/module.py: ",
            id="an-expression-too-deep-to-print",
        ),
        pytest.param(
            {"tests/module.py": ""},
            "country/tests",
            "tests holds no Python or parameter file to check outside the tests",
            id="only-tests",
        ),
    ],
)
def test_usage_errors(tmp_path, files, folder, message):
    write_package(tmp_path / "country", files)

    result = check_usage(tmp_path / folder)

    assert result.exit_code == USAGE_ERROR
    assert result.err.startswith("policyengine-core check-usage: ")
    assert message in result.err
    assert result.out == ""


def test_cores_own_code_is_a_usage_error():
    result = check_usage(CORE / "simulations")

    assert result.exit_code == USAGE_ERROR
    assert "simulations is policyengine_core's own code" in result.err
