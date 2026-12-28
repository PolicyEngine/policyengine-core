"""Tests for ``policyengine-core check-usage --base-ref``, and its shared rules.

Each test makes a repository whose base branch has a package with some uses of core
that core doesn't support, changes the package on a branch and runs the command. The
command parses the package's files and never imports them, so the package can't run.
"""

from __future__ import annotations

import importlib
import io
import subprocess
import sys
from pathlib import Path

import pytest

from policyengine_core.scripts import policyengine_command
from tests.fixtures.check_usage_command import (
    FINDINGS,
    NO_FINDING,
    USAGE_ERROR,
    check_usage,
    write_package,
)

ROOT = Path(__file__).parents[3]
TEMPLATE = "policyengine_core/country_template"
REPLACED_METHODS = "core.usage.replaced-methods"
SWAPPED_FUNCTIONS = "core.usage.swapped-functions"
PRIVATE_NAMES = "core.usage.private-names"
INTERNAL_NAMES = "core.usage.core-internal-names"
DEPRECATED_NAMES = "core.usage.deprecated-names"
# A package imports core's names from its public modules.
SIMULATION = "from policyengine_core import Simulation\n"

REGISTRY = f"""
schema_version = 1
repo = "example"

[repository]
rule_prefix = "ex"
pr_workflow = ".github/workflows/pr.yml"
script_directories = ["scripts"]
test_directories = ["tests"]
packages = ["."]
file_exception_directories = ["tests"]

[discovery]
guard_test_globs = []

[[include]]
package = "pkg"
check = "check-usage"
rules = [
    "{REPLACED_METHODS}",
    "{SWAPPED_FUNCTIONS}",
    "{PRIVATE_NAMES}",
    "{DEPRECATED_NAMES}",
]
[[include.ci]]
workflow = ".github/workflows/pr.yml"
job = "lint"
invocation = "policyengine-core check-usage"
"""


def replacing(*methods: str, name: str = "CountrySimulation") -> str:
    """Return a class based on core's simulation that replaces these methods."""
    body = "".join(
        f"    def {method}(self, *arguments):\n        pass\n" for method in methods
    )
    body = body or "    pass\n"
    return f"{SIMULATION}class {name}(Simulation):\n{body}"


def swapping(*functions: str) -> str:
    """Return a function that assigns onto these methods of core's simulation."""
    body = "".join(f"    Simulation.{name} = replacement\n" for name in functions)
    return f"{SIMULATION}def install(replacement):\n{body}"


def reading(*names: str) -> str:
    """Return a function that reads these private names of core's simulation."""
    body = "".join(f"    simulation.{name}\n" for name in names)
    return f"{SIMULATION}def read(simulation: Simulation):\n{body}"


# The package's files in the base branch, with one finding of each rule.
FILES = {
    "simulation.py": replacing("set_input"),
    "start_up.py": swapping("clone"),
    "saved_values.py": reading("_fast_cache"),
}


def row(rule: str, file: str, function: str, finding: str) -> str:
    """Return the registry row that accepts a finding."""
    return f"""
[[include.exception]]
rule = "{rule}"
path = "pkg/{file}"
function = "{function}"
finding = "{finding}"
reason = "Core has no declaration for it yet."
"""


ROWS = (
    row(
        REPLACED_METHODS,
        "simulation.py",
        "CountrySimulation.set_input",
        "Simulation.set_input",
    ),
    row(SWAPPED_FUNCTIONS, "start_up.py", "install", "Simulation.clone"),
)


def git(root: Path, *arguments: str) -> None:
    """Run git in a repository, as an author of its own."""
    author = ["-c", "user.name=Author", "-c", "user.email=author@example.com"]
    subprocess.run(["git", *author, *arguments], cwd=root, check=True)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Return a repository on a new branch, with the base in ``main``."""
    write_package(tmp_path / "pkg", FILES)
    (tmp_path / "rules").mkdir()
    (tmp_path / "rules" / "registry.toml").write_text(REGISTRY + "".join(ROWS))
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "Base")
    git(tmp_path, "checkout", "-q", "-b", "change")
    return tmp_path


def change(root: Path, files: dict[str, str], rows: tuple[str, ...] = ROWS) -> None:
    """Commit new versions of the package's files, and the registry's rows."""
    write_package(root / "pkg", files)
    (root / "rules" / "registry.toml").write_text(REGISTRY + "".join(rows))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "Change the package")


def compare(root: Path):
    """Run the command on a repository, against its base branch."""
    return check_usage("--root", root, "--base-ref", "main")


NEW_OVERRIDES = {
    "replaced-method": (
        {"simulation.py": replacing("set_input", "clone")},
        row(
            REPLACED_METHODS,
            "simulation.py",
            "CountrySimulation.clone",
            "Simulation.clone",
        ),
        "pkg/simulation.py, in CountrySimulation.clone: Simulation.clone",
        "replaced-methods",
    ),
    "replaced-constructor-of-a-variable": (
        {
            "income.py": "import numpy as np\n"
            "from policyengine_core.model_api import Variable\n"
            "class income(Variable):\n"
            "    def __init__(self, baseline_variable=None):\n"
            "        super().__init__(baseline_variable)\n"
            "        self.dtype = np.float64\n"
        },
        row(REPLACED_METHODS, "income.py", "income.__init__", "Variable.__init__"),
        "pkg/income.py, in income.__init__: Variable.__init__",
        "replaced-methods",
    ),
    "swapped-function": (
        {"start_up.py": swapping("clone", "set_input")},
        row(SWAPPED_FUNCTIONS, "start_up.py", "install", "Simulation.set_input"),
        "pkg/start_up.py, in install: Simulation.set_input",
        "swapped-functions",
    ),
}


@pytest.mark.parametrize("has_row", [False, True], ids=["without-a-row", "with-a-row"])
@pytest.mark.parametrize("case", NEW_OVERRIDES)
def test_a_new_row_does_not_accept_a_new_override(case, has_row, repository):
    files, new_row, finding, rule = NEW_OVERRIDES[case]
    change(repository, files, (*ROWS, new_row) if has_row else ROWS)

    result = compare(repository)

    assert result.exit_code == FINDINGS
    assert result.out.count(f"{finding} is new") == 1
    assert "2 findings, up from 1 in the base branch" in result.out
    assert f"docs/engineering/skills/usage-rules.md#{rule}" in result.out
    assert "[[include.exception]]" not in result.out


def test_a_row_left_behind_fails(repository):
    change(repository, {"simulation.py": replacing()})

    result = compare(repository)

    assert result.exit_code == FINDINGS
    assert (
        "the exception for pkg/simulation.py, in CountrySimulation.set_input: "
        "Simulation.set_input accepts no finding"
    ) in result.out


def test_a_replacement_that_goes_with_its_row_passes(repository):
    change(repository, {"simulation.py": replacing()}, ROWS[1:])

    result = compare(repository)

    assert result.exit_code == NO_FINDING


def test_more_private_names_fail(repository):
    files = {"saved_values.py": reading("_fast_cache", "_store_history")}
    change(repository, files)

    without_a_row = compare(repository)

    assert without_a_row.exit_code == FINDINGS
    finding = "pkg/saved_values.py, in read: simulation._store_history"
    assert f"{finding} is new" in without_a_row.out
    assert 'finding = "simulation._store_history"' in without_a_row.out

    accepted = row(
        PRIVATE_NAMES, "saved_values.py", "read", "simulation._store_history"
    )
    change(repository, files, (*ROWS, accepted))

    assert compare(repository).exit_code == NO_FINDING


def test_a_new_core_internal_name_needs_a_row(repository):
    registry = REGISTRY.replace(PRIVATE_NAMES, INTERNAL_NAMES)
    registry_file = repository / "rules" / "registry.toml"
    source = (
        "from policyengine_core.country_api import Population\n"
        "def is_empty(population: Population):\n"
        "    return not population.has_stored_values()\n"
    )
    write_package(repository / "pkg", {"stored.py": source})
    registry_file.write_text(registry + "".join(ROWS))
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Call a method that is for core's own use")

    refused = compare(repository)
    accepted = row(
        INTERNAL_NAMES, "stored.py", "is_empty", "population.has_stored_values"
    )
    registry_file.write_text(registry + "".join((*ROWS, accepted)))

    assert refused.exit_code == FINDINGS
    assert (
        "pkg/stored.py, in is_empty: population.has_stored_values is new" in refused.out
    )
    assert "docs/engineering/skills/usage-rules.md#core-internal-names" in refused.out
    assert compare(repository).exit_code == NO_FINDING


def test_a_new_deprecated_name_needs_a_row_and_is_given_its_replacement(repository):
    files = {"periods.py": "from policyengine_core.periods import YEAR\n"}
    change(repository, files)

    without_a_row = compare(repository)

    assert without_a_row.exit_code == FINDINGS
    statement = "from policyengine_core.periods import YEAR"
    assert f"pkg/periods.py: {statement} is new" in without_a_row.out
    fix = "write it without breaking the rule (use policyengine_core.YEAR), or accept"
    assert f"Fix: {fix} it by adding this row" in without_a_row.out

    accepted = row(DEPRECATED_NAMES, "periods.py", "", statement)
    change(repository, files, (*ROWS, accepted.replace('function = ""\n', "")))

    assert compare(repository).exit_code == NO_FINDING


def test_a_new_deprecated_parameter_key_needs_a_row(repository):
    parameter = "metadata: {uprating: {parameter: index}}\nvalues: {}\n"
    files = {"parameters/rate.yaml": parameter}
    change(repository, files)

    without_a_row = compare(repository)

    assert without_a_row.exit_code == FINDINGS
    assert "pkg/parameters/rate.yaml, in metadata: uprating is new" in without_a_row.out
    assert "policyengine-core writes), or accept it by" in without_a_row.out

    accepted = row(DEPRECATED_NAMES, "parameters/rate.yaml", "metadata", "uprating")
    change(repository, files, (*ROWS, accepted))
    include = importlib.import_module("policyengine_core.tools._rules.include")
    load = importlib.import_module("policyengine_core.tools._rules.load")
    registry, _ = load.load_registry(repository)
    violations, _ = include.validate_includes(registry, repository)

    assert compare(repository).exit_code == NO_FINDING
    assert [str(each) for each in violations if "exception" in str(each)] == []


def test_a_replacement_that_moves_to_another_file_passes(repository):
    (repository / "pkg" / "simulation.py").unlink()
    moved = ROWS[0].replace("simulation.py", "moved.py")
    change(repository, {"moved.py": FILES["simulation.py"]}, (moved, ROWS[1]))

    result = compare(repository)

    assert result.exit_code == NO_FINDING


def test_a_row_that_is_removed_too_early_is_printed_again(repository):
    change(repository, {}, ROWS[1:])

    result = compare(repository)

    assert result.exit_code == FINDINGS
    assert "Simulation.set_input is no longer excepted" in result.out
    assert 'function = "CountrySimulation.set_input"' in result.out


def test_a_finding_outside_functions_has_a_row_without_one(repository):
    change(
        repository,
        {
            "imports.py": "from policyengine_core.simulations.simulation import "
            "_latest_input_key\n"
        },
    )

    result = compare(repository)

    assert result.exit_code == FINDINGS
    printed_row = result.out.partition("[[include.exception]]")[2]
    assert 'path = "pkg/imports.py"\nfinding = "from policyengine_core' in printed_row
    assert "function = " not in printed_row


def test_a_change_to_no_file_that_is_read_is_not_scanned(repository):
    (repository / "pkg" / "rate.txt").write_text("1\n")
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Add a rate")

    result = compare(repository)

    assert result.exit_code == NO_FINDING
    assert "no Python or parameter file of pkg" in result.out
    assert "in the base branch" not in result.out


def test_a_base_that_does_not_parse_is_not_compared(repository):
    git(repository, "checkout", "-q", "main")
    change(repository, {"start_up.py": "def install(:\n"})
    git(repository, "checkout", "-q", "change")
    git(repository, "reset", "-q", "--hard", "main")
    change(repository, FILES)

    result = compare(repository)

    assert result.exit_code == NO_FINDING
    assert "can't read pkg/start_up.py" in result.out
    assert "in the base branch, so nothing was compared" in result.out


@pytest.mark.parametrize("file", ["rate.yaml", "tests/test_rate.py"])
def test_a_base_without_a_file_to_check_has_no_finding(repository, file):
    git(repository, "checkout", "-q", "main")
    git(repository, "rm", "-q", "-r", "pkg")
    (repository / "pkg" / file).parent.mkdir(parents=True)
    (repository / "pkg" / file).write_text("")
    (repository / "rules" / "registry.toml").write_text(REGISTRY)
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Keep one file")
    git(repository, "checkout", "-q", "-B", "change")
    change(repository, {"simulation.py": replacing("set_input", "clone")}, rows=())

    result = compare(repository)

    assert result.exit_code == FINDINGS
    assert "2 findings, up from 0 in the base branch" in result.out


def test_a_repository_that_starts_to_use_the_rules_passes(repository):
    registry = repository / "rules" / "registry.toml"
    git(repository, "rm", "-q", "--cached", "rules/registry.toml")
    git(repository, "commit", "-q", "-m", "Have no registry")
    git(repository, "branch", "-f", "main")
    private = row(PRIVATE_NAMES, "saved_values.py", "read", "simulation._fast_cache")
    registry.write_text(REGISTRY + "".join(ROWS) + private)
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Include the rules, with a row for each")

    result = compare(repository)

    assert result.exit_code == NO_FINDING
    assert f"{PRIVATE_NAMES}: 0 findings in pkg, 0 in the base" in result.out


@pytest.mark.parametrize("package", ["moved", "src/pkg"])
def test_a_package_that_moves_is_compared_with_what_it_was(repository, package):
    def write_registry() -> None:
        registry = (REGISTRY + "".join(ROWS) + private_name).replace(
            '"pkg', f'"{package}'
        )
        (repository / "rules" / "registry.toml").write_text(registry)
        git(repository, "add", "-A")
        git(repository, "commit", "-q", "-m", "Change the package")

    private_name = row(
        PRIVATE_NAMES, "saved_values.py", "read", "simulation._fast_cache"
    )
    (repository / package).parent.mkdir(exist_ok=True)
    git(repository, "mv", "pkg", package)
    write_registry()

    moved = compare(repository)

    assert moved.exit_code == NO_FINDING
    assert f"{REPLACED_METHODS}: 1 finding in {package}, 1 in the base" in moved.out

    write_package(repository / package, {"more.py": replacing("clone", name="Other")})
    write_registry()

    added = compare(repository)

    assert added.exit_code == FINDINGS
    assert f"{package}/more.py, in Other.clone: Simulation.clone is new" in added.out
    assert added.out.count(" is new") == 1


def test_the_rows_of_a_package_that_moves_count_as_if_it_had_not(repository):
    unused = row(PRIVATE_NAMES, "start_up.py", "install", "simulation._store_history")
    change(repository, {}, (*ROWS, unused))
    git(repository, "branch", "-f", "main")
    git(repository, "mv", "pkg", "moved")
    names = reading("_fast_cache", "_store_history")
    write_package(repository / "moved", {"saved_values.py": names})
    accepted = row(PRIVATE_NAMES, "saved_values.py", "read", "simulation._fast_cache")
    registry = REGISTRY + "".join([*ROWS, unused, accepted])
    (repository / "rules" / "registry.toml").write_text(
        registry.replace('"pkg', '"moved')
    )
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Move the package, and read another name")

    result = compare(repository)

    assert result.exit_code == FINDINGS
    assert "in read: simulation._store_history is new" in result.out
    assert result.out.count("  - [") == 1


def test_a_package_can_move_out_of_the_root_folder(repository):
    git(repository, "checkout", "-q", "main")
    root_package = (REGISTRY + "".join(ROWS)).replace('"pkg/', '"')
    root_package = root_package.replace('package = "pkg"', 'package = "."')
    (repository / "rules" / "registry.toml").write_text(root_package)
    git(repository, "rm", "-q", "-r", "pkg")
    write_package(repository, FILES)
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Have the package in the root folder")
    git(repository, "checkout", "-q", "-B", "change")
    (repository / "pkg").mkdir()
    git(repository, "mv", "__init__.py", *FILES, "pkg")
    (repository / "rules" / "registry.toml").write_text(REGISTRY + "".join(ROWS))
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Move the package to a folder")

    result = compare(repository)

    assert result.exit_code == NO_FINDING
    assert f"{REPLACED_METHODS}: 1 finding in pkg, 1 in the base" in result.out


def test_a_package_that_moves_can_leave_a_folder_behind(repository):
    git(repository, "mv", "pkg", "moved")
    write_package(repository / "pkg", {"__init__.py": "from moved import *\n"})
    registry = (REGISTRY + "".join(ROWS)).replace('"pkg', '"moved')
    (repository / "rules" / "registry.toml").write_text(registry)
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Rename the package, and keep its old name")

    result = compare(repository)

    assert f"{REPLACED_METHODS}: 1 finding in moved, 1 in the base" in result.out
    assert "simulation.py, in CountrySimulation.set_input" not in result.out


def test_only_one_new_package_can_be_the_one_that_moved(repository):
    git(repository, "mv", "pkg", "moved")
    write_package(repository / "second", {"simulation.py": replacing("clone")})
    include = REGISTRY[REGISTRY.index("[[include]]") :]
    registry = (REGISTRY + "".join(ROWS)).replace('"pkg', '"moved')
    function, finding = "CountrySimulation.clone", "Simulation.clone"
    accepted = row(REPLACED_METHODS, "simulation.py", function, finding)
    second = (include + accepted).replace('"pkg', '"second')
    (repository / "rules" / "registry.toml").write_text(registry + second)
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Rename the package, and add another")

    result = compare(repository)

    assert result.exit_code == FINDINGS
    added = "second/simulation.py, in CountrySimulation.clone: Simulation.clone is new"
    assert added in result.out


def test_another_package_in_place_of_one_that_is_gone_is_not_that_one(repository):
    git(repository, "checkout", "-q", "main")
    write_package(repository / "other", {"simulation.py": replacing("set_input")})
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Have another package")
    git(repository, "checkout", "-q", "-B", "change")
    git(repository, "rm", "-q", "-r", "pkg")
    registry = REGISTRY.replace('package = "pkg"', 'package = "other"')
    (repository / "rules" / "registry.toml").write_text(registry)
    files = {"simulation.py": replacing("set_input", "clone")}
    write_package(repository / "other", files)
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Include the other package")

    result = compare(repository)

    assert result.exit_code == FINDINGS
    assert "2 findings, up from 1 in the base branch" in result.out


def test_a_swap_of_two_replacements_needs_a_row(repository):
    files = {"simulation.py": replacing("clone")}
    change(repository, files, ROWS[1:])

    without_a_row = compare(repository)

    assert without_a_row.exit_code == FINDINGS
    assert "CountrySimulation.clone: Simulation.clone is new" in without_a_row.out
    assert 'function = "CountrySimulation.clone"' in without_a_row.out

    accepted = ROWS[0].replace("set_input", "clone")
    change(repository, files, (accepted, ROWS[1]))

    assert compare(repository).exit_code == NO_FINDING


def test_a_character_that_the_output_lacks_is_escaped(repository, monkeypatch):
    change(repository, {"simulation.py": replacing("set_input", "clone", name="Δ")})
    output = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    command = ["policyengine-core", "check-usage", "--base-ref", "main"]
    monkeypatch.setattr(sys, "argv", [*command, "--root", str(repository)])
    monkeypatch.setattr(sys, "stdout", output)

    with pytest.raises(SystemExit) as stopped:
        policyengine_command.main()

    output.flush()
    assert stopped.value.code == FINDINGS
    assert rb"\u0394.clone: Simulation.clone is new" in output.buffer.getvalue()


def test_a_copy_of_cores_example_country_is_read_from_its_own_files(tmp_path):
    folder = tmp_path / "policyengine_core" / "country_template"
    base = f"{SIMULATION}class Base(Simulation):\n    pass\n"
    system = (
        "from policyengine_core.country_template.constants import Base\n"
        "class Country(Base):\n    def calculate(self):\n        pass\n"
    )
    write_package(folder.parent, {})
    write_package(folder, {"constants.py": base, "system.py": system})

    result = check_usage(folder)

    assert "Country.calculate :: Simulation.calculate" in result.out


def test_a_folder_inside_a_package_is_read_with_the_package(repository):
    files = {
        "parts.py": f"{SIMULATION}class Base(Simulation):\n    pass\n",
        "inner/__init__.py": "",
        "inner/simulation.py": "from pkg.parts import Base\n"
        "class InnerSimulation(Base):\n"
        "    def set_input(self, *arguments):\n        pass\n",
    }
    registry = REGISTRY.replace('package = "pkg"', 'package = "pkg/inner"')
    git(repository, "checkout", "-q", "main")
    write_package(repository / "pkg", files)
    (repository / "rules" / "registry.toml").write_text(registry)
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Include a folder inside the package")
    git(repository, "checkout", "-q", "-B", "change")
    write_package(repository / "pkg", {"inner/new.py": "rate = 1\n"})
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Add a file")

    result = compare(repository)

    assert f"{REPLACED_METHODS}: 1 finding in pkg/inner, 1 in the base" in result.out
    assert result.exit_code == NO_FINDING


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ([], "one of the arguments folder --base-ref is required"),
        (["pkg", "--base-ref", "main"], "not allowed with argument"),
        (["--base-ref", "main", "--include-tests"], "--include-tests"),
        (["--base-ref", "main", "--root", "/"], "rules/registry.toml"),
    ],
    ids=["no-option", "folder-and-base", "tests-and-base", "no-registry"],
)
def test_usage_errors_exit_with_2(arguments, message):
    result = check_usage(*arguments)

    assert result.exit_code == USAGE_ERROR
    assert message in result.err


def test_an_included_folder_that_is_missing_is_an_error(repository):
    registry = repository / "rules" / "registry.toml"
    registry.write_text(REGISTRY.replace('package = "pkg"', 'package = "missing"'))

    result = compare(repository)

    assert result.exit_code == USAGE_ERROR
    assert "missing isn't a folder" in result.err


def test_a_registry_without_the_check_is_an_error(repository):
    registry = repository / "rules" / "registry.toml"
    registry.write_text(REGISTRY.replace('"check-usage"', '"check-formulas"'))

    result = compare(repository)

    assert result.exit_code == USAGE_ERROR
    assert "includes no rule of check-usage" in result.err


# --- the shared rules ---------------------------------------------------------


def shared_rules():
    """Return the shared rules that ``check-usage`` enforces, by id."""
    shared = importlib.import_module("policyengine_core.tools._rules.shared")
    return shared.load_shared_rules().rules_of("check-usage")


def test_shared_rules_name_the_rules_that_the_check_finds():
    check = importlib.import_module("policyengine_core.tools._usage_check.check")

    assert sorted(shared_rules()) == sorted(check.RULES.values())


def test_two_lists_only_shrink():
    shrinking = {rule.id for rule in shared_rules().values() if rule.only_shrinks}

    assert shrinking == {REPLACED_METHODS, SWAPPED_FUNCTIONS}


def test_the_guide_explains_every_shared_rule():
    guide = "docs/engineering/skills/usage-rules.md"
    text = (ROOT / guide).read_text(encoding="utf-8")

    explained = {
        f"{guide}#{heading.removeprefix('## ')}"
        for heading in text.splitlines()
        if heading.startswith("## ") and f"`core.usage.{heading[3:]}`" in text
    }

    assert explained == {rule.rationale for rule in shared_rules().values()}


def test_country_template_has_only_the_findings_its_registry_accepts():
    check = importlib.import_module("policyengine_core.tools._usage_check.check")
    load = importlib.import_module("policyengine_core.tools._rules.load")
    registry, _ = load.load_registry(ROOT)
    accepted = [
        (row.rule, row.path, row.function, row.finding)
        for include in registry.includes
        if include.check == "check-usage"
        for row in include.exceptions
    ]

    found = check.check_package(ROOT / TEMPLATE, TEMPLATE)

    assert [
        (each.rule, each.path, each.function, each.expression) for each in found
    ] == accepted
