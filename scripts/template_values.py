"""Compare the country template's calculated values between two versions of core.

A change to core's internals that is meant to keep every calculated value
shows it with this command; a change that alters values shows which ones.
It calculates a fixed set of variables on core's country template
(``policyengine_core.country_template``): every variable, over the example
households, the template dataset, the couple household under each of the
template's reforms and a two-parameter reform written as a dictionary (each
applied to a copy of the system, and passed to ``Simulation`` as the country
packages do), and in a branch, for months and years either side of the
template's formula and parameter dates. Values are written exactly (floats
keep every bit, enums are written as their names), so the comparison reports
any difference, however small.

Run it from the repository root:

    make compare-template-values                 # base: where this branch left origin/master
    make compare-template-values BASE=<git ref>  # any other commit, branch or tag

It installs the base version and this working tree (uncommitted changes
included) into two temporary environments with ``uv``, calculates the values
in each, and lists every value that differs. It exits with 0 when nothing
differs, 1 when a value differs and 2 when the command itself fails (make
reports both 1 and 2 as an error). Its subcommands can also be run on their
own:

    python scripts/template_values.py write <values.json>
    python scripts/template_values.py compare <before.json> <after.json>
    python scripts/template_values.py run [--base <git ref>] [--output-dir <dir>]

``write`` calculates with the core installed where it runs. This file is not
part of the published package. Both sides of ``run`` execute this working
tree's copy of the file, so it uses only interfaces that older versions of
core also have.

``run`` installs the base with the working tree's versions of every other
package, so that only core differs between the two sides. A base whose own
requirements exclude one of those versions (an older core that needs an older
pytest or numpy, say) is installed with the versions its requirements resolve
to instead, and the report lists every package whose version then differs.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FORMAT_VERSION = 1

# Months and years either side of the template's formula and parameter dates:
# basic income and the parenting allowance start on 2015-12-01, basic income
# changes on 2016-12-01, the housing allowance ends on 2016-11-30, the social
# security scale changes on 2016-01-01 and 2017-01-01, and the age of
# retirement on 2017-01-01. No period here comes before the scale's and the
# income tax rate's 2015-01-01 changes; the income tax rate's 2016-01-01 entry
# has no value. The example households give their inputs for 2017-01. A year
# runs the month-to-year sums, and a month the year-to-month divisions, for
# variables defined over the other.
HOUSEHOLD_PERIODS = ["2015-11", "2015-12", "2016-12", "2017-01", "2016", "2017"]
# The template dataset gives its inputs for 2022-01 and 2022.
DATASET_PERIODS = ["2022-01", "2022"]

REFORM_NAMES = [
    "add_dynamic_variable",
    "add_new_tax",
    "flat_social_security_contribution",
    "modify_social_security_taxation",
    "removal_basic_income",
]

# A reform written as a dictionary of parameter changes, as the app and the
# APIs write one. It changes two parameters, so applying it to a copy of the
# system also shows whether the second change keeps the first.
PARAMETER_REFORM_NAME = "parameter_reform"
PARAMETER_REFORM = {
    "taxes.income_tax_rate": {"2015-01-01.2030-12-31": 0.2},
    "benefits.basic_income": {"2015-12-01.2030-12-31": 700},
}

# The key a scenario's entry has when its simulation cannot be built.
CONSTRUCTION_KEY = "(construction)"

# The branch scenario raises the first person's salary in a branch of the
# couple household.
BRANCH_NAME = "salary_raise"
BRANCH_SALARY_PERIOD = "2017-01"
BRANCH_SALARIES = [5000, 2500]


class CommandError(Exception):
    """A failure of the command itself; ``main`` reports it and exits with 2."""


@dataclass
class Difference:
    """One entry whose values differ, or that one side does not have."""

    key: str
    before: dict[str, Any] | None
    after: dict[str, Any] | None


def encode_values(array: Any) -> dict[str, Any]:
    """Return a calculation result as JSON-ready data that keeps its exact value.

    Floats are converted to Python floats, which hold every float32 and
    float64 value exactly and are written by ``json`` so that they read back
    unchanged. Enum results are written as the names of their items, with
    the type of the stored codes, and a code that names no item as the code;
    dates are written as ISO strings, and text as text.
    """
    import numpy

    from policyengine_core.enums import EnumArray

    if hasattr(array, "values") and not isinstance(array, numpy.ndarray):
        # A weighted result (MicroSeries) or another pandas object.
        array = array.values
    if isinstance(array, EnumArray):
        item_names = {item.index: item.name for item in array.possible_values or []}
        return {
            "dtype": f"enum {array.dtype}",
            "values": [
                item_names.get(code, f"(code {code})") for code in array.tolist()
            ],
        }
    array = numpy.asarray(array)
    if array.dtype.kind == "M":
        return {
            "dtype": str(array.dtype),
            "values": [str(day) for day in numpy.datetime_as_string(array)],
        }
    if array.dtype.kind in ("O", "U", "S"):
        return {"dtype": str(array.dtype), "values": [_text(item) for item in array]}
    return {"dtype": str(array.dtype), "values": array.tolist()}


def _text(item: Any) -> str:
    # Text with a maximum length is stored as bytes.
    if isinstance(item, bytes):
        return item.decode("utf-8", errors="backslashreplace")
    return str(item)


def calculate_entry(simulation: Any, variable_name: str, period: str) -> dict[str, Any]:
    """Calculate one variable for one period, or record which error it raised.

    Only the error's type is recorded: its message can name objects by their
    address in memory, which differs between runs.
    """
    return _encode_calculation(
        lambda: simulation.calculate(variable_name, period, decode_enums=False)
    )


def _encode_calculation(calculate: Callable[[], Any]) -> dict[str, Any]:
    try:
        result = calculate()
    except Exception as error:  # noqa: BLE001  # records the error's type as the value compared between versions
        return {"error": type(error).__name__}
    return encode_values(result)


def _situation(file_name: str) -> dict[str, Any]:
    from policyengine_core.country_template import situation_examples

    # Read each time, so that nothing another caller did to a parsed copy
    # carries over.
    return copy.deepcopy(situation_examples.parse(file_name))


def _reform(name: str) -> Any:
    import importlib

    if name == PARAMETER_REFORM_NAME:
        from policyengine_core.reforms import Reform

        return Reform.from_dict(copy.deepcopy(PARAMETER_REFORM))
    module = importlib.import_module(
        f"policyengine_core.country_template.reforms.{name}"
    )
    return getattr(module, name)


def record_scenario(
    values: dict[str, dict[str, Any]],
    scenario: str,
    build: Callable[[], Any],
    periods: list[str],
    calculate: Callable[[Any, str, str], dict[str, Any]] = calculate_entry,
) -> None:
    """Record every variable of one scenario's simulation for each period.

    A simulation that cannot be built is recorded as one entry,
    ``<scenario>/(construction)``, naming the error's type, so that a version
    that builds it, or stops building it, shows as a difference.
    """
    try:
        simulation = build()
    except Exception as error:  # noqa: BLE001  # records the error's type as the value compared between versions
        values[f"{scenario}/{CONSTRUCTION_KEY}"] = {"error": type(error).__name__}
        return
    for variable_name in sorted(simulation.tax_benefit_system.variables):
        for period in periods:
            key = f"{scenario}/{variable_name}/{period}"
            try:
                values[key] = calculate(simulation, variable_name, period)
            except Exception as error:
                # A calculation's own errors are recorded by calculate; this
                # is a result the command cannot write, which it must not skip.
                raise CommandError(f"Could not write {key}: {error!r}") from error


def _calculate_microsimulation_entry(
    simulation: Any, variable_name: str, period: str
) -> dict[str, Any]:
    return _encode_calculation(
        lambda: simulation.calculate(
            variable_name, period, use_weights=False, decode_enums=False
        )
    )


def calculate_template_values() -> dict[str, Any]:
    """Calculate every scenario's values with the core installed here."""
    import numpy

    import policyengine_core
    from policyengine_core.country_template import (
        CountryTaxBenefitSystem,
        Microsimulation,
        Simulation,
    )

    # Each scenario builds its own tax-benefit system, so that nothing another
    # caller added to the template's shared system is counted.
    def household(file_name: str) -> Callable[[], Any]:
        def build() -> Any:
            return Simulation(
                tax_benefit_system=CountryTaxBenefitSystem(),
                situation=_situation(file_name),
            )

        return build

    def couple_with_reformed_system(reform_name: str) -> Callable[[], Any]:
        def build() -> Any:
            reformed_system = _reform(reform_name)(CountryTaxBenefitSystem())
            return Simulation(
                tax_benefit_system=reformed_system,
                situation=_situation("couple.json"),
            )

        return build

    def couple_with_reform_passed_to_simulation(
        reform_name: str,
    ) -> Callable[[], Any]:
        def build() -> Any:
            return Simulation(
                situation=_situation("couple.json"), reform=_reform(reform_name)
            )

        return build

    branch_parents: list[Any] = []

    def couple_branch() -> Any:
        parent = household("couple.json")()
        branch_parents.append(parent)
        # Calculated before branching, so that the branch starts from values
        # the parent holds.
        parent.calculate("disposable_income", BRANCH_SALARY_PERIOD)
        branch = parent.get_branch(BRANCH_NAME)
        branch.set_input("salary", BRANCH_SALARY_PERIOD, BRANCH_SALARIES)
        return branch

    def couple_after_branch() -> Any:
        if branch_parents:
            return branch_parents[0]
        return household("couple.json")()

    def template_dataset() -> Any:
        return Microsimulation(tax_benefit_system=CountryTaxBenefitSystem())

    values: dict[str, dict[str, Any]] = {}
    with warnings.catch_warnings():
        # Deprecation and other warnings are not values; they would only
        # clutter the report.
        warnings.simplefilter("ignore")
        for scenario, file_name in [
            ("single", "single.json"),
            ("couple", "couple.json"),
            ("housing", "housing.json"),
        ]:
            record_scenario(values, scenario, household(file_name), HOUSEHOLD_PERIODS)
        for reform_name in REFORM_NAMES + [PARAMETER_REFORM_NAME]:
            # A reform applied to a copy of the system (``Reform(system)``),
            # and the same reform passed to ``Simulation``, which is how the
            # country packages apply one.
            record_scenario(
                values,
                f"couple_{reform_name}",
                couple_with_reformed_system(reform_name),
                HOUSEHOLD_PERIODS,
            )
            record_scenario(
                values,
                f"couple_{reform_name}_passed_to_simulation",
                couple_with_reform_passed_to_simulation(reform_name),
                HOUSEHOLD_PERIODS,
            )
        record_scenario(values, "couple_branch", couple_branch, HOUSEHOLD_PERIODS)
        record_scenario(
            values, "couple_after_branch", couple_after_branch, HOUSEHOLD_PERIODS
        )
        record_scenario(
            values,
            "dataset",
            template_dataset,
            DATASET_PERIODS,
            calculate=_calculate_microsimulation_entry,
        )

    return {
        "format": FORMAT_VERSION,
        "versions": {
            "policyengine_core": getattr(policyengine_core, "__version__", None)
            or _installed_version("policyengine-core"),
            "core_path": str(Path(policyengine_core.__file__).parent),
            "numpy": numpy.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "values": values,
    }


def _installed_version(distribution: str) -> str | None:
    from importlib import metadata

    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _canonical(entry: dict[str, Any] | None) -> str:
    # JSON text compares NaN equal to NaN and tells -0.0 from 0.0, which
    # comparing Python objects would not.
    return json.dumps(entry, sort_keys=True)


def compare_documents(
    before: dict[str, Any], after: dict[str, Any]
) -> list[Difference]:
    """Return every entry whose values differ, in key order."""
    before_values = before["values"]
    after_values = after["values"]
    differences = []
    for key in sorted(set(before_values) | set(after_values)):
        before_entry = before_values.get(key)
        after_entry = after_values.get(key)
        if _canonical(before_entry) != _canonical(after_entry):
            differences.append(Difference(key, before_entry, after_entry))
    return differences


def format_report(
    before: dict[str, Any],
    after: dict[str, Any],
    differences: list[Difference],
    package_differences: list[str] | None = None,
) -> str:
    """Describe both sides and every difference.

    ``package_differences``, when given, lists the other packages whose
    versions differ between the two environments.
    """
    lines = [
        f"Before: {json.dumps(before.get('versions', {}), sort_keys=True)}",
        f"After:  {json.dumps(after.get('versions', {}), sort_keys=True)}",
    ]
    if package_differences is not None:
        if package_differences:
            lines.append("Other packages whose versions differ (before -> after):")
            lines.extend(f"- {package}" for package in package_differences)
        else:
            lines.append("Other packages: the same versions on both sides.")
    lines.append(
        f"Entries compared: {len(set(before['values']) | set(after['values']))}"
    )
    if not differences:
        lines.append("No calculated value differs.")
        return "\n".join(lines)
    lines.append(f"Entries that differ: {len(differences)}")
    for difference in differences:
        lines.append(f"- {difference.key}")
        lines.append(f"    before: {_describe(difference.before)}")
        lines.append(f"    after:  {_describe(difference.after)}")
    return "\n".join(lines)


def _describe(entry: dict[str, Any] | None) -> str:
    if entry is None:
        return "(no entry)"
    return json.dumps(entry, sort_keys=True)


def write_document(document: dict[str, Any], path: Path) -> None:
    try:
        path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    except OSError as error:
        raise CommandError(f"Could not write {path}: {error}") from error


def read_document(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise CommandError(f"Could not read {path}: {error}") from error
    if not isinstance(document, dict) or document.get("format") != FORMAT_VERSION:
        found = document.get("format") if isinstance(document, dict) else None
        raise CommandError(
            f"{path} has format {found}; this command reads format {FORMAT_VERSION}."
        )
    return document


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=repository, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise CommandError(
            f"`git {' '.join(arguments)}` failed: {result.stderr.strip()}"
        )
    return result.stdout.strip()


def default_base() -> str:
    """The commit where this branch left ``origin/master``."""
    try:
        return _git(_repository_root(), "merge-base", "HEAD", "origin/master")
    except CommandError as error:
        raise CommandError(
            f"Could not find where this branch left origin/master ({error}). "
            "Run `git fetch origin master`, or pass --base <git ref>."
        ) from error


def _environment_python(environment: Path) -> Path:
    if os.name == "nt":
        return environment / "Scripts" / "python.exe"
    return environment / "bin" / "python"


def _run_command(arguments: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(arguments, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise CommandError(
            f"`{' '.join(arguments)}` failed with exit code {result.returncode}:\n"
            f"{result.stdout}{result.stderr}"
        )
    return result.stdout


def export_commit(source_root: Path, reference: str, destination: Path) -> str:
    """Copy the files of one commit of ``source_root``; return the commit's hash."""
    try:
        commit = _git(source_root, "rev-parse", "--verify", f"{reference}^{{commit}}")
    except CommandError as error:
        raise CommandError(f"Unknown base {reference!r}: {error}") from error
    archive = subprocess.run(
        ["git", "archive", "--format=tar", commit],
        cwd=source_root,
        check=True,
        capture_output=True,
    ).stdout
    destination.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        if not hasattr(tarfile, "data_filter"):
            msg = "Extracting the base commit needs Python 3.11.4 or later."
            raise CommandError(msg)
        tar.extractall(destination, filter="data")
    return commit


def export_working_tree(source_root: Path, destination: Path) -> None:
    """Copy the files git tracks or would track, as they are on disk.

    Uncommitted changes and new files are copied; ignored files and files
    deleted from the working tree are not. ``run`` installs from this copy
    because uv reuses its build of a local folder until the folder's
    ``pyproject.toml`` changes, so installing the checkout itself could
    install an earlier state of its code.
    """
    listing = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=source_root,
        check=True,
        capture_output=True,
    ).stdout
    destination.mkdir(parents=True)
    relative_paths = {name for name in listing.decode("utf-8").split("\0") if name}
    for relative_path in sorted(relative_paths):
        source = source_root / relative_path
        # A file deleted from the working tree is still listed as tracked.
        if not source.is_file():
            continue
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _requirements_other_than_core(frozen: str) -> list[str]:
    return [
        requirement.strip()
        for requirement in frozen.splitlines()
        if requirement.strip()
        and not requirement.lower().startswith(
            ("policyengine-core", "policyengine_core", "-e ")
        )
    ]


def constraints_from_freeze(frozen: str) -> str:
    """Pin every package ``uv pip freeze`` lists, except core itself."""
    return "".join(
        f"{requirement}\n" for requirement in _requirements_other_than_core(frozen)
    )


def _versions_by_package(frozen: str) -> dict[str, str]:
    versions = {}
    for requirement in _requirements_other_than_core(frozen):
        name, separator, version = requirement.partition("==")
        # A package installed from a URL or a path is written as
        # ``name @ location``; its location stands for its version.
        if not separator:
            name, _, version = requirement.partition(" @ ")
        versions[name.strip().lower()] = version.strip()
    return versions


def package_version_differences(
    base_freeze: str, working_tree_freeze: str
) -> list[str]:
    """List each package other than core whose version differs, by name.

    Each is written as ``name: <base version> -> <working tree version>``,
    with ``(none)`` for a side that does not have the package.
    """
    base_versions = _versions_by_package(base_freeze)
    working_tree_versions = _versions_by_package(working_tree_freeze)
    differences = []
    for name in sorted(set(base_versions) | set(working_tree_versions)):
        base_version = base_versions.get(name, "(none)")
        working_tree_version = working_tree_versions.get(name, "(none)")
        if base_version != working_tree_version:
            differences.append(f"{name}: {base_version} -> {working_tree_version}")
    return differences


def install_base(
    install: Callable[[Path, Path, Path | None], Path],
    source: Path,
    environment: Path,
    constraints: Path,
) -> tuple[Path, bool]:
    """Install the base with the working tree's package versions if it accepts them.

    An older base can require versions of other packages that the working
    tree's versions fall outside, such as an older pytest or numpy. That base
    is installed with the versions its own requirements resolve to instead.
    Returns the environment's Python and whether the pins were used.
    """
    try:
        return install(source, environment, constraints), True
    except CommandError as error:
        print(
            "The base does not accept this working tree's versions of other "
            "packages, so it is installed with its own:\n"
            f"{error}",
            file=sys.stderr,
        )
    shutil.rmtree(environment, ignore_errors=True)
    return install(source, environment, None), False


def _install(source: Path, environment: Path, constraints: Path | None = None) -> Path:
    _run_command(
        ["uv", "venv", "--quiet", "--python", sys.executable, str(environment)]
    )
    python = _environment_python(environment)
    command = ["uv", "pip", "install", "--quiet", "--python", str(python), str(source)]
    if constraints is not None:
        command += ["--constraint", str(constraints)]
    _run_command(command)
    return python


def _write_with(
    python: Path, script: Path, output: Path, working_directory: Path
) -> None:
    # -I keeps the script's folder off the import path, so that the
    # environment's own installed core is the one imported.
    _run_command(
        [str(python), "-I", str(script), "write", str(output)],
        cwd=working_directory,
    )


def prepare_output_directory(output_directory: Path) -> None:
    """Make the output folder, so that a bad path fails before anything is installed."""
    try:
        output_directory.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise CommandError(
            f"Could not make the output folder {output_directory}: {error}"
        ) from error


def working_tree_label(repository: Path) -> str:
    """The checkout's commit, and whether files differ from it."""
    head = _git(repository, "rev-parse", "HEAD")
    if _git(repository, "status", "--porcelain"):
        return f"{head} with uncommitted changes"
    return head


def run(base: str | None, output_directory: Path | None) -> int:
    """Install the base and this working tree, calculate in each, compare."""
    if shutil.which("uv") is None:
        raise CommandError(
            "This command installs core with uv; install it first "
            "(https://docs.astral.sh/uv/)."
        )
    reference = base or default_base()
    if output_directory is not None:
        prepare_output_directory(output_directory)
    with tempfile.TemporaryDirectory(prefix="template-values-") as temporary:
        workspace = Path(temporary)
        base_commit = export_commit(
            _repository_root(), reference, workspace / "base-source"
        )
        # Read before the copy, so that the label describes the files copied.
        working_tree_commit = working_tree_label(_repository_root())
        working_tree_source = workspace / "working-tree-source"
        export_working_tree(_repository_root(), working_tree_source)
        # Both sides run the copied script, so that an edit made to the
        # checkout during the run reaches neither.
        script = working_tree_source / "scripts" / "template_values.py"

        print("Installing this working tree...", file=sys.stderr)
        working_python = _install(working_tree_source, workspace / "working-tree-env")
        working_tree_freeze = _run_command(
            ["uv", "pip", "freeze", "--python", str(working_python)]
        )
        # The base gets the working tree's versions of every other package if
        # it accepts them, so that only core differs between the two sides.
        constraints = workspace / "constraints.txt"
        constraints.write_text(constraints_from_freeze(working_tree_freeze))
        print(
            f"Installing the base, {reference} ({base_commit[:12]})...", file=sys.stderr
        )
        base_python, _ = install_base(
            _install, workspace / "base-source", workspace / "base-env", constraints
        )
        base_freeze = _run_command(
            ["uv", "pip", "freeze", "--python", str(base_python)]
        )

        before_path = workspace / "base.json"
        after_path = workspace / "working-tree.json"
        print("Calculating with the base...", file=sys.stderr)
        _write_with(base_python, script, before_path, workspace)
        print("Calculating with this working tree...", file=sys.stderr)
        _write_with(working_python, script, after_path, workspace)

        before = read_document(before_path)
        after = read_document(after_path)
        before["versions"]["git_commit"] = base_commit
        after["versions"]["git_commit"] = working_tree_commit
        differences = compare_documents(before, after)
        report = format_report(
            before,
            after,
            differences,
            package_version_differences(base_freeze, working_tree_freeze),
        )
        print(report)

        if output_directory is not None:
            write_document(before, output_directory / "base.json")
            write_document(after, output_directory / "working-tree.json")
            (output_directory / "report.txt").write_text(report + "\n")
            print(f"Saved both value files and the report in {output_directory}.")
    return 1 if differences else 0


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the country template's calculated values between two "
            "versions of policyengine-core."
        )
    )
    subcommands = parser.add_subparsers(dest="subcommand", required=True)

    write_parser = subcommands.add_parser(
        "write", help="Calculate with the core installed here and write the values."
    )
    write_parser.add_argument("output", type=Path)

    compare_parser = subcommands.add_parser(
        "compare", help="List every value that differs between two value files."
    )
    compare_parser.add_argument("before", type=Path)
    compare_parser.add_argument("after", type=Path)

    run_parser = subcommands.add_parser(
        "run",
        help="Compare a base version with this working tree, each in its own environment.",
    )
    run_parser.add_argument(
        "--base",
        help="Git commit, branch or tag to compare with (default: where this branch left origin/master).",
    )
    run_parser.add_argument(
        "--output-dir",
        type=Path,
        help="Folder to save both value files and the report in.",
    )

    options = parser.parse_args(arguments)
    try:
        return _run_subcommand(options)
    except CommandError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as error:
        # git or uv failed in a step that does not raise CommandError itself.
        stderr = error.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="backslashreplace")
        print(
            f"Error: `{' '.join(map(str, error.cmd))}` failed: {stderr}",
            file=sys.stderr,
        )
        return 2
    except OSError as error:
        # A file or folder the command could not read or write, or a missing
        # git executable.
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except ImportError as error:
        # ``write`` run where core, or a package it needs, is not installed.
        print(f"Error: could not import a package: {error}", file=sys.stderr)
        return 2
    except (tarfile.TarError, UnicodeError) as error:
        # A base commit's archive that cannot be unpacked, or a file name
        # that is not UTF-8.
        print(f"Error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


def _run_subcommand(options: argparse.Namespace) -> int:
    if options.subcommand == "write":
        write_document(calculate_template_values(), options.output)
        return 0
    if options.subcommand == "compare":
        before = read_document(options.before)
        after = read_document(options.after)
        differences = compare_documents(before, after)
        print(format_report(before, after, differences))
        return 1 if differences else 0
    return run(options.base, options.output_dir)


if __name__ == "__main__":
    sys.exit(main())
