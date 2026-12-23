"""The ``policyengine-core compare-versions`` command.

It compares a country package under two environments, such as two versions
of core or of the country package.

Each side records its results in its own Python process
(``recorder.py``), since two versions of a package cannot be imported in
one process. This process then compares the records and writes the report.

The comparison runs in stages, each a plan file of jobs that both sides
run:

1. ``record``: the parameter tree and variable definitions (part
   ``systems``), the fixed households (``households``) and the population
   sample (``population``), under current law and each ``--reform``.
2. ``list-tests`` (baseline only, part ``tests``): the baseline's YAML test
   cases whose outputs check a variable whose values differ in stage 1.
3. ``test-cases`` (part ``tests``): those cases, read from the baseline's
   test files, calculated on both sides.

Exit codes: 0 no counted difference, 1 at least one, 2 a usage error, 3 a
side could not be set up or failed, 4 the command itself failed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core.tools._version_comparison import (
    compare,
    environments,
    households,
    recorder,
    reforms,
)
from policyengine_core.tools._version_comparison.report import write_report

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Collection, Iterable, Mapping

PARTS = ("systems", "households", "population", "tests")
SIDES = ("baseline", "candidate")
DEFAULT_YEARS = [2025, 2026, 2030, 2035]
RECORDER_SCRIPT = Path(recorder.__file__).resolve()
TEST_CASES_PER_JOB = 50
# Marks an output folder as this command's, so a later run may clear it.
OUTPUT_MARKER = ".compare-versions"
# What the command writes into its output folder, besides plan-*.json files.
_OUTPUT_NAMES = ("baseline", "candidate", "environments", "report.json", "report.md")


class UsageError(ValueError):
    """The command was given arguments it cannot run with."""


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "-c",
        "--country-package",
        required=True,
        help="the country package's module, such as policyengine_us",
    )
    for side in SIDES:
        environment = parser.add_mutually_exclusive_group(required=True)
        environment.add_argument(
            f"--{side}-python",
            metavar="PYTHON",
            help=f"the Python interpreter of an existing {side} environment",
        )
        environment.add_argument(
            f"--{side}-install",
            nargs="+",
            metavar="SPEC",
            help=(
                f"requirement specifiers to install into a new {side} "
                "environment built with uv, such as policyengine-core==3.43.0 "
                "policyengine-us==1.500.0"
            ),
        )
    parser.add_argument(
        "--python-version",
        default=environments.default_python_version(),
        help="the Python version of environments built with --*-install "
        "(default: this interpreter's version)",
    )
    parser.add_argument(
        "--parts",
        nargs="+",
        choices=PARTS,
        default=list(PARTS),
        help="the parts to compare (default: all). tests needs households or "
        "population, whose differences pick the test cases",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=list(DEFAULT_YEARS),
        help="the years to calculate (default: 2025 2026 2030 2035)",
    )
    parser.add_argument(
        "--households",
        metavar="FILE",
        help="the households file (default: the one core ships for the country "
        "package)",
    )
    parser.add_argument(
        "--variables",
        nargs="+",
        default=[],
        metavar="VARIABLE",
        help="more variables to calculate for each household and over the population",
    )
    parser.add_argument(
        "--reform",
        action="append",
        default=None,
        metavar="FILE",
        help="a reform file (YAML or JSON); its reforms are compared like "
        "current law. Repeat for more files",
    )
    parser.add_argument(
        "--switch-on",
        action="append",
        default=None,
        metavar="PARAMETER",
        help="a parameter path; each true/false parameter at or under it is "
        "switched on in turn and the reformed parameters and variable "
        "definitions compared. Repeat for more paths",
    )
    parser.add_argument(
        "--dataset",
        metavar="SOURCE",
        help="the dataset the population sample is chosen from, as the country "
        "package's Microsimulation(dataset=...) reads it, such as an hf:// "
        "address or a file path (default: the package's default dataset)",
    )
    parser.add_argument(
        "--population-size",
        type=int,
        default=1000,
        help="households in the population sample (default: 1000)",
    )
    parser.add_argument(
        "--population-seed",
        default="policyengine-core compare-versions",
        help="the text that, with each household's ID, orders households for "
        "the sample",
    )
    parser.add_argument(
        "--max-test-cases",
        type=int,
        default=1000,
        help="the most YAML test cases to run (default: 1000)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes each side runs its jobs in (default: 1)",
    )
    parser.add_argument(
        "--output",
        default="version-comparison",
        help="the folder for records, logs and the report (default: "
        "version-comparison)",
    )
    return parser


def main(parser: argparse.ArgumentParser) -> int:
    return run_comparison(parser.parse_args())


# Running one side


# Rough seconds each kind of job takes, measured on policyengine-uk, used
# only to share jobs between workers.
_ESTIMATED_SECONDS = {
    "population": 200.0,
    "household": 12.0,
    "systems": 30.0,
    "list_tests": 30.0,
    "test_case": 1.0,
}


def _estimated_seconds(job: dict) -> float:
    if job["kind"] == "households":
        return _ESTIMATED_SECONDS["household"] * len(job.get("households") or [1])
    if job["kind"] == "test_cases":
        return _ESTIMATED_SECONDS["test_case"] * len(job["cases"])
    return _ESTIMATED_SECONDS.get(job["kind"], 30.0)


def _job_groups(jobs: list, workers: int) -> list:
    """Share the jobs between at most ``workers`` processes, longest first.

    Each job goes to the process with the least estimated time so far. The
    result lists each process's job IDs, sorted.
    """
    count = max(1, min(workers, len(jobs)))
    groups = [[] for _ in range(count)]
    loads = [0.0] * count
    for job in sorted(jobs, key=_estimated_seconds, reverse=True):
        least_loaded = loads.index(min(loads))
        groups[least_loaded].append(job["id"])
        loads[least_loaded] += _estimated_seconds(job)
    return [sorted(group) for group in groups if group]


def _log_tail(path: Path, lines: int = 20) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


@dataclass(frozen=True)
class SideRun:
    """One side's run of one stage: its interpreter, plan, and folders."""

    side: str
    python: str
    plan_path: Path
    record_directory: Path
    workers: int
    log_directory: Path


def run_side_processes(side_run: SideRun) -> None:
    """Run a stage's jobs for one side in ``workers`` recorder processes."""
    side, python, plan_path = side_run.side, side_run.python, side_run.plan_path
    record_directory, workers = side_run.record_directory, side_run.workers
    plan = json.loads(Path(plan_path).read_text())
    log_directory = Path(side_run.log_directory)
    log_directory.mkdir(parents=True, exist_ok=True)
    running = []
    for worker, group in enumerate(_job_groups(plan["jobs"], workers)):
        log_path = log_directory / f"worker-{worker}.log"
        log = log_path.open("w")
        try:
            process = subprocess.Popen(  # noqa: S603  # runs the recorder script with arguments built here, without a shell
                [
                    python,
                    "-I",
                    str(RECORDER_SCRIPT),
                    "--plan",
                    str(plan_path),
                    "--output",
                    str(record_directory),
                    "--worker",
                    str(worker),
                    "--jobs",
                    *group,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        except OSError as error:
            # Not a program this machine can run, for example.
            log.close()
            for started, started_log, _ in running:
                started.kill()
                started.wait()
                started_log.close()
            msg = f"{side}: {python} could not be run: {error}"
            raise environments.SideError(msg) from error
        running.append((process, log, log_path))
    failures = []
    for process, log, log_path in running:
        code = process.wait()
        log.close()
        if code != 0:
            failures.append(
                f"exited with {code}; see {log_path}:\n{_log_tail(log_path)}"
            )
    if failures:
        raise environments.SideError(f"{side}: " + "\n".join(failures))


# The plan


def _plan_base(
    arguments: argparse.Namespace, household_contents: dict, reform_definitions: dict
) -> dict:
    return {
        "format": recorder.RECORD_FORMAT,
        "country_package": arguments.country_package,
        "years": list(arguments.years),
        "households": household_contents,
        "extra_variables": list(arguments.variables or []),
        "reforms": reform_definitions,
        "switch_on": list(arguments.switch_on or []),
        "population": {
            "dataset": arguments.dataset,
            "size": arguments.population_size,
            "seed": arguments.population_seed,
        },
    }


def _household_groups(names: list, count: int) -> list:
    """Split the households into ``count`` runs of consecutive names."""
    count = max(1, min(count, len(names)))
    size, extra = divmod(len(names), count)
    groups, start = [], 0
    for index in range(count):
        end = start + size + (1 if index < extra else 0)
        groups.append(names[start:end])
        start = end
    return groups


def _record_jobs(
    parts: Collection[str],
    reform_names: Iterable[str],
    household_names: list[str],
    workers: int,
) -> list:
    """Return the record stage's jobs.

    Each reform's households are split into jobs the workers share.
    """
    jobs = []
    if "systems" in parts:
        jobs.append({"id": "systems", "kind": "systems"})
    # Two jobs per worker, so they can be shared around longer jobs.
    groups = _household_groups(household_names, 2 * workers if workers > 1 else 1)
    for number, reform_name in enumerate([None, *reform_names]):
        if "households" in parts:
            if len(groups) == 1:
                jobs.append(
                    {
                        "id": f"households-{number}",
                        "kind": "households",
                        "reform": reform_name,
                    }
                )
            else:
                jobs += [
                    {
                        "id": f"households-{number}-{group_number}",
                        "kind": "households",
                        "reform": reform_name,
                        "households": group,
                    }
                    for group_number, group in enumerate(groups)
                ]
        if "population" in parts:
            jobs.append(
                {
                    "id": f"population-{number}",
                    "kind": "population",
                    "reform": reform_name,
                }
            )
    return jobs


def _read_inputs(arguments: argparse.Namespace) -> tuple:
    """Return the households file's path and contents, and the reforms.

    Raises ``UsageError`` for an invalid option, or for a file that cannot be
    read. With no households file, and none needed, the path is ``None`` and
    the contents are empty.
    """
    parts = set(arguments.parts)
    if "tests" in parts and not parts & {"households", "population"}:
        msg = (
            "--parts tests needs households or population too: it lists the "
            "test cases that check a variable whose values differ there"
        )
        raise UsageError(msg)
    if arguments.population_size < 1:
        msg = "--population-size must be at least 1"
        raise UsageError(msg)
    if arguments.workers < 1:
        msg = "--workers must be at least 1"
        raise UsageError(msg)
    if arguments.max_test_cases < 0:
        msg = "--max-test-cases must be 0 or more"
        raise UsageError(msg)
    try:
        reform_definitions = reforms.read_reform_files(arguments.reform or [])
    except (OSError, ValueError) as error:
        msg = f"--reform: {error}"
        raise UsageError(msg) from error
    path = arguments.households or households.default_households_file(
        arguments.country_package
    )
    needs_households = bool(
        parts & {"households", "population"}
        or reform_definitions
        or arguments.switch_on
    )
    if path is None:
        if needs_households:
            msg = (
                f"core has no households file for {arguments.country_package}; "
                "pass --households"
            )
            raise UsageError(msg)
        return None, {"household_variables": [], "households": []}, reform_definitions
    try:
        household_contents = households.read_households(path)
    except (OSError, ValueError) as error:
        msg = f"--households: {error}"
        raise UsageError(msg) from error
    return Path(path), household_contents, reform_definitions


def _write_plan(output: Path, stage: str, base: dict, jobs: list) -> Path:
    path = output / f"plan-{stage}.json"
    path.write_text(json.dumps({**base, "jobs": jobs}, indent=2))
    return path


# The comparison


def _say(message: str) -> None:
    print(message, flush=True)  # noqa: T201  # compare-versions' output, which users read


@dataclass(frozen=True)
class _StageRunSettings:
    """What every stage of one comparison runs its sides with.

    ``pythons`` maps each side to its interpreter, ``run_side`` runs one
    side's jobs, and ``timings`` collects each side's seconds per stage.
    """

    pythons: Mapping[str, str]
    output: Path
    workers: int
    run_side: Callable[[SideRun], None]
    timings: dict


def _run_stage(
    settings: _StageRunSettings, stage: str, sides: tuple | list, plan_path: Path
) -> None:
    output = settings.output
    for side in sides:
        started = time.perf_counter()
        _say(f"{side}: running stage {stage}")
        settings.run_side(
            SideRun(
                side,
                settings.pythons[side],
                plan_path,
                output / side / stage,
                settings.workers,
                output / side / "logs" / stage,
            )
        )
        seconds = round(time.perf_counter() - started, 1)
        settings.timings.setdefault(side, {})[stage] = seconds
        _say(f"{side}: stage {stage} took {seconds} s")


def _case_order(seed: str, case: dict) -> str:
    return hashlib.sha256(f"{seed}|{case['file']}#{case['index']}".encode()).hexdigest()


def _run_tests_part(
    arguments: argparse.Namespace,
    base: dict,
    comparison: compare.Comparison,
    settings: _StageRunSettings,
) -> dict:
    """List the baseline's YAML test cases that check a variable whose values differ.

    Then run them (at most ``--max-test-cases`` of them) on both sides, add
    their differences to ``comparison``, and return a summary of the cases.
    """
    output = settings.output
    summary = {"variables": [], "tests_root": None, "listed": 0, "run": 0, "cases": []}
    changed = sorted(comparison.changed_variables)
    summary["variables"] = changed
    if not changed:
        comparison.notes.append(
            "tests: no variable's values differ, so no test case was listed"
        )
        return summary
    list_plan = _write_plan(
        output,
        "list-tests",
        base,
        [{"id": "list-tests", "kind": "list_tests", "variables": changed}],
    )
    _run_stage(settings, "list-tests", ["baseline"], list_plan)
    listing = compare.read_record(
        output / "baseline" / "list-tests" / "list-tests.json.gz"
    )
    summary["tests_root"] = listing.get("tests_root")
    cases = listing.get("cases") or []
    summary["listed"] = len(cases)
    if not cases:
        comparison.notes.append(
            "tests: no baseline test case checks a variable whose values differ"
            if listing.get("tests_root")
            else "tests: the baseline country package has no tests folder"
        )
        return summary
    chosen = sorted(
        cases, key=lambda case: _case_order(arguments.population_seed, case)
    )[: arguments.max_test_cases]
    chosen.sort(key=lambda case: (case["file"], case["index"]))
    summary["run"] = len(chosen)
    if len(chosen) < len(cases):
        comparison.notes.append(
            f"tests: {len(cases)} cases were listed and {len(chosen)} run "
            "(--max-test-cases)"
        )
    if not chosen:
        return summary
    jobs = [
        {
            "id": f"test-cases-{number}",
            "kind": "test_cases",
            "tests_root": listing["tests_root"],
            "cases": chosen[start : start + TEST_CASES_PER_JOB],
        }
        for number, start in enumerate(range(0, len(chosen), TEST_CASES_PER_JOB))
    ]
    cases_plan = _write_plan(output, "test-cases", base, jobs)
    _run_stage(settings, "test-cases", SIDES, cases_plan)
    test_comparison = compare.compare_records(
        output / "baseline" / "test-cases", output / "candidate" / "test-cases"
    )
    changed_cases = {
        difference.part.split(": ", 1)[1]
        for difference in test_comparison.differences
        if difference.part.startswith("test case: ")
    }
    summary["cases"] = [
        {
            "id": f"{case['file']}#{case['index']}",
            "name": case.get("name"),
            "changed": f"{case['file']}#{case['index']}" in changed_cases,
        }
        for case in chosen
    ]
    comparison.extend(test_comparison)
    return summary


def _prepare_output(output: Path) -> None:
    """Remove an earlier run's records, plans and reports from ``output``.

    A folder without this command's marker is used only if it holds nothing
    with a name the command writes, so another program's files are never
    deleted. An output path that cannot be used is a UsageError.
    """
    marker = output / OUTPUT_MARKER
    try:
        if output.exists() and not marker.exists():
            theirs = sorted(
                path.name
                for path in output.iterdir()
                if path.name in _OUTPUT_NAMES
                or (path.name.startswith("plan-") and path.suffix == ".json")
            )
            if theirs:
                msg = (
                    f"--output {output} holds {', '.join(theirs)}, which "
                    "compare-versions did not write; choose another folder"
                )
                raise UsageError(msg)
        output.mkdir(parents=True, exist_ok=True)
        marker.write_text("Written by policyengine-core compare-versions.\n")
        for side in SIDES:
            shutil.rmtree(output / side, ignore_errors=True)
        stale = [
            *output.glob("plan-*.json"),
            output / "report.json",
            output / "report.md",
        ]
        for path in stale:
            if path.exists():
                path.unlink()
    except OSError as error:
        msg = f"--output {output} cannot be used: {error}"
        raise UsageError(msg) from error


def run_comparison(
    arguments: argparse.Namespace,
    run_side: Callable[[SideRun], None] | None = None,
) -> int:
    run_side = run_side or run_side_processes
    output = Path(arguments.output)
    try:
        # The folder is cleared first, so a usage error leaves no earlier
        # report behind.
        _prepare_output(output)
        households_path, household_contents, reform_definitions = _read_inputs(
            arguments
        )
    except UsageError as error:
        print(f"compare-versions: {error}", file=sys.stderr)  # noqa: T201  # compare-versions' output, which users read
        return 2
    base = _plan_base(arguments, household_contents, reform_definitions)
    timings: dict = {}
    context = {
        "country_package": arguments.country_package,
        "parts": [part for part in PARTS if part in arguments.parts],
        "years": list(arguments.years),
        "households_file": str(households_path) if households_path else None,
        "households": [
            household["name"] for household in household_contents["households"]
        ],
        "reforms": list(reform_definitions),
        "switch_on": list(arguments.switch_on or []),
        "population": dict(base["population"]),
        "sides": {
            side: {
                "python": getattr(arguments, f"{side}_python"),
                "install": getattr(arguments, f"{side}_install"),
            }
            for side in SIDES
        },
        "timings": timings,
    }
    try:
        pythons = {}
        for side in SIDES:
            started = time.perf_counter()
            pythons[side] = environments.resolve_python(
                environments.SideEnvironment(
                    side,
                    getattr(arguments, f"{side}_python"),
                    getattr(arguments, f"{side}_install"),
                ),
                output,
                arguments.python_version,
            )
            if getattr(arguments, f"{side}_install"):
                timings.setdefault(side, {})["environment"] = round(
                    time.perf_counter() - started, 1
                )
            context["sides"][side]["interpreter"] = pythons[side]
        jobs = _record_jobs(
            arguments.parts,
            list(reform_definitions),
            [household["name"] for household in household_contents["households"]],
            arguments.workers,
        )
        settings = _StageRunSettings(
            pythons, output, arguments.workers, run_side, timings
        )
        comparison = compare.Comparison()
        if jobs:
            record_plan = _write_plan(output, "record", base, jobs)
            _run_stage(settings, "record", SIDES, record_plan)
            comparison = compare.compare_records(
                output / "baseline" / "record", output / "candidate" / "record"
            )
        context["test_cases"] = (
            _run_tests_part(arguments, base, comparison, settings)
            if "tests" in arguments.parts
            else None
        )
        write_report(comparison, context, output)
    except environments.SideError as error:
        print(f"compare-versions: {error}", file=sys.stderr)  # noqa: T201  # compare-versions' output, which users read
        return 3
    except Exception:  # noqa: BLE001  # prints the traceback of any fault and stops with an error code
        traceback.print_exc()
        print(  # noqa: T201  # compare-versions' output, which users read
            "compare-versions: stopped on the error above, a fault in "
            "compare-versions itself rather than a difference between the "
            "versions",
            file=sys.stderr,
        )
        return 4
    counted = len(comparison.counted)
    failed = len(comparison.failed_on_both_sides)
    _say(
        f"{counted} counted difference{'s' if counted != 1 else ''}"
        + (f", {failed} failed on both sides" if failed else "")
        + f"; report in {output / 'report.md'}"
    )
    return 1 if counted else 0
