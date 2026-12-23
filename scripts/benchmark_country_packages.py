r"""Measure a country package's time and memory under two versions side by side.

A change to core or to a country package shows what it costs with this
command. It runs one country package in two Python environments, a
*baseline* and a *candidate*, and measures five stages on each:

``import``
    ``import <package>``. policyengine-us and policyengine-uk build their
    tax-benefit system when imported, so this includes one system build.
``system_build``
    Building another ``CountryTaxBenefitSystem()`` after the import.
``reform``
    Building ``Simulation(situation=..., reform=...)`` for one household with
    a parameter reform, after the import: the country package derives or
    builds the reformed system here.
``household``
    Building ``Simulation(situation=...)`` for one household, then
    calculating one variable (``household_net_income`` by default).
``population``
    Building ``Microsimulation(dataset=...)`` from a sample of households of
    the country package's dataset, then calculating the same variable.

Run it from the repository root:

    make benchmark-country-packages ARGS="--country-package policyengine_us \
        --baseline-python ../before/.venv/bin/python \
        --candidate-python ../after/.venv/bin/python"

or with ``python scripts/benchmark_country_packages.py run ...``. Each side is
an existing environment (``--baseline-python``) or the requirement specifiers
to install into a new one with ``uv`` (``--baseline-install``).

Every measurement runs in a new process, so caches, memory and imports from
an earlier one cannot carry over. In each repeat (``--repeats``, 5 by
default) every stage runs on both sides back to back, and the side that goes
first alternates between repeats. Python's garbage collector runs before each
timed part, so where its full collections fall varies less between runs.
After the timed runs, one more run per stage and side records core's own
measurements, which cost time and so stay out of the timings: the time of
each step of building a system and deriving a reform
(``policyengine_core.record_step_timings``), cache hits and misses and the
time of each formula (``Simulation.count_calculations``), and the memory the
simulation keeps (``Simulation.get_memory_usage``). An environment whose core
lacks one of them records it as unavailable.

The population sample is chosen in each environment, in a process that is
not timed: ``--population-size`` households (1,000 by default) of the
country package's dataset (``--dataset``, or its default), chosen by a hash
of ``--population-seed`` and each household ID, so both sides choose the
same households from the same data whatever the row order.

The command writes ``report.md`` and ``report.json`` (every measurement, the
versions on each side and the machine) into ``--output``
(``benchmark-results`` by default), which it marks as its own; it refuses a
folder without its mark that is not empty. It exits with 0 when every
measurement completed, 2 when its arguments cannot be used, 3 when a side
could not be set up or a measurement failed (the report lists each failure),
and 4 when the command itself failed.

This file is not part of the published package. Each side runs this working
tree's copy of the file in its own environment (``measure``, ``sample`` and
``describe``), so the code that runs there uses only what older versions of
core also have, and core's newer measurements only where they exist.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import traceback
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any

#: The package the parts load into when this file has no package of its own:
#: when it runs as a program (``__package__`` is ``None``) or is loaded by its
#: path (``__package__`` is ``""``).
_PARTS_PACKAGE = "_policyengine_core_benchmark_parts"


def _part(name: str) -> types.ModuleType:
    """Import the part ``name``, a module in this file's folder.

    This file has no package: it runs as a program, in each side's
    environment with ``python -I``, which puts no folder on ``sys.path``,
    and core's tests load it by its path. So it loads its parts from its
    own folder as modules of a stand-in package.
    """
    package = __package__
    if not package:
        package = _PARTS_PACKAGE
        if package not in sys.modules:
            stand_in = types.ModuleType(package)
            stand_in.__path__ = [str(Path(__file__).resolve().parent)]
            sys.modules[package] = stand_in
    return importlib.import_module(f".{name}", package)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from scripts import _benchmark_measurement as _measurement
    from scripts import _benchmark_report as _report
    from scripts._benchmark_measurement import (
        PACKAGE_DEFAULTS,
        SIDES,
        STAGE_RUNNERS,
        STAGES,
        TEMPLATE_PACKAGE,
        PlanError,
        _calculate,
        _describe_error,
        _peak_resident_bytes,
        _PlanOptions,
        _timed_part,
        build_plan,
        describe_environment,
        measure_stage,
        measurement_order,
        select_households,
        write_population_sample,
    )
    from scripts._benchmark_report import (
        _seconds,
        render_report,
        summarise,
    )
else:
    _measurement = _part("_benchmark_measurement")
    _report = _part("_benchmark_report")

    PACKAGE_DEFAULTS = _measurement.PACKAGE_DEFAULTS
    SIDES = _measurement.SIDES
    STAGES = _measurement.STAGES
    STAGE_RUNNERS = _measurement.STAGE_RUNNERS
    TEMPLATE_PACKAGE = _measurement.TEMPLATE_PACKAGE
    PlanError = _measurement.PlanError
    _calculate = vars(_measurement)["_calculate"]
    _describe_error = vars(_measurement)["_describe_error"]
    _peak_resident_bytes = vars(_measurement)["_peak_resident_bytes"]
    _PlanOptions = vars(_measurement)["_PlanOptions"]
    _timed_part = vars(_measurement)["_timed_part"]
    build_plan = _measurement.build_plan
    describe_environment = _measurement.describe_environment
    measure_stage = _measurement.measure_stage
    measurement_order = _measurement.measurement_order
    select_households = _measurement.select_households
    write_population_sample = _measurement.write_population_sample
    _seconds = vars(_report)["_seconds"]
    render_report = _report.render_report
    summarise = _report.summarise

__all__ = [
    "PACKAGE_DEFAULTS",
    "SIDES",
    "STAGES",
    "STAGE_RUNNERS",
    "TEMPLATE_PACKAGE",
    "PlanError",
    "_calculate",
    "_describe_error",
    "_peak_resident_bytes",
    "_seconds",
    "_timed_part",
    "build_plan",
    "describe_environment",
    "measure_stage",
    "measurement_order",
    "render_report",
    "select_households",
    "summarise",
    "write_population_sample",
]

DEFAULT_OUTPUT = "benchmark-results"
OUTPUT_MARK = ".benchmark-country-packages"
# What ``run`` writes into its output folder, and so removes from an earlier
# run's folder before it starts.
OUTPUT_NAMES = ["plan.json", "report.json", "report.md", *SIDES]


class SideError(Exception):
    """One side could not be set up."""


# Running both sides


def _machine_description() -> dict:
    cpu = platform.processor() or None
    try:
        if sys.platform == "darwin":
            cpu = (
                subprocess.run(
                    ["sysctl", "-n", "machdep.cpu.brand_string"],
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout.strip()
                or cpu
            )
        elif Path("/proc/cpuinfo").exists():
            for text in Path("/proc/cpuinfo").read_text().splitlines():
                if text.startswith("model name"):
                    cpu = text.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        import psutil  # noqa: PLC0415  # a side may not have psutil

        memory_bytes = int(psutil.virtual_memory().total)
    except Exception:  # noqa: BLE001  # memory that can't be read is reported as unknown
        memory_bytes = None
    return {
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "memory_bytes": memory_bytes,
        "platform": platform.platform(),
        "load_average_start": _load_average(),
    }


def _load_average() -> list[float] | None:
    try:
        return [round(value, 2) for value in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def _prepare_output(output: Path) -> None:
    """Make the output folder, or clear an earlier run's files from it.

    Clears them only from a folder this command made. Refuses a non-empty
    folder it did not make, and a path that isn't a folder, with ``PlanError``.
    Then writes the file that marks the folder as this command's.
    """
    if output.exists():
        if not output.is_dir():
            msg = f"{output} is not a folder"
            raise PlanError(msg)
        if any(output.iterdir()) and not (output / OUTPUT_MARK).exists():
            msg = (
                f"{output} is not empty and was not made by this command; "
                "pass another --output"
            )
            raise PlanError(msg)
        for name in OUTPUT_NAMES:
            path = output / name
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
    output.mkdir(parents=True, exist_ok=True)
    (output / OUTPUT_MARK).write_text(
        "Made by scripts/benchmark_country_packages.py; a later run clears it.\n",
        encoding="utf-8",
    )


def _tail(text: str, lines: int = 20) -> str:
    return "\n".join((text or "").strip().splitlines()[-lines:])


def _run_in_side(
    python: str, arguments: list, workdir: Path
) -> subprocess.CompletedProcess[str]:
    """Run one subcommand of this file with a side's Python.

    ``-I`` keeps ``PYTHONPATH``, user site-packages and this file's folder out
    of it, so the side imports only its own environment's packages. Its input
    is empty, so nothing in it can wait for an answer at a prompt nobody sees
    (core asks for a Hugging Face token only when its input is interactive).
    """
    return subprocess.run(
        [python, "-I", str(Path(__file__).resolve()), *arguments],
        capture_output=True,
        text=True,
        cwd=workdir,
        stdin=subprocess.DEVNULL,
        check=False,
    )


def _read_record(
    path: Path, completed: subprocess.CompletedProcess[str], description: dict
) -> dict:
    """Return the record a subcommand wrote, or one describing why it wrote none."""
    if completed.returncode == 0 and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        **description,
        "error": {
            "type": "ProcessFailed",
            "message": f"exit code {completed.returncode}: "
            + (_tail(completed.stderr or completed.stdout, 5) or "no output"),
        },
    }


def _resolve_side_python(
    side: str,
    python: str | None,
    install: list[str] | None,
    output: Path,
    python_version: str,
) -> str:
    try:
        from policyengine_core.tools._version_comparison.environments import (  # noqa: PLC0415  # would load core before the timed import
            SideEnvironment,
            resolve_python,
        )
        from policyengine_core.tools._version_comparison.environments import (  # noqa: PLC0415  # would load core before the timed import
            SideError as EnvironmentError_,
        )
    except ImportError as error:
        msg = (
            f"{side}: building environments needs a core with "
            "policyengine_core.tools._version_comparison; run this command "
            "from this repository's environment"
        )
        raise SideError(msg) from error
    try:
        return resolve_python(
            SideEnvironment(side, python, install), output, python_version
        )
    except EnvironmentError_ as error:
        raise SideError(str(error)) from error


def _with_text_dates(value: Any) -> Any:  # noqa: ANN401  # YAML or JSON of any shape
    """Return the value with every date YAML read written as ISO text.

    A date YAML read is an unquoted ``2026-01-01``. ISO text is how
    ``Simulation`` reads a period, and JSON cannot hold a date. The dates in
    dict keys and values and in lists are converted at every depth.
    """
    if isinstance(value, dict):
        return {
            _with_text_dates(key): _with_text_dates(item) for key, item in value.items()
        }
    if isinstance(value, list):
        return [_with_text_dates(item) for item in value]
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    return value


def _read_mapping_file(path: str, option: str) -> dict:
    import yaml  # type: ignore[import-untyped]  # noqa: PLC0415  # would load yaml before the timed import

    try:
        file_text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        msg = f"{option} {path}: {error}"
        raise PlanError(msg) from error
    try:
        # JSON first: YAML forbids the tabs JSON allows as indentation.
        contents = json.loads(file_text)
    except ValueError:
        try:
            contents = yaml.safe_load(file_text)
        except yaml.YAMLError as error:
            msg = f"{option} {path}: {error}"
            raise PlanError(msg) from error
    if not isinstance(contents, dict):
        msg = f"{option} {path}: expected a mapping at the top level"
        raise PlanError(msg)
    contents = _with_text_dates(contents)
    try:
        json.dumps(contents)
    except (TypeError, ValueError) as error:
        msg = f"{option} {path}: holds a value that cannot be passed on: {error}"
        raise PlanError(msg) from error
    return contents


def _refuse_an_environment_being_rebuilt(
    arguments: argparse.Namespace, output: Path
) -> None:
    """Refuse a side's ``--*-python`` inside an environment the other side rebuilds.

    The other side's ``--*-install`` makes that environment again, in place, in
    the output folder: both sides would then run the new environment. Raises
    ``PlanError`` naming the interpreter and the environment.
    """
    for installed in SIDES:
        if not getattr(arguments, f"{installed}_install"):
            continue
        environment = os.path.realpath(output / "environments" / installed)
        for side in SIDES:
            python = getattr(arguments, f"{side}_python")
            if not python:
                continue
            # The interpreter's folder is resolved, not the interpreter: an
            # environment's python is a link to another environment's.
            folder = os.path.realpath(Path(os.path.abspath(python)).parent)  # noqa: PTH100  # abspath keeps links, which Path.resolve() follows, and drops '..', which Path.absolute() keeps
            if folder == environment or folder.startswith(environment + os.sep):
                msg = (
                    f"--{side}-python {python} is in {environment}, the "
                    f"environment --{installed}-install makes again; copy it "
                    "elsewhere or pass another --output"
                )
                raise PlanError(msg)


def _plan_from_arguments(arguments: argparse.Namespace, stages: list) -> dict:
    """Return the plan ``run``'s arguments ask for, reading its mapping files."""
    options = _PlanOptions(
        variable=arguments.variable,
        period=arguments.period,
        situation=(
            _read_mapping_file(arguments.situation, "--situation")
            if arguments.situation
            else None
        ),
        reform=(
            _read_mapping_file(arguments.reform, "--reform")
            if arguments.reform
            else None
        ),
        population_size=arguments.population_size,
        population_seed=arguments.population_seed,
    )
    return build_plan(
        arguments.country_package,
        options=options,
        dataset=arguments.dataset,
        stages=stages,
    )


def _side_pythons(arguments: argparse.Namespace, output: Path) -> dict:
    """Return each side's Python interpreter, making its environment if asked."""
    pythons = {}
    for side in SIDES:
        pythons[side] = _resolve_side_python(
            side,
            getattr(arguments, f"{side}_python"),
            getattr(arguments, f"{side}_install"),
            output,
            arguments.python_version
            or f"{sys.version_info.major}.{sys.version_info.minor}",
        )
    return pythons


def _describe_sides(pythons: dict, country_package: str, output: Path) -> dict:
    """Return each side's versions, or raise SideError for a side that has none."""
    descriptions = {}
    for side in SIDES:
        side_folder = output / side
        side_folder.mkdir(parents=True, exist_ok=True)
        record_path = side_folder / "environment.json"
        completed = _run_in_side(
            pythons[side],
            [
                "describe",
                "--country-package",
                country_package,
                "--record",
                str(record_path),
            ],
            side_folder,
        )
        if completed.returncode != 0 or not record_path.is_file():
            msg = (
                f"{side}: {pythons[side]} could not run this script:\n"
                f"{_tail(completed.stderr or completed.stdout)}"
            )
            raise SideError(msg)
        descriptions[side] = json.loads(record_path.read_text(encoding="utf-8"))
        if descriptions[side].get("error"):
            error = descriptions[side]["error"]
            msg = (
                f"{side}: {pythons[side]} cannot import "
                f"{country_package}: {error['type']}: {error['message']}"
            )
            raise SideError(msg)
    return descriptions


def _choose_samples(pythons: dict, plan_path: Path, output: Path) -> dict:
    """Return the record of each side's population sample, chosen in its environment."""
    samples = {}
    for side in SIDES:
        side_folder = output / side
        print(f"Choosing the population sample: {side}", file=sys.stderr)
        completed = _run_in_side(
            pythons[side],
            [
                "sample",
                "--plan",
                str(plan_path),
                "--output",
                str(side_folder / "population.pkl"),
                "--record",
                str(side_folder / "population.json"),
            ],
            side_folder,
        )
        samples[side] = _read_record(
            side_folder / "population.json", completed, {"side": side}
        )
    return samples


def _run_name(entry: dict) -> str:
    return "counted" if entry["counted"] else f"repeat-{entry['repeat']}"


def _measure_entry(
    entry: dict, python: str, plan_path: Path, side_folder: Path, sample: dict | None
) -> dict:
    """Return the record of one measurement, run in its side's environment.

    A population measurement on a side without its sample is not run.
    """
    stage = entry["stage"]
    record_path = side_folder / f"{stage}-{_run_name(entry)}.json"
    description = {
        "stage": stage,
        "side": entry["side"],
        "repeat": entry["repeat"],
        "counted": entry["counted"],
    }
    if stage == "population" and (sample or {}).get("error"):
        return {
            **description,
            "error": {
                "type": "NoSample",
                "message": "this side's population sample could not be made",
            },
        }
    command = [
        "measure",
        "--plan",
        str(plan_path),
        "--stage",
        stage,
        "--record",
        str(record_path),
    ]
    if stage == "population":
        command += ["--sample", str(side_folder / "population.pkl")]
    if entry["counted"]:
        command.append("--counted")
    completed = _run_in_side(python, command, side_folder)
    return {
        **_read_record(record_path, completed, description),
        **description,
    }


def _measure_in_order(
    order: list, pythons: dict, plan_path: Path, output: Path, samples: dict
) -> tuple[list, list]:
    """Run each measurement in ``order``, printing its outcome.

    Returns the records of the timed runs and of the counted runs.
    """
    measurements: list = []
    counted: list = []
    for position, entry in enumerate(order, start=1):
        side, stage = entry["side"], entry["stage"]
        record = _measure_entry(
            entry, pythons[side], plan_path, output / side, samples.get(side)
        )
        (measurements if not entry["counted"] else counted).append(record)
        outcome = (
            f"failed: {record['error']['type']}"
            if record.get("error")
            else _seconds(record.get("wall_seconds"))
        )
        print(
            f"[{position}/{len(order)}] {stage}, {side}, {_run_name(entry)}: {outcome}",
            file=sys.stderr,
        )
    return measurements, counted


def _write_reports(output: Path, report: dict) -> None:
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(render_report(report), encoding="utf-8")
    print(f"Wrote {output / 'report.md'} and {output / 'report.json'}", file=sys.stderr)


def run(arguments: argparse.Namespace) -> int:
    stages = list(dict.fromkeys(arguments.stages or STAGES))
    if arguments.repeats < 1:
        msg = "--repeats must be at least 1"
        raise PlanError(msg)
    plan = _plan_from_arguments(arguments, stages)
    output = Path(arguments.output).resolve()
    _refuse_an_environment_being_rebuilt(arguments, output)
    _prepare_output(output)
    plan_path = output / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    machine = _machine_description()
    pythons = _side_pythons(arguments, output)
    descriptions = _describe_sides(pythons, plan["country_package"], output)
    samples = {}
    if "population" in stages:
        samples = _choose_samples(pythons, plan_path, output)
    measurements, counted = _measure_in_order(
        measurement_order(stages, arguments.repeats),
        pythons,
        plan_path,
        output,
        samples,
    )
    machine["load_average_end"] = _load_average()
    report = {
        "country_package": plan["country_package"],
        "stages": stages,
        "repeats": arguments.repeats,
        "plan": plan,
        "machine": machine,
        "sides": {
            side: {**descriptions[side], "python_path": pythons[side]} for side in SIDES
        },
        "samples": samples,
        "summary": summarise(measurements),
        "measurements": measurements,
        "counted": counted,
    }
    _write_reports(output, report)
    failed = any(record.get("error") for record in [*measurements, *counted]) or any(
        sample.get("error") for sample in samples.values()
    )
    return 3 if failed else 0


# The command line


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure a country package's time and memory under two "
        "versions side by side."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="measure both sides and report")
    run_parser.add_argument("--country-package", required=True)
    for side in SIDES:
        group = run_parser.add_mutually_exclusive_group(required=True)
        group.add_argument(
            f"--{side}-python", help=f"the {side} environment's Python interpreter"
        )
        group.add_argument(
            f"--{side}-install",
            nargs="+",
            help=f"requirement specifiers to install into a new {side} environment",
        )
    run_parser.add_argument(
        "--python-version",
        help="the Python version of environments made with --*-install "
        "(default: the one running this command)",
    )
    run_parser.add_argument("--stages", nargs="+", choices=STAGES)
    run_parser.add_argument("--repeats", type=int, default=5)
    run_parser.add_argument("--variable")
    run_parser.add_argument("--period")
    run_parser.add_argument(
        "--situation", help="a YAML or JSON household, as Simulation(situation=...)"
    )
    run_parser.add_argument(
        "--reform",
        help="a YAML or JSON mapping of parameter paths to values, as "
        "Simulation(reform=...)",
    )
    run_parser.add_argument(
        "--dataset", help="the dataset to sample, as Microsimulation(dataset=...)"
    )
    run_parser.add_argument("--population-size", type=int, default=1_000)
    run_parser.add_argument("--population-seed", default="0")
    run_parser.add_argument("--output", default=DEFAULT_OUTPUT)

    measure_parser = commands.add_parser(
        "measure", help="measure one stage in this process"
    )
    measure_parser.add_argument("--plan", required=True)
    measure_parser.add_argument("--stage", required=True, choices=STAGES)
    measure_parser.add_argument("--sample")
    measure_parser.add_argument("--counted", action="store_true")
    measure_parser.add_argument("--record", required=True)

    sample_parser = commands.add_parser(
        "sample", help="choose and write this environment's population sample"
    )
    sample_parser.add_argument("--plan", required=True)
    sample_parser.add_argument("--output", required=True)
    sample_parser.add_argument("--record", required=True)

    describe_parser = commands.add_parser(
        "describe", help="write this environment's versions"
    )
    describe_parser.add_argument("--country-package", required=True)
    describe_parser.add_argument("--record", required=True)
    return parser


def _write_record(record: dict, path: str) -> None:
    Path(path).write_text(json.dumps(record, indent=2), encoding="utf-8")


def _measure_command(arguments: argparse.Namespace) -> int:
    plan = json.loads(Path(arguments.plan).read_text(encoding="utf-8"))
    record = measure_stage(
        plan, arguments.stage, arguments.sample, counted=arguments.counted
    )
    _write_record(record, arguments.record)
    return 0


def _sample_command(arguments: argparse.Namespace) -> int:
    plan = json.loads(Path(arguments.plan).read_text(encoding="utf-8"))
    try:
        record = write_population_sample(plan, arguments.output)
    except Exception as error:  # noqa: BLE001  # records any error as the run's result
        record = {"error": _describe_error(error)}
    _write_record(record, arguments.record)
    return 0


def _describe_command(arguments: argparse.Namespace) -> int:
    try:
        record = describe_environment(arguments.country_package)
    except Exception as error:  # noqa: BLE001  # records any error as the run's result
        record = {"error": _describe_error(error)}
    _write_record(record, arguments.record)
    return 0


def _run_subcommand(arguments: argparse.Namespace) -> int:
    """Run the subcommand the arguments name; 4 for one this file has no code for."""
    if arguments.command == "run":
        return run(arguments)
    if arguments.command == "measure":
        return _measure_command(arguments)
    if arguments.command == "sample":
        return _sample_command(arguments)
    if arguments.command == "describe":
        return _describe_command(arguments)
    return 4


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        return _run_subcommand(arguments)
    except PlanError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except SideError as error:
        print(f"error: {error}", file=sys.stderr)
        return 3
    except Exception:  # noqa: BLE001  # prints the traceback of any fault and exits with code 4
        traceback.print_exc()
        return 4


if __name__ == "__main__":
    sys.exit(main())
