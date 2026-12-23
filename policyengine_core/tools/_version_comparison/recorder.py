"""Record one side of a ``policyengine-core compare-versions`` run.

The command runs this file with each side's own Python::

    python -I recorder.py --plan PLAN.json --output DIRECTORY --jobs ID [ID ...]

so it imports that side's ``policyengine_core`` and country package, never the
core that runs the command. It has to work under every core release from
3.34.9, which predate this tool. So at module level it imports only the
standard library and numpy, and it reads only what those releases already
have: each holder's in-memory arrays, each simulation's branches, the
parameter tree and the attributes of each variable.

Each job writes one gzip-compressed JSON file, ``<job id>.json.gz``, and each
process writes ``meta.json`` with the versions it imported. Arrays are
described by :func:`describe_array`; the comparison reads those descriptions,
so the equality rule lives in that function and in
``compare.array_difference``. :func:`_recorder_simulations._same_array`
applies the same rule within one process, to leave out arrays a branch or
clone repeats.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
import time
import types
from pathlib import Path
from typing import TYPE_CHECKING

#: The package the parts load into when this file has no package of its own:
#: when it runs as a program (``__package__`` is ``None``) or is loaded by its
#: path (``__package__`` is ``""``).
_PARTS_PACKAGE = "_policyengine_core_recorder_parts"


def _part(name: str) -> types.ModuleType:
    """Import the part ``name``, a module in this file's folder.

    Imported as a module of core, this file loads its parts from the same
    package. Run as a program with ``python -I``, which puts no folder on
    ``sys.path``, under a side's core, which may have no parts or other
    versions of them, it loads them from its own folder as modules of a
    stand-in package.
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
    from collections.abc import Iterable, Sequence

    from policyengine_core.tools._version_comparison import (
        _recorder_population as _population,
    )
    from policyengine_core.tools._version_comparison import (
        _recorder_simulations as _simulations,
    )
    from policyengine_core.tools._version_comparison import (
        _recorder_systems as _systems,
    )
    from policyengine_core.tools._version_comparison import (
        _recorder_test_cases as _test_cases,
    )
    from policyengine_core.tools._version_comparison import _recorder_values as _values
    from policyengine_core.tools._version_comparison._recorder_population import (
        _household_order_key,
        _run_population,
        describe_export,
        household_id_column,
        select_households,
        weighted_total,
    )
    from policyengine_core.tools._version_comparison._recorder_simulations import (
        _parameter_at_path,
        _run_households,
        record_simulation_arrays,
        reform_changes,
        situation_for_year,
        situation_for_years,
    )
    from policyengine_core.tools._version_comparison._recorder_systems import (
        _boolean_leaves,
        _run_systems,
        record_parameters,
        record_systems,
        record_variables,
    )
    from policyengine_core.tools._version_comparison._recorder_test_cases import (
        _entity_keys,
        _tests_root,
        find_test_cases,
        run_test_cases,
    )
    from policyengine_core.tools._version_comparison._recorder_values import (
        CURRENT_LAW,
        RECORD_FORMAT,
        canonical,
        canonical_text,
        describe_array,
        write_record,
    )
else:
    _values = _part("_recorder_values")
    _simulations = _part("_recorder_simulations")
    _systems = _part("_recorder_systems")
    _population = _part("_recorder_population")
    _test_cases = _part("_recorder_test_cases")

    CURRENT_LAW = _values.CURRENT_LAW
    RECORD_FORMAT = _values.RECORD_FORMAT
    canonical = _values.canonical
    canonical_text = _values.canonical_text
    describe_array = _values.describe_array
    write_record = _values.write_record
    _parameter_at_path = vars(_simulations)["_parameter_at_path"]
    _run_households = vars(_simulations)["_run_households"]
    record_simulation_arrays = _simulations.record_simulation_arrays
    reform_changes = _simulations.reform_changes
    situation_for_year = _simulations.situation_for_year
    situation_for_years = _simulations.situation_for_years
    _boolean_leaves = vars(_systems)["_boolean_leaves"]
    _run_systems = vars(_systems)["_run_systems"]
    record_parameters = _systems.record_parameters
    record_systems = _systems.record_systems
    record_variables = _systems.record_variables
    _household_order_key = vars(_population)["_household_order_key"]
    _run_population = vars(_population)["_run_population"]
    describe_export = _population.describe_export
    household_id_column = _population.household_id_column
    select_households = _population.select_households
    weighted_total = _population.weighted_total
    _entity_keys = vars(_test_cases)["_entity_keys"]
    _tests_root = vars(_test_cases)["_tests_root"]
    find_test_cases = _test_cases.find_test_cases
    run_test_cases = _test_cases.run_test_cases

__all__ = [
    "CURRENT_LAW",
    "RECORD_FORMAT",
    "_boolean_leaves",
    "_entity_keys",
    "_household_order_key",
    "_parameter_at_path",
    "_run_households",
    "_run_population",
    "_run_systems",
    "_tests_root",
    "canonical",
    "canonical_text",
    "describe_array",
    "describe_export",
    "find_test_cases",
    "household_id_column",
    "record_parameters",
    "record_simulation_arrays",
    "record_systems",
    "record_variables",
    "reform_changes",
    "run_test_cases",
    "select_households",
    "situation_for_year",
    "situation_for_years",
    "weighted_total",
    "write_record",
]


# Running jobs


def _versions(country_package: str) -> dict:
    from importlib import metadata

    def version(*names: str) -> str | None:
        for name in names:
            try:
                return metadata.version(name)
            except metadata.PackageNotFoundError:
                continue
        return None

    top_level = country_package.split(".", maxsplit=1)[0]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "policyengine-core": version("policyengine-core"),
        country_package: version(top_level, top_level.replace("_", "-")),
        "numpy": version("numpy"),
        "pandas": version("pandas"),
    }


def run_jobs(
    plan: dict, job_ids: Iterable[str], output_dir: str | Path, worker: int = 0
) -> None:
    """Run the plan's jobs named in ``job_ids``, writing one record each.

    Also write ``meta-<worker>.json``, with the versions imported and each
    job's time.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    package = importlib.import_module(plan["country_package"])
    jobs = {job["id"]: job for job in plan["jobs"]}
    meta = {
        "format": RECORD_FORMAT,
        "versions": _versions(plan["country_package"]),
        "seconds": {},
    }
    for job_id in job_ids:
        job = jobs[job_id]
        started = time.perf_counter()
        if job["kind"] == "systems":
            data = _run_systems(plan, package)
        elif job["kind"] == "households":
            data = _run_households(
                plan, package, job.get("reform"), job.get("households")
            )
        elif job["kind"] == "population":
            data = _run_population(plan, package, job.get("reform"))
        elif job["kind"] == "list_tests":
            tests_root = _tests_root(package)
            data = {
                "kind": "list_tests",
                "tests_root": str(tests_root) if tests_root.is_dir() else None,
                "cases": (
                    find_test_cases(tests_root, job["variables"], _entity_keys(package))
                    if tests_root.is_dir()
                    else []
                ),
            }
        elif job["kind"] == "test_cases":
            data = {
                "kind": "test_cases",
                "results": run_test_cases(
                    package, job.get("tests_root") or _tests_root(package), job["cases"]
                ),
            }
        else:
            msg = f"unknown job kind {job['kind']!r}"
            raise ValueError(msg)
        write_record(output_dir, job_id, data)
        meta["seconds"][job_id] = round(time.perf_counter() - started, 1)
    (output_dir / f"meta-{worker}.json").write_text(json.dumps(meta, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Record one side of a version comparison."
    )
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--jobs", nargs="+", required=True)
    arguments = parser.parse_args(argv)
    plan = json.loads(Path(arguments.plan).read_text())
    run_jobs(plan, arguments.jobs, arguments.output, arguments.worker)
    return 0


if __name__ == "__main__":
    sys.exit(main())
