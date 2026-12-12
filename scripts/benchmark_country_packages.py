"""Measure a country package's time and memory under two versions side by side.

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

    make benchmark-country-packages ARGS="--country-package policyengine_us \\
        --baseline-python ../before/.venv/bin/python \\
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
import contextlib
import copy
import datetime
import gc
import hashlib
import importlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

STAGES = ["import", "system_build", "reform", "household", "population"]
SIDES = ["baseline", "candidate"]
DEFAULT_OUTPUT = "benchmark-results"
OUTPUT_MARK = ".benchmark-country-packages"
# What ``run`` writes into its output folder, and so removes from an earlier
# run's folder before it starts.
OUTPUT_NAMES = ["plan.json", "report.json", "report.md", *SIDES]
TEMPLATE_PACKAGE = "policyengine_core.country_template"
# Linux's account of this process, whose ``VmHWM`` is its peak resident memory.
PROCESS_STATUS = Path("/proc/self/status")


class PlanError(ValueError):
    """The arguments cannot be used."""


class SideError(Exception):
    """One side could not be set up."""


# What each stage runs, for the country packages core knows


def _us_situation(year: str) -> dict:
    # As policyengine-us's scripts/benchmark_household_simulation.py: a
    # couple with one child in Los Angeles County, which also suits versions
    # that need an explicit county for the SPM area.
    return {
        "people": {
            "you": {"age": {year: 40}, "employment_income": {year: 50_000}},
            "spouse": {"age": {year: 38}},
            "child": {"age": {year: 6}},
        },
        "families": {"family": {"members": ["you", "spouse", "child"]}},
        "marital_units": {"marital_unit": {"members": ["you", "spouse"]}},
        "tax_units": {"tax_unit": {"members": ["you", "spouse", "child"]}},
        "spm_units": {"spm_unit": {"members": ["you", "spouse", "child"]}},
        "households": {
            "household": {
                "members": ["you", "spouse", "child"],
                "state_code": {year: "CA"},
                "county_fips": {year: "06037"},
            }
        },
    }


def _uk_situation(year: str) -> dict:
    # A couple with one child, renting privately in London.
    return {
        "people": {
            "adult": {"age": {year: 35}, "employment_income": {year: 30_000}},
            "partner": {"age": {year: 33}, "employment_income": {year: 15_000}},
            "child": {"age": {year: 6}},
        },
        "benunits": {"benunit": {"members": ["adult", "partner", "child"]}},
        "households": {
            "household": {
                "members": ["adult", "partner", "child"],
                "region": {year: "LONDON"},
                "tenure_type": {year: "RENT_PRIVATELY"},
                "rent": {year: 18_000},
                "council_tax": {year: 1_600},
            }
        },
    }


def _template_situation(month: str) -> dict:
    return {
        "persons": {
            "earner": {"salary": {month: 4_000}},
            "partner": {"salary": {month: 2_500}},
        },
        "households": {"household": {"parents": ["earner", "partner"]}},
    }


PACKAGE_DEFAULTS = {
    "policyengine_us": {
        "variable": "household_net_income",
        "period": "2026",
        "situation": _us_situation("2026"),
        "reform": {"gov.irs.credits.ctc.amount.base[0].amount": 3_000},
        "needs_dataset": False,
    },
    "policyengine_uk": {
        "variable": "household_net_income",
        "period": "2026",
        "situation": _uk_situation("2026"),
        "reform": {"gov.hmrc.income_tax.rates.uk[0].rate": 0.21},
        # policyengine-uk has no default dataset.
        "needs_dataset": True,
    },
    TEMPLATE_PACKAGE: {
        "variable": "disposable_income",
        "period": "2022-01",
        "situation": _template_situation("2022-01"),
        "reform": {"taxes.income_tax_rate": 0.2},
        "needs_dataset": False,
    },
}


def _dataset_argument(dataset):
    """The dataset as each side's processes read it. They run in the side's
    own output folder, so a relative path to a local file is made absolute;
    anything else (a ``hf://`` or ``gs://`` address) is passed on as given.
    A symbolic link is not followed: Hugging Face's cache names each file by
    a link to a blob without a suffix, and country packages choose how to
    read a file by its suffix.
    """
    if dataset and Path(dataset).exists():
        return os.path.abspath(dataset)
    return dataset


def build_plan(
    country_package: str,
    variable=None,
    period=None,
    situation=None,
    reform=None,
    dataset=None,
    population_size: int = 1_000,
    population_seed: str = "0",
    stages=None,
) -> dict:
    """What each measurement runs: the package's defaults, overridden by the
    values given. Raises ``PlanError`` naming each value a package without
    defaults still needs.
    """
    defaults = PACKAGE_DEFAULTS.get(country_package, {})
    plan = {
        "country_package": country_package,
        "variable": variable if variable is not None else defaults.get("variable"),
        "period": str(period) if period is not None else defaults.get("period"),
        "situation": situation if situation is not None else defaults.get("situation"),
        "reform": reform if reform is not None else defaults.get("reform"),
        "dataset": _dataset_argument(dataset),
        "population_size": int(population_size),
        "population_seed": str(population_seed),
    }
    missing = [
        option
        for option, key in (
            ("--situation", "situation"),
            ("--reform", "reform"),
            ("--variable", "variable"),
            ("--period", "period"),
        )
        if plan[key] is None
    ]
    if missing:
        raise PlanError(
            f"core has no default household, reform, variable or period for "
            f"{country_package}; pass {', '.join(missing)}"
        )
    if plan["population_size"] < 1:
        raise PlanError("--population-size must be at least 1")
    if (
        "population" in (stages or STAGES)
        and defaults.get("needs_dataset")
        and not dataset
    ):
        raise PlanError(
            f"{country_package} has no default dataset: pass --dataset, or "
            "leave the population stage out with --stages"
        )
    return plan


def measurement_order(stages, repeats: int) -> list:
    """Every measurement ``run`` makes, in order: the timed runs, in which
    each stage runs on both sides back to back and the side that goes first
    alternates between repeats, then one counted run per stage and side.
    """
    order = []
    for repeat in range(1, repeats + 1):
        sides = SIDES if repeat % 2 == 1 else list(reversed(SIDES))
        for stage in stages:
            for side in sides:
                order.append(
                    {"stage": stage, "side": side, "repeat": repeat, "counted": False}
                )
    for stage in stages:
        for side in SIDES:
            order.append(
                {"stage": stage, "side": side, "repeat": None, "counted": True}
            )
    return order


# Measuring one stage, in the process that runs it


def _resident_bytes():
    """The process's resident memory now, or ``None`` if it can't be read."""
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def _peak_resident_bytes():
    """The process's highest resident memory since it started, or ``None``."""
    # Linux keeps getrusage's peak across execve, so a process started from a
    # larger one would report that one's peak; VmHWM starts again at execve.
    try:
        for entry in PROCESS_STATUS.read_text().splitlines():
            if entry.startswith("VmHWM:"):
                return int(entry.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        import resource
    except ImportError:
        # Windows has no ``resource``; psutil reports the peak working set.
        try:
            import psutil

            peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
            return None if peak is None else int(peak)
        except Exception:
            return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Bytes on macOS, kilobytes on Linux.
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


@contextlib.contextmanager
def _timed_part(record: dict, part: str, collect: bool = True):
    """Time the block as one part of the stage. The garbage collector runs
    first, outside the clocks, unless ``collect`` is false because it has
    just run. A part that raises is not recorded.
    """
    if collect:
        gc.collect()
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    yield
    record["parts"][part] = {
        "wall_seconds": time.perf_counter() - wall_start,
        "cpu_seconds": time.process_time() - cpu_start,
    }


@contextlib.contextmanager
def _step_timings(record: dict, counted: bool):
    """Record core's step timings for the block in a counted run, if this
    core has them. The garbage collector runs first, before the recording
    opens, so core's figure for the time outside its steps does not include
    it; the timed part inside needs no collection of its own, and nothing
    runs between the collection and its clocks.
    """
    recorder = None
    if counted:
        import policyengine_core

        recorder = getattr(policyengine_core, "record_step_timings", None)
        if recorder is None:
            record["unavailable"]["step_timings"] = (
                "this core has no policyengine_core.record_step_timings"
            )
    gc.collect()
    if recorder is None:
        yield
        return
    with recorder() as timings:
        yield
    record["step_timings"] = timings.to_dict()


def _result_figures(values) -> dict:
    """The unweighted sum of a numeric result's values that are numbers, and
    how many are not, to show that both sides calculated the same thing (a
    sum over a value that is not a number would hide every other
    difference); ``None`` for both for any other result.
    """
    import numpy as np

    array = np.asarray(values)
    if array.dtype.kind not in "biuf":
        return {"result_sum": None, "result_nan_count": None}
    array = array.astype(np.float64)
    return {
        "result_sum": float(np.nansum(array)),
        "result_nan_count": int(np.isnan(array).sum()),
    }


def _memory_summary(usage: dict) -> dict:
    """The totals of ``get_memory_usage``: the whole, each variable and each
    branch (with its own variables and branches).
    """
    return {
        "total_nb_bytes": usage.get("total_nb_bytes"),
        "by_variable": {
            str(name): entry.get("total_nb_bytes")
            for name, entry in (usage.get("by_variable") or {}).items()
            if isinstance(entry, dict)
        },
        "by_branch": {
            str(name): _memory_summary(branch)
            for name, branch in (usage.get("by_branch") or {}).items()
            if isinstance(branch, dict)
        },
    }


def _calculate(simulation, plan: dict, record: dict, counted: bool) -> None:
    """Calculate the plan's variable as the stage's ``calculate`` part; in a
    counted run, with core's counters on, and read the memory kept after.
    """
    variable, period = plan["variable"], plan["period"]
    counter = getattr(simulation, "count_calculations", None) if counted else None
    if counted and counter is None:
        record["unavailable"]["calculation_counts"] = (
            "this core's Simulation has no count_calculations"
        )
    if counter is not None:
        with counter() as counts, _timed_part(record, "calculate"):
            values = simulation.calculate(variable, period)
        record["calculation_counts"] = counts.to_dict()
    else:
        with _timed_part(record, "calculate"):
            values = simulation.calculate(variable, period)
    record.update(_result_figures(values))
    if counted:
        memory_usage = getattr(simulation, "get_memory_usage", None)
        if memory_usage is None:
            record["unavailable"]["memory_usage"] = (
                "this core's Simulation has no get_memory_usage"
            )
        else:
            record["memory_usage"] = _memory_summary(memory_usage())


# Each stage returns what it built, which ``measure_stage`` holds until it
# has read the memory after the stage.


def _run_import(plan, package, sample, record, counted):
    with _step_timings(record, counted):
        with _timed_part(record, "total", collect=False):
            return importlib.import_module(plan["country_package"])


def _run_system_build(plan, package, sample, record, counted):
    with _step_timings(record, counted):
        with _timed_part(record, "total", collect=False):
            return package.CountryTaxBenefitSystem()


def _run_reform(plan, package, sample, record, counted):
    situation = copy.deepcopy(plan["situation"])
    reform = copy.deepcopy(plan["reform"])
    with _step_timings(record, counted):
        with _timed_part(record, "total", collect=False):
            return package.Simulation(situation=situation, reform=reform)


def _run_household(plan, package, sample, record, counted):
    situation = copy.deepcopy(plan["situation"])
    with _timed_part(record, "construct"):
        simulation = package.Simulation(situation=situation)
    _calculate(simulation, plan, record, counted)
    return simulation


def _run_population(plan, package, sample, record, counted):
    with _timed_part(record, "construct"):
        simulation = package.Microsimulation(dataset=sample)
    _calculate(simulation, plan, record, counted)
    return simulation


STAGE_RUNNERS = {
    "import": _run_import,
    "system_build": _run_system_build,
    "reform": _run_reform,
    "household": _run_household,
    "population": _run_population,
}


def _describe_error(error: BaseException) -> dict:
    return {
        "type": type(error).__name__,
        "message": str(error),
        "traceback": "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )[-4_000:],
    }


def measure_stage(plan: dict, stage: str, sample_path=None, counted=False) -> dict:
    """Measure one stage in this process and return its record. An error is
    recorded, not raised; a record with an error has no times.
    """
    record: dict = {
        "stage": stage,
        "counted": bool(counted),
        "error": None,
        "parts": {},
        "wall_seconds": None,
        "cpu_seconds": None,
        "rss_before_bytes": None,
        "rss_after_bytes": None,
        "rss_growth_bytes": None,
        "peak_rss_bytes": None,
        "result_sum": None,
        "result_nan_count": None,
        "step_timings": None,
        "calculation_counts": None,
        "memory_usage": None,
        "unavailable": {},
    }
    try:
        if stage not in STAGE_RUNNERS:
            raise PlanError(f"no stage named {stage!r}")
        # Everything a stage needs before its timed part, so that only the
        # stage itself is timed.
        package = None
        if stage != "import":
            package = importlib.import_module(plan["country_package"])
        sample = None
        if stage == "population":
            if sample_path is None:
                raise PlanError("the population stage needs its sample")
            import pandas as pd

            sample = pd.read_pickle(sample_path)
        gc.collect()
        record["rss_before_bytes"] = _resident_bytes()
        built = STAGE_RUNNERS[stage](plan, package, sample, record, counted)
    except Exception as error:
        record["error"] = _describe_error(error)
    # Read while what the stage built is still held, so the growth counts it.
    record["rss_after_bytes"] = _resident_bytes()
    built = None
    record["peak_rss_bytes"] = _peak_resident_bytes()
    if record["rss_before_bytes"] is not None and record["rss_after_bytes"] is not None:
        record["rss_growth_bytes"] = (
            record["rss_after_bytes"] - record["rss_before_bytes"]
        )
    if record["error"] is None:
        record["wall_seconds"] = sum(
            part["wall_seconds"] for part in record["parts"].values()
        )
        record["cpu_seconds"] = sum(
            part["cpu_seconds"] for part in record["parts"].values()
        )
    return record


# The population sample


def household_id_column(frame) -> str:
    """The column of an input frame that holds each person's household."""
    for prefix in ("household_id__", "person_household_id__"):
        for column in frame.columns:
            if str(column).startswith(prefix):
                return column
    raise LookupError(
        "the input frame has no household_id or person_household_id column"
    )


def _household_id_text(household_id) -> str:
    """The same text for 7, 7.0 and numpy's 7, so a change of the ID column's
    data type does not change which households are chosen.
    """
    if hasattr(household_id, "item"):
        household_id = household_id.item()
    if isinstance(household_id, float) and household_id.is_integer():
        household_id = int(household_id)
    return str(household_id)


def _household_order_key(seed: str, household_id) -> str:
    return hashlib.sha256(
        f"{seed}|{_household_id_text(household_id)}".encode()
    ).hexdigest()


def select_households(frame, size: int, seed: str):
    """The rows of ``size`` households, chosen by a hash of the seed and each
    household's ID, so the choice depends on neither row order nor a random
    draw. (The method of ``policyengine-core compare-versions``.)
    """
    column = household_id_column(frame)
    household_ids = sorted(
        set(frame[column].tolist()),
        key=lambda household_id: _household_order_key(str(seed), household_id),
    )
    chosen = set(household_ids[:size])
    return frame[frame[column].isin(chosen)]


def _with_person_ids(frame, person_key: str):
    """The frame with a person ID column, numbering its rows, if it has none:
    some country packages export none, and core cannot build a simulation
    from a frame without one.
    """
    import numpy as np

    id_column = f"{person_key}_id"
    if any(str(column).split("__")[0] == id_column for column in frame.columns):
        return frame
    period = str(household_id_column(frame)).split("__", 1)[1]
    return frame.assign(**{f"{id_column}__{period}": np.arange(len(frame))})


def write_population_sample(plan: dict, sample_path) -> dict:
    """Load the package's dataset, choose the sample and write it to
    ``sample_path`` as a pickled frame, for this environment alone. Returns
    how many households and people it holds, and a hash of the chosen
    household IDs, so the report can show whether both sides chose the same
    households.
    """
    package = importlib.import_module(plan["country_package"])
    microsimulation_class = package.Microsimulation
    full = (
        microsimulation_class(dataset=plan["dataset"])
        if plan.get("dataset")
        else microsimulation_class()
    )
    frame = full.to_input_dataframe()
    sample = select_households(
        frame, plan["population_size"], plan["population_seed"]
    ).reset_index(drop=True)
    sample = _with_person_ids(sample, full.tax_benefit_system.person_entity.key)
    sample.to_pickle(sample_path)
    household_ids = sorted(
        _household_id_text(household_id)
        for household_id in set(sample[household_id_column(sample)].tolist())
    )
    return {
        "households": len(household_ids),
        "people": len(sample),
        "household_ids_sha256": hashlib.sha256(
            "\n".join(household_ids).encode()
        ).hexdigest(),
    }


def describe_environment(country_package: str) -> dict:
    """The Python and package versions of this environment. Imports the
    package first: that shows the side can import it, and writes its
    bytecode, which the first timed import would otherwise pay for.
    """
    from importlib import metadata

    importlib.import_module(country_package)

    top_level = country_package.split(".", maxsplit=1)[0]
    distributions = ["policyengine-core"]
    # An editable install lists no files, so its module maps to no
    # distribution; its distribution is then usually the module's name with
    # hyphens (policyengine_us is policyengine-us).
    names = metadata.packages_distributions().get(top_level) or [
        top_level.replace("_", "-")
    ]
    for name in names:
        if name not in distributions:
            distributions.append(name)
    distributions += ["numpy", "pandas"]
    versions: dict = {}
    for name in distributions:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "versions": versions,
    }


# The summary and the report


def _statistics(values) -> dict:
    values = [value for value in values if value is not None]
    if not values:
        return {"median": None, "minimum": None, "maximum": None}
    return {
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def _difference(candidate, baseline):
    if candidate is None or baseline is None:
        return None
    return candidate - baseline


def _percent(candidate, baseline):
    if candidate is None or baseline in (None, 0):
        return None
    return (candidate - baseline) / baseline * 100


def summarise(records) -> dict:
    """Each stage's figures on each side, from the timed runs (counted runs
    are left out), and the difference between the sides' medians.
    """
    summary = {}
    stages = [
        stage for stage in STAGES if any(record["stage"] == stage for record in records)
    ]
    for stage in stages:
        stage_summary: dict = {}
        for side in SIDES:
            side_records = [
                record
                for record in records
                if record["stage"] == stage
                and record.get("side") == side
                and not record.get("counted")
            ]
            completed = [record for record in side_records if record["error"] is None]
            part_names = []
            for record in completed:
                for part in record["parts"]:
                    if part not in part_names:
                        part_names.append(part)
            stage_summary[side] = {
                "measurements": len(completed),
                "failed": len(side_records) - len(completed),
                "wall_seconds": _statistics(
                    record["wall_seconds"] for record in completed
                ),
                "cpu_seconds": _statistics(
                    record["cpu_seconds"] for record in completed
                ),
                "parts": {
                    part: {
                        "wall_seconds": _statistics(
                            record["parts"][part]["wall_seconds"]
                            for record in completed
                            if part in record["parts"]
                        ),
                        "cpu_seconds": _statistics(
                            record["parts"][part]["cpu_seconds"]
                            for record in completed
                            if part in record["parts"]
                        ),
                    }
                    for part in part_names
                },
                "peak_rss_bytes": _statistics(
                    record["peak_rss_bytes"] for record in completed
                ),
                "rss_growth_bytes": _statistics(
                    record["rss_growth_bytes"] for record in completed
                ),
                "result_sums": sorted(
                    {
                        record["result_sum"]
                        for record in completed
                        if record["result_sum"] is not None
                    }
                ),
                "result_nan_counts": sorted(
                    {
                        record.get("result_nan_count") or 0
                        for record in completed
                        if record["result_sum"] is not None
                    }
                ),
            }
        baseline, candidate = stage_summary["baseline"], stage_summary["candidate"]
        difference: dict = {}
        for measure in ("wall_seconds", "cpu_seconds", "peak_rss_bytes"):
            difference[f"{measure}_median"] = _difference(
                candidate[measure]["median"], baseline[measure]["median"]
            )
            difference[f"{measure}_median_percent"] = _percent(
                candidate[measure]["median"], baseline[measure]["median"]
            )
        difference["rss_growth_bytes_median"] = _difference(
            candidate["rss_growth_bytes"]["median"],
            baseline["rss_growth_bytes"]["median"],
        )
        if baseline["result_sums"] and candidate["result_sums"]:
            difference["results_equal"] = (
                baseline["result_sums"] == candidate["result_sums"]
                and baseline["result_nan_counts"] == candidate["result_nan_counts"]
            )
        else:
            difference["results_equal"] = None
        stage_summary["difference"] = difference
        summary[stage] = stage_summary
    return summary


def _seconds(value, sign: str = "") -> str:
    """Seconds, or milliseconds below one second. ``sign="+"`` writes the
    sign of a difference.
    """
    if value is None:
        return "n/a"
    if abs(value) < 1:
        return f"{value * 1000:{sign}.1f} ms"
    return f"{value:{sign}.2f} s"


def _bytes(value) -> str:
    if value is None:
        return "n/a"
    if abs(value) >= 1e9:
        return f"{value / 1e9:.2f} GB"
    if abs(value) >= 1e6:
        return f"{value / 1e6:.1f} MB"
    return f"{value / 1e3:.1f} kB"


def _signed_seconds(value) -> str:
    return _seconds(value, sign="+")


def _signed_bytes(value) -> str:
    if value is None:
        return "n/a"
    return ("+" if value >= 0 else "-") + _bytes(abs(value))


def _signed_percent(value) -> str:
    return "" if value is None else f" ({value:+.1f}%)"


def _with_minimum(figures: dict, format_value) -> str:
    if figures["median"] is None:
        return "n/a"
    return f"{format_value(figures['median'])} (minimum {format_value(figures['minimum'])})"


STAGE_TITLES = {
    "import": "import",
    "system_build": "system build",
    "reform": "reformed simulation",
    "household": "household",
    "population": "population",
}


def _time_and_memory_rows(stage: str, figures: dict) -> list:
    baseline, candidate = figures["baseline"], figures["candidate"]
    difference = figures["difference"]
    rows = [
        (
            "wall time",
            _with_minimum(baseline["wall_seconds"], _seconds),
            _with_minimum(candidate["wall_seconds"], _seconds),
            _signed_seconds(difference["wall_seconds_median"])
            + _signed_percent(difference["wall_seconds_median_percent"]),
        ),
        (
            "CPU time",
            _with_minimum(baseline["cpu_seconds"], _seconds),
            _with_minimum(candidate["cpu_seconds"], _seconds),
            _signed_seconds(difference["cpu_seconds_median"])
            + _signed_percent(difference["cpu_seconds_median_percent"]),
        ),
    ]
    part_names = [
        part for part in [*baseline["parts"], *candidate["parts"]] if part != "total"
    ]
    for part in dict.fromkeys(part_names):
        baseline_part = baseline["parts"].get(part, {}).get("wall_seconds")
        candidate_part = candidate["parts"].get(part, {}).get("wall_seconds")
        empty = {"median": None, "minimum": None}
        baseline_median = (baseline_part or empty)["median"]
        candidate_median = (candidate_part or empty)["median"]
        rows.append(
            (
                f"wall time: {part}",
                _with_minimum(baseline_part or empty, _seconds),
                _with_minimum(candidate_part or empty, _seconds),
                _signed_seconds(_difference(candidate_median, baseline_median))
                + _signed_percent(_percent(candidate_median, baseline_median)),
            )
        )
    rows += [
        (
            "peak memory",
            _bytes(baseline["peak_rss_bytes"]["median"]),
            _bytes(candidate["peak_rss_bytes"]["median"]),
            _signed_bytes(difference["peak_rss_bytes_median"])
            + _signed_percent(difference["peak_rss_bytes_median_percent"]),
        ),
        (
            "memory growth",
            _bytes(baseline["rss_growth_bytes"]["median"]),
            _bytes(candidate["rss_growth_bytes"]["median"]),
            _signed_bytes(difference["rss_growth_bytes_median"]),
        ),
    ]
    return [
        f"| {STAGE_TITLES.get(stage, stage)} | {measure} | {first} | {second} | {change} |"
        for measure, first, second, change in rows
    ]


def _counted_record(report: dict, stage: str, side: str):
    for record in report.get("counted", []):
        if record["stage"] == stage and record.get("side") == side:
            return record
    return None


def _top_level_steps(step_timings) -> dict:
    """Each top-level step's total wall time, by name, plus the block's time
    outside every step.
    """
    if not step_timings:
        return {}
    totals: dict = {"whole recorded block": step_timings.get("wall_seconds")}
    for step in step_timings.get("steps", []):
        if step.get("parent_index") is None:
            totals[step["name"]] = totals.get(step["name"], 0.0) + step["wall_seconds"]
    totals["outside every timed step"] = step_timings.get("untimed_wall_seconds")
    return totals


def _counter_totals(calculation_counts) -> dict:
    if not calculation_counts:
        return {}
    formulas = calculation_counts.get("formulas", [])
    totals = {
        "formula runs": sum(entry.get("formula_runs", 0) for entry in formulas),
        "formula seconds": sum(entry.get("formula_seconds", 0.0) for entry in formulas),
    }
    for cache in calculation_counts.get("caches", []):
        for outcome in ("hits", "misses"):
            key = f"{cache['cache']} {outcome}"
            totals[key] = totals.get(key, 0) + cache.get(outcome, 0)
    return totals


def _format_count(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}"
    return f"{value:,}"


def _times(count) -> str:
    return "once" if count == 1 else f"{count} times"


def render_report(report: dict) -> str:
    """The Markdown report."""
    package = report["country_package"]
    sides = report.get("sides", {})
    lines = [
        f"# Benchmark of {package}: baseline and candidate",
        "",
        f"Each stage ran {_times(report.get('repeats'))} on each side, each time "
        "in a new process, alternating which side went first. Figures are the "
        "median, with the minimum in brackets for times. Peak memory is the process's "
        "highest resident memory since it started, so for every stage after "
        "`import` it includes the import. Memory growth is the change in "
        "resident memory over the stage, read while what the stage built is "
        "still held.",
        "",
        "## Versions",
        "",
    ]
    names = []
    for side in SIDES:
        for name in sides.get(side, {}).get("versions") or {}:
            if name not in names:
                names.append(name)
    lines.append("| | Python | " + " | ".join(names) + " |")
    lines.append("|---|---|" + "---|" * len(names))
    for side in SIDES:
        description = sides.get(side, {})
        versions = description.get("versions") or {}
        lines.append(
            f"| {side} | {description.get('python', 'n/a')} | "
            + " | ".join(str(versions.get(name) or "n/a") for name in names)
            + " |"
        )
    machine = report.get("machine", {})
    lines += [
        "",
        f"Machine: {machine.get('cpu', 'unknown CPU')}, "
        f"{machine.get('cpu_count', '?')} cores, "
        f"{_bytes(machine.get('memory_bytes'))} memory, "
        f"{machine.get('platform', '')}. Load average at the start "
        f"{machine.get('load_average_start', 'n/a')}, at the end "
        f"{machine.get('load_average_end', 'n/a')}.",
        "",
        "## Time and memory",
        "",
        "| Stage | Measure | Baseline | Candidate | Difference |",
        "|---|---|---|---|---|",
    ]
    summary = report.get("summary", {})
    for stage, figures in summary.items():
        lines += _time_and_memory_rows(stage, figures)
    lines += ["", "## Calculated results", ""]
    for stage, figures in summary.items():
        equal = figures["difference"]["results_equal"]
        if equal is None:
            continue
        lines.append(
            f"- {STAGE_TITLES.get(stage, stage)}: "
            + (
                "both sides calculated the same values."
                if equal
                else "**the sides calculated different values**: sums baseline "
                f"{figures['baseline']['result_sums']}, candidate "
                f"{figures['candidate']['result_sums']}; values that are not "
                f"numbers baseline {figures['baseline']['result_nan_counts']}, "
                f"candidate {figures['candidate']['result_nan_counts']}."
            )
        )
    samples = report.get("samples") or {}
    if samples:
        lines += ["", "## Population sample", ""]
        for side in SIDES:
            sample = samples.get(side) or {}
            if sample.get("error"):
                lines.append(
                    f"- {side}: could not be made: {sample['error']['message']}"
                )
            else:
                lines.append(
                    f"- {side}: {sample.get('households')} households, "
                    f"{sample.get('people')} people."
                )
        digests = {
            (samples.get(side) or {}).get("household_ids_sha256") for side in SIDES
        }
        if len(digests) == 1 and None not in digests:
            lines.append("- Both sides chose the same households.")
        elif None not in digests:
            lines.append("- **The sides chose different households.**")
    counted_stages = [
        stage
        for stage in summary
        if any(_counted_record(report, stage, side) for side in SIDES)
    ]
    if counted_stages:
        lines += [
            "",
            "## Core's measurements (one more run per stage and side)",
            "",
            "| Stage | Measure | Baseline | Candidate |",
            "|---|---|---|---|",
        ]
        for stage in counted_stages:
            records = {side: _counted_record(report, stage, side) for side in SIDES}
            rows: dict = {}
            for side, record in records.items():
                if record is None:
                    continue
                for name, seconds in _top_level_steps(
                    record.get("step_timings")
                ).items():
                    rows.setdefault(f"step: {name}", {})[side] = _seconds(seconds)
                for name, value in _counter_totals(
                    record.get("calculation_counts")
                ).items():
                    rows.setdefault(name, {})[side] = _format_count(value)
                memory = record.get("memory_usage")
                if memory:
                    rows.setdefault("memory kept by the simulation", {})[side] = _bytes(
                        memory.get("total_nb_bytes")
                    )
                for name, reason in (record.get("unavailable") or {}).items():
                    rows.setdefault(name.replace("_", " "), {})[side] = (
                        f"unavailable: {reason}"
                    )
            for name, values in rows.items():
                lines.append(
                    f"| {STAGE_TITLES.get(stage, stage)} | {name} | "
                    f"{values.get('baseline', 'n/a')} | {values.get('candidate', 'n/a')} |"
                )
    failures = [
        record
        for record in [*report.get("measurements", []), *report.get("counted", [])]
        if record.get("error")
    ]
    if failures:
        lines += ["", "## Failures", ""]
        for record in failures:
            run = (
                "counted run"
                if record.get("counted")
                else f"repeat {record.get('repeat')}"
            )
            lines.append(
                f"- {STAGE_TITLES.get(record['stage'], record['stage'])}, "
                f"{record.get('side')}, {run}: {record['error']['type']}: "
                f"{record['error']['message']}"
            )
    return "\n".join(lines) + "\n"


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
        import psutil

        memory_bytes = int(psutil.virtual_memory().total)
    except Exception:
        memory_bytes = None
    return {
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "memory_bytes": memory_bytes,
        "platform": platform.platform(),
        "load_average_start": _load_average(),
    }


def _load_average():
    try:
        return [round(value, 2) for value in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def _prepare_output(output: Path) -> None:
    """Make the output folder, or clear an earlier run's files from one this
    command made. Refuses a non-empty folder it did not make.
    """
    if output.exists():
        if not output.is_dir():
            raise PlanError(f"{output} is not a folder")
        if any(output.iterdir()) and not (output / OUTPUT_MARK).exists():
            raise PlanError(
                f"{output} is not empty and was not made by this command; "
                "pass another --output"
            )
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


def _run_in_side(python: str, arguments: list, workdir: Path):
    """Run one subcommand of this file with a side's Python. ``-I`` keeps
    ``PYTHONPATH``, user site-packages and this file's folder out of it, so
    the side imports only its own environment's packages. Its input is
    empty, so nothing in it can wait for an answer at a prompt nobody sees
    (core asks for a Hugging Face token only when its input is interactive).
    """
    return subprocess.run(
        [python, "-I", str(Path(__file__).resolve()), *arguments],
        capture_output=True,
        text=True,
        cwd=workdir,
        stdin=subprocess.DEVNULL,
    )


def _read_record(path: Path, completed, description: dict) -> dict:
    """The record a subcommand wrote, or one describing why it wrote none."""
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


def _resolve_side_python(side: str, python, install, output: Path, python_version):
    try:
        from policyengine_core.tools._version_comparison.environments import (
            SideError as EnvironmentError_,
        )
        from policyengine_core.tools._version_comparison.environments import (
            resolve_python,
        )
    except ImportError as error:
        raise SideError(
            f"{side}: building environments needs a core with "
            "policyengine_core.tools._version_comparison; run this command "
            "from this repository's environment"
        ) from error
    try:
        return resolve_python(side, python, install, output, python_version)
    except EnvironmentError_ as error:
        raise SideError(str(error)) from error


def _with_text_dates(value):
    """The value with every date YAML read (an unquoted ``2026-01-01``) as
    ISO text, as ``Simulation`` reads a period; JSON cannot hold a date.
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
    import yaml  # type: ignore[import-untyped]

    try:
        file_text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise PlanError(f"{option} {path}: {error}") from error
    try:
        # JSON first: YAML forbids the tabs JSON allows as indentation.
        contents = json.loads(file_text)
    except ValueError:
        try:
            contents = yaml.safe_load(file_text)
        except yaml.YAMLError as error:
            raise PlanError(f"{option} {path}: {error}") from error
    if not isinstance(contents, dict):
        raise PlanError(f"{option} {path}: expected a mapping at the top level")
    contents = _with_text_dates(contents)
    try:
        json.dumps(contents)
    except (TypeError, ValueError) as error:
        raise PlanError(
            f"{option} {path}: holds a value that cannot be passed on: {error}"
        ) from error
    return contents


def _refuse_an_environment_being_rebuilt(arguments, output: Path) -> None:
    """Refuse a side's ``--*-python`` inside the environment that the other
    side's ``--*-install`` makes again, in place, in the output folder: both
    sides would then run the new environment.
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
            folder = os.path.realpath(os.path.dirname(os.path.abspath(python)))
            if folder == environment or folder.startswith(environment + os.sep):
                raise PlanError(
                    f"--{side}-python {python} is in {environment}, the "
                    f"environment --{installed}-install makes again; copy it "
                    "elsewhere or pass another --output"
                )


def run(arguments) -> int:
    stages = list(dict.fromkeys(arguments.stages or STAGES))
    if arguments.repeats < 1:
        raise PlanError("--repeats must be at least 1")
    plan = build_plan(
        arguments.country_package,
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
        dataset=arguments.dataset,
        population_size=arguments.population_size,
        population_seed=arguments.population_seed,
        stages=stages,
    )
    output = Path(arguments.output).resolve()
    _refuse_an_environment_being_rebuilt(arguments, output)
    _prepare_output(output)
    plan_path = output / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    machine = _machine_description()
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
                plan["country_package"],
                "--record",
                str(record_path),
            ],
            side_folder,
        )
        if completed.returncode != 0 or not record_path.is_file():
            raise SideError(
                f"{side}: {pythons[side]} could not run this script:\n"
                f"{_tail(completed.stderr or completed.stdout)}"
            )
        descriptions[side] = json.loads(record_path.read_text(encoding="utf-8"))
        if descriptions[side].get("error"):
            error = descriptions[side]["error"]
            raise SideError(
                f"{side}: {pythons[side]} cannot import "
                f"{plan['country_package']}: {error['type']}: {error['message']}"
            )
    samples = {}
    if "population" in stages:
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
    order = measurement_order(stages, arguments.repeats)
    measurements: list = []
    counted: list = []
    for position, entry in enumerate(order, start=1):
        side, stage = entry["side"], entry["stage"]
        side_folder = output / side
        run_name = "counted" if entry["counted"] else f"repeat-{entry['repeat']}"
        record_path = side_folder / f"{stage}-{run_name}.json"
        description = {
            "stage": stage,
            "side": side,
            "repeat": entry["repeat"],
            "counted": entry["counted"],
        }
        if stage == "population" and (samples.get(side) or {}).get("error"):
            record = {
                **description,
                "error": {
                    "type": "NoSample",
                    "message": "this side's population sample could not be made",
                },
            }
        else:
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
            completed = _run_in_side(pythons[side], command, side_folder)
            record = {
                **_read_record(record_path, completed, description),
                **description,
            }
        (measurements if not entry["counted"] else counted).append(record)
        outcome = (
            f"failed: {record['error']['type']}"
            if record.get("error")
            else _seconds(record.get("wall_seconds"))
        )
        print(
            f"[{position}/{len(order)}] {stage}, {side}, {run_name}: {outcome}",
            file=sys.stderr,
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
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(render_report(report), encoding="utf-8")
    print(f"Wrote {output / 'report.md'} and {output / 'report.json'}", file=sys.stderr)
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


def main(argv=None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "run":
            return run(arguments)
        if arguments.command == "measure":
            plan = json.loads(Path(arguments.plan).read_text(encoding="utf-8"))
            record = measure_stage(
                plan, arguments.stage, arguments.sample, arguments.counted
            )
            Path(arguments.record).write_text(
                json.dumps(record, indent=2), encoding="utf-8"
            )
            return 0
        if arguments.command == "sample":
            plan = json.loads(Path(arguments.plan).read_text(encoding="utf-8"))
            try:
                record = write_population_sample(plan, arguments.output)
            except Exception as error:
                record = {"error": _describe_error(error)}
            Path(arguments.record).write_text(
                json.dumps(record, indent=2), encoding="utf-8"
            )
            return 0
        if arguments.command == "describe":
            try:
                record = describe_environment(arguments.country_package)
            except Exception as error:
                record = {"error": _describe_error(error)}
            Path(arguments.record).write_text(
                json.dumps(record, indent=2), encoding="utf-8"
            )
            return 0
    except PlanError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except SideError as error:
        print(f"error: {error}", file=sys.stderr)
        return 3
    except Exception:
        traceback.print_exc()
        return 4
    return 4


if __name__ == "__main__":
    sys.exit(main())
