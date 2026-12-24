"""The benchmark's plan, and its measurement of each stage in one environment."""

from __future__ import annotations

import contextlib
import copy
import gc
import hashlib
import importlib
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from types import ModuleType

    import pandas as pd

    from policyengine_core.simulations import Microsimulation, Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

STAGES = ["import", "system_build", "reform", "household", "population"]
SIDES = ["baseline", "candidate"]
TEMPLATE_PACKAGE = "policyengine_core.country_template"
# Linux's account of this process, whose ``VmHWM`` is its peak resident memory.
PROCESS_STATUS = Path("/proc/self/status")


class PlanError(ValueError):
    """The arguments cannot be used."""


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


def _dataset_argument(dataset: str | None) -> str | None:
    """Return the dataset as each side's processes read it.

    They run in the side's own output folder, so a relative path to a local
    file is made absolute; anything else (a ``hf://`` or ``gs://`` address) is
    passed on as given.
    A symbolic link is not followed: Hugging Face's cache names each file by
    a link to a blob without a suffix, and country packages choose how to
    read a file by its suffix.
    """
    if dataset and Path(dataset).exists():
        return os.path.abspath(dataset)  # noqa: PTH100  # abspath keeps links, which Path.resolve() follows, and drops '..', which Path.absolute() keeps
    return dataset


class _PlanOptions(NamedTuple):
    """The plan's values given in place of its defaults.

    ``None`` leaves the package's default variable, period, situation or
    reform. It is a named tuple, not a dataclass, because each side's
    processes load this module before they time the import: on Python 3.13
    nothing loaded before then imports ``dataclasses``, so importing it here
    would take its loading out of the timed import.
    """

    variable: str | None = None
    period: str | None = None
    situation: dict | None = None
    reform: dict | None = None
    population_size: int = 1_000
    population_seed: str = "0"


def build_plan(
    country_package: str,
    *,
    options: _PlanOptions | None = None,
    dataset: str | None = None,
    stages: Sequence[str] | None = None,
) -> dict:
    """Return what each measurement runs.

    The plan is the package's defaults, overridden by the values given. Raises
    ``PlanError`` naming each value a package without defaults still needs. Also
    raises it when ``population_size`` is below 1, or when the population stage
    is measured with no dataset given for a package whose ``PACKAGE_DEFAULTS``
    entry sets ``needs_dataset``; a package with no entry isn't checked for one.
    """
    if options is None:
        options = _PlanOptions()
    defaults = PACKAGE_DEFAULTS.get(country_package, {})
    plan = {
        "country_package": country_package,
        "variable": (
            options.variable
            if options.variable is not None
            else defaults.get("variable")
        ),
        "period": (
            str(options.period)
            if options.period is not None
            else defaults.get("period")
        ),
        "situation": (
            options.situation
            if options.situation is not None
            else defaults.get("situation")
        ),
        "reform": (
            options.reform if options.reform is not None else defaults.get("reform")
        ),
        "dataset": _dataset_argument(dataset),
        "population_size": int(options.population_size),
        "population_seed": str(options.population_seed),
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
        msg = (
            f"core has no default household, reform, variable or period for "
            f"{country_package}; pass {', '.join(missing)}"
        )
        raise PlanError(msg)
    if plan["population_size"] < 1:
        msg = "--population-size must be at least 1"
        raise PlanError(msg)
    if (
        "population" in (stages or STAGES)
        and defaults.get("needs_dataset")
        and not dataset
    ):
        msg = (
            f"{country_package} has no default dataset: pass --dataset, or "
            "leave the population stage out with --stages"
        )
        raise PlanError(msg)
    return plan


def measurement_order(stages: Sequence[str], repeats: int) -> list:
    """Return every measurement ``run`` makes, in order.

    First come the timed runs, in which each stage runs on both sides back to
    back and the side that goes first alternates between repeats, then one
    counted run per stage and side.
    """
    order = []
    for repeat in range(1, repeats + 1):
        sides = SIDES if repeat % 2 == 1 else list(reversed(SIDES))
        order.extend(
            {"stage": stage, "side": side, "repeat": repeat, "counted": False}
            for stage in stages
            for side in sides
        )
    order.extend(
        {"stage": stage, "side": side, "repeat": None, "counted": True}
        for stage in stages
        for side in SIDES
    )
    return order


# Measuring one stage, in the process that runs it


def _resident_bytes() -> int | None:
    """Return the process's resident memory now, or ``None`` if it can't be read."""
    try:
        import psutil  # noqa: PLC0415  # a side may not have psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001  # memory that can't be read is reported as unknown
        return None


def _peak_resident_bytes() -> int | None:
    """Return the process's highest resident memory since it started, or ``None``."""
    # Linux keeps getrusage's peak across execve, so a process started from a
    # larger one would report that one's peak; VmHWM starts again at execve.
    try:
        for entry in PROCESS_STATUS.read_text().splitlines():
            if entry.startswith("VmHWM:"):
                return int(entry.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        import resource  # noqa: PLC0415  # Windows has no resource module
    except ImportError:
        # Windows has no ``resource``; psutil reports the peak working set.
        try:
            import psutil  # noqa: PLC0415  # a side may not have psutil

            peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
            return None if peak is None else int(peak)
        except Exception:  # noqa: BLE001  # memory that can't be read is reported as unknown
            return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Bytes on macOS, kilobytes on Linux.
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


@contextlib.contextmanager
def _timed_part(record: dict, part: str, *, collect: bool = True) -> Iterator[None]:
    """Time the block as one part of the stage.

    The garbage collector runs first, outside the clocks, unless ``collect`` is
    false because it has just run. A part that raises is not recorded.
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
def _step_timings(record: dict, *, counted: bool) -> Iterator[None]:
    """Record core's step timings for the block in a counted run, if this core has them.

    The garbage collector runs first, before the recording opens, so core's
    figure for the time outside its steps does not include it; the timed part
    inside needs no collection of its own, and nothing runs between the
    collection and its clocks.
    """
    recorder = None
    if counted:
        import policyengine_core  # noqa: PLC0415  # would load before the timed import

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


def _result_figures(values: object) -> dict:
    """Return the sum of a result's values that are numbers, and how many are not.

    The two figures show that both sides calculated the same thing (a sum over
    a value that is not a number would hide every other difference). The sum
    is unweighted. A result that isn't numeric gives ``None`` for both.
    """
    import numpy as np  # noqa: PLC0415  # would load before the timed import

    array = np.asarray(values)
    if array.dtype.kind not in "biuf":
        return {"result_sum": None, "result_nan_count": None}
    array = array.astype(np.float64)
    return {
        "result_sum": float(np.nansum(array)),
        "result_nan_count": int(np.isnan(array).sum()),
    }


def _memory_summary(usage: dict) -> dict:
    """Return the totals of ``get_memory_usage``'s report.

    The totals are those of the whole, each variable and each branch (with its
    own variables and branches).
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


def _calculate(
    simulation: Simulation, plan: dict, record: dict, *, counted: bool
) -> None:
    """Calculate the plan's variable as the stage's ``calculate`` part.

    In a counted run, calculate it with core's counters on, and read the memory
    kept after. Records the result's figures from ``_result_figures``.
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


def _run_import(
    plan: dict,
    _package: ModuleType | None,
    _sample: pd.DataFrame | None,
    record: dict,
    *,
    counted: bool,
) -> ModuleType:
    with (
        _step_timings(record, counted=counted),
        _timed_part(record, "total", collect=False),
    ):
        return importlib.import_module(plan["country_package"])


def _run_system_build(
    _plan: dict,
    package: ModuleType,
    _sample: pd.DataFrame | None,
    record: dict,
    *,
    counted: bool,
) -> TaxBenefitSystem:
    with (
        _step_timings(record, counted=counted),
        _timed_part(record, "total", collect=False),
    ):
        return package.CountryTaxBenefitSystem()


def _run_reform(
    plan: dict,
    package: ModuleType,
    _sample: pd.DataFrame | None,
    record: dict,
    *,
    counted: bool,
) -> Simulation:
    situation = copy.deepcopy(plan["situation"])
    reform = copy.deepcopy(plan["reform"])
    with (
        _step_timings(record, counted=counted),
        _timed_part(record, "total", collect=False),
    ):
        return package.Simulation(situation=situation, reform=reform)


def _run_household(
    plan: dict,
    package: ModuleType,
    _sample: pd.DataFrame | None,
    record: dict,
    *,
    counted: bool,
) -> Simulation:
    situation = copy.deepcopy(plan["situation"])
    with _timed_part(record, "construct"):
        simulation = package.Simulation(situation=situation)
    _calculate(simulation, plan, record, counted=counted)
    return simulation


def _run_population(
    plan: dict,
    package: ModuleType,
    sample: pd.DataFrame,
    record: dict,
    *,
    counted: bool,
) -> Microsimulation:
    with _timed_part(record, "construct"):
        simulation = package.Microsimulation(dataset=sample)
    _calculate(simulation, plan, record, counted=counted)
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


def _check_stage_name(stage: str) -> None:
    """Raise PlanError unless a runner measures the named stage."""
    if stage not in STAGE_RUNNERS:
        msg = f"no stage named {stage!r}"
        raise PlanError(msg)


def _sample_path_given(
    sample_path: str | os.PathLike[str] | None,
) -> str | os.PathLike[str]:
    """Return the population stage's sample path, or raise PlanError without one."""
    if sample_path is None:
        msg = "the population stage needs its sample"
        raise PlanError(msg)
    return sample_path


def measure_stage(
    plan: dict,
    stage: str,
    sample_path: str | Path | None = None,
    *,
    counted: bool = False,
) -> dict:
    """Measure one stage in this process and return its record.

    An ``Exception`` is recorded, not raised; other exceptions, such as
    ``KeyboardInterrupt``, propagate. A record with an error has no total
    times, but keeps the times of any parts that finished before the error.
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
    built = None
    try:
        _check_stage_name(stage)
        # Everything a stage needs before its timed part, so that only the
        # stage itself is timed.
        package = None
        if stage != "import":
            package = importlib.import_module(plan["country_package"])
            # A package may build its system when these are first read, as
            # core's country template does.
            for name in ("Simulation", "Microsimulation"):
                getattr(package, name, None)
        sample = None
        if stage == "population":
            given_sample_path = _sample_path_given(sample_path)
            import pandas as pd  # noqa: PLC0415  # would load before the timed import

            sample = pd.read_pickle(given_sample_path)  # noqa: S301  # reads the sample this benchmark run wrote in an earlier stage
        gc.collect()
        record["rss_before_bytes"] = _resident_bytes()
        built = STAGE_RUNNERS[stage](plan, package, sample, record, counted=counted)
    except Exception as error:  # noqa: BLE001  # records any error the stage raises as the stage's result
        record["error"] = _describe_error(error)
    # Read while what the stage built is still held, so the growth counts it.
    record["rss_after_bytes"] = _resident_bytes()
    del built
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


def household_id_column(frame: pd.DataFrame) -> str:
    """Return the column of an input frame that holds each person's household.

    That is the first column whose name starts with ``household_id__``, or,
    only when no name does, the first that starts with ``person_household_id__``.
    Raises ``LookupError`` when there is none, even when the frame has a bare
    ``household_id`` column.
    """
    for prefix in ("household_id__", "person_household_id__"):
        for column in frame.columns:
            if str(column).startswith(prefix):
                return column
    msg = "the input frame has no household_id or person_household_id column"
    raise LookupError(msg)


def _household_id_text(
    household_id: Any,  # noqa: ANN401  # a Python or numpy scalar; with object, Pyright rejects the .item() call hasattr guards
) -> str:
    """Return the same text for 7, 7.0 and numpy's 7.

    That way, a change of the ID column's data type does not change which
    households are chosen.
    """
    if hasattr(household_id, "item"):
        household_id = household_id.item()
    if isinstance(household_id, float) and household_id.is_integer():
        household_id = int(household_id)
    return str(household_id)


def _household_order_key(seed: str, household_id: object) -> str:
    return hashlib.sha256(
        f"{seed}|{_household_id_text(household_id)}".encode()
    ).hexdigest()


def select_households(frame, size: int, seed: str):
    """Return the rows of ``size`` households, chosen by a hash of their IDs.

    The hash is of the seed and each household's ID, so the choice depends on
    neither row order nor a random draw. (The method of
    ``policyengine-core compare-versions``.)
    """
    column = household_id_column(frame)
    household_ids = sorted(
        set(frame[column].tolist()),
        key=lambda household_id: _household_order_key(str(seed), household_id),
    )
    chosen = set(household_ids[:size])
    return frame[frame[column].isin(chosen)]


def _with_person_ids(frame: pd.DataFrame, person_key: str) -> pd.DataFrame:
    """Return the frame with a person ID column that numbers its rows, if it has none.

    Some country packages export none, and core cannot build a simulation from
    a frame without one.
    """
    import numpy as np  # noqa: PLC0415  # would load before the timed import

    id_column = f"{person_key}_id"
    if any(str(column).split("__")[0] == id_column for column in frame.columns):
        return frame
    period = str(household_id_column(frame)).split("__", 1)[1]
    return frame.assign(**{f"{id_column}__{period}": np.arange(len(frame))})


def write_population_sample(plan: dict, sample_path: str | Path) -> dict:
    """Load the package's dataset, choose the sample and write it to ``sample_path``.

    The sample is written as a pickled frame, for this environment alone.
    Returns how many households and people it holds, and a hash of the chosen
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
    """Return the Python and package versions of this environment.

    Imports the package first: that shows the side can import it, and writes
    its bytecode, which the first timed import would otherwise pay for.
    """
    from importlib import (  # noqa: PLC0415  # would load before the timed import
        metadata,
    )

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
