"""Time seeded reform runs against full ones, and compare every value they store.

Task 1.9 · 1 of the public core API project. This file lives only on the
``seeded-reform-runs-measurement`` branch, the record of the code that was
measured: it is never opened as a pull request, merged or released, and it is
not part of the published package. It needs policyengine-us.

Three modes calculate the same reform simulation:

``full``
    Build ``Microsimulation(dataset=..., reform=...)`` and calculate the
    outputs.
``seeded_d_off``
    Load the saved file of a recorded run without a reform (``Seeds.load``),
    build the reform simulation, attach the seeds, and calculate the outputs,
    with change D off (``SeedSource._values_from_ancestors``): a branch takes
    a saved value only at its own branch path, as #731 does.
``seeded_d_on``
    The same with change D on: a branch may also take the saved value of a
    simulation it was branched from, when the record shows it read that value
    from its copy of that simulation's values.

Subcommands:

``run-set``
    One set of households, in this process. Untimed: the import, the
    households, and one full run of the first reform (a warm-up). Timed and
    reported, but not counted: the recorded run without a reform
    (``record_for_seeds``, the outputs, ``export_seeds``, ``Seeds.save``).
    Then, for each reform: one untimed repeat of the three modes inside
    ``count_calculations()``, with every branch kept, in which every array
    each seeded run stores is compared bit for bit with the full run's; then
    the timed repeats, the order of the three modes rotated in each. One JSON
    file per reform, written under a temporary name and renamed once
    complete; a reform whose file exists is skipped.
``peak``
    One process for one reform and one mode: build, attach (seeded modes)
    and calculate, then record ``ru_maxrss`` (bytes on macOS) in the
    reform's file. Skipped when the file already holds it.
``all``
    For each set: wait until the one-minute load average is below the limit
    (at most ``--load-wait-seconds``, then start anyway), and run
    ``run-set`` in a new process. Then the ``peak`` processes for
    ``--peak-set``.

Every process runs Python with ``-I``. Sets are given as ``NAME=made-up:COPIES``
(the households of the 2.4 · 3 pathway runs, ``COPIES`` times with incomes
raised 0 to 19%, built in memory as that task's ``cases_us_scale.py`` builds
them) or ``NAME=file:PATH`` (an HDF5 subset of the survey dataset).
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import gc
import importlib.util
import json
import logging
import os
import resource
import statistics
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

YEAR = 2026
MODES = ("full", "seeded_d_off", "seeded_d_on")
SEEDED_MODES = ("seeded_d_off", "seeded_d_on")

# .py's US output variables (``PY_OUTPUTS`` in task 1.4 · 5's ``run_once.py``,
# from .py's ``tax_benefit_models/us/model.py``), by entity.
PY_OUTPUTS = {
    "person": [
        "age",
        "is_male",
        "race",
        "is_child",
        "is_adult",
        "employment_income",
        "ssi",
        "social_security",
        "medicare_cost",
        "medicaid",
        "unemployment_compensation",
    ],
    "spm_unit": [
        "snap",
        "tanf",
        "spm_unit_net_income",
        "spm_unit_is_in_spm_poverty",
        "spm_unit_is_in_deep_spm_poverty",
    ],
    "tax_unit": [
        "income_tax",
        "employee_payroll_tax",
        "state_income_tax",
        "household_state_income_tax",
        "eitc",
        "ctc",
    ],
    "household": [
        "household_count_people",
        "household_net_income",
        "household_income_decile",
        "household_benefits",
        "household_tax",
        "household_market_income",
        "congressional_district_geoid",
    ],
}
HEADLINE = "household_net_income"
# As ``run_once.py`` calculates them: the headline first, then the rest in order.
OUTPUT_ORDER = [("household", HEADLINE)] + [
    (entity, name)
    for entity, names in PY_OUTPUTS.items()
    for name in names
    if name != HEADLINE
]

# 2.4 · 3's control reform: one value for 1990 only, so no 2026 value changes,
# though core's matching marks the parameter as changed.
CONTROL_NAME = "no_change"
CONTROL_REFORM = {
    "gov.irs.deductions.standard.amount.JOINT": {"1990-01-01.1990-12-31": 1}
}

# The reform whose untimed repeat checks that #731's look-up is wired into
# ``Simulation._calculate``: seeded with change D off, it must run fewer
# formulas than the full run.
WIRING_REFORM = "standard_deduction"
WIRING_FAILED_EXIT = 5
# The wiring check could not run: its reform failed, or is not measurable.
WIRING_NOT_RUN_EXIT = 6

LOGGER = logging.getLogger("measure_seeded_reform_runs")


# ----- Values and branches (from 2.4 · 3's ``harness.py``) ----- #


def path_of(simulation) -> tuple[str, ...]:
    names = []
    current = simulation
    while current is not None:
        names.append(current.branch_name)
        current = getattr(current, "parent_branch", None)
    return tuple(reversed(names))


@contextlib.contextmanager
def keeping_branches(kept: list):
    """Keep every branch made meanwhile, with its path and creation number."""
    from policyengine_core.simulations import Simulation as CoreSimulation

    original = CoreSimulation.get_branch

    def get_branch(self, name="branch", clone_system=False):
        before = self.branches.get(name) if hasattr(self, "branches") else None
        branch = original(self, name, clone_system)
        if branch is not self and branch is not before:
            branch_path = path_of(branch)
            number = sum(1 for other, _, _ in kept if other == branch_path)
            kept.append((branch_path, number, branch))
        return branch

    CoreSimulation.get_branch = get_branch
    try:
        yield
    finally:
        CoreSimulation.get_branch = original


def keep_existing_branches(simulation, kept: list) -> None:
    """Keep the branches ``simulation`` already has, and theirs, in ``kept``.

    policyengine-us makes the current-law copy (branch ``baseline``) while
    it builds a reform simulation, before ``keeping_branches`` starts. They
    are kept in the order ``branches`` lists them, nearest first, so both
    runs number the same paths alike.
    """
    waiting = collections.deque(getattr(simulation, "branches", {}).values())
    seen = {id(simulation)}
    while waiting:
        branch = waiting.popleft()
        if id(branch) in seen:
            continue
        seen.add(id(branch))
        branch_path = path_of(branch)
        number = sum(1 for other, _, _ in kept if other == branch_path)
        kept.append((branch_path, number, branch))
        waiting.extend(getattr(branch, "branches", {}).values())


def members_of(simulation, kept: list) -> dict:
    return {
        (path_of(simulation), 0): simulation,
        **{(branch_path, number): member for branch_path, number, member in kept},
    }


def stored_values(simulation, kept: list) -> dict:
    """Every value stored under each simulation's or branch's own name."""
    values = {}
    for (branch_path, number), member in members_of(simulation, kept).items():
        for population in member.populations.values():
            for name, holder in list(population._holders.items()):
                for branch_name, period in holder.get_known_branch_periods():
                    if branch_name != member.branch_name:
                        continue
                    array = holder._memory_storage.get(period, branch_name)
                    if array is not None:
                        is_input = bool(holder._is_input(period, branch_name))
                        values[(branch_path, number, name, str(period))] = (
                            array,
                            is_input,
                        )
    return values


def readable_by(members: dict, key: tuple):
    """The value the run's member at ``key``'s path reads for it without calculating."""
    from policyengine_core import periods

    branch_path, number, name, period = key
    member = members.get((branch_path, number))
    if member is None:
        return None
    try:
        holder = member.get_holder(name)
        return holder.get_array(periods.period(period), member.branch_name)
    except Exception:  # noqa: BLE001
        return None


def key_label(key: tuple) -> str:
    branch_path, number, name, period = key
    where = "/".join(branch_path) + (f"#{number}" if number else "")
    return f"{where}:{name}@{period}"


def short(array) -> str:
    return str(np.asarray(array))[:120]


def difference_entry(key: tuple, kind: str, full_array, seeded_array) -> dict:
    entry = {
        "key": key_label(key),
        "kind": kind,
        "full": short(full_array),
        "seeded": short(seeded_array),
    }
    full_values, seeded_values = np.asarray(full_array), np.asarray(seeded_array)
    entry["types"] = [
        f"{full_values.dtype}{full_values.shape}",
        f"{seeded_values.dtype}{seeded_values.shape}",
    ]
    if full_values.shape != seeded_values.shape:
        return entry
    numeric = full_values.dtype.kind in "biuf" and seeded_values.dtype.kind in "biuf"
    if not numeric:
        entry["elements_different"] = int(
            sum(
                1
                for full_item, seeded_item in zip(
                    full_values.ravel().tolist(),
                    seeded_values.ravel().tolist(),
                    strict=True,
                )
                if full_item != seeded_item
            )
        )
        return entry
    full_floats = full_values.astype(float)
    seeded_floats = seeded_values.astype(float)
    unequal = ~(
        (full_floats == seeded_floats)
        | (np.isnan(full_floats) & np.isnan(seeded_floats))
    )
    entry["elements_different"] = int(unequal.sum())
    # -0.0 against 0.0, which ``_identical`` counts as different.
    entry["elements_different_in_sign_only"] = int(
        (
            (full_floats == seeded_floats)
            & (np.signbit(full_floats) != np.signbit(seeded_floats))
        ).sum()
    )
    if unequal.any():
        entry["largest_absolute_difference"] = float(
            np.nanmax(np.abs(full_floats - seeded_floats))
        )
    return entry


def compare_runs(full_run: dict, seeded_run: dict, source) -> dict:
    """Compare every array the seeded run stores with the full run's.

    As 2.4 · 3's ``harness.run_case`` does: a key both store directly; a key
    only one stores with the value the other run's simulation at that branch
    path reads without calculating; and a key with no counterpart is listed
    as stored only in that run (pathway 60), not as a difference. Arrays
    change D stored in a branch's holder under an ancestor's name are
    compared with what the full run's branch at the asking branch's path
    stores or reads for that variable and period, or failing that with the
    full run's array at the ancestor's branch path. An output that failed in
    one run only, failed in both with different errors, or returned a
    different array, is a difference too. Two
    arrays are the same when #731's ``_identical`` says so (``-0.0`` and
    ``0.0`` differ).
    """
    from policyengine_core.simulations.seeds import _identical

    full_stored, seeded_stored = full_run["stored"], seeded_run["stored"]
    full_members, seeded_members = full_run["members"], seeded_run["members"]
    both = full_stored.keys() & seeded_stored.keys()
    differences = [
        difference_entry(
            key, "stored in both", full_stored[key][0], seeded_stored[key][0]
        )
        for key in sorted(both, key=key_label)
        if not _identical(full_stored[key][0], seeded_stored[key][0])
    ]
    compared_with_copy = 0
    only = {"full": [], "seeded": []}
    for side, here, there_members in (
        ("seeded", seeded_stored, full_members),
        ("full", full_stored, seeded_members),
    ):
        for key in sorted(here.keys() - both, key=key_label):
            other = readable_by(there_members, key)
            if other is None:
                only[side].append(key_label(key))
                continue
            compared_with_copy += 1
            if not _identical(here[key][0], other):
                full_array, seeded_array = (
                    (other, here[key][0]) if side == "seeded" else (here[key][0], other)
                )
                differences.append(
                    difference_entry(
                        key,
                        f"stored only in the {side} run, compared with the value "
                        "the other run reads there",
                        full_array,
                        seeded_array,
                    )
                )
    input_marks_different = [
        key_label(key)
        for key in sorted(both, key=key_label)
        if full_stored[key][1] != seeded_stored[key][1]
    ]
    ancestor = {
        "stored": 0,
        "compared": 0,
        "compared_at_ancestor_path": 0,
        "dropped_later": 0,
        "no_counterpart": [],
        "by_branch_path": {},
    }
    if source is not None:
        ancestor["by_branch_path"] = {
            "/".join(branch_path): count
            for branch_path, count in sorted(source.ancestor_stores.items())
        }
        for (
            simulation_reference,
            asking_key,
            ancestor_key,
            storing_name,
            period,
        ) in source.ancestor_stored:
            ancestor["stored"] += 1
            simulation = simulation_reference()
            if simulation is None:
                ancestor["dropped_later"] += 1
                continue
            holder = simulation.get_holder(asking_key.variable)
            array = holder._get_array_from_storage(period, storing_name)
            if array is None:
                ancestor["dropped_later"] += 1
                continue
            storage_period = str(holder._storage_period(period))
            ancestor_full_key = (
                ancestor_key.branch_path,
                0,
                ancestor_key.variable,
                storage_period,
            )
            # First what the full run's branch at the asking path stores or
            # reads there; failing that, the full run's array at the
            # ancestor's path.
            reference, compared_at = None, None
            for full_key, where in (
                (
                    (asking_key.branch_path, 0, asking_key.variable, storage_period),
                    "the asking branch's path",
                ),
                (ancestor_full_key, "the ancestor's branch path"),
            ):
                stored = full_stored.get(full_key)
                reference = (
                    stored[0]
                    if stored is not None
                    else readable_by(full_members, full_key)
                )
                if reference is not None:
                    compared_at = (full_key, where)
                    break
            label = (
                f"{'/'.join(asking_key.branch_path)} took "
                f"{key_label(ancestor_full_key)}"
            )
            if reference is None:
                ancestor["no_counterpart"].append(label)
                continue
            ancestor["compared"] += 1
            ancestor["compared_at_ancestor_path"] += compared_at[1] != (
                "the asking branch's path"
            )
            if not _identical(reference, array):
                entry = difference_entry(
                    compared_at[0],
                    "change D's array in a branch, compared with the full run's "
                    f"value at {compared_at[1]}",
                    reference,
                    array,
                )
                entry["branch"] = "/".join(asking_key.branch_path)
                entry["taken_from"] = key_label(ancestor_full_key)
                differences.append(entry)
    # An output that failed in one run only, or failed differently, is a
    # difference: its values were never stored, so no array shows it.
    full_failures, seeded_failures = full_run["failures"], seeded_run["failures"]
    differences.extend(
        {
            "key": f"output {name}",
            "kind": "output failed in one run, or failed differently",
            "full": full_failures.get(name, "calculated"),
            "seeded": seeded_failures.get(name, "calculated"),
        }
        for name in sorted(set(full_failures) | set(seeded_failures))
        if full_failures.get(name) != seeded_failures.get(name)
    )
    outputs_different = [
        name
        for name in full_run["outputs"]
        if name in seeded_run["outputs"]
        and not _identical(full_run["outputs"][name], seeded_run["outputs"][name])
    ]
    # An output that differs counts even when every stored array matches (a
    # value returned but not kept, say).
    differences.extend(
        difference_entry(
            ((), 0, f"output {name}", str(YEAR)),
            "output returned",
            full_run["outputs"][name],
            seeded_run["outputs"][name],
        )
        for name in outputs_different
    )
    # Branches are paired by path and creation number: where the two runs made
    # a path a different number of times, the pairs may be different branches.
    full_creations = collections.Counter(path for path, _ in full_members)
    seeded_creations = collections.Counter(path for path, _ in seeded_members)
    creations_different = {
        "/".join(path): {
            "full": full_creations.get(path, 0),
            "seeded": seeded_creations.get(path, 0),
        }
        for path in sorted(full_creations.keys() | seeded_creations.keys())
        if full_creations.get(path, 0) != seeded_creations.get(path, 0)
    }
    return {
        "differences": len(differences),
        "differing_keys": differences,
        "stored_in_both": len(both),
        "compared_with_copy": compared_with_copy,
        "stored_only_full": len(only["full"]),
        "stored_only_seeded": len(only["seeded"]),
        "stored_only_full_keys": only["full"],
        "stored_only_seeded_keys": only["seeded"],
        "input_marks_different": len(input_marks_different),
        "input_marks_different_keys": input_marks_different,
        "outputs_different": outputs_different,
        "branch_paths_made_a_different_number_of_times": creations_different,
        "change_d_arrays": ancestor,
    }


# ----- Calculation counts ----- #


def formulas_by_branch(counts) -> dict:
    totals: dict[str, dict] = {}
    for record in counts.to_dict()["formulas"]:
        branch = "/".join([*record["parent_branches"], record["branch"]])
        entry = totals.setdefault(
            branch, {"formula_runs": 0, "formula_seconds": 0.0, "calculations": 0}
        )
        entry["formula_runs"] += record["formula_runs"]
        entry["formula_seconds"] += record["formula_seconds"]
        entry["calculations"] += record["calculations"]
    return dict(sorted(totals.items()))


def current_law_copy_seconds(by_branch: dict, root_name: str) -> float:
    """Formula seconds on the current-law copy (a branch named ``baseline``) and under it."""
    copy_path = f"{root_name}/baseline"
    return sum(
        entry["formula_seconds"]
        for branch, entry in by_branch.items()
        if branch == copy_path or branch.startswith(copy_path + "/")
    )


# ----- Timing ----- #


def timed(function):
    """Run ``function`` with the garbage collector off, and time it."""
    load_before = os.getloadavg()[0]
    gc.collect()
    gc.disable()
    wall_started, processor_started = time.perf_counter(), time.process_time()
    try:
        value = function()
    finally:
        wall = time.perf_counter() - wall_started
        processor = time.process_time() - processor_started
        gc.enable()
    return value, {
        "wall": round(wall, 4),
        "processor": round(processor, 4),
        "load_before": round(load_before, 2),
        "load_after": round(os.getloadavg()[0], 2),
    }


def summary_of(values: list[float]) -> dict:
    return {
        "median": round(statistics.median(values), 4) if values else None,
        "lowest": round(min(values), 4) if values else None,
    }


def rotated(repeat: int) -> tuple[str, ...]:
    shift = repeat % len(MODES)
    return MODES[shift:] + MODES[:shift]


# ----- Stop reasons ----- #


class StopReasons(logging.Handler):
    """The reasons ``SeedSource.stop`` logs (``_log_stop``)."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if message.startswith("Stopped storing values"):
            self.messages.append(message)


# ----- The structural-reform report ----- #


def parameter_paths_read(function, *arguments) -> set[str]:
    """The parameter paths ``function`` reads, by name.

    A value read from a node at an instant (an attribute or item that is not
    itself a node) is read at its own path; a node iterated or read with an
    array (every child), a parameter called for a value, and a scale called
    for its brackets, at the node's, parameter's or scale's path.
    """
    from policyengine_core.parameters import (
        Parameter,
        ParameterNodeAtInstant,
        ParameterScale,
    )

    read: set[str] = set()
    node_get_attribute = ParameterNodeAtInstant.__getattribute__
    node_get_item = ParameterNodeAtInstant.__getitem__
    node_iterate = ParameterNodeAtInstant.__iter__
    node_get_missing = ParameterNodeAtInstant.__getattr__
    parameter_at_instant = Parameter.get_at_instant
    scale_at_instant = ParameterScale.get_at_instant

    def child_name(node, key) -> str:
        name = node_get_attribute(node, "_name")
        return f"{name}.{key}" if name else str(key)

    def traced_get_attribute(node, key):
        value = node_get_attribute(node, key)
        if (
            not key.startswith("_")
            and not callable(value)
            and not isinstance(value, ParameterNodeAtInstant)
        ):
            read.add(child_name(node, key))
        return value

    def traced_get_item(node, key):
        value = node_get_item(node, key)
        if isinstance(key, str):
            if not isinstance(value, ParameterNodeAtInstant):
                read.add(child_name(node, key))
        else:
            read.add(node_get_attribute(node, "_name"))
        return value

    def traced_get_missing(node, key):
        # A child not read before on this node: resolved here, past the
        # replaced ``__getattribute__`` (which raised) and ``get_at_instant``.
        value = node_get_missing(node, key)
        if not key.startswith("_") and not isinstance(value, ParameterNodeAtInstant):
            read.add(child_name(node, key))
        return value

    def traced_iterate(node):
        read.add(node_get_attribute(node, "_name"))
        return node_iterate(node)

    def traced_parameter_at_instant(parameter, instant):
        read.add(parameter.name)
        return parameter_at_instant(parameter, instant)

    def traced_scale_at_instant(scale, instant):
        read.add(scale.name)
        return scale_at_instant(scale, instant)

    replacements = (
        (ParameterNodeAtInstant, "__getattribute__", traced_get_attribute),
        (ParameterNodeAtInstant, "__getitem__", traced_get_item),
        (ParameterNodeAtInstant, "__iter__", traced_iterate),
        (ParameterNodeAtInstant, "__getattr__", traced_get_missing),
        (Parameter, "get_at_instant", traced_parameter_at_instant),
        (ParameterScale, "get_at_instant", traced_scale_at_instant),
    )
    # Each class's own attribute, or None where it inherits the method.
    originals = [
        (owner, name, owner.__dict__.get(name)) for owner, name, _ in replacements
    ]
    for owner, name, replacement in replacements:
        setattr(owner, name, replacement)
    try:
        function(*arguments)
    finally:
        for owner, name, original in originals:
            if original is None:
                delattr(owner, name)
            else:
                setattr(owner, name, original)
    return read


def overlaps(first: str, second: str) -> bool:
    """Whether one parameter path is the other, or lies under it."""
    if first == second:
        return True
    shorter, longer = sorted((first, second), key=len)
    return longer.startswith((shorter + ".", shorter + "["))


def structural_reform_check(reforms: dict) -> dict:
    """Check that policyengine-us's structural reforms read none of the reforms' paths.

    policyengine-us has no ``structural_reform_report``, so ``classify_keys``
    refuses every reform. As 2.4 · 3 did, the script stands in an empty
    report; that holds only for a reform none of whose parameter paths
    ``create_structural_reforms_from_parameters`` reads, which builds the
    structural reforms from the parameters. It runs in a process of its own
    (``structural-check``), so the methods it replaces while it reads never
    touch a measured process.
    """
    from policyengine_us.reforms.reforms import (
        create_structural_reforms_from_parameters,
    )
    from policyengine_us.system import DEFAULT_START_DATE, CountryTaxBenefitSystem

    # As a simulation calls it while it is built: with its system's
    # parameters, from the default start date.
    system = CountryTaxBenefitSystem()
    paths = parameter_paths_read(
        create_structural_reforms_from_parameters,
        system.parameters,
        DEFAULT_START_DATE,
    )
    results = {}
    for name, reform in reforms.items():
        read_paths = sorted(
            {read for read in paths for changed in reform if overlaps(read, changed)}
        )
        results[name] = {"measurable": not read_paths, "paths_read": read_paths}
    return {"paths_read_count": len(paths), "reforms": results}


def stand_in_report() -> None:
    """The report policyengine-us would give with no structural reform applied."""
    from policyengine_us.system import CountryTaxBenefitSystem

    from policyengine_core.reforms.structural_reform_report import (
        StructuralReformReport,
    )

    CountryTaxBenefitSystem.structural_reform_report = lambda self: (
        StructuralReformReport()
    )


# ----- Households ----- #


def made_up_frame(copies: int, households_module: str):
    """The 2.4 · 3 households, ``copies`` times, as a DataFrame.

    As 2.4 · 3's ``cases_us_scale.cases`` builds it (lines 7 to 34): 357
    households (seven kinds in each of the 51 states), entered ``copies``
    times with incomes raised by 0 to 19%.
    """
    import pandas as pd
    from policyengine_us import Simulation

    specification = importlib.util.spec_from_file_location(
        "us_households", households_module
    )
    homes = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(homes)
    situation = homes.everyone_everywhere(YEAR)
    source = Simulation(situation=situation)
    frame = source.to_input_dataframe()
    frame[f"person_id__{YEAR}"] = np.arange(len(frame))
    sizes = {"person": len(frame)}
    for key, population in source.populations.items():
        if key == "person":
            continue
        sizes[key] = population.count
        frame[f"{key}_id__{YEAR}"] = population.members_entity_id
        frame[f"person_{key}_id__{YEAR}"] = population.members_entity_id
    frame[f"household_weight__{YEAR}"] = 1_000.0
    # to_input_dataframe leaves the state out, and policyengine-us then
    # defaults to California.
    frame[f"state_code_str__{YEAR}"] = np.asarray(
        source.calculate("state_code_str", YEAR)
    ).astype(str)[source.populations["household"].members_entity_id]
    parts = []
    for copy_number in range(copies):
        part = frame.copy()
        for column in part.columns:
            name = column.split("__")[0]
            if name.endswith("_id"):
                key = name[:-3]
                key = key.removeprefix("person_")
                part[column] = part[column] + copy_number * sizes[key]
            elif "income" in name and part[column].dtype.kind == "f":
                part[column] = np.round(
                    part[column] * (1 + 0.01 * (copy_number % 40)), 2
                )
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


class HouseholdSet:
    """A set of households, and how to build a simulation over it."""

    def __init__(self, name: str, specification: str, households_module: str):
        self.name = name
        kind, _, value = specification.partition(":")
        self.kind = kind
        if kind == "made-up":
            self.copies = int(value)
            self.frame = made_up_frame(self.copies, households_module)
            self.description = (
                f"2.4 · 3's 357 made-up households, {self.copies} times "
                "(cases_us_scale.py)"
            )
        elif kind == "file":
            self.file = value
            self.description = value
        else:
            message = (
                f"Unknown set {specification!r}: give made-up:COPIES or file:PATH."
            )
            raise ValueError(message)

    def build(self, reform: dict | None):
        from policyengine_us import Microsimulation

        if self.kind == "made-up":
            return Microsimulation(dataset=self.frame.copy(), reform=reform)
        return Microsimulation(dataset=self.file, reform=reform)


def calculate_outputs(simulation, keep: bool = False) -> tuple[dict, dict]:
    """Calculate .py's 29 outputs for 2026, as ``run_once.py`` does."""
    outputs, failures = {}, {}
    for entity, name in OUTPUT_ORDER:
        try:
            values = simulation.calculate(name, YEAR, map_to=entity)
            if keep:
                outputs[name] = np.asarray(getattr(values, "values", values))
        except Exception as error:  # noqa: BLE001
            failures[name] = f"{type(error).__name__}: {error}"[:300]
    return outputs, failures


# ----- One set ----- #


def load_reforms(reforms_file: str) -> tuple[dict, list[str]]:
    with open(reforms_file) as handle:
        loaded = json.load(handle)
    reforms = {name: entry["reform"] for name, entry in loaded.items()}
    counted = list(reforms)
    reforms[CONTROL_NAME] = CONTROL_REFORM
    return reforms, counted


def result_path(output: Path, set_name: str, reform_name: str) -> Path:
    return output / f"{set_name}-{reform_name}.json"


def write_json(target: Path, content: dict) -> None:
    temporary = target.with_name(target.name + ".tmp")
    with open(temporary, "w") as handle:
        json.dump(content, handle, indent=1, default=str)
    os.replace(temporary, target)


def versions(arguments) -> dict:
    from importlib import metadata

    return {
        "policyengine_core_commit": arguments.core_commit,
        "policyengine_us_commit": arguments.us_commit,
        "policyengine_core_version": metadata.version("policyengine-core"),
        "policyengine_us_version": metadata.version("policyengine-us"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "dataset_sha256": arguments.dataset_sha256,
    }


def seeding_state(simulation, outcome, stop_reasons: StopReasons) -> dict:
    source = simulation.__dict__.get("_seed_source")
    state = {
        "used": outcome.used,
        "reason": outcome.reason,
        "reusable": outcome.reusable,
        "conditional": outcome.conditional,
        "flagged": outcome.flagged,
        "recomputed": outcome.recomputed,
        "stopped": bool(source is not None and source.stopped),
        "stop_reasons": list(stop_reasons.messages),
        "change_d_stores": 0
        if source is None
        else sum(source.ancestor_stores.values()),
        # Processor seconds change D spent checking inputs (``_inputs_reach``).
        "change_d_input_check_seconds": 0.0
        if source is None
        else round(source.input_check_seconds, 4),
    }
    if source is not None:
        state["change_d_on"] = source._ancestor_reads is not None
    return state


def run_instrumented(household_set, reform, mode, seeds_file, stop_reasons) -> dict:
    """One untimed run with every branch kept and calculations counted."""
    from policyengine_core.simulations import Seeds
    from policyengine_core.simulations.seeds import SeedSource

    run: dict = {}
    seeds = None
    if mode != "full":
        SeedSource._values_from_ancestors = mode == "seeded_d_on"
        seeds = Seeds.load(seeds_file)
    simulation = household_set.build(reform)
    outcome = None
    if seeds is not None:
        stop_reasons.messages.clear()
        outcome = simulation.attach_seeds(seeds)
    kept: list = []
    keep_existing_branches(simulation, kept)
    run["branches_before_calculating"] = ["/".join(path) for path, _, _ in kept]
    with (
        keeping_branches(kept),
        simulation.count_calculations(peak_memory=False) as counts,
    ):
        run["outputs"], run["failures"] = calculate_outputs(simulation, keep=True)
    run["formulas_by_branch"] = formulas_by_branch(counts)
    run["formula_runs"] = sum(
        entry["formula_runs"] for entry in run["formulas_by_branch"].values()
    )
    run["formula_seconds"] = round(
        sum(entry["formula_seconds"] for entry in run["formulas_by_branch"].values()), 4
    )
    run["current_law_copy_seconds"] = round(
        current_law_copy_seconds(run["formulas_by_branch"], simulation.branch_name), 4
    )
    run["branches_made"] = dict(
        collections.Counter("/".join(branch_path) for branch_path, _, _ in kept)
    )
    if outcome is not None:
        run["seeding"] = seeding_state(simulation, outcome, stop_reasons)
    run["stored"] = stored_values(simulation, kept)
    run["members"] = members_of(simulation, kept)
    run["source"] = simulation.__dict__.get("_seed_source")
    run["simulation"] = simulation
    return run


def run_timed(household_set, reform, mode, seeds_file, stop_reasons) -> dict:
    """One timed run: each part between ``gc.collect(); gc.disable()`` and ``gc.enable()``."""
    from policyengine_core.simulations import Seeds
    from policyengine_core.simulations.seeds import SeedSource

    parts = {}
    outcome = None
    if mode != "full":
        SeedSource._values_from_ancestors = mode == "seeded_d_on"
        seeds, parts["load"] = timed(lambda: Seeds.load(seeds_file))
    simulation, parts["build"] = timed(lambda: household_set.build(reform))
    if mode != "full":
        stop_reasons.messages.clear()
        outcome, parts["attach"] = timed(lambda: simulation.attach_seeds(seeds))
    (_, failures), parts["calculate"] = timed(lambda: calculate_outputs(simulation))
    run = {
        "parts": parts,
        "total": {
            "wall": round(sum(part["wall"] for part in parts.values()), 4),
            "processor": round(sum(part["processor"] for part in parts.values()), 4),
        },
        "failures": failures,
    }
    if outcome is not None:
        run["seeding"] = seeding_state(simulation, outcome, stop_reasons)
    return run


def measure_reform(
    arguments,
    household_set,
    reform_name,
    reform,
    counted,
    seeds_file,
    stop_reasons,
    common,
) -> dict:
    result = dict(common)
    result.update(
        {
            "reform": reform_name,
            "counted": counted,
            "reform_parameters": reform,
        }
    )
    # The untimed repeat: every array compared.
    full_run = run_instrumented(household_set, reform, "full", None, stop_reasons)
    result["households"] = int(full_run["simulation"].populations["household"].count)
    result["people"] = int(full_run["simulation"].populations["person"].count)
    instrumented = {
        "full": {
            key: full_run[key]
            for key in (
                "failures",
                "formula_runs",
                "formula_seconds",
                "current_law_copy_seconds",
                "branches_made",
                "branches_before_calculating",
                "formulas_by_branch",
            )
        }
    }
    comparisons = {}
    for mode in SEEDED_MODES:
        seeded_run = run_instrumented(
            household_set, reform, mode, seeds_file, stop_reasons
        )
        instrumented[mode] = {
            key: seeded_run[key]
            for key in (
                "failures",
                "formula_runs",
                "formula_seconds",
                "current_law_copy_seconds",
                "branches_made",
                "branches_before_calculating",
                "formulas_by_branch",
                "seeding",
            )
        }
        comparisons[mode] = compare_runs(full_run, seeded_run, seeded_run["source"])
        del seeded_run
        gc.collect()
    del full_run
    gc.collect()
    result["untimed_repeat"] = instrumented
    result["comparison"] = comparisons
    result["differences"] = {
        mode: comparisons[mode]["differences"] for mode in SEEDED_MODES
    }
    if reform_name == WIRING_REFORM:
        seeded = instrumented["seeded_d_off"]
        result["wiring_check"] = {
            "full_formula_runs": instrumented["full"]["formula_runs"],
            "seeded_d_off_formula_runs": seeded["formula_runs"],
            "seeded_d_off_used": seeded["seeding"]["used"],
            "passed": bool(
                not seeded["seeding"]["used"]
                or seeded["formula_runs"] < instrumented["full"]["formula_runs"]
            ),
        }

    # The timed repeats, the order of the modes rotated in each.
    timed_runs: dict[str, list] = {mode: [] for mode in MODES}
    for repeat in range(arguments.repeats):
        for mode in rotated(repeat):
            run = run_timed(household_set, reform, mode, seeds_file, stop_reasons)
            run["repeat"] = repeat
            run["order"] = list(rotated(repeat))
            timed_runs[mode].append(run)
            gc.collect()
    result["timed"] = {}
    for mode, runs in timed_runs.items():
        part_names = list(runs[0]["parts"]) if runs else []
        result["timed"][mode] = {
            "repeats": runs,
            "total": {
                measure: summary_of([run["total"][measure] for run in runs])
                for measure in ("processor", "wall")
            },
            "parts": {
                part: {
                    measure: summary_of([run["parts"][part][measure] for run in runs])
                    for measure in ("processor", "wall")
                }
                for part in part_names
            },
        }
    full_median = result["timed"]["full"]["total"]["processor"]["median"]
    result["processor_share_of_full"] = {
        mode: (
            round(
                result["timed"][mode]["total"]["processor"]["median"] / full_median, 4
            )
            if full_median
            else None
        )
        for mode in SEEDED_MODES
    }
    return result


def run_set(arguments) -> int:
    warnings.filterwarnings("ignore")
    stop_reasons = StopReasons()
    seeds_logger = logging.getLogger("policyengine_core.simulations.seeds")
    seeds_logger.addHandler(stop_reasons)
    # Whatever level a country package gives the root logger, the warnings
    # ``SeedSource.stop`` logs reach the handler.
    seeds_logger.setLevel(logging.WARNING)
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    reforms, counted = load_reforms(arguments.reforms)
    missing = [
        name
        for name in reforms
        if not result_path(output, arguments.set_name, name).exists()
    ]
    if not missing:
        print(f"{arguments.set_name}: every reform's file exists", flush=True)
        return 0
    started = {
        "load_at_start": round(os.getloadavg()[0], 2),
        "load_wait_seconds": arguments.load_wait_seconds_spent,
        "started_at_or_above_limit": arguments.load_at_start >= arguments.load_limit
        if arguments.load_at_start is not None
        else None,
        "load_limit": arguments.load_limit,
        "driver_load_at_start": arguments.load_at_start,
    }

    import policyengine_us  # noqa: F401

    import policyengine_core  # noqa: F401  (imported here, untimed)

    checked = subprocess.run(
        [
            sys.executable,
            "-I",
            __file__,
            "structural-check",
            "--reforms",
            arguments.reforms,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stand_in_check = json.loads(checked.stdout.strip().splitlines()[-1])
    stand_in_report()
    household_set = HouseholdSet(
        arguments.set_name, arguments.set_specification, arguments.households_module
    )
    common = {
        "set": arguments.set_name,
        "set_description": household_set.description,
        "year": YEAR,
        "outputs": [name for _, name in OUTPUT_ORDER],
        "versions": versions(arguments),
        "machine": started,
        "structural_reform_check": stand_in_check,
    }

    # Warm-up: one full run of the first reform, untimed.
    first_reform = next(iter(reforms.values()))
    warm_up = household_set.build(first_reform)
    calculate_outputs(warm_up)
    del warm_up
    gc.collect()

    # The recorded run without a reform: timed and reported, not counted.
    from policyengine_core.simulations import export_seeds, record_for_seeds

    seeds_file = Path(arguments.work) / f"{arguments.set_name}.seeds.h5"
    seeds_file.parent.mkdir(parents=True, exist_ok=True)
    recorded_parts = {}
    baseline, recorded_parts["build"] = timed(lambda: household_set.build(None))

    def recorded_calculation():
        with record_for_seeds(baseline) as recorder:
            _, failures = calculate_outputs(baseline)
        return recorder, failures

    (recorder, recorded_failures), recorded_parts["calculate_recorded"] = timed(
        recorded_calculation
    )
    record, recorded_parts["record"] = timed(recorder.record)
    seeds, recorded_parts["export"] = timed(
        lambda: export_seeds(baseline, record, source_run_id=arguments.set_name)
    )
    _, recorded_parts["save"] = timed(lambda: seeds.save(seeds_file))
    common["recorded_run"] = {
        "parts": recorded_parts,
        "failures": recorded_failures,
        "saved_values": len(seeds.arrays),
        "saved_file_bytes": seeds_file.stat().st_size,
        "saved_megabytes_in_memory": round(
            sum(array.nbytes for array in seeds.arrays.values()) / 1e6, 1
        ),
        "recorded_keys": len(record.keys),
        "branch_creations": {
            "/".join(branch_path): count
            for branch_path, count in record.branch_creations.items()
        },
    }
    del baseline, recorder, record, seeds
    gc.collect()
    print(
        f"{arguments.set_name}: recorded run done, "
        f"{common['recorded_run']['saved_file_bytes'] / 1e6:.0f} MB saved",
        flush=True,
    )

    # The reform the wiring check reads goes first, so that a failed check
    # stops the set before any other reform's file is written.
    in_order = sorted(reforms.items(), key=lambda item: item[0] != WIRING_REFORM)
    for reform_name, reform in in_order:
        target = result_path(output, arguments.set_name, reform_name)
        if target.exists():
            continue
        if not stand_in_check["reforms"][reform_name]["measurable"]:
            result = dict(common)
            result.update(
                {
                    "reform": reform_name,
                    "counted": reform_name in counted,
                    "reform_parameters": reform,
                    "not_measurable": "create_structural_reforms_from_parameters "
                    "reads one of its parameter paths, so the empty "
                    "structural-reform report cannot stand in",
                }
            )
            if reform_name == WIRING_REFORM:
                # Under another name, so that a restart does not skip it.
                write_json(target.with_name(target.name + ".wiring-not-run"), result)
                print("Wiring check not run: its reform is not measurable.", flush=True)
                return WIRING_NOT_RUN_EXIT
            write_json(target, result)
            continue
        try:
            result = measure_reform(
                arguments,
                household_set,
                reform_name,
                reform,
                reform_name in counted,
                seeds_file,
                stop_reasons,
                common,
            )
        except Exception:  # noqa: BLE001
            result = dict(common)
            result.update(
                {
                    "reform": reform_name,
                    "counted": reform_name in counted,
                    "error": traceback.format_exc()[-4000:],
                }
            )
            error_target = target.with_name(target.name + ".error")
            write_json(error_target, result)
            print(
                f"{arguments.set_name} {reform_name}: error, see {error_target}",
                flush=True,
            )
            if reform_name == WIRING_REFORM:
                # No other reform is measured without the check.
                return WIRING_NOT_RUN_EXIT
            continue
        wiring_failed = (
            reform_name == WIRING_REFORM and not result["wiring_check"]["passed"]
        )
        # A failed check's file goes under another name, so that a start
        # after a fix does not skip the reform.
        write_json(
            target.with_name(target.name + ".wiring-failed")
            if wiring_failed
            else target,
            result,
        )
        timed_summary = {
            mode: result["timed"][mode]["total"]["processor"]["median"]
            for mode in MODES
        }
        failures = {
            mode: len(result["untimed_repeat"][mode]["failures"]) for mode in MODES
        }
        print(
            f"{arguments.set_name} {reform_name}: processor medians {timed_summary}, "
            f"differences {result['differences']}, outputs failed {failures}",
            flush=True,
        )
        if wiring_failed:
            print(
                "Wiring check failed: seeded with change D off ran as many formulas "
                "as the full run.",
                flush=True,
            )
            return WIRING_FAILED_EXIT
    return 0


# ----- Peak memory ----- #


def peak(arguments) -> int:
    warnings.filterwarnings("ignore")
    target = result_path(Path(arguments.output), arguments.set_name, arguments.reform)
    if not target.exists():
        print(f"No results file {target}", flush=True)
        return 3
    with open(target) as handle:
        existing = json.load(handle)
    if arguments.mode in existing.get("peak_memory", {}):
        return 0
    if existing.get("not_measurable"):
        return 0
    reforms, _ = load_reforms(arguments.reforms)
    reform = reforms[arguments.reform]
    load_before = round(os.getloadavg()[0], 2)
    import policyengine_us  # noqa: F401

    from policyengine_core.simulations import Seeds
    from policyengine_core.simulations.seeds import SeedSource

    stand_in_report()
    household_set = HouseholdSet(
        arguments.set_name, arguments.set_specification, arguments.households_module
    )
    seeds = None
    if arguments.mode != "full":
        SeedSource._values_from_ancestors = arguments.mode == "seeded_d_on"
        seeds = Seeds.load(Path(arguments.work) / f"{arguments.set_name}.seeds.h5")
    simulation = household_set.build(reform)
    used = None
    if seeds is not None:
        used = simulation.attach_seeds(seeds).used
    _, failures = calculate_outputs(simulation)
    peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with open(target) as handle:
        existing = json.load(handle)
    existing.setdefault("peak_memory", {})[arguments.mode] = {
        "ru_maxrss_bytes": int(peak_bytes),
        "gibibytes": round(peak_bytes / 2**30, 3),
        "seeds_used": used,
        "failures": failures,
        "load_before": load_before,
        "load_after": round(os.getloadavg()[0], 2),
    }
    write_json(target, existing)
    print(
        f"peak {arguments.set_name} {arguments.reform} {arguments.mode}: "
        f"{peak_bytes / 2**30:.2f} GiB",
        flush=True,
    )
    return 0


# ----- The driver ----- #


def wait_for_load(limit: float, longest: float, every: float) -> tuple[float, float]:
    """Wait until the one-minute load average is below ``limit``, at most ``longest`` seconds."""
    waited = 0.0
    load = os.getloadavg()[0]
    while load >= limit and waited < longest:
        time.sleep(every)
        waited += every
        load = os.getloadavg()[0]
    return load, waited


def shared_arguments(arguments) -> list[str]:
    return [
        "--output",
        arguments.output,
        "--work",
        arguments.work,
        "--reforms",
        arguments.reforms,
        "--households-module",
        arguments.households_module,
        "--core-commit",
        arguments.core_commit,
        "--us-commit",
        arguments.us_commit,
        "--dataset-sha256",
        arguments.dataset_sha256,
    ]


def run_all(arguments) -> int:
    reforms, _ = load_reforms(arguments.reforms)
    sets = [specification.split("=", 1) for specification in arguments.set]
    for set_name, set_specification in sets:
        if all(
            result_path(Path(arguments.output), set_name, name).exists()
            for name in reforms
        ):
            continue
        load, waited = wait_for_load(
            arguments.load_limit,
            arguments.load_wait_seconds,
            arguments.load_check_seconds,
        )
        repeats = (
            arguments.made_up_repeats
            if set_specification.startswith("made-up:")
            else arguments.file_repeats
        )
        command = [
            sys.executable,
            "-I",
            __file__,
            "run-set",
            "--set-name",
            set_name,
            "--set-specification",
            set_specification,
            "--repeats",
            str(repeats),
            "--load-limit",
            str(arguments.load_limit),
            "--load-at-start",
            str(load),
            "--load-wait-seconds-spent",
            str(waited),
            *shared_arguments(arguments),
        ]
        print(
            f"{time.strftime('%H:%M:%S')} starting {set_name} (load {load:.2f}, "
            f"waited {waited:.0f} s)",
            flush=True,
        )
        completed = subprocess.run(command, check=False)
        if completed.returncode in {WIRING_FAILED_EXIT, WIRING_NOT_RUN_EXIT}:
            print("Stopping: the wiring check failed or could not run.", flush=True)
            return completed.returncode
        if completed.returncode != 0:
            print(f"{set_name} ended with exit code {completed.returncode}", flush=True)
    if arguments.peak_set:
        peak_specification = dict(sets)[arguments.peak_set]
        for reform_name in reforms:
            for mode in MODES:
                command = [
                    sys.executable,
                    "-I",
                    __file__,
                    "peak",
                    "--set-name",
                    arguments.peak_set,
                    "--set-specification",
                    peak_specification,
                    "--reform",
                    reform_name,
                    "--mode",
                    mode,
                    *shared_arguments(arguments),
                ]
                completed = subprocess.run(command, check=False)
                if completed.returncode != 0:
                    print(
                        f"peak {reform_name} {mode} ended with exit code "
                        f"{completed.returncode}",
                        flush=True,
                    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def add_shared(command) -> None:
        command.add_argument("--output", required=True, help="the results folder")
        command.add_argument(
            "--work", required=True, help="the folder for each set's saved seeds file"
        )
        command.add_argument("--reforms", required=True, help="1.4 · 5's reforms.json")
        command.add_argument(
            "--households-module",
            required=True,
            help="2.4 · 3's us_households.py, for made-up sets",
        )
        command.add_argument("--core-commit", required=True)
        command.add_argument("--us-commit", required=True)
        command.add_argument("--dataset-sha256", required=True)

    one_set = commands.add_parser("run-set")
    add_shared(one_set)
    one_set.add_argument("--set-name", required=True)
    one_set.add_argument("--set-specification", required=True)
    one_set.add_argument("--repeats", type=int, required=True)
    one_set.add_argument("--load-limit", type=float, default=4.0)
    one_set.add_argument("--load-at-start", type=float, default=None)
    one_set.add_argument("--load-wait-seconds-spent", type=float, default=None)

    memory = commands.add_parser("peak")
    add_shared(memory)
    memory.add_argument("--set-name", required=True)
    memory.add_argument("--set-specification", required=True)
    memory.add_argument("--reform", required=True)
    memory.add_argument("--mode", choices=MODES, required=True)

    driver = commands.add_parser("all")
    add_shared(driver)
    driver.add_argument(
        "--set",
        action="append",
        required=True,
        help="NAME=made-up:COPIES or NAME=file:PATH, in the order to run them",
    )
    driver.add_argument("--made-up-repeats", type=int, default=5)
    driver.add_argument("--file-repeats", type=int, default=3)
    driver.add_argument("--peak-set", default=None)
    driver.add_argument("--load-limit", type=float, default=4.0)
    driver.add_argument("--load-wait-seconds", type=float, default=600.0)
    driver.add_argument("--load-check-seconds", type=float, default=30.0)

    structural = commands.add_parser("structural-check")
    structural.add_argument("--reforms", required=True, help="1.4 · 5's reforms.json")

    arguments = parser.parse_args()
    if arguments.command == "structural-check":
        warnings.filterwarnings("ignore")
        reforms, _ = load_reforms(arguments.reforms)
        print(json.dumps(structural_reform_check(reforms)), flush=True)
        return 0
    if arguments.command == "run-set":
        return run_set(arguments)
    if arguments.command == "peak":
        return peak(arguments)
    return run_all(arguments)


if __name__ == "__main__":
    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Every result is written by now; freeing large simulations at
    # interpreter shutdown measures nothing.
    os._exit(exit_code)
