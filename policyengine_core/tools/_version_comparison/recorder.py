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
``compare.array_difference``. :func:`_same_array` applies the same rule
within one process, to leave out arrays a branch or clone repeats.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import importlib
import inspect
import json
import math
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

RECORD_FORMAT = 1
CURRENT_LAW = "current law"
# The arrays a record lists for a household run keep their values; a
# population run keeps a digest and a summary of each array instead.
SUMMARY_KEYS = ("count", "sum", "minimum", "maximum", "nan_count", "nonzero_count")
_MEMORY_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


# Exact, JSON-safe forms of values


def canonical(value):
    """A JSON form of a parameter, metadata or array element value that keeps it exact.

    Floats keep their ``repr``, which reads back to the same float. JSON has no
    NaN or infinity, so those are written as ``{"float": "nan"}``. Anything
    else that is not a JSON type is written as its ``repr`` without memory
    addresses.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return {"float": repr(value)}
        return value
    if isinstance(value, dict):
        return {str(key): canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(item) for item in value]
    if isinstance(value, np.ndarray):
        return [canonical(item) for item in value.tolist()]
    if isinstance(value, (set, frozenset)):
        # A set's order depends on the process's string hashing.
        return sorted((canonical(item) for item in value), key=canonical_text)
    return {"repr": _MEMORY_ADDRESS.sub("", repr(value))}


def canonical_text(value) -> str:
    """The text two canonical values are compared by: 1 and 1.0, or 0.0 and
    -0.0, differ here though Python's ``==`` calls them equal.
    """
    return json.dumps(value, sort_keys=True)


def _digest(*parts) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part if isinstance(part, bytes) else str(part).encode())
        digest.update(b"\0")
    return digest.hexdigest()


def describe_array(values, keep_values: bool = False) -> dict:
    """Describe an array for the comparison.

    ``digest`` decides equality: it covers the data type, the shape and the
    bytes, so NaN matches NaN only with the same bits, and -0.0 differs from
    0.0. Enum arrays are compared by member name, whatever their indices; text
    and object arrays by their elements' values. ``value_digest`` leaves the
    data type out, so a data-type change with equal values can be told apart.
    """
    possible_values = getattr(values, "possible_values", None)
    if possible_values is not None and hasattr(values, "decode_to_str"):
        names = [str(name) for name in np.asarray(values.decode_to_str()).tolist()]
        shape = list(np.shape(values))
        text = canonical_text(names)
        description = {
            "kind": "enum",
            "dtype": "enum",
            "shape": shape,
            "digest": _digest("enum", shape, text),
            "value_digest": _digest("enum", shape, text),
            "summary": {"count": len(names)},
        }
        if keep_values:
            description["values"] = names
        return description

    array = np.asarray(values)
    shape = list(array.shape)
    if array.dtype.kind in "biufc":
        contiguous = np.ascontiguousarray(array)
        as_float = (
            contiguous.astype(np.float64) if array.dtype.kind != "c" else contiguous
        )
        description = {
            "kind": "number",
            "dtype": array.dtype.str,
            "shape": shape,
            "digest": _digest(array.dtype.str, shape, contiguous.tobytes()),
            "value_digest": _digest(
                "number", shape, np.ascontiguousarray(as_float).tobytes()
            ),
            "summary": _numeric_summary(array),
        }
    else:
        elements = canonical(array.tolist())
        text = canonical_text(elements)
        description = {
            "kind": "other",
            "dtype": array.dtype.str,
            "shape": shape,
            "digest": _digest(array.dtype.str, shape, text),
            "value_digest": _digest("other", shape, canonical_text(_as_text(elements))),
            "summary": {"count": int(array.size)},
        }
    if keep_values:
        description["values"] = canonical(array.tolist())
    return description


def _as_text(elements):
    if isinstance(elements, list):
        return [_as_text(element) for element in elements]
    return elements if isinstance(elements, str) else canonical_text(elements)


def _numeric_summary(array: np.ndarray) -> dict:
    if array.size == 0:
        return {"count": 0}
    values = array.astype(np.float64) if array.dtype.kind in "biu" else array
    if array.dtype.kind == "c":
        return {"count": int(array.size)}
    finite = values[~np.isnan(values)]
    return {
        "count": int(array.size),
        "sum": canonical(float(np.sum(finite))),
        "minimum": canonical(float(np.min(finite))) if finite.size else None,
        "maximum": canonical(float(np.max(finite))) if finite.size else None,
        "nan_count": int(np.isnan(values).sum()),
        "nonzero_count": int(np.count_nonzero(array)),
    }


def describe_error(error: BaseException) -> dict:
    return {
        "type": type(error).__name__,
        "message": _MEMORY_ADDRESS.sub("", str(error)),
    }


# Parameters and variable definitions


def _parameter_leaves(node, path: str):
    """``(path, parameter)`` for every parameter with dated values below
    ``node``, scale brackets included (``a.b[0].c``).

    Parameters are named by their path in the tree, not their ``name``: a
    country package may keep a copy of a node under another path whose
    parameters keep the original names. Nodes are told apart by class, since
    a node may have a child named ``brackets`` or ``values_list``.
    """
    from policyengine_core.parameters import Parameter, ParameterNode, ParameterScale

    if isinstance(node, ParameterScale):
        for index, bracket in enumerate(node.brackets):
            yield from _parameter_leaves(bracket, f"{path}[{index}]")
    elif isinstance(node, Parameter):
        yield path, node
    elif isinstance(node, ParameterNode):
        for name, child in list(node.children.items()):
            yield from _parameter_leaves(child, f"{path}.{name}" if path else name)


def _system_parameter_leaves(system):
    """Every parameter of a system, without the ``baseline`` copy of the
    unreformed parameters that core adds at the root.
    """
    for name, child in list(system.parameters.children.items()):
        if name != "baseline":
            yield from _parameter_leaves(child, name)


def record_parameters(system) -> dict:
    """Each parameter's dated values (latest first, as core keeps them), its
    uprating, and its other metadata.
    """
    record = {}
    for path, parameter in _system_parameter_leaves(system):
        metadata = dict(getattr(parameter, "metadata", None) or {})
        try:
            values = [
                [value_at_instant.instant_str, canonical(value_at_instant.value)]
                for value_at_instant in parameter.values_list
            ]
        except Exception as error:
            # A country package may keep a removed parameter that raises when
            # read. Its values are recorded as missing, and the error with its
            # metadata, so a reworded message is listed but not counted.
            values = None
            metadata["unreadable"] = describe_error(error)
        record[path] = {
            "values": values,
            "uprating": canonical(metadata.get("uprating")),
            "metadata": canonical(metadata),
        }
    return record


def _callable_name(value):
    if value is None or isinstance(value, str):
        return value
    return (
        getattr(value, "__name__", None)
        or getattr(value, "name", None)
        or canonical(value)
    )


def _period_unit(variable) -> str:
    unit = variable.definition_period
    return str(getattr(unit, "value", unit))


_formula_sources: dict = {}


def _formula_source_digest(formula):
    key = id(formula)
    cached = _formula_sources.get(key)
    if cached is not None and cached[0] is formula:
        return cached[1]
    try:
        digest = _digest(inspect.getsource(formula))
    except (OSError, TypeError):
        digest = None
    _formula_sources[key] = (formula, digest)
    return digest


def record_variables(system) -> dict:
    """Each variable's definition, split into what decides its values
    (``definition``) and what only describes it (``description``) or is its
    code (``formula_source``).
    """
    record = {}
    for name, variable in system.variables.items():
        possible_values = getattr(variable, "possible_values", None)
        default_value = getattr(variable, "default_value", None)
        if possible_values is not None and hasattr(default_value, "name"):
            default_value = default_value.name
        end = getattr(variable, "end", None)
        formulas = getattr(variable, "formulas", None) or {}
        record[name] = {
            "definition": {
                "entity": variable.entity.key,
                "definition_period": _period_unit(variable),
                "value_type": getattr(
                    variable.value_type, "__name__", str(variable.value_type)
                ),
                "default_value": canonical(default_value),
                "possible_values": (
                    [member.name for member in possible_values]
                    if possible_values is not None
                    else None
                ),
                "max_length": canonical(getattr(variable, "max_length", None)),
                "unit": canonical(getattr(variable, "unit", None)),
                "quantity_type": canonical(getattr(variable, "quantity_type", None)),
                "adds": canonical(getattr(variable, "adds", None)),
                "subtracts": canonical(getattr(variable, "subtracts", None)),
                "defined_for": _callable_name(getattr(variable, "defined_for", None)),
                "uprating": canonical(getattr(variable, "uprating", None)),
                "end": None if end is None else str(end),
                "is_neutralized": bool(getattr(variable, "is_neutralized", False)),
                "set_input": _callable_name(getattr(variable, "set_input", None)),
                "calculate_output": _callable_name(
                    getattr(variable, "calculate_output", None)
                ),
                "min_value": canonical(getattr(variable, "min_value", None)),
                "max_value": canonical(getattr(variable, "max_value", None)),
                "formula_start_dates": [str(start) for start in formulas.keys()],
            },
            "description": {
                "label": canonical(getattr(variable, "label", None)),
                "documentation": canonical(getattr(variable, "documentation", None)),
                "reference": canonical(getattr(variable, "reference", None)),
                "metadata": canonical(getattr(variable, "metadata", None)),
            },
            "formula_source": {
                str(start): _formula_source_digest(formula)
                for start, formula in formulas.items()
            },
        }
    return record


def _changes_from(baseline: dict, other: dict) -> dict:
    """What ``other`` changes from ``baseline``: its entries that differ, and
    the keys it lacks. A reformed system is recorded this way, so a record
    holds one full tree per side.
    """
    return {
        "changed": {
            key: value
            for key, value in other.items()
            if canonical_text(baseline.get(key)) != canonical_text(value)
        },
        "removed": sorted(set(baseline) - set(other)),
    }


def _system_changes(parameters: dict, variables: dict, system) -> dict:
    return {
        "error": None,
        "parameters": _changes_from(parameters, record_parameters(system)),
        "variables": _changes_from(variables, record_variables(system)),
    }


def _record_built_system(parameters: dict, variables: dict, build) -> dict:
    """What the system ``build()`` returns changes from the baseline's
    records, or the error building it raised. The system is dropped before
    this returns, so a job holds one reformed system at a time.
    """
    try:
        recorded = _system_changes(parameters, variables, build())
    except Exception as error:
        recorded = {"error": describe_error(error)}
    # A country package's system can hold the simulation that built it in a
    # reference cycle; collect it now rather than letting systems pile up.
    gc.collect()
    return recorded


def record_systems(baseline_system, reform_systems=None, switch_systems=None) -> dict:
    """The baseline system's parameters and variables in full, and for each
    reformed system what it changes from the baseline. A value in
    ``reform_systems`` or ``switch_systems`` may be the exception raised while
    building that system.
    """
    parameters = record_parameters(baseline_system)
    variables = record_variables(baseline_system)

    def changes(systems):
        recorded = {}
        for name, system in (systems or {}).items():
            if isinstance(system, BaseException):
                recorded[name] = {"error": describe_error(system)}
                continue
            recorded[name] = _system_changes(parameters, variables, system)
        return recorded

    return {
        "kind": "systems",
        "baseline": {"parameters": parameters, "variables": variables},
        "reforms": changes(reform_systems),
        "switches": changes(switch_systems),
    }


def write_record(directory, name: str, data: dict) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(data, handle)
    return path


# Simulations


class _CloneLog:
    """Keeps each simulation ``Simulation.clone`` makes while installed, so
    branches a formula makes and drops are recorded too.
    """

    def __init__(self):
        from policyengine_core.simulations import Simulation

        self.simulation_class = Simulation
        self.clones: list = []

    def __enter__(self):
        original = self.original = self.simulation_class.clone
        clones = self.clones

        def clone(simulation, *args, **kwargs):
            copy = original(simulation, *args, **kwargs)
            clones.append(copy)
            return copy

        self.simulation_class.clone = clone
        return self

    def __exit__(self, *exception):
        self.simulation_class.clone = self.original


# The key under which a simulation records which of its stored arrays were
# left out for equalling the first simulation's (see ``_record_holders``).
EQUAL_TO_FIRST = "arrays equal to the first simulation's"


def _same_array(left, right) -> bool:
    """Whether two arrays held in this process are equal by the equality rule
    of ``describe_array``, comparing bytes where it can instead of hashing.

    For fixed-size data types, equal type, shape and bytes is exactly what
    equal digests mean; enum arrays of one enum class have equal member names
    exactly when their indices are equal. Anything else falls back to the
    digests, so this can only be stricter than ``describe_array``.
    """
    if left is right:
        return True
    if type(left) is not type(right) or getattr(
        left, "possible_values", None
    ) is not getattr(right, "possible_values", None):
        return False
    left_array, right_array = np.asarray(left), np.asarray(right)
    if left_array.dtype != right_array.dtype or left_array.shape != right_array.shape:
        return False
    if left_array.dtype.kind in "biufcSU":
        return left_array.tobytes() == right_array.tobytes()
    return describe_array(left)["digest"] == describe_array(right)["digest"]


def _record_holders(
    simulation, label: str, arrays: dict, keep_values: bool, first_seen: dict
) -> None:
    """Record ``simulation``'s stored arrays under ``label``. ``first_seen``
    holds the array each earlier simulation stored for a variable, branch and
    period; an equal array is not recorded again (see
    ``record_simulation_arrays``), but its key is listed under
    ``EQUAL_TO_FIRST``, so which arrays a simulation stores is still
    compared.
    """
    stored_here: dict = {}
    equal_to_first: list = []
    for population in simulation.populations.values():
        for variable_name, holder in list(population._holders.items()):
            storage = getattr(holder, "_memory_storage", None)
            for storage_key, values in list(
                (getattr(storage, "_arrays", None) or {}).items()
            ):
                branch_name, _, period = str(storage_key).partition(":")
                key = f"{variable_name}|{branch_name}|{period}"
                stored_here[key] = values
                earlier = first_seen.get(key)
                if earlier is not None and _same_array(earlier, values):
                    equal_to_first.append(key)
                    continue
                first_seen.setdefault(key, values)
                arrays[f"{label}|{key}"] = describe_array(values, keep_values)
    if equal_to_first:
        listing = "\n".join(sorted(equal_to_first))
        arrays[f"{label}|{EQUAL_TO_FIRST}"] = {
            "kind": "keys",
            "dtype": "keys",
            "shape": [len(equal_to_first)],
            "digest": _digest("keys", listing),
            "value_digest": _digest("keys", listing),
            "summary": {"count": len(equal_to_first)},
        }
    # The fast cache keeps a second reference to most calculated arrays. An
    # entry is recorded only when it differs from the array this simulation
    # stores for the same variable and period, so one change is not reported
    # twice.
    branch_name = getattr(simulation, "branch_name", "default")
    for cache_key, values in list(
        (getattr(simulation, "_fast_cache", None) or {}).items()
    ):
        variable_name, period = cache_key
        stored = stored_here.get(f"{variable_name}|{branch_name}|{period}")
        if stored is None:
            # An eternal variable is cached under the period asked for but
            # stored for all time.
            stored = stored_here.get(f"{variable_name}|{branch_name}|ETERNITY")
        if stored is not None and _same_array(stored, values):
            continue
        arrays[f"{label}|{variable_name}|fast cache|{period}"] = describe_array(
            values, keep_values
        )


def record_simulation_arrays(root, clones=(), keep_values: bool = False) -> dict:
    """Every array stored in ``root``, in its branches and baseline, and in
    each clone that neither reaches, keyed ``simulation|variable|branch|period``.

    Branches are named by their path from the root; a clone nothing reaches
    by its branch name and the order it was made in.

    A branch or clone starts as a copy of the simulation it was made from, so
    most of its arrays equal ones already recorded. An array equal to the one
    the first simulation visited (the root, as a rule) stored for the same
    variable, branch and period is not recorded again. A difference between
    two versions still shows: as a changed array, or as an array recorded on
    one side only, where the other side's equals the root's.
    """
    arrays: dict = {}
    seen: set = set()
    first_seen: dict = {}

    def visit(simulation, label: str) -> None:
        if id(simulation) in seen:
            return
        seen.add(id(simulation))
        _record_holders(simulation, label, arrays, keep_values, first_seen)
        # The current-law copy first: a branch shares its parent's, and core
        # keeps it in ``branches`` in some versions and not in others, so it
        # is labelled ``<label>/baseline`` whichever branches there are.
        baseline = getattr(simulation, "baseline", None)
        if baseline is not None:
            visit(baseline, f"{label}/baseline")
        branches = getattr(simulation, "branches", None) or {}
        for name in sorted(branches):
            visit(branches[name], f"{label}/{name}")

    visit(root, "root")
    made: dict = {}
    for clone in clones:
        if id(clone) in seen:
            continue
        branch_name = getattr(clone, "branch_name", "default")
        made[branch_name] = made.get(branch_name, 0) + 1
        visit(clone, f"clone:{branch_name}#{made[branch_name]}")
    return arrays


def _calculate(simulation, variable_name: str, year: int):
    variable = simulation.tax_benefit_system.get_variable(variable_name)
    if variable is None:
        raise LookupError(f"{variable_name} is not a variable of this system")
    unit = _period_unit(variable)
    if unit == "eternity":
        return simulation.calculate(variable_name, "eternity")
    if unit == "year":
        return simulation.calculate(variable_name, str(year))
    return simulation.calculate_add(variable_name, str(year))


# Households


def situation_for_year(situation: dict, system, year: int) -> dict:
    """Date each value in a households file's situation for ``year``.

    A yearly variable's value is set for that year, a monthly variable's for
    each of its months, and an eternal variable's for all time. Role lists
    (``members``, ``parents`` and so on) and names the system does not know
    are kept as they are; building the simulation reports an unknown name.
    """
    entities_by_plural = {entity.plural: entity for entity in system.entities}
    dated = {}
    for plural, instances in situation.items():
        entity = entities_by_plural.get(plural)
        if entity is None or not isinstance(instances, dict):
            dated[plural] = instances
            continue
        role_keys = set()
        for role in getattr(entity, "roles", None) or []:
            role_keys.update({role.key, getattr(role, "plural", None) or role.key})
        dated[plural] = {}
        for instance_name, values in instances.items():
            dated_values = {}
            for key, value in (values or {}).items():
                variable = system.variables.get(key)
                if key in role_keys or variable is None or isinstance(value, dict):
                    dated_values[key] = value
                    continue
                unit = _period_unit(variable)
                if unit == "eternity":
                    dated_values[key] = {"ETERNITY": value}
                elif unit == "year":
                    dated_values[key] = {str(year): value}
                else:
                    dated_values[key] = {
                        f"{year}-{month:02d}": value for month in range(1, 13)
                    }
            dated[plural][instance_name] = dated_values
    return dated


def situation_for_years(situation: dict, system, years) -> dict:
    """Date each value in a households file's situation for every year in
    ``years``, as ``situation_for_year`` dates it for one.
    """
    merged: dict = {}
    for year in years:
        for plural, instances in situation_for_year(situation, system, year).items():
            if not isinstance(instances, dict):
                merged[plural] = instances
                continue
            merged_instances = merged.setdefault(plural, {})
            for instance_name, values in instances.items():
                merged_values = merged_instances.setdefault(instance_name, {})
                for key, value in values.items():
                    if isinstance(value, dict) and isinstance(
                        merged_values.get(key), dict
                    ):
                        merged_values[key] = {**merged_values[key], **value}
                    else:
                        merged_values[key] = value
    return merged


def _child(node, name: str):
    """A node's child, looked up among its children: a child named like a
    node attribute, such as ``parent``, is not reachable as an attribute.
    """
    children = getattr(node, "children", None)
    if isinstance(children, dict):
        if name not in children:
            raise LookupError(f"{getattr(node, 'name', '')!r} has no child {name!r}")
        return children[name]
    return getattr(node, name)


def _parameter_at_path(root, path: str):
    """The parameter at ``a.b[0].c``."""
    node = root
    for part in path.split("."):
        match = re.fullmatch(r"(?P<name>[^\[\]]+)\[(?P<index>\d+)\]", part)
        if match:
            node = _child(node, match["name"]).brackets[int(match["index"])]
        else:
            node = _child(node, part)
    return node


def reform_changes(reform: dict, baseline_parameters, years) -> dict:
    """The parameter changes a reform makes, in the form ``Reform.from_dict``
    reads. A ``scale`` entry sets each compared year to that year's baseline
    value, read at 1 January, times its factor.
    """
    changes = dict(reform.get("parameters") or {})
    for path, factor in (reform.get("scale") or {}).items():
        parameter = _parameter_at_path(baseline_parameters, path)
        changes[path] = {
            str(year): float(parameter(f"{year}-01-01")) * factor for year in years
        }
    return changes


def _default_system(package):
    instance = getattr(
        getattr(package, "Simulation", None),
        "default_tax_benefit_system_instance",
        None,
    )
    return instance if instance is not None else package.CountryTaxBenefitSystem()


def _household_variables(plan: dict, kind: str) -> list:
    households = plan.get("households") or {}
    names = list(households.get(f"{kind}_variables") or [])
    for name in plan.get("extra_variables") or []:
        if name not in names:
            names.append(name)
    return names


def _reform_for(plan: dict, reform_name, system):
    if reform_name is None:
        return None
    return reform_changes(
        plan["reforms"][reform_name], system.parameters, plan["years"]
    )


def _run_households(plan: dict, package, reform_name, names=None) -> dict:
    """Run each household (or each one in ``names``) in one simulation that
    holds its values for every compared year, calculating each year in turn.
    Building a country package's simulation can take longer than its
    calculations, so one simulation serves all the years.
    """
    system = _default_system(package)
    record = {"kind": "households", "reform": reform_name, "runs": {}, "error": None}
    try:
        reform = _reform_for(plan, reform_name, system)
    except Exception as error:
        record["error"] = describe_error(error)
        return record
    variables = _household_variables(plan, "household")
    runs = record["runs"]
    with _CloneLog() as log:
        for household in (plan.get("households") or {}).get("households", []):
            if names is not None and household["name"] not in names:
                continue
            log.clones.clear()
            run = {"arrays": {}, "errors": {}, "error": None}
            try:
                situation = situation_for_years(
                    household["situation"], system, plan["years"]
                )
                arguments = {"situation": situation}
                if reform is not None:
                    arguments["reform"] = reform
                simulation = package.Simulation(**arguments)
                for year in plan["years"]:
                    for variable_name in variables:
                        try:
                            _calculate(simulation, variable_name, year)
                        except Exception as error:
                            run["errors"][f"{variable_name}|{year}"] = describe_error(
                                error
                            )
                run["arrays"] = record_simulation_arrays(
                    simulation, log.clones, keep_values=True
                )
            except Exception as error:
                run["error"] = describe_error(error)
            runs[household["name"]] = run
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
    if isinstance(household_id, np.generic):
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
    draw.
    """
    column = household_id_column(frame)
    household_ids = sorted(
        set(frame[column].tolist()),
        key=lambda household_id: _household_order_key(seed, household_id),
    )
    chosen = set(household_ids[:size])
    return frame[frame[column].isin(chosen)]


def with_person_ids(frame, person_key: str):
    """The frame with a person ID column, numbering its rows, if it has none.

    Core sets person IDs while building a simulation rather than as inputs,
    so some country packages export no person ID column, and core cannot
    build a simulation from a frame without one.
    """
    id_column = f"{person_key}_id"
    if any(str(column).split("__")[0] == id_column for column in frame.columns):
        return frame
    period = str(household_id_column(frame)).split("__", 1)[1]
    return frame.assign(**{f"{id_column}__{period}": np.arange(len(frame))})


_population_samples: dict = {}


def _population_sample(plan: dict, package):
    population = plan.get("population") or {}
    source = population.get("dataset")
    key = (
        plan["country_package"],
        source,
        population.get("size"),
        population.get("seed"),
    )
    if key not in _population_samples:
        full = (
            package.Microsimulation(dataset=source)
            if source
            else package.Microsimulation()
        )
        frame = full.to_input_dataframe()
        sample = select_households(
            frame, int(population["size"]), str(population["seed"])
        )
        selected = sorted(set(sample[household_id_column(sample)].tolist()))
        sample = with_person_ids(
            sample.reset_index(drop=True),
            full.tax_benefit_system.person_entity.key,
        )
        _population_samples[key] = (sample, selected)
        del full
    return _population_samples[key]


def describe_export(frame, system) -> dict:
    """Describe each column of an input frame. A column of an enum variable
    holds member indices; it is described by member name, as stored arrays
    are, so reordering an enum's members does not read as changed inputs.
    """
    descriptions = {}
    for column in frame.columns:
        values = frame[column].to_numpy()
        variable = system.variables.get(str(column).split("__")[0])
        possible_values = getattr(variable, "possible_values", None)
        if possible_values is not None and values.dtype.kind in "iu":
            from policyengine_core.enums import EnumArray

            values = EnumArray(values, possible_values)
        descriptions[str(column)] = describe_array(values)
    return descriptions


def weighted_total(values, weights):
    """The weighted sum of a numeric array, or ``None`` for an enum, text or
    other array, which has none.
    """
    if getattr(values, "possible_values", None) is not None:
        return None
    array = np.asarray(values)
    if array.dtype.kind not in "biuf":
        return None
    return float(
        np.sum(array.astype(np.float64) * np.asarray(weights, dtype=np.float64))
    )


def _weight_variable(system, entity_key: str):
    name = f"{entity_key}_weight"
    return name if system.variables.get(name) is not None else None


def _run_population(plan: dict, package, reform_name) -> dict:
    record = {
        "kind": "population",
        "reform": reform_name,
        "error": None,
        "skipped": None,
        "households_selected": [],
        "export": {},
        "inputs": {},
        "arrays": {},
        "totals": {},
        "errors": {},
    }
    microsimulation_class = getattr(package, "Microsimulation", None)
    if microsimulation_class is None:
        record["skipped"] = "the country package has no Microsimulation"
        return record
    if not (plan.get("population") or {}).get("dataset") and (
        getattr(microsimulation_class, "default_dataset", None) is None
    ):
        record["skipped"] = (
            "the country package's Microsimulation has no default dataset; pass --dataset"
        )
        return record
    try:
        sample, selected = _population_sample(plan, package)
        record["households_selected"] = canonical(selected)
        system = _default_system(package)
        record["export"] = describe_export(sample, system)
        reform = _reform_for(plan, reform_name, system)
        with _CloneLog() as log:
            arguments = {"dataset": sample}
            if reform is not None:
                arguments["reform"] = reform
            simulation = microsimulation_class(**arguments)
            inputs = record_simulation_arrays(simulation, log.clones)
            record["inputs"] = inputs
            variables = _household_variables(plan, "population")
            system = simulation.tax_benefit_system
            for year in plan["years"]:
                weights = {}
                for entity in system.entities:
                    weight_name = _weight_variable(system, entity.key)
                    if weight_name is None:
                        continue
                    try:
                        weights[entity.key] = np.asarray(
                            _calculate(simulation, weight_name, year), dtype=np.float64
                        )
                    except Exception as error:
                        record["errors"][f"{weight_name}|{year}"] = describe_error(
                            error
                        )
                for variable_name in variables:
                    key = f"{variable_name}|{year}"
                    try:
                        values = _calculate(simulation, variable_name, year)
                        entity_key = system.get_variable(variable_name).entity.key
                        record["totals"][key] = (
                            canonical(weighted_total(values, weights[entity_key]))
                            if entity_key in weights
                            else None
                        )
                    except Exception as error:
                        record["errors"][key] = describe_error(error)
            arrays = record_simulation_arrays(simulation, log.clones)
        # Arrays the calculation left as they were loaded are already in
        # ``inputs``; listing them twice would report one change twice.
        record["arrays"] = {
            key: description
            for key, description in arrays.items()
            if inputs.get(key, {}).get("digest") != description["digest"]
        }
    except Exception as error:
        record["error"] = describe_error(error)
    return record


# Parameters, definitions and reformed systems


def _is_true_or_false(parameter) -> bool:
    try:
        values = parameter.values_list
    except Exception:
        return False
    return bool(values) and all(
        isinstance(value.value, (bool, np.bool_)) for value in values
    )


def _boolean_leaves(system, path: str) -> list:
    """The paths of the true/false parameters at or under ``path``."""
    node = _parameter_at_path(system.parameters, path)
    return [
        leaf_path
        for leaf_path, parameter in _parameter_leaves(node, path)
        if _is_true_or_false(parameter)
    ]


def _system_under(package, plan: dict, changes: dict):
    """The system a simulation runs on under ``changes``, built the way the
    country package builds one for a household, so reforms a package derives
    from switched-on parameters apply too.
    """
    households = (plan.get("households") or {}).get("households") or []
    if not households:
        raise LookupError(
            "a reformed system is built from a household, and the households file has none"
        )
    system = _default_system(package)
    situation = situation_for_year(households[0]["situation"], system, plan["years"][0])
    return package.Simulation(situation=situation, reform=changes).tax_benefit_system


def _run_systems(plan: dict, package) -> dict:
    baseline_system = package.CountryTaxBenefitSystem()
    record = record_systems(baseline_system)
    parameters = record["baseline"]["parameters"]
    variables = record["baseline"]["variables"]
    for name, reform in (plan.get("reforms") or {}).items():
        record["reforms"][name] = _record_built_system(
            parameters,
            variables,
            lambda reform=reform: _system_under(
                package,
                plan,
                reform_changes(reform, baseline_system.parameters, plan["years"]),
            ),
        )
    for path in plan.get("switch_on") or []:
        try:
            leaves = _boolean_leaves(baseline_system, path)
            if not leaves:
                raise LookupError(f"{path} holds no true/false parameter")
        except Exception as error:
            record["switches"][path] = {"error": describe_error(error)}
            continue
        for leaf_path in leaves:
            record["switches"][leaf_path] = _record_built_system(
                parameters,
                variables,
                lambda leaf_path=leaf_path: _system_under(
                    package, plan, {leaf_path: True}
                ),
            )
    return record


# YAML test cases


def _load_yaml_tests(path: Path) -> list:
    try:
        from policyengine_core.tools.test_runner import import_yaml

        yaml, loader = import_yaml()
        tests = yaml.load(path.read_text(), Loader=loader)
    except ImportError:
        import yaml

        tests = yaml.safe_load(path.read_text())
    if tests is None:
        return []
    return tests if isinstance(tests, list) else [tests]


def _checked_names(output, entity_keys) -> set:
    """Each name a test's ``output`` block checks: its keys, and the keys one
    and two levels inside an entity's key (``household: {x: …}`` and
    ``households: {home: {x: …}}``).
    """
    names = set()
    if not isinstance(output, dict):
        return names
    for key, value in output.items():
        if key in entity_keys and isinstance(value, dict):
            for inner_key, inner_value in value.items():
                names.add(inner_key)
                if isinstance(inner_value, dict):
                    names.update(inner_value)
        else:
            names.add(key)
    return names


def find_test_cases(tests_root, variables, entity_keys) -> list:
    """The YAML test cases under ``tests_root`` whose output checks one of
    ``variables``, as ``{"file", "index", "name"}``, in file order.
    """
    tests_root = Path(tests_root)
    variables = set(variables)
    entity_keys = set(entity_keys)
    cases = []
    files = sorted(
        (
            path
            for path in tests_root.rglob("*")
            if path.suffix in (".yaml", ".yml") and path.is_file()
        ),
        key=lambda path: path.relative_to(tests_root).as_posix(),
    )
    for path in files:
        try:
            tests = _load_yaml_tests(path)
        except Exception:
            continue
        for index, test in enumerate(tests):
            if (
                isinstance(test, dict)
                and _checked_names(test.get("output"), entity_keys) & variables
            ):
                cases.append(
                    {
                        "file": path.relative_to(tests_root).as_posix(),
                        "index": index,
                        "name": str(test.get("name", "")),
                    }
                )
    return cases


def _output_variables(output, system):
    """``(variable, period or None)`` for each variable a test's output
    checks, read as core's YAML runner reads it.
    """
    singular_keys = {entity.key for entity in system.entities}
    plural_keys = {entity.plural for entity in system.entities}

    def variable_periods(name, expected, period=None):
        if isinstance(expected, dict):
            for nested_period, nested_expected in expected.items():
                yield from variable_periods(name, nested_expected, nested_period)
        else:
            yield name, period

    if not isinstance(output, dict):
        return
    for key, value in output.items():
        if system.variables.get(key) is not None:
            yield from variable_periods(key, value)
        elif key in singular_keys and isinstance(value, dict):
            for name, expected in value.items():
                yield from variable_periods(name, expected)
        elif key in plural_keys and isinstance(value, dict):
            for instance in value.values():
                if isinstance(instance, dict):
                    for name, expected in instance.items():
                        yield from variable_periods(name, expected)
        else:
            yield key, None


def _test_system(baseline, test: dict, systems: dict):
    """The system core's YAML runner builds for a test: its named reforms,
    then its inline parameter values (dotted input keys), then extensions.
    """
    from policyengine_core.reforms import Reform, set_parameter

    inline = [
        (key, value) for key, value in (test.get("input") or {}).items() if "." in key
    ]
    reforms = test.get("reforms") or []
    reforms = [reforms] if isinstance(reforms, str) else list(reforms)
    extensions = test.get("extensions") or []
    extensions = [extensions] if isinstance(extensions, str) else list(extensions)
    key = (tuple(reforms), canonical_text(canonical(inline)), tuple(sorted(extensions)))
    if key in systems:
        return systems[key]
    system = baseline.clone()
    for reform_path in reforms:
        system = system.apply_reform(reform_path)
        system._parameters_at_instant_cache = {}
    if inline:
        try:
            runner = importlib.import_module("policyengine_core.tools.test_runner")
        except ImportError:
            make_modifiers = None
        else:
            make_modifiers = getattr(runner, "_inline_parameter_modifiers", None)

        if make_modifiers is None:
            # Older Core releases restrict inline overrides to 2000 through 2039.
            modifiers = [
                set_parameter(path, value, return_modifier=True, period="year:2000:40")
                for path, value in inline
            ]
        else:
            modifiers = make_modifiers(inline)

        class InlineReform(Reform):
            def apply(self):
                for modifier in modifiers:
                    self.parameters = modifier(self.parameters)

        system = InlineReform(system)
        system._parameters_at_instant_cache = {}
    for extension in extensions:
        system = system.clone()
        system.load_extension(extension)
    systems[key] = system
    return system


# The country system and the reformed systems test cases run on, kept for the
# process: core's YAML runner also shares one system between test files.
_test_case_systems: dict = {}


def run_test_cases(package, tests_root, cases) -> dict:
    """Build each case as core's YAML runner does and calculate each output
    it checks, keeping the values. Expected values are not checked.
    """
    from policyengine_core.simulations import SimulationBuilder

    tests_root = Path(tests_root)
    if package.__name__ not in _test_case_systems:
        _test_case_systems[package.__name__] = (package.CountryTaxBenefitSystem(), {})
    baseline, systems = _test_case_systems[package.__name__]
    loaded: dict = {}
    results = {}
    for case in cases:
        case_id = f"{case['file']}#{case['index']}"
        result = {"name": case.get("name"), "error": None, "outputs": {}}
        results[case_id] = result
        try:
            path = tests_root / case["file"]
            if path not in loaded:
                loaded[path] = _load_yaml_tests(path) if path.exists() else None
            tests = loaded[path]
            if tests is None:
                raise FileNotFoundError(f"{tests_root / case['file']} does not exist")
            if case["index"] >= len(tests):
                raise LookupError(f"{case['file']} has no case {case['index']}")
            test = tests[case["index"]]
            system = _test_system(baseline, test, systems)
            period = test.get("period")
            inputs = {
                key: value
                for key, value in (test.get("input") or {}).items()
                if "." not in key
            }
            builder = SimulationBuilder()
            builder.set_default_period(period)
            simulation = builder.build_from_dict(system, inputs)
            simulation.default_calculation_period = builder.default_period
        except Exception as error:
            result["error"] = describe_error(error)
            continue
        for variable_name, output_period in _output_variables(
            test.get("output"), system
        ):
            calculation_period = output_period if output_period is not None else period
            key = f"{variable_name}|{calculation_period}"
            try:
                result["outputs"][key] = describe_array(
                    simulation.calculate(variable_name, calculation_period),
                    keep_values=True,
                )
            except Exception as error:
                result["outputs"][key] = {"error": describe_error(error)}
    return results


def _tests_root(package) -> Path:
    return Path(package.__file__).resolve().parent / "tests"


def _entity_keys(package) -> set:
    system = _default_system(package)
    return {entity.key for entity in system.entities} | {
        entity.plural for entity in system.entities
    }


# Running jobs


def _versions(country_package: str) -> dict:
    from importlib import metadata

    def version(*names):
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


def run_jobs(plan: dict, job_ids, output_dir, worker: int = 0) -> None:
    """Run the plan's jobs named in ``job_ids``, writing one record each, and
    ``meta-<worker>.json`` with the versions imported and each job's time.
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
            raise ValueError(f"unknown job kind {job['kind']!r}")
        write_record(output_dir, job_id, data)
        meta["seconds"][job_id] = round(time.perf_counter() - started, 1)
    (output_dir / f"meta-{worker}.json").write_text(json.dumps(meta, indent=2))


def main(argv=None) -> int:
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
