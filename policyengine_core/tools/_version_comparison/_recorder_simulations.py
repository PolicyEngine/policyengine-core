"""The arrays each simulation and branch stores, and the household runs."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np

from ._recorder_values import _digest, _period_unit, describe_array, describe_error

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable
    from types import ModuleType
    from typing import Self

    from numpy.typing import ArrayLike

    from policyengine_core.simulations import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

# Simulations


class _CloneLog:
    """Keeps each simulation ``Simulation.clone`` makes while installed.

    Used as a context manager, it replaces ``Simulation.clone`` with a function
    that also appends each copy to ``clones``, so branches a formula makes and
    drops are recorded too.
    """

    def __init__(self) -> None:
        from policyengine_core.simulations import (  # noqa: PLC0415  # the side's core, loaded on use
            Simulation,
        )

        self.simulation_class = Simulation
        self.clones: list = []

    def __enter__(self) -> Self:
        original = self.original = self.simulation_class.clone
        clones = self.clones

        def clone(simulation: Simulation, *args: bool, **kwargs: bool) -> Simulation:
            copy = original(simulation, *args, **kwargs)
            clones.append(copy)
            return copy

        self.simulation_class.clone = clone
        return self

    def __exit__(self, *exception: object) -> None:
        self.simulation_class.clone = self.original


# The key under which a simulation records which of its stored arrays were
# left out for equalling the first simulation's (see ``_record_holders``).
EQUAL_TO_FIRST = "arrays equal to the first simulation's"


def _same_array(left: np.ndarray, right: np.ndarray) -> bool:
    """Return whether two arrays in this process are equal by ``describe_array``'s rule.

    Bytes are compared where they can be, instead of hashing. For fixed-size
    data types, equal type, shape and bytes is exactly what equal digests mean;
    enum arrays of one enum class have equal member names exactly when their
    indices are equal. Anything else falls back to the digests, so this can
    only be stricter than ``describe_array``.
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
    simulation: Simulation,
    label: str,
    arrays: dict,
    *,
    keep_values: bool,
    first_seen: dict,
) -> None:
    """Record ``simulation``'s stored arrays under ``label``.

    ``first_seen`` holds the array each earlier simulation stored for a
    variable, branch and period; an equal array is not recorded again (see
    ``record_simulation_arrays``), but its key is listed under
    ``EQUAL_TO_FIRST``, so which arrays a simulation stores is still compared.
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
                arrays[f"{label}|{key}"] = describe_array(
                    values, keep_values=keep_values
                )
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
            values, keep_values=keep_values
        )


def record_simulation_arrays(
    root: Simulation,
    clones: Iterable[Simulation] = (),
    *,
    keep_values: bool = False,
) -> dict:
    """Return every array stored in ``root``, its branches and baseline, and ``clones``.

    A clone is recorded when neither ``root`` nor its branches reach it. Arrays
    are keyed ``simulation|variable|branch|period``. Branches are named by
    their path from the root; a clone nothing reaches by its branch name and
    the order it was made in.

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

    def visit(simulation: Simulation, label: str) -> None:
        if id(simulation) in seen:
            return
        seen.add(id(simulation))
        _record_holders(
            simulation, label, arrays, keep_values=keep_values, first_seen=first_seen
        )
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


def _calculate(simulation: Simulation, variable_name: str, year: int) -> ArrayLike:
    variable = simulation.tax_benefit_system.get_variable(variable_name)
    if variable is None:
        msg = f"{variable_name} is not a variable of this system"
        raise LookupError(msg)
    unit = _period_unit(variable)
    if unit == "eternity":
        return simulation.calculate(variable_name, "eternity")
    if unit == "year":
        return simulation.calculate(variable_name, str(year))
    return simulation.calculate_add(variable_name, str(year))


# Households


def situation_for_year(situation: dict, system: TaxBenefitSystem, year: int) -> dict:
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


def situation_for_years(
    situation: dict, system: TaxBenefitSystem, years: Iterable[int]
) -> dict:
    """Date each value in a households file's situation for every year in ``years``.

    Each year's values are dated as ``situation_for_year`` dates them.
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


def _child(
    node: object,
    name: str,
) -> Any:  # noqa: ANN401  # a parameter-tree node whose class the name decides
    """Return a node's child, looked up among its children.

    A child named like a node attribute, such as ``parent``, is not reachable
    as an attribute. A missing child raises ``LookupError``, except on a node
    without a ``children`` dictionary: that node is read by attribute, and a
    missing attribute raises ``AttributeError``.
    """
    children = getattr(node, "children", None)
    if isinstance(children, dict):
        if name not in children:
            msg = f"{getattr(node, 'name', '')!r} has no child {name!r}"
            raise LookupError(msg)
        return children[name]
    return getattr(node, name)


def _parameter_at_path(
    root: object,
    path: str,
) -> Any:  # noqa: ANN401  # a parameter-tree node whose class the path decides
    """Return the parameter at a path such as ``a.b[0].c``.

    An index in square brackets picks a bracket of a scale.
    """
    node = root
    for part in path.split("."):
        match = re.fullmatch(r"(?P<name>[^\[\]]+)\[(?P<index>\d+)\]", part)
        if match:
            node = _child(node, match["name"]).brackets[int(match["index"])]
        else:
            node = _child(node, part)
    return node


def reform_changes(
    reform: dict, baseline_parameters: object, years: Iterable[int]
) -> dict:
    """Return a reform's parameter changes, in the form ``Reform.from_dict`` reads.

    A ``scale`` entry sets each compared year to that year's baseline value,
    read at 1 January, times its factor.
    """
    changes = dict(reform.get("parameters") or {})
    for path, factor in (reform.get("scale") or {}).items():
        parameter = _parameter_at_path(baseline_parameters, path)
        changes[path] = {
            str(year): float(parameter(f"{year}-01-01")) * factor for year in years
        }
    return changes


def _default_system(package: ModuleType) -> TaxBenefitSystem:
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


def _reform_for(
    plan: dict, reform_name: str | None, system: TaxBenefitSystem
) -> dict | None:
    if reform_name is None:
        return None
    return reform_changes(
        plan["reforms"][reform_name], system.parameters, plan["years"]
    )


def _run_households(
    plan: dict,
    package: ModuleType,
    reform_name: str | None,
    names: Collection[str] | None = None,
) -> dict:
    """Run each household (or each one in ``names``), and return their record.

    Each household runs in one simulation that holds its values for every
    compared year, calculating each year in turn. Building a country package's
    simulation can take longer than its calculations, so one simulation serves
    all the years.
    """
    system = _default_system(package)
    record = {"kind": "households", "reform": reform_name, "runs": {}, "error": None}
    try:
        reform = _reform_for(plan, reform_name, system)
    except Exception as error:  # noqa: BLE001  # records any error the country package raises as the result it compares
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
                        except Exception as error:  # noqa: BLE001  # records any error the country package raises as the result it compares
                            run["errors"][f"{variable_name}|{year}"] = describe_error(
                                error
                            )
                run["arrays"] = record_simulation_arrays(
                    simulation, log.clones, keep_values=True
                )
            except Exception as error:  # noqa: BLE001  # records any error the country package raises as the result it compares
                run["error"] = describe_error(error)
            runs[household["name"]] = run
    return record
