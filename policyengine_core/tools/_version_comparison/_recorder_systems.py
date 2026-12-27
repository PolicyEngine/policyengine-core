"""The parameters and variables of the country system and its reformed systems."""

from __future__ import annotations

import gc
import inspect
from typing import TYPE_CHECKING

import numpy as np

from ._recorder_simulations import (
    _default_system,
    _parameter_at_path,
    reform_changes,
    situation_for_year,
)
from ._recorder_values import (
    _digest,
    _period_unit,
    canonical,
    canonical_text,
    describe_error,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from types import ModuleType

    from policyengine_core.parameters import Parameter
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

# Parameters and variable definitions


def _parameter_leaves(node: object, path: str) -> Iterator[tuple[str, Parameter]]:
    """Yield ``(path, parameter)`` for every parameter with dated values below ``node``.

    Scale brackets are included, with paths such as ``a.b[0].c``.

    Parameters are named by their path in the tree, not their ``name``: a
    country package may keep a copy of a node under another path whose
    parameters keep the original names. Nodes are told apart by class, since
    a node may have a child named ``brackets`` or ``values_list``.
    """
    from policyengine_core.parameters import (  # noqa: PLC0415  # the side's core, loaded on use
        Parameter,
        ParameterNode,
        ParameterScale,
    )

    if isinstance(node, ParameterScale):
        for index, bracket in enumerate(node.brackets):
            yield from _parameter_leaves(bracket, f"{path}[{index}]")
    elif isinstance(node, Parameter):
        yield path, node
    elif isinstance(node, ParameterNode):
        for name, child in list(node.children.items()):
            yield from _parameter_leaves(child, f"{path}.{name}" if path else name)


def _system_parameter_leaves(system) -> Iterator[tuple[str, Parameter]]:
    """Yield every parameter of a system but the ``baseline`` copy core adds.

    Core adds that copy of the unreformed parameters at the root. Each
    parameter comes with its path, as ``_parameter_leaves`` gives it.
    """
    for name, child in list(system.parameters.children.items()):
        if name != "baseline":
            yield from _parameter_leaves(child, name)


def record_parameters(system: TaxBenefitSystem) -> dict:
    """Record each parameter's dated values, its uprating, and its other metadata.

    Values are listed latest first, as core keeps them, and parameters are
    keyed by path. A parameter that raises when read is recorded with no
    values, and the error in its metadata (``unreadable``).
    """
    record = {}
    for path, parameter in _system_parameter_leaves(system):
        metadata = dict(getattr(parameter, "metadata", None) or {})
        try:
            values = [
                [value_at_instant.instant_str, canonical(value_at_instant.value)]
                for value_at_instant in parameter.values_list
            ]
        except Exception as error:  # noqa: BLE001  # a removed parameter can raise any error when read; it is recorded as missing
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


def _callable_name(value: object) -> object:
    if value is None or isinstance(value, str):
        return value
    return (
        getattr(value, "__name__", None)
        or getattr(value, "name", None)
        or canonical(value)
    )


_formula_sources: dict = {}


def _formula_source_digest(formula: Callable[..., object]) -> str | None:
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


def record_variables(system: TaxBenefitSystem) -> dict:
    """Record each variable's definition, split into three parts, by variable name.

    The parts are what decides its values (``definition``), what only
    describes it (``description``), and what is its code
    (``formula_source``: a digest of each formula's source, by start date).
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
                "formula_start_dates": [str(start) for start in formulas],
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
    """Return what ``other`` changes from ``baseline``.

    That is its entries that differ (``changed``), and the keys it lacks
    (``removed``). A reformed system is recorded this way, so a record holds
    one full tree per side.
    """
    return {
        "changed": {
            key: value
            for key, value in other.items()
            if canonical_text(baseline.get(key)) != canonical_text(value)
        },
        "removed": sorted(set(baseline) - set(other)),
    }


def _system_changes(
    parameters: dict, variables: dict, system: TaxBenefitSystem
) -> dict:
    return {
        "error": None,
        "parameters": _changes_from(parameters, record_parameters(system)),
        "variables": _changes_from(variables, record_variables(system)),
    }


def _record_built_system(
    parameters: dict, variables: dict, build: Callable[[], TaxBenefitSystem]
) -> dict:
    """Return what the system ``build()`` returns changes from the baseline's records.

    If building it raises, the error is returned instead. The system is
    dropped before this returns, so a job holds one reformed system at a time.
    """
    try:
        recorded = _system_changes(parameters, variables, build())
    except Exception as error:  # noqa: BLE001  # records any error the country package raises as the result it compares
        recorded = {"error": describe_error(error)}
    # A country package's system can hold the simulation that built it in a
    # reference cycle; collect it now rather than letting systems pile up.
    gc.collect()
    return recorded


def record_systems(
    baseline_system: TaxBenefitSystem,
    reform_systems: Mapping[str, TaxBenefitSystem | BaseException] | None = None,
    switch_systems: Mapping[str, TaxBenefitSystem | BaseException] | None = None,
) -> dict:
    """Record a baseline system in full, and what each reformed system changes.

    The record holds the baseline system's parameters and variables in full,
    and for each reformed system what it changes from the baseline. A value in
    ``reform_systems`` or ``switch_systems`` may be the exception raised while
    building that system.
    """
    parameters = record_parameters(baseline_system)
    variables = record_variables(baseline_system)

    def changes(
        systems: Mapping[str, TaxBenefitSystem | BaseException] | None,
    ) -> dict:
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


# Parameters, definitions and reformed systems


def _is_true_or_false(parameter: Parameter) -> bool:
    try:
        values = parameter.values_list
    except Exception:  # noqa: BLE001  # a parameter whose values can't be read is not a true-or-false switch
        return False
    return bool(values) and all(
        isinstance(value.value, (bool, np.bool_)) for value in values
    )


def _boolean_leaves(system: TaxBenefitSystem, path: str) -> list:
    """Return the paths of the true/false parameters at or under ``path``."""
    node = _parameter_at_path(system.parameters, path)
    return [
        leaf_path
        for leaf_path, parameter in _parameter_leaves(node, path)
        if _is_true_or_false(parameter)
    ]


def _system_under(package: ModuleType, plan: dict, changes: dict) -> TaxBenefitSystem:
    """Return the system a simulation runs on under ``changes``.

    It is built the way the country package builds one for a household (the
    households file's first household, in the first compared year), so
    reforms a package derives from switched-on parameters apply too. Raises
    ``LookupError`` if the households file has no household.
    """
    households = (plan.get("households") or {}).get("households") or []
    if not households:
        msg = (
            "a reformed system is built from a household, and the "
            "households file has none"
        )
        raise LookupError(msg)
    system = _default_system(package)
    situation = situation_for_year(households[0]["situation"], system, plan["years"][0])
    return package.Simulation(situation=situation, reform=changes).tax_benefit_system


def _boolean_leaves_found(system: TaxBenefitSystem, path: str) -> list:
    """Return the paths of the true/false parameters at or under a path.

    Raise LookupError when there are none.
    """
    leaves = _boolean_leaves(system, path)
    if not leaves:
        msg = f"{path} holds no true/false parameter"
        raise LookupError(msg)
    return leaves


def _run_systems(plan: dict, package: ModuleType) -> dict:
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
            leaves = _boolean_leaves_found(baseline_system, path)
        except Exception as error:  # noqa: BLE001  # records any error the country package raises as the result it compares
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
