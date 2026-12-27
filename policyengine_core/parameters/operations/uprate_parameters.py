"""Uprating: adding values to parameters past their last one, from an index's growth.

``uprate_parameters`` uprates only the parameters with their own ``uprating``
metadata. When an index is one of them, it is uprated before the parameters that use
it; an index without that metadata isn't uprated. The module also re-exports the
helpers of ``_base_mode_uprating`` and ``_cadence_uprating``.
"""

import math
from typing import TYPE_CHECKING, Optional, Union

from policyengine_core._step_timings import _returned_tree, _timed_step
from policyengine_core.parameters._dated_values import is_calculated
from policyengine_core.parameters._reform_record import leaving_out_reform_values
from policyengine_core.parameters.operations._base_mode_uprating import (
    BASE_MODE_UPRATING_KEYS,
    INCREASE_ROUNDING_FUNCTIONS,
    ROUNDING_KEYS,
    UPRATING_BASE_KEYS,
    _project,
    base_mode_error,
    exact_decimal,
    get_base_mode_index_value,
    get_base_value,
    is_number,
    is_real_number,
    parse_increase_rounding,
    parse_uprating_base,
    project_from_base,
    round_half_up,
    round_uprated_value,
)
from policyengine_core.parameters.operations._cadence_uprating import (
    construct_cadence_options,
    construct_uprater_self,
    find_cadence_first,
    find_cadence_last,
    uprate_by_cadence,
)
from policyengine_core.parameters.operations.get_parameter import get_parameter
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_at_instant import (
    ParameterAtInstant,
)
from policyengine_core.parameters.parameter_node import ParameterNode
from policyengine_core.parameters.parameter_paths import current_path_for
from policyengine_core.parameters.value_sources import ValueSource
from policyengine_core.periods import instant

if TYPE_CHECKING:
    from datetime import datetime

__all__ = [
    "BASE_MODE_UPRATING_KEYS",
    "INCREASE_ROUNDING_FUNCTIONS",
    "ROUNDING_KEYS",
    "UPRATING_BASE_KEYS",
    "base_mode_error",
    "construct_cadence_options",
    "construct_uprater_self",
    "exact_decimal",
    "find_cadence_first",
    "find_cadence_last",
    "get_base_mode_index_value",
    "get_base_value",
    "get_parameter_lookup_names",
    "get_parameter_paths",
    "get_parameter_scope_prefixes",
    "get_scoped_uprating_dependency_names",
    "get_uprating_dependency_name",
    "get_uprating_parameter",
    "is_number",
    "is_real_number",
    "join_parameter_path",
    "map_original_parameter_path",
    "normalize_uprating_metadata",
    "parse_increase_rounding",
    "parse_uprating_base",
    "project_from_base",
    "round_half_up",
    "round_uprated_value",
    "sort_parameters_by_uprating_dependencies",
    "uprate_by_cadence",
    "uprate_parameter",
    "uprate_parameter_from_base",
    "uprate_parameters",
]


@_timed_step(counted_tree=_returned_tree)
def uprate_parameters(root: ParameterNode) -> ParameterNode:
    """Uprates parameters according to their metadata.

    Args:
        root (ParameterNode): The root of the parameter tree.

    Returns:
        ParameterNode: The same root, with uprating applied to descendants.

    """
    parameters = [
        parameter
        for parameter in root.get_descendants()
        if isinstance(parameter, Parameter)
    ]
    parameter_paths = get_parameter_paths(root)

    for parameter in sort_parameters_by_uprating_dependencies(
        parameters,
        parameter_paths,
    ):
        uprate_parameter(parameter, root, parameter_paths)
    return root


def normalize_uprating_metadata(meta: dict | str) -> dict:
    """Return uprating metadata as a dictionary.

    A string, such as ``"self"`` or an index's name, becomes
    ``{"parameter": meta}``; anything else is returned unchanged.
    """
    if meta == "self":
        return {"parameter": "self"}
    if isinstance(meta, str):
        return {"parameter": meta}
    return meta


def get_uprating_dependency_name(parameter: Parameter) -> str | None:
    """Return the name of the index that ``parameter``'s uprating metadata names.

    Returns ``None`` when the parameter has no uprating metadata or is uprated by
    its own values (``"self"``), and raises ``ValueError`` when the metadata names
    no index.
    """
    meta = parameter.metadata.get("uprating")
    if meta is None:
        return None
    meta = normalize_uprating_metadata(meta)
    dependency_name = meta.get("parameter") if isinstance(meta, dict) else None
    if not isinstance(dependency_name, str):
        msg = (
            f"Failed to uprate {parameter.name}: its uprating metadata "
            f"{meta!r} has no `parameter` that names an index."
        )
        raise ValueError(msg)  # noqa: TRY004  # TypeError would change what except ValueError clauses catch
    if dependency_name == "self":
        return None
    return dependency_name


def get_parameter_paths(root: ParameterNode) -> dict[int, str]:
    """Return the dotted path from ``root`` of each parameter under it.

    The dictionary's keys are the parameters' ``id`` values. The paths of a scale's
    bracket's parameters start ``<scale path>[<index>]``. A parameter's path differs
    from its ``name`` when its subtree was cloned to another place, as in a
    ``baseline`` copy that a country package adds to its parameters.
    """
    paths = {}

    def visit_parameter_node(node: ParameterNode, path: str) -> None:
        for child_name, child in node.children.items():
            child_path = f"{path}.{child_name}" if path else child_name
            visit_child(child, child_path)

    def visit_child(child: object, path: str) -> None:
        if isinstance(child, Parameter):
            paths[id(child)] = path
        elif isinstance(child, ParameterNode):
            visit_parameter_node(child, path)
        else:
            brackets = getattr(child, "brackets", None)
            if brackets is not None:
                for index, bracket in enumerate(brackets):
                    visit_parameter_node(bracket, f"{path}[{index}]")

    visit_parameter_node(root, "")
    return paths


def join_parameter_path(prefix: str, suffix: str) -> str:
    """Join two dotted paths with a dot, or return one of them if the other is empty."""
    if not prefix:
        return suffix
    if not suffix:
        return prefix
    return f"{prefix}.{suffix}"


def get_parameter_scope_prefixes(
    parameter: Parameter,
    parameter_paths: dict[int, str],
) -> tuple[str, str] | None:
    """Return the different starts of a parameter's name and of its path.

    The parameter's ``name`` and its path in ``parameter_paths`` lose their
    longest common ending: a parameter named ``a.b.rate`` at the path ``x.b.rate``
    gives ``("a", "x")``. Returns ``None`` when the parameter has no path, its path
    is its name, or the two have different last parts.
    """
    parameter_path = parameter_paths.get(id(parameter))
    if parameter_path is None or parameter_path == parameter.name:
        return None
    parameter_name_parts = parameter.name.split(".")
    parameter_path_parts = parameter_path.split(".")
    common_suffix_length = 0
    max_common_suffix_length = min(
        len(parameter_name_parts),
        len(parameter_path_parts),
    )
    while (
        common_suffix_length < max_common_suffix_length
        and parameter_name_parts[-common_suffix_length - 1]
        == parameter_path_parts[-common_suffix_length - 1]
    ):
        common_suffix_length += 1
    if common_suffix_length == 0:
        return None
    original_prefix = ".".join(parameter_name_parts[:-common_suffix_length])
    current_prefix = ".".join(parameter_path_parts[:-common_suffix_length])
    return original_prefix, current_prefix


def map_original_parameter_path(
    parameter_path: str,
    original_prefix: str,
    current_prefix: str,
) -> str | None:
    """Move ``parameter_path`` from under ``original_prefix`` to ``current_prefix``.

    Returns ``None`` when the path is neither ``original_prefix`` nor under it. An
    empty ``original_prefix`` puts ``current_prefix`` in front of any path.
    """
    if not original_prefix:
        return join_parameter_path(current_prefix, parameter_path)
    if parameter_path == original_prefix:
        return current_prefix
    original_prefix_with_separator = f"{original_prefix}."
    if parameter_path.startswith(original_prefix_with_separator):
        return join_parameter_path(
            current_prefix,
            parameter_path[len(original_prefix_with_separator) :],
        )
    return None


def get_scoped_uprating_dependency_names(
    parameter: Parameter,
    dependency_name: str,
    parameter_paths: dict[int, str],
) -> list[str]:
    """Return the names to look the index ``dependency_name`` up by, in order.

    For a parameter whose path differs from its name, as in a cloned subtree, the
    first name is ``dependency_name`` moved the way the parameter's name was (see
    ``get_parameter_scope_prefixes``), when that applies. The last name is
    ``dependency_name`` itself, or its current path when it is an old one that
    the country declares.
    """
    dependency_name = current_path_for(parameter, dependency_name)
    parameter_path = parameter_paths.get(id(parameter))
    if parameter_path is None or parameter_path == parameter.name:
        return [dependency_name]

    dependency_names = []

    def add_dependency_name(candidate: str | None) -> None:
        if candidate and candidate not in dependency_names:
            dependency_names.append(candidate)

    scope_prefixes = get_parameter_scope_prefixes(parameter, parameter_paths)
    if scope_prefixes is not None:
        original_prefix, current_prefix = scope_prefixes
        add_dependency_name(
            map_original_parameter_path(
                dependency_name,
                original_prefix,
                current_prefix,
            )
        )

    add_dependency_name(dependency_name)
    return dependency_names


def get_parameter_lookup_names(
    parameter: Parameter,
    parameter_paths: dict[int, str],
) -> set[str]:
    """Return the set of names that ``parameter`` is found by as another's index.

    The set holds one name: the parameter's path in ``parameter_paths``, or its
    ``name`` when it has no path.
    """
    parameter_path = parameter_paths.get(id(parameter))
    if parameter_path is None:
        return {parameter.name}
    return {parameter_path}


def get_uprating_parameter(
    root: ParameterNode,
    parameter: Parameter,
    dependency_name: str,
    parameter_paths: dict[int, str],
) -> Parameter:
    """Return the index parameter that ``parameter`` is uprated by.

    Tries the names ``get_scoped_uprating_dependency_names`` gives, in order. If
    none is found, looks ``dependency_name`` up once more, so that ``get_parameter``
    raises its ``ValueError``.
    """
    for scoped_dependency_name in get_scoped_uprating_dependency_names(
        parameter,
        dependency_name,
        parameter_paths,
    ):
        try:
            return get_parameter(root, scoped_dependency_name)
        except ValueError:
            continue
    return get_parameter(root, dependency_name)


def sort_parameters_by_uprating_dependencies(
    parameters: list[Parameter],
    parameter_paths: dict[int, str] | None = None,
) -> list[Parameter]:
    """Return the parameters with uprating metadata, each after the index it uses.

    An index that is itself one of these parameters comes before the parameters
    uprated by it. Otherwise the order follows the parameters' names. Raises
    ``ValueError`` naming the parameters of a cycle of dependencies.
    """
    if parameter_paths is None:
        parameter_paths = {}
    parameters_to_uprate = [
        parameter
        for parameter in parameters
        if parameter.metadata.get("uprating") is not None
    ]
    parameters_by_name = {}
    for parameter in parameters_to_uprate:
        for name in get_parameter_lookup_names(parameter, parameter_paths):
            parameters_by_name.setdefault(name, []).append(parameter)
    ordered_parameters = []
    visited = set()
    visiting = []
    visiting_ids = set()

    def visit(parameter: Parameter) -> None:
        parameter_id = id(parameter)
        if parameter_id in visited:
            return
        if parameter_id in visiting_ids:
            raise _uprating_cycle_error(visiting, parameter)
        visiting.append(parameter)
        visiting_ids.add(parameter_id)
        for dependency in _uprating_dependencies(
            parameter, parameters_by_name, parameter_paths
        ):
            visit(dependency)
        visiting.pop()
        visiting_ids.remove(parameter_id)
        visited.add(parameter_id)
        ordered_parameters.append(parameter)

    for parameter in sorted(parameters_to_uprate, key=lambda p: p.name):
        visit(parameter)

    return ordered_parameters


def _uprating_cycle_error(
    visiting: list[Parameter], parameter: Parameter
) -> ValueError:
    """Return the error for a parameter met again while its uprating is followed."""
    parameter_id = id(parameter)
    cycle_start = next(
        index
        for index, visiting_parameter in enumerate(visiting)
        if id(visiting_parameter) == parameter_id
    )
    cycle = [*visiting[cycle_start:], parameter]
    return ValueError(
        "Cyclic uprating dependency detected: "
        + " -> ".join(parameter.name for parameter in cycle)
    )


def _uprating_dependencies(
    parameter: Parameter,
    parameters_by_name: dict[str, list[Parameter]],
    parameter_paths: dict[int, str],
) -> list[Parameter]:
    """Return the parameters to uprate that the parameter's index names.

    The index name is looked up in the parameter's own subtree first, then as
    written; the first name that names parameters to uprate gives them.
    """
    dependency_name = get_uprating_dependency_name(parameter)
    dependency_parameters = []
    if dependency_name is not None:
        for scoped_dependency_name in get_scoped_uprating_dependency_names(
            parameter,
            dependency_name,
            parameter_paths,
        ):
            dependency_parameters = parameters_by_name.get(
                scoped_dependency_name,
                [],
            )
            if dependency_parameters:
                break
    return dependency_parameters


class _Projection(ParameterAtInstant):
    """A grown value in a tree pickled by core 3.50 or earlier. Nothing makes one."""

    source = ValueSource.CALCULATED


def _calculated_value(
    parameter: Parameter, instant_str: str, value: float
) -> ParameterAtInstant:
    """Return a dated value that growth gives, never one growth starts from."""
    calculated = ParameterAtInstant(parameter.name, instant_str, data={"value": value})
    calculated.source = ValueSource.CALCULATED
    return calculated


def _cadence_options_checked(
    cadence_meta: dict, parameter: Parameter, uprating_parameter: Parameter
) -> dict:
    """Check a parameter's cadence settings and return its cadence options."""
    cadence_options_test = [
        cadence_meta.get("start"),
        cadence_meta.get("end"),
        cadence_meta.get("enactment"),
    ]

    # Ensure that all options are properly defined
    if not all(cadence_options_test):
        msg = (
            f"Failed to uprate {parameter.name} using cadence; start, "
            "end, and enactment must all be provided"
        )
        raise SyntaxError(msg)

    # Construct cadence options object
    cadence_options = construct_cadence_options(cadence_meta, parameter)

    # Ensure that end comes after start and enactment comes after end
    if cadence_options["end"] <= cadence_options["start"]:
        msg = (
            f"Failed to uprate {parameter.name} using "
            f"{uprating_parameter.name}: end must come after start"
        )
        raise ValueError(msg)
    if cadence_options["enactment"] <= cadence_options["end"]:
        msg = (
            f"Failed to uprate {parameter.name} using "
            f"{uprating_parameter.name}: enactment must come after end"
        )
        raise ValueError(msg)
    return cadence_options


def uprate_parameter(
    parameter: Parameter,
    root: ParameterNode,
    parameter_paths: dict[int, str] | None = None,
) -> None:
    """Add projected values to a parameter according to its uprating metadata.

    The projected values have the source ``ValueSource.CALCULATED``. They
    continue the law: a reform's changes to the parameter are left out while it
    grows, and apply on top of the projected values afterwards.

    Chained mode, the default, grows the parameter's last law value by the
    index's change since that value's instant and rounds the uprated amount.
    Base mode, chosen by an ``uprating.base`` block, computes each projected
    value from a fixed base amount and rounds the increase over it; see
    :func:`uprate_parameter_from_base`.

    Args:
        parameter: The parameter to uprate. Its ``values_list`` gains the
            projected values.
        root: The root of the parameter tree, where the index is looked up.
        parameter_paths: The parameter's path in a cloned subtree, which
            scopes the index lookup; see :func:`get_parameter_paths`.

    """
    if parameter_paths is None:
        parameter_paths = {}
    # Pull the uprating definition dict
    meta = normalize_uprating_metadata(parameter.metadata["uprating"])

    with leaving_out_reform_values(parameter):
        if isinstance(meta, dict) and "base" in meta:
            uprate_parameter_from_base(parameter, root, meta, parameter_paths)
        else:
            _uprate_from_last_value(parameter, root, meta, parameter_paths)


def _uprate_from_last_value(
    parameter: Parameter,
    root: ParameterNode,
    meta: dict,
    parameter_paths: dict[int, str],
) -> None:
    """Project a parameter from its last law value (chained and cadence modes)."""
    history = [value for value in parameter.values_list if not is_calculated(value)]
    last = next((v for v in history if v.value is not None), None)
    if last is None:
        return
    # If param is "self", construct the uprating table
    if meta["parameter"] == "self":
        uprating_parameter = construct_uprater_self(
            parameter,
            meta,
            last.instant_str,
        )
    # Otherwise, pull uprating table from YAML
    else:
        uprating_parameter = get_uprating_parameter(
            root,
            parameter,
            meta["parameter"],
            parameter_paths,
        )

    # If uprating with a set candence, ensure that all
    # required values are present
    cadence_meta = meta.get("at_defined_interval")
    if cadence_meta:
        _add_cadence_values(parameter, uprating_parameter, cadence_meta, meta)
    else:
        _add_index_projections(parameter, uprating_parameter, meta, history, last)
    # Whether using cadence or not, sort the parameter values_list
    parameter.values_list.sort(key=lambda x: x.instant_str, reverse=True)
    if len(parameter.values_list) > len(history):
        parent = getattr(parameter, "parent", None)
        if parent is not None:
            parent.clear_parent_cache()


def _add_cadence_values(
    parameter: Parameter,
    uprating_parameter: Parameter,
    cadence_meta: dict,
    meta: dict,
) -> None:
    """Add the values cadence uprating sets at its fixed dates."""
    cadence_options = _cadence_options_checked(
        cadence_meta, parameter, uprating_parameter
    )

    # Determine the first date from which to start uprating -
    # this should be the first application date (month, day)
    # following the last defined param value (not including the
    # final value)
    uprating_first_date: datetime = find_cadence_first(parameter, cadence_options)

    # Uprate data
    uprated_data = uprate_by_cadence(
        parameter,
        uprating_parameter,
        cadence_options,
        uprating_first_date,
        meta,
    )

    # Append uprated data to parameter values list
    parameter.values_list.extend(uprated_data)


def _add_index_projections(
    parameter: Parameter,
    uprating_parameter: Parameter,
    meta: dict,
    history: list[ParameterAtInstant],
    last: ParameterAtInstant,
) -> None:
    """Add a projected value at each later instant of the index (chained mode)."""
    # Start from the latest value
    if "start_instant" in meta:
        last_instant = instant(meta["start_instant"])
    else:
        last_instant = instant(last.instant_str)

    # Pre-compute values that don't change in the loop
    value_at_start = parameter(last_instant)
    uprater_at_start = uprating_parameter(last_instant)

    if uprater_at_start is None:
        msg = (
            f"Failed to uprate using {uprating_parameter.name} at "
            f"{last_instant} for {parameter.name} because the uprating "
            f"parameter is not defined at {last_instant}."
        )
        raise ValueError(msg)

    values_list = parameter.values_list
    occupied = {v.instant_str for v in values_list}
    index_values = uprating_parameter.values_list
    # The first value listed for a date is the one that applies on it.
    index_on_date = {entry.instant_str: entry.value for entry in index_values[::-1]}

    # For each defined instant in the uprating parameter
    for entry in index_values[::-1]:
        if history[0].value is None and entry.instant_str >= history[0].instant_str:
            break
        if entry.instant_str in occupied or entry.value is None:
            continue
        entry_instant = instant(entry.instant_str)
        # If the uprater instant is defined after the last parameter instant
        if entry_instant > last_instant:
            # Apply the uprater and add to the parameter
            uprated_value = _project(
                value_at_start,
                uprater_at_start,
                index_on_date[entry.instant_str],
                meta,
            )
            values_list.append(
                _calculated_value(parameter, entry.instant_str, uprated_value)
            )


def uprate_parameter_from_base(
    parameter: Parameter,
    root: ParameterNode,
    meta: dict,
    parameter_paths: dict[int, str] | None = None,
) -> None:
    """Project a parameter from a fixed base amount (base mode).

    Statutes such as 26 U.S.C. 63(c)(7)(B)(ii) and 213(d)(10)(B) increase a
    stated dollar amount by the change in a price index since a base year and
    round the increase, not the increased amount. Base mode computes, for
    every instant ``t`` at which the uprating index has a value after the
    parameter's last explicit value (and no earlier than the base period)::

        base_value + round(base_value * (index(t) / index(base) - 1))

    ``rounding`` takes the same ``type`` and ``interval`` as in chained mode
    and applies them to the increase, computed exactly on the decimals the
    amounts and index values print as; ``nearest`` takes an exact half up
    (see :func:`project_from_base`). Without ``rounding`` the value is
    ``base_value * index(t) / index(base)``. Explicit values always win: base
    mode adds values only after the last of them. An index below its
    base-period level gives a value below the base unless ``base.floor`` is
    set, and an infinite base amount, such as a scale's ``-inf`` lowest
    threshold, stays infinite.

    The ``base`` block holds:

    * ``period`` (required): a year, such as ``2025``, or a date, such as
      ``1997-01-01`` (from Python, also an ``Instant``, or a ``Period``, read
      at its start). Base mode reads the index there, so it names the base
      in the index's own periods. Where an index's value at
      period ``Y`` stands for calendar year ``Y - 1``, a statute's base year
      ``Y - 1`` is ``period: Y``.
    * ``value`` (optional): the base amount. It defaults to the parameter's
      value at ``period``. When the parameter has a value there, a stated
      ``value`` must match it to one part in a billion, which catches a
      ``period`` one year off.
    * ``floor`` (optional, default ``false``): when ``true``, base mode counts
      the index as no lower than its base-period level, so the index ratio is
      at least 1 and a positive base never projects below itself. Statutes
      that add "the percentage (if any) by which" an index exceeds its
      base-year level, such as 26 U.S.C. 1(f)(3), floor the adjustment this
      way.

    Args:
        parameter: The parameter to uprate. Its ``values_list`` gains the
            projected values.
        root: The root of the parameter tree, where the index is looked up.
        meta: The parameter's uprating metadata, holding ``parameter``,
            ``base`` and optionally ``rounding``. It is read, never changed:
            a scale's brackets can share one dict.
        parameter_paths: The parameter's path in a cloned subtree, which
            scopes the index lookup; see :func:`get_parameter_paths`.

    Raises:
        ValueError: The metadata is malformed or combines ``base`` with
            ``start_instant``, ``at_defined_interval`` or ``self``; the index
            is undefined, not positive or not finite where base mode reads
            it; the base amount is missing, not a number, or differs from the
            parameter's value at the base period; the parameter has no values
            or its last value is null; or a projected value overflows.

    """
    if parameter_paths is None:
        parameter_paths = {}
    base_instant, stated_value, floor_at_base = parse_uprating_base(parameter, meta)
    rounding = (
        parse_increase_rounding(parameter, meta["rounding"])
        if "rounding" in meta
        else None
    )
    try:
        uprating_parameter = get_uprating_parameter(
            root,
            parameter,
            meta["parameter"],
            parameter_paths,
        )
    except ValueError as error:
        raise base_mode_error(parameter, f"its index: {error}") from error
    index_at_base = get_base_mode_index_value(
        parameter, uprating_parameter, base_instant
    )
    base_value = get_base_value(parameter, base_instant, stated_value)

    if not parameter.values_list:
        raise base_mode_error(parameter, "it has no values to project after.")
    latest = max(parameter.values_list, key=lambda value: value.instant_str)
    if latest.value is None:
        raise base_mode_error(
            parameter,
            f"its last value, at {latest.instant_str}, is null, which ends the "
            "parameter; base mode does not project past an explicit end.",
        )
    last_instant = instant(latest.instant_str)

    for entry in uprating_parameter.values_list[::-1]:
        entry_instant = instant(entry.instant_str)
        if entry_instant <= last_instant or entry_instant < base_instant:
            continue
        index_at_entry = get_base_mode_index_value(
            parameter, uprating_parameter, entry_instant
        )
        try:
            value = project_from_base(
                base_value,
                index_at_entry,
                index_at_base,
                rounding,
                floor=floor_at_base,
            )
        except OverflowError:
            value = math.copysign(math.inf, base_value)
        if not math.isfinite(value) and math.isfinite(base_value):
            raise base_mode_error(
                parameter,
                f"its projected value at {entry.instant_str} is {value!r}.",
            )
        parameter.values_list.append(
            _calculated_value(parameter, entry.instant_str, value)
        )
    parameter.values_list.sort(key=lambda x: x.instant_str, reverse=True)
    if (parent := getattr(parameter, "parent", None)) is not None:
        parent.clear_parent_cache()
