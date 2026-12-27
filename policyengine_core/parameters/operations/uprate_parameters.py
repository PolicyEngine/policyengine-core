"""Uprating: adding values to parameters past their last one, from an index's growth.

``uprate_parameters`` gives values to the parameters with their own ``uprating`` or
``calculated`` metadata. When an index or an input is one of them, it gets its values
before the parameters that use it. ``policyengine_core.parameters.growth`` reads the
metadata and calculates the values. The module also re-exports the helpers of the
private modules beside it.
"""

import inspect
import logging
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

from policyengine_core._public_names.deprecation import warn_deprecated
from policyengine_core._step_timings import _returned_tree, _timed_step
from policyengine_core.parameters._checked_values import is_number, is_real_number
from policyengine_core.parameters._dated_values import (
    ReplacesRemoval,
    is_calculated,
    law_entries,
)
from policyengine_core.parameters._indexed_changes import index_changes_again
from policyengine_core.parameters._reform_record import leaving_out_reform_values
from policyengine_core.parameters._todays_uprating_forms import (
    TODAYS_KEYS,
    TodaysForm,
    grow_todays_form,
    is_todays_form,
    todays_mapping,
)
from policyengine_core.parameters._uprating_rule import UpratingRule
from policyengine_core.parameters.growth import (
    get_uprating_dependency_name,
    grow_values,
    named_failure,
    read_calculated,
    read_uprating,
    sort_parameters_by_uprating_dependencies,
    used_parameter,
    with_the_laws_dates,
)
from policyengine_core.parameters.operations._base_mode_uprating import (
    BASE_MODE_UPRATING_KEYS,
    INCREASE_ROUNDING_FUNCTIONS,
    ROUNDING_KEYS,
    UPRATING_BASE_KEYS,
    base_mode_entries,
    base_mode_error,
    exact_decimal,
    get_base_mode_index_value,
    get_base_value,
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
from policyengine_core.parameters.operations._last_value_uprating import (
    dated_value,
    law_values,
)
from policyengine_core.parameters.operations._parameter_paths import (
    get_parameter_lookup_names,
    get_parameter_paths,
    get_parameter_scope_prefixes,
    get_scoped_uprating_dependency_names,
    get_uprating_parameter,
    join_parameter_path,
    map_original_parameter_path,
)
from policyengine_core.parameters.operations.interpolate_parameters import fill_gaps
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant
from policyengine_core.parameters.parameter_node import ParameterNode
from policyengine_core.parameters.value_sources import ValueSource

if TYPE_CHECKING:
    from collections.abc import Mapping

    from policyengine_core.parameters._uprating_rule import HasIndexReadingDay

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

logger = logging.getLogger(__name__)

#: How many of the files in today's forms one build's message lists.
_LISTED_FILES = 5


class _Projection(ParameterAtInstant):
    """A grown value in a tree pickled by core 3.50 or earlier. Nothing makes one."""

    source = ValueSource.CALCULATED


@_timed_step(counted_tree=_returned_tree)
def uprate_parameters(
    root: ParameterNode, system: "HasIndexReadingDay | None" = None
) -> ParameterNode:
    """Give parameters the values that their metadata grows or calculates.

    Args:
        root (ParameterNode): The root of the parameter tree.
        system (TaxBenefitSystem): The system the tree belongs to, whose
            ``index_reading_day`` a rule may leave to it; 1 January without one.

    Returns:
        ParameterNode: The same root, with uprating applied to descendants.

    """
    parameters = [
        parameter
        for parameter in root.get_descendants()
        if isinstance(parameter, Parameter)
    ]
    parameter_paths = get_parameter_paths(root)

    ordered_parameters = sort_parameters_by_uprating_dependencies(
        parameters, parameter_paths
    )
    for parameter in ordered_parameters:
        grow_parameter(parameter, root, parameter_paths, system)
    _report_todays_forms(ordered_parameters)
    return root


def grow_parameter(
    parameter: Parameter,
    root: ParameterNode,
    parameter_paths: dict[int, str],
    system: "HasIndexReadingDay | None" = None,
    *,
    again: bool = False,
) -> None:
    """Give a parameter all the values that growth, a function or indexing gives it.

    What the parameter's values depend on already has its own; see
    :func:`sort_parameters_by_uprating_dependencies`. ``again`` takes the place of the
    values that growth gave it before.
    """
    if parameter.metadata.get("calculated") is not None:
        calculate_parameter(parameter, root, parameter_paths)
    elif parameter.metadata.get("uprating") is not None:
        uprate_parameter(parameter, root, parameter_paths, system, again=again)
    index_changes_again(parameter, root, parameter_paths, system)


def _report_todays_forms(parameters: list[Parameter]) -> None:
    """Warn once that ``parameters`` have metadata in today's forms, if any has.

    The log names how many files have it, and the first of them.
    """
    files = sorted(
        {
            parameter.file_path or parameter.name
            for parameter in parameters
            if is_todays_form(parameter.metadata.get("uprating"))
        }
    )
    if files:
        logger.info(
            "Parameter files with an older form of uprating metadata: %d. First: %s",
            len(files),
            ", ".join(files[:_LISTED_FILES]),
        )
        warn_deprecated(
            "An older form of `uprating` metadata in a parameter file",
            stacklevel=_stacklevel_outside_core(),
        )


def _stacklevel_outside_core() -> int:
    """Return ``warn_deprecated``'s stacklevel for the first caller outside core.

    That is the country package or the code that builds the system, which has the
    parameter files.
    """
    frame = inspect.currentframe()
    stacklevel = 0
    while (
        frame is not None
        and frame.f_globals.get("__name__", "").partition(".")[0] == "policyengine_core"
    ):
        frame = frame.f_back
        stacklevel += 1
    return stacklevel


def normalize_uprating_metadata(meta: dict | str) -> dict:
    """Return uprating metadata as a mapping with today's keys.

    A string, such as ``"self"`` or an index's name, becomes
    ``{"parameter": meta}``, and a rule in the structure the mapping that gives the
    same values. A mapping with today's keys is returned unchanged.

    Raises:
        ValueError: The metadata is in the structure and isn't valid, or states a rule
            that no mapping with today's keys gives.

    """
    if isinstance(meta, str):
        return {"parameter": meta}
    if "index" in meta and TODAYS_KEYS.isdisjoint(meta):
        read_uprating(meta)  # refuses a rule that a file can't state
        return todays_mapping(UpratingRule.from_dict(meta).to_dict())
    return meta


def calculate_parameter(
    parameter: Parameter,
    root: ParameterNode,
    parameter_paths: dict[int, str] | None = None,
) -> None:
    """Give a parameter the values that its ``calculated`` function returns.

    They fill the dates on which the parameter has no law value, between two law
    values too. A law value of ``None`` counts as none.

    Args:
        parameter: The parameter, which has ``calculated`` metadata.
        root: The root of the parameter tree, where the inputs are looked up.
        parameter_paths: The parameters' paths, which scope the lookup in a cloned
            subtree; see :func:`get_parameter_paths`.

    """
    calculated = read_calculated(parameter)
    if calculated is None:
        return
    with named_failure("calculate", parameter):
        inputs = {
            path: used_parameter(root, parameter, path, parameter_paths or {})
            for path in calculated.inputs
        }
        values = calculated.calculate(parameter, inputs)
    with leaving_out_reform_values(parameter):
        _fill_values(parameter, _with_law_none_filled(parameter, values))


def uprate_parameter(
    parameter: Parameter,
    root: ParameterNode,
    parameter_paths: dict[int, str] | None = None,
    system: "HasIndexReadingDay | None" = None,
    *,
    again: bool = False,
) -> None:
    """Add grown values to a parameter according to its uprating metadata.

    ``growth.read_uprating`` reads the metadata and ``growth.grow_values`` calculates
    the values. Metadata in one of today's forms keeps that form's arithmetic. The
    values continue the law: a reform's changes to the parameter are left out while it
    grows, and apply on top of the grown values afterwards.

    Args:
        parameter: The parameter to uprate. Its ``values_list`` gains the
            projected values.
        root: The root of the parameter tree, where the index is looked up.
        parameter_paths: The parameter's path in a cloned subtree, which
            scopes the index lookup; see :func:`get_parameter_paths`.
        system: The system the tree belongs to; see :func:`uprate_parameters`.
        again: Whether to leave out first what an earlier call added.

    """
    if parameter_paths is None:
        parameter_paths = {}
    with leaving_out_reform_values(parameter):
        if again:
            _drop_grown_values(parameter)
        _add_grown_values(parameter, root, parameter_paths, system)


def _add_grown_values(
    parameter: Parameter,
    root: ParameterNode,
    parameter_paths: dict[int, str],
    system: "HasIndexReadingDay | None",
) -> None:
    rule, form = read_uprating(parameter.metadata["uprating"], system, parameter)
    last = _last_law_value(parameter)
    if form is not None:
        entries = _todays_entries(form, parameter, root, parameter_paths)
        _add_entries(parameter, entries)
    elif last is not None and isinstance(rule, UpratingRule):
        # The error for a plain path that names no parameter keeps its text.
        is_plain_path = isinstance(parameter.metadata["uprating"], str)
        with nullcontext() if is_plain_path else named_failure("uprate", parameter):
            index = used_parameter(
                root, parameter, rule.index.parameter, parameter_paths
            )
        with named_failure("uprate", parameter):
            values = grow_values(rule, parameter, with_the_laws_dates(index))
        _fill_values(parameter, values, replaces_after=last.instant_str)


def _drop_grown_values(parameter: Parameter) -> None:
    """Go back to what the parameter held before it first grew."""
    parameter.values_list = law_entries(parameter.values_list)
    if parameter.interpolated:
        fill_gaps(parameter)


def _last_law_value(parameter: Parameter) -> "ParameterAtInstant | None":
    """Return the parameter's last law value that isn't ``None``, if it has one."""
    return next((v for v in law_values(parameter) if v.value is not None), None)


def _todays_entries(
    form: TodaysForm,
    parameter: Parameter,
    root: ParameterNode,
    parameter_paths: dict[int, str],
) -> "list[ParameterAtInstant]":
    """Return the values that a block in one of today's forms adds."""
    meta = form.metadata
    if "base" in meta:
        index = _base_mode_index(parameter, root, meta, parameter_paths)
        return grow_todays_form(form, parameter, index)
    last = _last_law_value(parameter)
    if last is None:
        return []
    if meta["parameter"] == "self":
        index = construct_uprater_self(parameter, meta, last.instant_str)
    else:
        index = used_parameter(root, parameter, meta["parameter"], parameter_paths)
    with named_failure("uprate", parameter):
        return grow_todays_form(form, parameter, with_the_laws_dates(index))


def _with_law_none_filled(
    parameter: Parameter, values: "Mapping[str, Any]"
) -> dict[str, Any]:
    """Return a function's values, and one on each date where the law has ``None``.

    Such a date counts as one with no law value, so where the function gives none for
    it either, the value in effect before it goes on.
    """
    law = law_values(parameter)
    in_effect = {**values}
    in_effect.update(
        (entry.instant_str, entry.value) for entry in law if entry.value is not None
    )
    filled = {**values}
    for entry in law:
        if entry.value is None and entry.instant_str not in values:
            earlier = [date for date in in_effect if date < entry.instant_str]
            if earlier:
                filled[entry.instant_str] = in_effect[max(earlier)]
    return filled


def _add_entries(parameter: Parameter, entries: "list[ParameterAtInstant]") -> None:
    """Add entries that today's arithmetic made to the parameter's values."""
    law_count = len(law_values(parameter))
    parameter.values_list.extend(entries)
    parameter.values_list.sort(key=lambda x: x.instant_str, reverse=True)
    if len(parameter.values_list) > law_count:
        _clear_parent_cache(parameter)


def _fill_values(
    parameter: Parameter, values: "Mapping[str, Any]", replaces_after: str = ""
) -> None:
    """Set the values that growth or a function gives, by date, beside the law's.

    They replace the calculated values after ``replaces_after``, which an earlier run
    gave, and never a law value that isn't ``None``. A value in the place of a law value
    of ``None`` keeps it, for the next run to read. The first value is copied to an
    earlier date again where it was before.
    """
    law = law_values(parameter)
    filled = [entry for entry in law if entry.value is not None]
    filled += [
        entry
        for entry in parameter.values_list
        if is_calculated(entry) and entry.instant_str <= replaces_after
    ]
    stated = {entry.instant_str for entry in filled}
    removals: dict[str, ParameterAtInstant] = {
        entry.instant_str: entry for entry in law if entry.value is None
    }
    for date, value in values.items():
        if date in removals:
            filled.append(ReplacesRemoval.with_value(removals.pop(date), value))
        elif date not in stated:
            filled.append(dated_value(parameter, date, value, ValueSource.CALCULATED))
    filled += removals.values()
    filled.sort(key=lambda entry: entry.instant_str, reverse=True)
    for entry in parameter.values_list:
        if (
            entry.source is ValueSource.BACKDATED
            and filled
            and entry.instant_str < filled[-1].instant_str
        ):
            first_value = filled[-1].value
            filled.append(
                dated_value(
                    parameter, entry.instant_str, first_value, ValueSource.BACKDATED
                )
            )
    parameter.values_list = filled
    if values:
        _clear_parent_cache(parameter)


def _clear_parent_cache(parameter: Parameter) -> None:
    parent = getattr(parameter, "parent", None)
    if parent is not None:
        parent.clear_parent_cache()


def _base_mode_index(
    parameter: Parameter,
    root: ParameterNode,
    meta: dict,
    parameter_paths: dict[int, str],
) -> Parameter:
    """Return the index of a base-mode block, or raise base mode's error."""
    try:
        index = used_parameter(root, parameter, meta["parameter"], parameter_paths)
    except ValueError as error:
        raise base_mode_error(parameter, f"its index: {error}") from error
    return with_the_laws_dates(index)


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
    parse_uprating_base(parameter, meta)
    if "rounding" in meta:
        parse_increase_rounding(parameter, meta["rounding"])
    index = _base_mode_index(parameter, root, meta, parameter_paths or {})
    _add_entries(parameter, base_mode_entries(parameter, index, meta))
