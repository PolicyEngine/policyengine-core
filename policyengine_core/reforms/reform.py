"""The ``Reform`` class, a tax-benefit system changed from a baseline system.

``Reform.from_dict`` builds a reform class from parameter values, and
``set_parameter`` builds one that sets a single parameter.
"""

from __future__ import annotations

import copy
import dataclasses
import re
from typing import TYPE_CHECKING, Any, Union, cast

from policyengine_core._step_timings import (
    _call_step,
    _returned_tree,
    _system_tree,
    _timed_step,
)
from policyengine_core.parameters import (
    Parameter,
    ParameterAtInstant,
    ParameterChange,
    ParameterNode,
    UpratingRule,
)
from policyengine_core.parameters._indexed_changes import (
    apply_indexed_change,
    in_index_order,
)
from policyengine_core.parameters._reform_record import record_writes_as_reform
from policyengine_core.parameters._tree_state import raise_tree_version
from policyengine_core.parameters.operations._parameter_paths import (
    get_parameter_paths,
)
from policyengine_core.parameters.parameter_change import ALL_TIME_START
from policyengine_core.parameters.parameter_paths import (
    current_path_for,
    declare_parameter_paths,
    find_descendant,
)
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.taxbenefitsystems._applied_reforms import (
    continue_record,
    note_simulation_read,
    recorded_application,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from policyengine_core.reforms.structural_reform_report import (
        StructuralReformReport,
    )
    from policyengine_core.simulations import Simulation
from policyengine_core.periods import (
    Instant,
    Period,
)
from policyengine_core.periods import (
    instant as instant_,
)
from policyengine_core.periods import (
    period as period_,
)

# ---------------------------------------------------------------------------
# Reform period-key handling.
#
# A reform dict maps a parameter path to ``{period_key: value}``. Each
# ``period_key`` is classified by format and translated into keyword arguments
# for ``Parameter.update``. These are small pure functions so each format is
# independently testable.
# ---------------------------------------------------------------------------

_SCALAR_REFORM_PERIOD = "year:2000:100"
"""Window applied for the ``{path: scalar}`` shorthand (a value with no period)."""

_NO_END = "onward"
"""What a range names in place of its last day when the value has no end date."""

_NO_END_FROM = Instant((2100, 12, 31))
"""A last day on or after this one also means the value has no end date."""

_KEY_DATE = re.compile(r"[0-9]{4}(-[0-9]{2}(-[0-9]{2})?)?")

_ACCEPTED_KEYS = (
    "A reform's date is a day such as '2026-01-01' (or '2026-01' or '2026'), from "
    "which the value applies, a range such as '2026-01-01.2027-12-31' or "
    "'2026-01-01.onward', a period such as 'year:2026:2', or 'ETERNITY'."
)


def _key_instant(date: str) -> Instant:
    """Return the instant a date in a period key names."""
    named = instant_(date) if _KEY_DATE.fullmatch(date) else None
    if named is None:
        message = f"'{date}' is not a valid instant. {_ACCEPTED_KEYS}"
        raise ValueError(message)
    return named


def _eternity_update_kwargs(value: object) -> dict:
    """``"ETERNITY"`` -> the value applies for all time."""
    return {"value": value}


def _range_update_kwargs(period_key: str, value: object) -> dict:
    """``"start.stop"`` -> the bounded interval ``[start, stop]``.

    ``"start.onward"``, or a ``stop`` on or after 2100-12-31, has no end.
    """
    start, _, stop = period_key.partition(".")
    update_kwargs = {"start": _key_instant(start), "value": value}
    if stop != _NO_END and (stop_instant := _key_instant(stop)) < _NO_END_FROM:
        update_kwargs["stop"] = stop_instant
    return update_kwargs


def _bounded_period_update_kwargs(period_key: str, value: object) -> dict:
    """Return update arguments that apply ``value`` over a compound period only.

    The key is a compound period such as ``"year:2026:5"`` or
    ``"month:2026-01:3"``, and the value applies over that bounded period only.
    A period that ends on or after 2100-12-31 has no end.
    """
    _key_instant(period_key.split(":")[1])
    period = period_(period_key)
    if period.size > 0 and period.stop >= _NO_END_FROM:
        return {"start": period.start, "value": value}
    return {"period": period, "value": value}


def _from_instant_update_kwargs(period_key: str, value: object) -> dict:
    """Return update arguments that apply ``value`` from a bare ISO instant onward.

    The key is an instant such as ``"2026"``, ``"2026-01"`` or ``"2026-01-01"``;
    the value applies from that instant onward (``stop`` omitted).
    """
    return {"start": _key_instant(period_key), "value": value}


def _period_key_update_kwargs(period_key: object, value: object) -> dict:
    """Translate one ``period_key`` into ``Parameter.update`` kwargs.

    Non-string keys (e.g. an int year) are coerced to ``str`` so they behave
    like their string form rather than raising.
    """
    period_key = str(period_key)
    if period_key == "ETERNITY":
        return _eternity_update_kwargs(value)
    if "." in period_key:
        return _range_update_kwargs(period_key, value)
    if ":" in period_key:
        return _bounded_period_update_kwargs(period_key, value)
    return _from_instant_update_kwargs(period_key, value)


def _update_start_instant(update_kwargs: dict) -> Instant:
    """Return the instant an update begins at, used to order the updates.

    Updates are applied in this order so a later-starting key can't clobber an
    earlier one via ``stop=None``. Value-only (``ETERNITY``) updates sort
    first, as the all-time base.
    """
    if "start" in update_kwargs:
        return update_kwargs["start"]
    if "period" in update_kwargs:
        return update_kwargs["period"].start
    return Instant((1, 1, 1))


def _parameter_change(path: str, update_kwargs: dict) -> ParameterChange:
    """Return the change that ``update_kwargs`` make to the parameter at ``path``.

    Formatting an instant checks that the calendar has the day.
    """
    value, indexing = _value_and_indexing(path, update_kwargs["value"])
    if "period" in update_kwargs:
        period = update_kwargs["period"]
        if period.size <= 0:
            message = f"Period size for '{path}' must be positive."
            raise ValueError(message)
        start, stop = str(period.start), str(period.stop)
    elif "start" not in update_kwargs:
        start, stop = ALL_TIME_START, None
    else:
        start, stop = str(update_kwargs["start"]), update_kwargs.get("stop")
        stop = None if stop is None else str(stop)
    return ParameterChange(path, start, stop, value=value, indexing=indexing)


def _value_and_indexing(path: str, value: object) -> tuple[object, UpratingRule | None]:
    """Read a reform dictionary's value, which can state how it is indexed."""
    if not isinstance(value, dict) or "value" not in value:
        return value, None
    unknown_keys = [str(key) for key in value if key not in ("value", "indexing")]
    if unknown_keys:
        message = (
            f"A value of '{path}' takes only `value` and `indexing`, not "
            + ", ".join(f"`{key}`" for key in unknown_keys)
            + "."
        )
        raise ValueError(message)
    if value.get("indexing") is None:
        return value["value"], None
    try:
        return value["value"], UpratingRule.from_dict(value["indexing"])
    except ValueError as error:
        message = f"Failed to read the `indexing` of a value of '{path}': {error}"
        raise ValueError(message) from error


def _tree_with(system: TaxBenefitSystem, paths: Iterable[str]) -> ParameterNode:
    """Return the system's parameters, once each of ``paths`` names one of them."""
    # Reading the parameters can make a country package copy them.
    root = system.parameters
    for path in paths:
        parameter = None if root is None else root.get_child(path)
        if not isinstance(parameter, Parameter):
            message = f"'{path}' is not a parameter."
            raise TypeError(message)
    return cast("ParameterNode", root)  # Each path was found below it.


def _check_values(changes: Iterable[ParameterChange]) -> None:
    """Raise an error unless a parameter can hold the value of each change."""
    for change in changes:
        last_day = "" if change.end is None else f".{change.end}"
        name = f"{change.path}[{change.start}{last_day}]"
        ParameterAtInstant.validate_value(name, change.value)


def _with_current_path(change: ParameterChange, root: ParameterNode) -> ParameterChange:
    """Return ``change`` under its parameter's current path.

    A country can declare old paths, and the changes to an index are found by one
    path before what is indexed with it.
    """
    current_path = current_path_for(root, change.path)
    if current_path == change.path:
        return change
    return dataclasses.replace(change, path=current_path)


def _changes_from_dict(
    parameter_values: dict, root: ParameterNode
) -> list[ParameterChange]:
    """Return the changes a reform dictionary makes, in the order they apply.

    Those of an old path and of its current one are put in one order. Every change is
    read, and then checked, including one that a value with no period replaces.
    """
    given_changes: list[ParameterChange] = []
    dated_changes: dict[str, list[tuple[Instant, ParameterChange]]] = {}
    for path, given in parameter_values.items():
        has_periods = isinstance(given, dict)
        period_values = given if has_periods else {_SCALAR_REFORM_PERIOD: given}
        updates = [
            _period_key_update_kwargs(period_key, value)
            for period_key, value in period_values.items()
        ]
        updates.sort(key=_update_start_instant)
        new_changes = [
            (
                _update_start_instant(update_kwargs),
                _parameter_change(path, update_kwargs),
            )
            for update_kwargs in updates
        ]
        given_changes.extend(change for _, change in new_changes)
        current_path = current_path_for(root, path)
        if not has_periods:
            # It replaces what the parameter's other path was given before.
            dated_changes.pop(current_path, None)
        dated_changes.setdefault(current_path, []).extend(new_changes)
    _check_values(given_changes)
    return [
        _with_current_path(change, root)
        for changes in dated_changes.values()
        for _, change in sorted(changes, key=lambda dated_change: dated_change[0])
    ]


def _apply_change(parameter: Parameter, change: ParameterChange) -> None:
    """Apply one change of a reform, without ``indexing``, to its parameter."""
    parameter.update(
        start=None if change.start == ALL_TIME_START else instant_(change.start),
        stop=None if change.end is None else instant_(change.end),
        value=cast("float | list | None", change.value),
    )


def _apply_changes(
    system: TaxBenefitSystem, root: ParameterNode, changes: list[ParameterChange]
) -> None:
    """Apply checked ``changes`` to ``root``, the system's parameters."""
    parameters = {
        path: cast("Parameter", root.get_child(path))
        for path in dict.fromkeys(change.path for change in changes)
    }
    indexed = any(change.indexing is not None for change in changes)
    parameter_paths = get_parameter_paths(root) if indexed else {}
    ordered_changes = in_index_order(changes, parameters, root, parameter_paths)
    attributes = {path: dict(vars(found)) for path, found in parameters.items()}
    try:
        for change in ordered_changes:
            parameter = parameters[change.path]
            if change.indexing is not None:
                apply_indexed_change(change, parameter, root, parameter_paths, system)
                continue
            _apply_change(parameter, change)
    except Exception:
        # An indexed change can only be checked once its index has its own values.
        for path, parameter in parameters.items():
            vars(parameter).clear()
            vars(parameter).update(attributes[path])
            raise_tree_version(parameter)
        raise


class Reform(TaxBenefitSystem):
    """A modified TaxBenefitSystem.

    All reforms must subclass `Reform` and implement a method `apply()`.

    In this method, the reform can add or replace variables and call `modify_parameters`
    to modify the parameters of the legislation.

    Example:
        >>> from policyengine_core import reforms
        >>> from policyengine_core.parameters import load_parameter_file
        >>>
        >>> def modify_my_parameters(parameters):
        >>>     # Add new parameters
        >>>     new_parameters = load_parameter_file(
        >>>         name='reform_name', file_path='path_to_yaml_file.yaml'
        >>>     )
        >>>     parameters.add_child('reform_name', new_parameters)
        >>>
        >>>     # Update a value
        >>>     parameters.taxes.some_tax.some_param.update(
        >>>         period=some_period, value=1000.0
        >>>     )
        >>>
        >>>    return parameters
        >>>
        >>> class MyReform(reforms.Reform):
        >>>    def apply(self):
        >>>        self.add_variable(some_variable)
        >>>        self.update_variable(some_other_variable)
        >>>        self.modify_parameters(modifier_function = modify_my_parameters)

    """

    name: str | None = None
    """The name of the reform. This is used to identify the reform in the UI."""

    country_id: str | None = None
    """The country id of the reform, if one was given."""

    parameter_values: dict = None
    """The parameter values a reform created by :meth:`Reform.from_dict` applies."""

    @_timed_step()
    def __init__(self, baseline: TaxBenefitSystem) -> None:
        """:param baseline: Baseline TaxBenefitSystem."""
        super().__init__(baseline.entities)
        self.baseline = baseline
        # Clone the parameter tree so in-place mutations inside ``apply()``
        # (``set_parameter(...)`` or ``self.parameters.path.update(...)``)
        # don't leak into the baseline. ``modify_parameters()`` was already
        # deep-copying, but plenty of reforms mutate ``self.parameters``
        # directly (bug C4).
        if baseline.parameters is not None:
            self.parameters = baseline.parameters.clone()
        else:
            self.parameters = None
        # Use a fresh at-instant cache so reform mutations aren't shadowed
        # by previously-computed baseline ``ParameterNodeAtInstant`` objects.
        self._parameters_at_instant_cache = {}
        self.variables = baseline.variables.copy()
        self.decomposition_file_path = baseline.decomposition_file_path
        # ``load_parameters`` in ``apply`` then declares the same paths. These are
        # dictionaries because a country's own mapping may not be copyable.
        self.parameter_aliases: Mapping[str, str] = dict(
            getattr(baseline, "parameter_aliases", {})
        )
        self.removed_parameters: Mapping[str, str] = dict(
            getattr(baseline, "removed_parameters", {})
        )
        # A class attribute, so ``__getattr__`` never reaches the country's own.
        self.index_reading_day = baseline.index_reading_day
        self.key = self.__class__.__name__
        if not hasattr(self, "apply"):
            msg = f"Reform {self.key} must define an `apply` function"
            raise Exception(msg)  # noqa: TRY002  # another type changes the error's type name or what except clauses catch
        record_writes_as_reform(self.parameters)
        continue_record(self, baseline)
        with recorded_application(self, type(self)):
            _call_step(
                "Reform.apply",
                self.apply,
                lambda _arguments, _result: self.parameters,
            )
        # ``apply`` can have replaced the tree.
        declare_parameter_paths(self, self.__dict__.get("parameters"))

    @property
    def simulation(self) -> Simulation:
        """The simulation that last used this system, or ``None`` before the first."""
        note_simulation_read(self)
        return cast("Simulation", self.__dict__.get("simulation"))

    @simulation.setter
    def simulation(self, simulation: Simulation) -> None:
        self.__dict__["simulation"] = simulation

    @simulation.deleter
    def simulation(self) -> None:
        if "simulation" not in self.__dict__:
            message = f"{type(self).__name__!r} object has no attribute 'simulation'"
            raise AttributeError(message, name="simulation", obj=self)
        del self.__dict__["simulation"]

    def __getattr__(self, attribute: str) -> Any:  # noqa: ANN401  # attribute of the baseline system
        """Return the baseline system's value for an attribute the reform lacks."""
        return getattr(self.baseline, attribute)

    def structural_reform_report(self) -> StructuralReformReport | None:
        """Return the structural reform report of the system this reform was built on.

        ``TaxBenefitSystem`` defines the hook, so ``__getattr__`` never
        reaches the country's override.
        """
        return self.baseline.structural_reform_report()

    def preprocess_situation(
        self, situation: dict, default_period: str | int | Period | None = None
    ) -> dict:
        """Return ``situation`` as preprocessed by the country system's hook.

        The hook is ``preprocess_situation``, and the country system is the first
        baseline, through any chain of reforms, that is not a ``Reform``. Its
        class's hook runs with this reform as the system. A hook set on the
        country system instance is called as it is, with only ``situation`` and
        ``default_period``: a plain function receives no system, and a bound
        method runs bound to its own instance.
        """
        # TaxBenefitSystem defines a no-op hook, so ``__getattr__`` never
        # reaches the country's override. Run the country system's hook with
        # this reform as the system, so the hook reads the reformed parameters
        # and variables. A hook set on the country system instance itself
        # stays bound to that instance.
        country_system = self.baseline
        while isinstance(country_system, Reform):
            country_system = country_system.baseline
        instance_hook = vars(country_system).get("preprocess_situation")
        if instance_hook is not None:
            return instance_hook(situation, default_period)
        return type(country_system).preprocess_situation(
            self, situation, default_period
        )

    @property
    def full_key(self) -> str:
        """The reform's key, preceded by its baseline's full key and a dot.

        The baseline's full key is left out if the baseline has no ``key``.
        """
        key = self.key
        if key is None:
            msg = f"key was not set for reform {self} (name: {self.name!r})"
            raise AssertionError(msg)
        if self.baseline is not None and hasattr(self.baseline, "key"):
            baseline_full_key = self.baseline.full_key
            key = f"{baseline_full_key}.{key}"
        return key

    @_timed_step(counted_tree=_system_tree)
    def modify_parameters(
        self, modifier_function: Callable[[ParameterNode], ParameterNode]
    ) -> None:
        """Make modifications on the parameters of the legislation.

        Call this function in `apply()` if the reform asks for legislation parameter
        modifications.

        Args:
            modifier_function: A function that takes a :obj:`.ParameterNode` and
                returns it with the changes. It is given a copy of the baseline's
                parameters.

        Raises:
            ValueError: ``modifier_function`` returns anything else, such as
                nothing.

        """
        baseline_parameters = self.baseline.parameters
        baseline_parameters_copy = _call_step(
            "copy.deepcopy",
            lambda: copy.deepcopy(baseline_parameters),
            _returned_tree,
        )
        record_writes_as_reform(baseline_parameters_copy)
        reform_parameters = None
        try:
            reform_parameters = modifier_function(baseline_parameters_copy)
        finally:
            self._clear_parameter_caches(baseline_parameters_copy, reform_parameters)
        if isinstance(reform_parameters, ParameterNode):
            declare_parameter_paths(self, reform_parameters)
            self.parameters = reform_parameters
            record_writes_as_reform(reform_parameters)
            return
        # A functools.partial has no __name__.
        name = getattr(modifier_function, "__name__", repr(modifier_function))
        message = (
            f"modifier_function {name} in module "
            f"{modifier_function.__module__} must return a "
            "ParameterNode"
        )
        raise ValueError(message)

    @staticmethod
    def from_dict(
        parameter_values: dict,
        country_id: str | None = None,
        name: str | None = None,
    ) -> Reform:
        """Create a reform from a dictionary of parameters.

        Args:
            parameter_values: A mapping of ``path -> {period_key: value}``
                (or the ``path -> scalar`` shorthand, applied across
                ``year:2000:100``).
            country_id: The country ID, stored on the reform class as
                ``country_id``.
            name: The reform's name, stored on the reform class as ``name``.

        Period-key formats, interpreted per parameter (see the module-level
        ``_*_update_kwargs`` helpers):
            * Bare ISO instant (``"2026"`` / ``"2026-01"`` / ``"2026-01-01"``):
              the value applies **from that instant onward**, flattening any
              later scheduled breakpoints (e.g. uprating). The instant is
              literal: ``{"2026-06-01": v}`` applies from 1 June 2026, so an
              annual value read at 1 January 2026 is still the baseline - use
              ``"2026-01-01"`` for a full-year-onward change. To keep later
              breakpoints, bound the change with a range instead.
            * Range ``"start.stop"`` (e.g. ``"2026-01-01.2027-12-31"``): the
              value applies over the bounded interval ``[start, stop]``; the
              prior value is restored afterwards.
            * Range ``"start.onward"``: the value applies from ``start`` with no
              end date, as with a bare instant.
            * Compound bounded period (``"year:2026:5"`` / ``"month:2026-01:3"``):
              the value applies over that bounded period only.
            * ``"ETERNITY"``: the value applies for all time.

        A value can also be ``{"value": <value>, "indexing": {...}}``. Its
        ``indexing`` states how the value grows in later years, with the keys of a
        parameter file's ``uprating`` metadata (see :class:`.UpratingRule`), and
        each of them can be left out. ``index.parameter`` is then ``current_law``:
        the value grows as the parameter does in current law.

        A range or period that ends on or after 2100-12-31 has no end date.
        Months and days have two digits. Any other key raises ``ValueError``,
        which names the accepted ones.

        Entries are applied in ascending start-instant order, so a
        later-starting key never clobbers an earlier one. Entries sharing a
        start instant are applied in their given order (the last wins for any
        overlap). Non-string keys are coerced to ``str``.

        A path can be an old one that the country declares. Entries that reach
        one parameter by two paths are applied as entries of one path, those of
        the path given later last, and a value given with no period replaces
        what was given before it.

        The reform checks every path, period and value before applying any update.
        An error inside a custom parameter's update method can leave partial changes.

        Returns:
            A reform.

        """

        # policyengine-uk recognises this class by its qualified name, and its
        # changes by the name ``parameter_values`` in ``apply``.
        class reform(Reform):
            def apply(self) -> None:
                if not parameter_values:
                    return
                root = _tree_with(self, parameter_values)
                changes = _changes_from_dict(parameter_values, root)
                _apply_changes(self, root, changes)
                if self._parameters_at_instant_cache is not None:
                    self._parameters_at_instant_cache.clear()

        reform.country_id = country_id
        reform.parameter_values = parameter_values
        reform.name = name

        # Core's annotations write ``Reform`` for a reform class, as on ``Simulation``.
        return cast("Reform", reform)

    @staticmethod
    def from_changes(
        changes: Iterable[ParameterChange],
        country_id: str | None = None,
        name: str | None = None,
    ) -> Reform:
        """Create a reform from parameter changes.

        The reform checks every path and value before applying any change, as
        one from :meth:`from_dict` does.

        Args:
            changes: The changes, applied together in this order: where two
                cover the same day of a parameter, the later one applies. A
                change's path can be an old one that the country declares.
            country_id: The country ID, stored on the reform class as
                ``country_id``.
            name: The reform's name, stored on the reform class as ``name``.

        """
        given_changes = tuple(changes)
        paths = tuple(change.path for change in given_changes)

        class ChangesReform(Reform):
            def apply(self) -> None:
                if not given_changes:
                    return
                root = _tree_with(self, paths)
                _check_values(given_changes)
                changes = [_with_current_path(change, root) for change in given_changes]
                _apply_changes(self, root, changes)
                if self._parameters_at_instant_cache is not None:
                    self._parameters_at_instant_cache.clear()

        ChangesReform.country_id = country_id
        ChangesReform.name = name

        return cast("Reform", ChangesReform)


def set_parameter(
    path: Parameter | str,
    value: float,
    period: str | None = None,
    start: str | None = None,
    stop: str | None = None,
    return_modifier=False,
) -> Reform:
    """Build a reform class that sets the value of one parameter.

    ``path`` is a ``Parameter`` or its dot-separated name, in which a step such
    as ``rates[2]`` selects bracket 2 of the scale ``rates``. The modifier calls
    the parameter's ``update`` with ``value`` and either ``period`` or ``start``
    and ``stop``. With ``return_modifier``, return the modifier function, which
    takes and returns a parameter tree, instead of a reform class. The modifier
    raises ``ValueError`` when the path does not lead to a node: a
    ``RemovedParameterError``, with the country's message, when the country
    removed it. An old path that the country declares changes the parameter's
    current one.
    """
    stop_instant = None if stop is None else instant_(stop)
    start_instant = None if start is None else instant_(start)

    if isinstance(path, Parameter):
        path = path.name

    def modifier(parameters: ParameterNode) -> ParameterNode:
        node, _ = find_descendant(parameters, path)
        node.update(period=period, value=value, start=start_instant, stop=stop_instant)
        return parameters

    if return_modifier:
        return modifier

    class reform(Reform):
        def apply(self) -> None:
            self.modify_parameters(modifier)

    return reform
