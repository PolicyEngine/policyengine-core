"""The ``Reform`` class, a tax-benefit system changed from a baseline system.

``Reform.from_dict`` builds a reform class from parameter values, and
``set_parameter`` builds one that sets a single parameter.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
from collections.abc import Mapping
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
from policyengine_core.periods import instant as instant_
from policyengine_core.reforms.reform_dictionary import (
    _require_dictionary,
    in_date_order,
    parameter_changes_from_dict,
    read_period_key,
)
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.taxbenefitsystems._applied_reforms import (
    WHILE_APPLYING,
    continue_record,
    note_simulation_read,
)
from policyengine_core.taxbenefitsystems.parameter_build import (
    PARAMETER_BUILD_SETTINGS,
    applying_reform,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from policyengine_core.periods import Period
    from policyengine_core.reforms.structural_reform_report import (
        StructuralReformReport,
    )
    from policyengine_core.simulations import Simulation


def _period_key_update_kwargs(period_key: object, value: object) -> dict:
    """Return the ``Parameter.update`` arguments that give ``value`` for a date key.

    policyengine-uk imports this function. ``read_period_key`` is the public one.
    """
    first_day, last_day = read_period_key(str(period_key), "a parameter")
    update_kwargs = {"value": value}
    if first_day != ALL_TIME_START:
        update_kwargs["start"] = instant_(first_day)
    if last_day is not None:
        update_kwargs["stop"] = instant_(last_day)
    return update_kwargs


class _AppliedChanges:
    """``Reform.parameter_changes`` of a class that ``Reform`` made, and its subclasses.

    It is ``None`` on a subclass that doesn't keep the class's ``apply``. The changes
    are read each time: a dictionary's reform applies what it holds at that moment.
    """

    def __init__(
        self,
        reform: type[Reform],
        read_changes: Callable[[], Iterable[ParameterChange]],
    ) -> None:
        self._apply = vars(reform)["apply"]
        self._read_changes = read_changes

    def __get__(
        self, instance: object, owner: type | None = None
    ) -> tuple[ParameterChange, ...] | None:
        if getattr(owner, "apply", None) is not self._apply:
            return None
        return tuple(self._read_changes())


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


def _in_one_order(
    changes: list[ParameterChange], parameter_values: Mapping, root: ParameterNode
) -> list[ParameterChange]:
    """Put a dictionary's changes to one parameter in one order, under its own path.

    A country can declare old paths, so a dictionary can name a parameter by two. Its
    changes are then those of one path. A value with no key replaces what the other
    path was given before it.
    """
    changes_by_path: dict[str, list[ParameterChange]] = {}
    for path, path_changes in itertools.groupby(
        changes, key=lambda change: change.path
    ):
        current_path = current_path_for(root, path)
        if not isinstance(parameter_values[path], Mapping):
            changes_by_path.pop(current_path, None)
        changes_by_path.setdefault(current_path, []).extend(
            _with_current_path(change, root) for change in path_changes
        )
    return [
        change
        for of_one in changes_by_path.values()
        for change in in_date_order(of_one)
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

    parameter_changes: tuple[ParameterChange, ...] | None = None
    """The changes a reform created by :meth:`Reform.from_dict` or
    :meth:`Reform.from_changes` applies, in order. ``None`` for any other, and for
    a subclass with an ``apply`` of its own.

    One from :meth:`Reform.from_dict` converts its dictionary at each read, which
    raises ``ReformDictionaryError`` for a key that can't be read."""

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
        # Class attributes, so ``__getattr__`` never reaches the country's own. Core's
        # stand in where the baseline is another object, without them.
        for setting in PARAMETER_BUILD_SETTINGS:
            setattr(self, setting, getattr(baseline, setting, getattr(self, setting)))
        self.key = self.__class__.__name__
        if not hasattr(self, "apply"):
            msg = f"Reform {self.key} must define an `apply` function"
            raise Exception(msg)  # noqa: TRY002  # another type changes the error's type name or what except clauses catch
        continue_record(self, baseline)
        with applying_reform(self, type(self)):
            _call_step(
                "Reform.apply",
                self.apply,
                lambda _arguments, _result: self.parameters,
            )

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

    def _as_country_system(self) -> TaxBenefitSystem:
        """Return a system of the country's class with this reform's parameters.

        A step that builds the country's parameters is called with it. Called with
        this reform, the step would find the country's methods bound to the system
        that the reform was made from, and change that one.
        """
        country_system = self.baseline
        while isinstance(country_system, Reform):
            country_system = country_system.baseline
        system = copy.copy(country_system)
        vars(system)["_parameters_at_instant_cache"] = {}
        for attribute in WHILE_APPLYING:
            vars(system).pop(attribute, None)
        system.variables = self.variables
        system.parameters = self.parameters
        return system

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

        ``parameter_changes_from_dict`` reads the dictionary when the reform
        applies, and ``read_period_key`` lists the date keys.

        Args:
            parameter_values: Each parameter's path, with its values by date key
                or with one value, which applies from 2000 to 2099.
            country_id: The country ID, stored on the reform class as
                ``country_id``.
            name: The reform's name, stored on the reform class as ``name``.

        A value applies on the days its key names. With no end date it also
        replaces the parameter's later values, such as uprated ones, and with one
        the parameter has its own values again afterwards. The first day is
        literal: ``{"2026-06-01": v}`` applies from 1 June 2026, so an annual
        value read at 1 January 2026 is still the baseline's.

        A value can also be ``{"value": <value>, "indexing": {...}}``. Its
        ``indexing`` states how the value grows in later years, with the keys of a
        parameter file's ``uprating`` metadata (see :class:`.UpratingRule`), and
        each of them can be left out. ``index.parameter`` is then ``current_law``:
        the value grows as the parameter does in current law.

        A parameter's values apply in the order of their first days, so where two
        cover the same day, the one that starts later applies. Of values that
        start together, the last one given applies.

        A path can be an old one that the country declares. The changes that reach
        one parameter by two paths apply as changes of one path, and a value given
        with no key replaces what was given before it.

        The reform checks every path, key and value before applying any update.
        An error inside a custom parameter's update method can leave partial changes.

        Returns:
            A reform.

        Raises:
            ReformDictionaryError: ``parameter_values`` isn't a dictionary.

        """
        _require_dictionary(parameter_values)

        # policyengine-uk recognises this class by its qualified name, and its
        # changes by the name ``parameter_values`` in ``apply``.
        class reform(Reform):
            def apply(self) -> None:
                if not parameter_values:
                    return
                root = _tree_with(self, parameter_values)
                changes = parameter_changes_from_dict(parameter_values)
                _check_values(changes)
                changes = _in_one_order(changes, parameter_values, root)
                _apply_changes(self, root, changes)
                if self._parameters_at_instant_cache is not None:
                    self._parameters_at_instant_cache.clear()

        reform.country_id = country_id
        reform.parameter_values = parameter_values
        reform.parameter_changes = cast(
            "tuple[ParameterChange, ...]",
            _AppliedChanges(
                reform, lambda: parameter_changes_from_dict(parameter_values)
            ),
        )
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
        paths = [change.path for change in given_changes]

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
        ChangesReform.parameter_changes = cast(
            "tuple[ParameterChange, ...]",
            _AppliedChanges(ChangesReform, lambda: given_changes),
        )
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
