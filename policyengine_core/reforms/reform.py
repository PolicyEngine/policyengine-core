"""The ``Reform`` class, a tax-benefit system changed from a baseline system.

``Reform.from_dict`` builds a reform class from parameter values, and
``set_parameter`` builds one that sets a single parameter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Union

from policyengine_core._step_timings import (
    _call_step,
    _returned_tree,
    _system_tree,
    _timed_step,
)
from policyengine_core.parameters import Parameter, ParameterAtInstant, ParameterNode
from policyengine_core.parameters.parameter_node import deepcopy_without_reads
from policyengine_core.taxbenefitsystems import TaxBenefitSystem

if TYPE_CHECKING:
    from collections.abc import Callable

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


def _eternity_update_kwargs(value: object) -> dict:
    """``"ETERNITY"`` -> the value applies for all time."""
    return {"value": value}


def _range_update_kwargs(period_key: str, value: object) -> dict:
    """``"start.stop"`` -> the bounded interval ``[start, stop]``."""
    start, stop = period_key.split(".")
    return {"start": instant_(start), "stop": instant_(stop), "value": value}


def _bounded_period_update_kwargs(period_key: str, value: object) -> dict:
    """Return update arguments that apply ``value`` over a compound period only.

    The key is a compound period such as ``"year:2026:5"`` or
    ``"month:2026-01:3"``, and the value applies over that bounded period only.
    """
    return {"period": period_(period_key), "value": value}


def _from_instant_update_kwargs(period_key: str, value: object) -> dict:
    """Return update arguments that apply ``value`` from a bare ISO instant onward.

    The key is an instant such as ``"2026"``, ``"2026-01"`` or ``"2026-01-01"``;
    the value applies from that instant onward (``stop`` omitted).
    """
    return {"start": instant_(period_key), "value": value}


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

    simulation: Simulation = None

    @_timed_step()
    def __init__(self, baseline: TaxBenefitSystem) -> None:
        """:param baseline: Baseline TaxBenefitSystem."""
        super().__init__(baseline.entities)
        self.baseline = baseline
        # Defer the private tree until the first direct access or modifier.
        # A first modifier can then make the only copy it needs.
        del self.parameters
        # Use a fresh at-instant cache so reform mutations aren't shadowed
        # by previously-computed baseline ``ParameterNodeAtInstant`` objects.
        self._parameters_at_instant_cache = {}
        self.variables = baseline.variables.copy()
        self.decomposition_file_path = baseline.decomposition_file_path
        self.key = self.__class__.__name__
        if not hasattr(self, "apply"):
            msg = f"Reform {self.key} must define an `apply` function"
            raise Exception(msg)  # noqa: TRY002  # another type changes the error's type name or what except clauses catch
        _call_step(
            "Reform.apply",
            self.apply,
            lambda _arguments, _result: self.parameters,
        )

        # Even a variable-only reform must have a snapshot when it returns.
        if "parameters" not in vars(self):
            self.parameters = deepcopy_without_reads(baseline.parameters)

    def __getattr__(self, attribute: str) -> Any:  # noqa: ANN401  # attribute of the baseline system
        """Return the baseline system's value for an attribute the reform lacks."""
        if attribute == "parameters":
            self.parameters = deepcopy_without_reads(self.baseline.parameters)
            return self.parameters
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

        The modifier receives a copy of the reform's current parameters, including
        earlier edits. If it raises, the reform keeps its previous tree.

        Args:
            modifier_function: A function that takes a :obj:`.ParameterNode` and should
                return an object of the same type.

        """
        # Work on a candidate so a failed modifier leaves earlier edits intact.
        current = (
            self.parameters if "parameters" in vars(self) else self.baseline.parameters
        )
        candidate = _call_step(
            "copy.deepcopy",
            lambda: deepcopy_without_reads(current),
            _returned_tree,
        )
        reform_parameters = None
        try:
            reform_parameters = modifier_function(candidate)
        finally:
            self._clear_parameter_caches(candidate, reform_parameters)
        if not isinstance(reform_parameters, ParameterNode):
            return ValueError(
                f"modifier_function {modifier_function.__name__} in module "
                f"{modifier_function.__module__} must return a "
                "ParameterNode"
            )
        self.parameters = reform_parameters
        return None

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
            * Compound bounded period (``"year:2026:5"`` / ``"month:2026-01:3"``):
              the value applies over that bounded period only.
            * ``"ETERNITY"``: the value applies for all time.

        Entries are applied in ascending start-instant order, so a
        later-starting key never clobbers an earlier one. Entries sharing a
        start instant are applied in their given order (the last wins for any
        overlap). Non-string keys are coerced to ``str``.

        The reform checks every path, period and value before applying any update.
        An error inside a custom parameter's update method can leave partial changes.

        Returns:
            A reform.

        """

        class reform(Reform):
            def apply(self) -> None:
                pending: list[tuple[Parameter, dict]] = []
                # Reading the parameters can make a country package copy them.
                root = self.parameters if parameter_values else None
                for path, change in parameter_values.items():
                    parameter = root.get_child(path) if root is not None else None
                    if not isinstance(parameter, Parameter):
                        message = f"'{path}' is not a parameter."
                        raise TypeError(message)
                    period_values = change
                    if not isinstance(period_values, dict):
                        period_values = {_SCALAR_REFORM_PERIOD: change}
                    updates = [
                        _period_key_update_kwargs(period_key, value)
                        for period_key, value in period_values.items()
                    ]
                    updates.sort(key=_update_start_instant)
                    for update in updates:
                        # Instants check calendar dates only when formatted.
                        start = _update_start_instant(update)
                        period = update.get("period")
                        if period is not None and period.size <= 0:
                            message = f"Period size for '{path}' must be positive."
                            raise ValueError(message)
                        stop = period.stop if period else update.get("stop")
                        dates = f"{start}.{stop}" if stop else str(start)
                        name = f"{path}[{dates}]"
                        if stop is not None and stop < start:
                            message = f"Range {name} ends before it starts."
                            raise ValueError(message)
                        ParameterAtInstant.validate_value(name, update["value"])
                        pending.append((parameter, update))

                for parameter, update in pending:
                    parameter.update(**update)
                if pending and self._parameters_at_instant_cache is not None:
                    self._parameters_at_instant_cache.clear()

        reform.country_id = country_id
        reform.parameter_values = parameter_values
        reform.name = name

        return reform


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
    raises ``ValueError`` when the path does not lead to a node.
    """
    stop_instant = None if stop is None else instant_(stop)
    start_instant = None if start is None else instant_(start)

    if isinstance(path, Parameter):
        path = path.name

    def modifier(parameters: ParameterNode) -> ParameterNode:
        node = parameters
        for segment in path.split("."):
            # The error below names the text before a bracket once it is split off.
            name = segment
            try:
                if "[" not in name:
                    node = node.children[name]
                else:
                    try:
                        name, index = name.split("[")
                        index = int(index[:-1])
                        node = node.children[name].brackets[index]
                    except Exception as error:
                        msg = (
                            "Invalid bracket syntax (should be e.g. "
                            "tax.brackets[3].rate"
                        )
                        raise ValueError(msg) from error
            except Exception as error:
                msg = f"Could not find the parameter {path} (failed at {name})."
                raise ValueError(msg) from error
        node.update(period=period, value=value, start=start_instant, stop=stop_instant)
        return parameters

    if return_modifier:
        return modifier

    class reform(Reform):
        def apply(self) -> None:
            self.modify_parameters(modifier)

    return reform
