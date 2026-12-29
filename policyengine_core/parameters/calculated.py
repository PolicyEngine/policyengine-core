"""Parameters whose values a named function calculates from declared inputs.

A parameter states ``metadata.calculated``: the ``function``, as ``module:name``, the
``inputs``, as parameter paths, and the ``arguments``. Core calls the function with
``CalculationInputs`` once its inputs have their values, and fills the dates it
returns that the parameter's own law values leave free.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple, Self, cast

from policyengine_core.parameters._reform_record import (
    stated_values,
    values_on_the_laws_dates,
)
from policyengine_core.parameters._uprating_rule import refuse
from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant
from policyengine_core.parameters.parameter_change import ALL_TIME_START
from policyengine_core.parameters.value_sources import ValueSource
from policyengine_core.periods import instant as get_instant

if TYPE_CHECKING:
    from collections.abc import Iterable

    from policyengine_core.parameters.parameter import Parameter
    from policyengine_core.parameters.parameter_change import ParameterChange
    from policyengine_core.periods import Instant

#: Core's own functions that any parameter may name.
CORE_CALCULATIONS = "policyengine_core.parameters.calculations"

#: Metadata that a parameter with ``calculated`` can't have too: the function gives the
#: values that these would.
NOT_WITH_CALCULATED = ("uprating", "interpolation")

_CALCULATED_KEYS = ("function", "inputs", "arguments")


class DatedValue(NamedTuple):
    """One of a parameter's values: the date it starts and what it is."""

    date: str
    value: Any
    metadata: Mapping[str, Any] = MappingProxyType({})
    source: ValueSource = ValueSource.LAW


@dataclass(frozen=True)
class CalculationInputs:
    """What a calculated parameter's function is given."""

    path: str
    """The path of the parameter being calculated."""

    arguments: Mapping[str, Any] = field(default_factory=dict)
    """The ``arguments`` its metadata states."""

    own_values: tuple[DatedValue, ...] = ()
    """
    The parameter's own law values, newest first, never a value a reform sets or core
    calculates. So a reform to the parameter doesn't change what its function grows
    from.
    """

    own_changes: tuple[ParameterChange, ...] = ()
    """
    A reform's changes to the parameter, in the order they apply; empty without one.
    They apply on top of the values that the function returns, so a function reads them
    only to have the values after a change follow it.
    """

    parameters: Mapping[str, Parameter] = field(default_factory=dict)
    """The declared inputs, by the path that the metadata gives each."""

    def __call__(self, path: str, instant: Instant | str) -> float | None:
        """Return the value at ``instant`` of the declared input ``path``.

        That is ``None`` before the input's first value, even where core copied that
        value to an earlier date: core does so after it calls the function.
        """
        date = _date_text(instant)
        return next(
            (entry.value for entry in self.input_values(path) if entry.date <= date),
            None,
        )

    def input_values(self, path: str) -> tuple[DatedValue, ...]:
        """Return every dated value of the declared input ``path``, newest first.

        Each has its source. Where a reform changes the input, the reform's values
        take the place of the law's, on the law's dates too. Where it ends before the
        law's first value, the input has the value ``None`` from then on.
        """
        return _dated_values(values_on_the_laws_dates(self._input(path)))

    def law_values(self, path: str) -> tuple[DatedValue, ...]:
        """Return the law values of the declared input ``path``, newest first.

        They leave out grown and calculated values, and any change that a reform makes.
        """
        return _dated_values(stated_values(self._input(path)))

    def _input(self, path: str) -> Parameter:
        if path not in self.parameters:
            message = f"{path} isn't one of the inputs that {self.path} declares."
            raise KeyError(message)
        return self.parameters[path]


def _date_text(date: Instant | str) -> str:
    """Return a date as text.

    The date of an all-time value is text already, with a year that no calendar has.
    """
    return ALL_TIME_START if date == ALL_TIME_START else str(get_instant(date))


def _dated_values(entries: Iterable[ParameterAtInstant]) -> tuple[DatedValue, ...]:
    # The metadata is copied, as the entries can be another tree's too.
    return tuple(
        DatedValue(entry.instant_str, entry.value, dict(entry.metadata), entry.source)
        for entry in entries
    )


@dataclass(frozen=True)
class CalculatedParameter:
    """The function that calculates a parameter, with its inputs and arguments."""

    function: str
    """``module:name``, in the country package that owns the file or in
    ``policyengine_core.parameters.calculations``."""

    inputs: tuple[str, ...] = ()
    """The paths of the parameters that the function may read."""

    arguments: Mapping[str, Any] = field(default_factory=dict)
    """What else the function is given, as the file writes it."""

    @classmethod
    def from_dict(cls, metadata: object) -> Self:
        """Read a parameter's ``calculated`` metadata.

        Raises:
            ValueError: The metadata isn't a mapping of the three keys, or one of
                them isn't valid.

        """
        if not isinstance(metadata, Mapping):
            refuse(f"`calculated` must be a mapping, not {metadata!r}")
        unknown_keys = [str(key) for key in metadata if key not in _CALCULATED_KEYS]
        if unknown_keys:
            refuse(
                "`calculated` takes only `function`, `inputs` and `arguments`, not "
                + ", ".join(f"`{key}`" for key in unknown_keys)
            )
        function = metadata.get("function")
        module, _, name = str(function).partition(":")
        if not (
            isinstance(function, str)
            and name.isidentifier()
            and all(part.isidentifier() for part in module.split("."))
        ):
            refuse(
                f"`calculated.function` {function!r} isn't written `module:name`, such "
                f"as `{CORE_CALCULATIONS}:grow_at_own_rate`"
            )
        inputs = metadata.get("inputs") or []
        if not isinstance(inputs, (list, tuple)) or not all(
            isinstance(path, str) for path in inputs
        ):
            refuse(f"`calculated.inputs` {inputs!r} isn't a list of parameter paths")
        arguments = metadata.get("arguments") or {}
        if not isinstance(arguments, Mapping):
            refuse(f"`calculated.arguments` {arguments!r} isn't a mapping")
        return cls(function, tuple(inputs), dict(arguments))

    def load_function(
        self, file_path: str | None
    ) -> Callable[[CalculationInputs], Mapping]:
        """Import the function, for a parameter that the file ``file_path`` holds.

        Loading a parameter file runs no code but its own package's and core's.

        Raises:
            ValueError: The function is in another package than the file, or its
                module has no function of that name.

        """
        module, _, name = self.function.partition(":")
        package = module.partition(".")[0]
        if module != CORE_CALCULATIONS and package not in _owning_packages(file_path):
            refuse(
                f"`calculated.function` {self.function} is neither in the package that "
                f"owns the parameter's file nor in {CORE_CALCULATIONS}"
            )
        try:
            loaded_module = importlib.import_module(module)
        except ModuleNotFoundError as error:
            refuse(f"`calculated.function` {self.function} can't be imported: {error}")
        function = getattr(loaded_module, name, None)
        if not callable(function):
            refuse(f"{module} has no function `{name}`, which `calculated` names")
        return cast("Callable[[CalculationInputs], Mapping]", function)

    def calculate(
        self, parameter: Parameter, inputs: Mapping[str, Parameter]
    ) -> dict[str, Any]:
        """Return the values that the function gives ``parameter``, by date.

        ``inputs`` holds the parameter that each declared path names, already
        calculated.
        """
        function = self.load_function(parameter.file_path)
        values = function(
            CalculationInputs(
                path=parameter.name,
                arguments=self.arguments,
                own_values=_dated_values(stated_values(parameter)),
                own_changes=parameter.reform_values,
                parameters=inputs,
            )
        )
        if not isinstance(values, Mapping):
            message = (
                f"{self.function} returned {type(values).__name__} for "
                f"{parameter.name}, not a mapping of dates to values."
            )
            raise TypeError(message)
        dated: dict[str, Any] = {}
        for given_date, value in values.items():
            if given_date is None:
                refuse(f"{self.function} returned a value for None, which isn't a date")
            date = _date_text(given_date)
            if date in dated:
                refuse(f"{self.function} returned two values for {date}")
            ParameterAtInstant.validate_value(f"{parameter.name}[{date}]", value)
            dated[date] = value
        return dated


def _owning_packages(file_path: str | None) -> set[str]:
    """Return the names of the top-level packages whose folders hold the file.

    A folder of a package holds an ``__init__.py``, and a top-level one is in a
    folder without it. A country package's parameter folders may leave it out.
    """
    if file_path is None:
        return set()
    return {
        folder.name
        for folder in Path(file_path).resolve().parents
        if (folder / "__init__.py").exists()
        and not (folder.parent / "__init__.py").exists()
    }
