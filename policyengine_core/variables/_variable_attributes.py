"""Variable's attribute declarations and the setters that read them."""

import datetime
import re
import textwrap
from collections.abc import Callable, Container
from typing import Any, Never

import sortedcontainers
from numpy.typing import ArrayLike, DTypeLike

from policyengine_core.entities import Entity
from policyengine_core.enums import Enum
from policyengine_core.variables import config


class _VariableAttributes:
    """Declares the attributes of a variable, and sets them when it is built."""

    name: str
    """Name of the variable"""

    value_type: type
    """The value type of the variable. Possible value types in OpenFisca are ``int``
    ``float`` ``bool`` ``str`` ``date`` and ``Enum``.
    """

    entity: Entity
    """`Entity <https://openfisca.org/doc/key-concepts/person,_entities,_role.html>`_
    the variable is defined for. For instance : ``Person``, ``Household``.
    """

    definition_period: str
    """`Period <https://openfisca.org/doc/coding-the-legislation/35_periods.html>`_ the
    variable is defined for. Possible value: ``MONTH``, ``YEAR``, ``ETERNITY``.
    """

    formulas: sortedcontainers.SortedDict
    """Formulas used to calculate the variable"""

    label: str
    """Description of the variable"""

    reference: str
    """Legislative reference describing the variable."""

    default_value: object
    """`Default value
    <https://openfisca.org/doc/key-concepts/variables.html#default-values>`_ of the
    variable.
    """

    baseline_variable: str
    """If the variable has been introduced in a `reform
    <https://openfisca.org/doc/key-concepts/reforms.html>`_ to replace another variable,
    baseline_variable is the replaced variable.
    """

    dtype: DTypeLike
    """The `NumPy number type <https://numpy.org/doc/stable/reference/arrays.dtypes.html>`_
    of the variable's values. A class whose value type is ``float`` can declare
    ``dtype = np.float64``, which stores about fifteen digits and takes twice the
    memory of ``np.float32``, the default, which stores about seven. Every other value
    type sets its own.
    """

    end: datetime.date
    """`Date
    <https://openfisca.org/doc/coding-the-legislation/40_legislation_evolutions.html#variable-end>`_
    when the variable disappears from the legislation.
    """

    is_neutralized: bool
    """True if the variable is neutralized. Neutralized variables never use their
    formula, and only return their default values when calculated.
    """

    json_type: str
    """JSON type corresponding to the variable."""

    max_length: int
    """If the value type of the variable is ``str``, max length of the string allowed.
    ``None`` if there is no limit.
    """

    possible_values: type[Enum]
    """If the value type of the variable is ``Enum``, contains the values the variable
    can take.
    """

    set_input: Callable[..., None] | None
    """Function used to automatically process variable inputs defined for periods not
    matching the definition_period of the variable. See more on the `documentation
    <https://openfisca.org/doc/coding-the-legislation/35_periods.html#set-input-automatically-process-variable-inputs-defined-for-periods-not-matching-the-definition-period>`_.
    Possible values are ``set_input_dispatch_by_period``,
    ``set_input_divide_by_period``, or nothing.
    """

    unit: str
    """Free text field describing the unit of the variable. Only used as metadata."""

    documentation: str
    """Free multilines text field describing the variable context and usage."""

    quantity_type: str
    """Categorical attribute describing whether the variable is a stock or a flow."""

    defined_for: str | None = None
    """The name of another variable, nonzero values of which are used to define the set
    of entities for which this variable is defined. That variable must be a ``bool``,
    ``int`` or ``float`` variable; the tax-benefit system rejects an Enum, ``str`` or
    date one when both variables are registered. An Enum member is also accepted, and
    names the variable called after its value (``StateCode.CA`` names ``CA``).
    """

    metadata: dict = None
    """Free dictionary field used to store any metadata."""

    module_name: str = None
    """The name of the module it is defined in."""

    index_in_module: int = None
    """Index of the variable in the module it is defined in."""

    adds: list[str] = None
    """List of variables that are added to the variable. Alternatively, can be a
    parameter name.
    """

    subtracts: list[str] = None
    """List of variables that are subtracted from the variable. Alternatively, can be a
    parameter name.
    """

    hidden_input: bool = False
    """Whether the variable is hidden from the input screen entirely on PolicyEngine."""

    requires_computation_after: str = None
    """Name of a variable that must be computed before this variable."""

    exhaustive_parameter_dependencies: list[str] = None
    """If these parameters (plus the dataset, branch and period) haven't changed, Core
    will use caching on this variable.
    """

    min_value: (float, int) = None
    """Minimum value of the variable."""

    max_value: (float, int) = None
    """Maximum value of the variable."""

    def set(
        self,
        attributes: dict[str, object],
        attribute_name: str,
        required=False,
        allowed_values: Container[object] | None = None,
        allowed_type: type | tuple[type, ...] | None = None,
        setter: Callable[..., object] | None = None,
        default: object = None,
    ) -> Any:  # noqa: ANN401  # value type differs per attribute
        value = attributes.pop(attribute_name, None)
        if value is None and self.baseline_variable:
            return getattr(self.baseline_variable, attribute_name)
        if required and value is None:
            msg = (
                f"Missing attribute '{attribute_name}' in definition of "
                f"variable '{self.name}'."
            )
            raise ValueError(msg)
        if required and allowed_values is not None and value not in allowed_values:
            msg = (
                f"Invalid value '{value}' for attribute '{attribute_name}' "
                f"in variable '{self.name}'. Allowed values are "
                f"'{allowed_values}'."
            )
            raise ValueError(msg)
        if (
            allowed_type is not None
            and value is not None
            and not isinstance(value, allowed_type)
        ):
            if allowed_type is float and isinstance(value, int):
                value = float(value)
            else:
                msg = (
                    f"Invalid value '{value}' for attribute "
                    f"'{attribute_name}' in variable '{self.name}'. Must "
                    f"be of type '{allowed_type}'."
                )
                raise ValueError(msg)
        if setter is not None:
            value = setter(value)
        if value is None and default is not None:
            return default
        return value

    def set_entity(self, entity: object) -> Entity:
        if not isinstance(entity, Entity):
            msg = (
                f"Invalid value '{entity}' for attribute 'entity' in "
                f"variable '{self.name}'. Must be an instance of Entity."
            )
            raise ValueError(msg)  # noqa: TRY004  # TypeError would change what except ValueError clauses catch
        return entity

    def set_possible_values(self, possible_values: type) -> type[Enum]:
        if not issubclass(possible_values, Enum):
            msg = (
                f"Invalid value '{possible_values}' for attribute "
                f"'possible_values' in variable '{self.name}'. Must be a "
                f"subclass of {Enum}."
            )
            raise ValueError(msg)  # noqa: TRY004  # TypeError would change what except ValueError clauses catch
        return possible_values

    def set_label(self, label: str | None) -> str | None:
        if label:
            return label
        return None

    def set_end(self, end: str | None) -> datetime.date | None:
        if end:
            try:
                return (
                    datetime.datetime.strptime(end, "%Y-%m-%d")
                    .replace(tzinfo=datetime.UTC)
                    .date()
                )
            except ValueError as error:
                msg = (
                    f"Incorrect 'end' attribute format in '{self.name}'. "
                    "'YYYY-MM-DD' expected where YYYY, MM and DD are "
                    f"year, month and day. Found: {end}"
                )
                raise ValueError(msg) from error
        return None

    def set_reference(
        self, reference: str | dict | list | tuple | None
    ) -> str | dict | list | tuple | None:
        if reference:
            if isinstance(reference, str):
                reference = [reference]
            elif isinstance(reference, list):
                pass
            elif isinstance(reference, tuple):
                reference = list(reference)
            elif isinstance(reference, dict):
                reference = [reference]

        return reference

    def set_documentation(self, documentation: str | None) -> str | None:
        if documentation:
            return textwrap.dedent(documentation)
        return None

    def set_set_input(
        self, set_input: Callable[..., None] | None
    ) -> Callable[..., None] | None:
        if not set_input and self.baseline_variable:
            return self.baseline_variable.set_input
        return set_input

    def set_calculate_output(
        self, calculate_output: Callable[..., ArrayLike] | None
    ) -> Callable[..., ArrayLike] | None:
        if not calculate_output and self.baseline_variable:
            return self.baseline_variable.calculate_output
        return calculate_output

    def set_formulas(
        self, formulas_attr: dict[str, Callable[..., object]]
    ) -> sortedcontainers.SortedDict:
        formulas = sortedcontainers.sorteddict.SortedDict()
        for formula_name, formula in formulas_attr.items():
            starting_date = self.parse_formula_name(formula_name)

            if self.end is not None and starting_date > self.end:
                msg = (
                    f'You declared that "{self.name}" ends on '
                    f'"{self.end}", but you wrote a formula to calculate '
                    f'it from "{starting_date}" ({formula_name}). The '
                    '"end" attribute of a variable must be posterior to '
                    "the start dates of all its formulas."
                )
                raise ValueError(msg)

            formulas[str(starting_date)] = formula

        # If the variable is reforming a baseline variable, keep the formulas from the
        # latter when they are not overridden by new formulas.
        if self.baseline_variable is not None:
            first_reform_formula_date = formulas.peekitem(0)[0] if formulas else None
            baseline_formulas = self.baseline_variable.formulas
            formulas.update(
                {
                    start_date: baseline_formula
                    for start_date, baseline_formula in baseline_formulas.items()
                    if first_reform_formula_date is None
                    or start_date < first_reform_formula_date
                }
            )

        return formulas

    def set_defined_for(self, defined_for: str | Enum | None) -> str | None:
        if isinstance(defined_for, Enum):
            return defined_for.value
        return defined_for

    def set_min_value(self, min_value: float | None) -> float | None:
        if min_value is not None:
            if self.max_value is not None and min_value > self.max_value:
                msg = "min_value cannot be greater than max_value"
                raise ValueError(msg)
            return min_value
        return None

    def set_max_value(self, max_value: float | None) -> float | None:
        if max_value is not None:
            if self.min_value is not None and max_value < self.min_value:
                msg = "max_value cannot be smaller than min_value"
                raise ValueError(msg)
            return max_value
        return None

    def parse_formula_name(self, attribute_name: str) -> datetime.date:
        """Return the starting date of a formula based on its name.

        Valid dated name formats are : 'formula', 'formula_YYYY', 'formula_YYYY_MM' and
        'formula_YYYY_MM_DD' where YYYY, MM and DD are a year, month and day.

        By convention, the starting date of:
            - `formula` is `0001-01-01` (minimal date in Python)
            - `formula_YYYY` is `YYYY-01-01`
            - `formula_YYYY_MM` is `YYYY-MM-01`
            - `formula_YYYY_MM_DD` is `YYYY-MM-DD`

        Raises ``ValueError`` for any other name, or a name with an invalid
        date.
        """

        def raise_error() -> Never:
            msg = (
                f'Unrecognized formula name in variable "{self.name}". '
                'Expecting "formula_YYYY" or "formula_YYYY_MM" or '
                '"formula_YYYY_MM_DD where YYYY, MM and DD are year, '
                f'month and day. Found: "{attribute_name}".'
            )
            raise ValueError(msg)

        if attribute_name == config.FORMULA_NAME_PREFIX:
            return datetime.date.min

        # YYYY or YYYY_MM or YYYY_MM_DD
        formula_regex = r"formula_(\d{4})(?:_(\d{2}))?(?:_(\d{2}))?$"

        match = re.match(formula_regex, attribute_name)
        if not match:
            raise_error()
        date_str = "-".join(
            [match.group(1), match.group(2) or "01", match.group(3) or "01"]
        )

        try:
            return (
                datetime.datetime.strptime(date_str, "%Y-%m-%d")
                .replace(tzinfo=datetime.UTC)
                .date()
            )
        except ValueError:  # formula_2005_99_99 for instance
            raise_error()
