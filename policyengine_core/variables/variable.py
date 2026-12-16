import datetime
import inspect
import re
import textwrap
from collections.abc import Callable
from typing import List, Type

import numpy
import pandas as pd
import sortedcontainers
from numpy.typing import ArrayLike, NDArray

from policyengine_core import periods, tools
from policyengine_core.commons.misc import empty_clone
from policyengine_core.entities import Entity
from policyengine_core.enums import Enum, EnumArray
from policyengine_core.holders import (
    set_input_dispatch_by_period,
    set_input_divide_by_period,
)
from policyengine_core.periods import DAY, ETERNITY, Period

from . import config, helpers
from .formula_randomness import check_formula_determinism


class QuantityType:
    STOCK = "stock"
    FLOW = "flow"


class VariableStage:
    INPUT = "input"
    INTERMEDIATE = "intermediate"
    OUTPUT = "output"


class VariableCategory:
    TAX = "tax"
    BENEFIT = "benefit"
    INCOME = "income"
    CONSUMPTION = "consumption"
    WEALTH = "wealth"
    DEMOGRAPHIC = "demographic"


NUMERIC_VALUE_TYPES = (bool, int, float)
"""Value types whose arrays support arithmetic and comparison with numbers.

Only these can be uprated (multiplied by an index ratio) or used as a
``defined_for`` mask (compared with zero). Enum arrays allow only ``==`` and
``!=``, and ``str`` and date arrays cannot be multiplied by a float or
compared with a number, so either use raised a ``TypeError`` in the middle
of a calculation.
"""


def _value_type_name(value_type: type) -> str:
    return getattr(value_type, "__name__", str(value_type))


class Variable:
    """A `variable <https://openfisca.org/doc/key-concepts/variables.html>`_ of the legislation."""

    name: str
    """Name of the variable"""

    value_type: type
    """The value type of the variable. Possible value types in OpenFisca are ``int`` ``float`` ``bool`` ``str`` ``date`` and ``Enum``."""

    entity: Entity
    """`Entity <https://openfisca.org/doc/key-concepts/person,_entities,_role.html>`_ the variable is defined for. For instance : ``Person``, ``Household``."""

    definition_period: str
    """`Period <https://openfisca.org/doc/coding-the-legislation/35_periods.html>`_ the variable is defined for. Possible value: ``MONTH``, ``YEAR``, ``ETERNITY``."""

    formulas: list[Callable]
    """Formulas used to calculate the variable"""

    label: str
    """Description of the variable"""

    reference: str
    """Legislative reference describing the variable."""

    default_value: object
    """`Default value <https://openfisca.org/doc/key-concepts/variables.html#default-values>`_ of the variable."""

    baseline_variable: str
    """If the variable has been introduced in a `reform <https://openfisca.org/doc/key-concepts/reforms.html>`_ to replace another variable, baseline_variable is the replaced variable."""

    dtype: numpy.dtype
    """Numpy `dtype <https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.dtype.html>`_ used under the hood for the variable."""

    end: datetime.date
    """`Date <https://openfisca.org/doc/coding-the-legislation/40_legislation_evolutions.html#variable-end>`_  when the variable disappears from the legislation."""

    is_neutralized: bool
    """True if the variable is neutralized. Neutralized variables never use their formula, and only return their default values when calculated."""

    json_type: str
    """JSON type corresponding to the variable."""

    max_length: int
    """If the value type of the variable is ``str``, max length of the string allowed. ``None`` if there is no limit."""

    possible_values: EnumArray
    """If the value type of the variable is ``Enum``, contains the values the variable can take."""

    set_input: Callable
    """Function used to automatically process variable inputs defined for periods not matching the definition_period of the variable. See more on the `documentation <https://openfisca.org/doc/coding-the-legislation/35_periods.html#set-input-automatically-process-variable-inputs-defined-for-periods-not-matching-the-definition-period>`_. Possible values are ``set_input_dispatch_by_period``, ``set_input_divide_by_period``, or nothing."""

    unit: str
    """Free text field describing the unit of the variable. Only used as metadata."""

    documentation: str
    """Free multilines text field describing the variable context and usage."""

    quantity_type: str
    """Categorical attribute describing whether the variable is a stock or a flow."""

    defined_for: str = None
    """The name of another variable, nonzero values of which are used to define the set of entities for which this variable is defined. That variable must be a ``bool``, ``int`` or ``float`` variable; the tax-benefit system rejects an Enum, ``str`` or date one when both variables are registered. An Enum member is also accepted, and names the variable called after its value (``StateCode.CA`` names ``CA``)."""

    metadata: dict = None
    """Free dictionary field used to store any metadata."""

    module_name: str = None
    """The name of the module it is defined in."""

    index_in_module: int = None
    """Index of the variable in the module it is defined in."""

    adds: list[str] = None
    """List of variables that are added to the variable. Alternatively, can be a parameter name."""

    subtracts: list[str] = None
    """List of variables that are subtracted from the variable. Alternatively, can be a parameter name."""

    uprating: str = None
    """Name of a parameter used to uprate the variable. Only ``bool``, ``int`` and ``float`` variables can be uprated; ``uprating`` on an Enum, ``str`` or date variable raises a ``ValueError`` when the variable is defined or the attribute is assigned. When the variable has no value for a requested period, its value in the latest earlier input period this branch reads is multiplied by the ratio of this parameter at the two period starts, or carried over unchanged if the parameter is zero at the earlier start. Calculated and defaulted cached values are not used as sources. Where the parameter has no value it is held flat: before its first value it takes that first value, and after an explicit null it keeps the last value before the null. The variable therefore carries over unchanged across any span the parameter does not cover."""

    hidden_input: bool = False
    """Whether the variable is hidden from the input screen entirely on PolicyEngine."""

    current_law_read: bool = False
    """Whether formulas may read the variable's current-law value with ``Population.current_law``. In a simulation with a reform, that call returns the value calculated under current law; without a reform, the simulation's own value. Reading the current-law value of a variable that does not declare this raises ``UndeclaredCurrentLawReadError``. A reform's ``update_variable`` keeps it unless the new class sets it."""

    requires_computation_after: str = None
    """Name of a variable that must be computed before this variable."""

    exhaustive_parameter_dependencies: list[str] = None
    """If these parameters (plus the dataset, branch and period) haven't changed, Core will use caching on this variable."""

    min_value: (float, int) = None
    """Minimum value of the variable."""

    max_value: (float, int) = None
    """Maximum value of the variable."""

    def __init__(self, baseline_variable=None):
        self.name = self.__class__.__name__
        attr = {
            name: value
            for name, value in self.__class__.__dict__.items()
            if not name.startswith("__")
        }
        # Attributes the class declares itself, as opposed to attributes
        # inherited from a baseline variable when a reform updates it.
        # Computation-mode checks only apply to explicit declarations.
        self._explicit_attribute_names = frozenset(
            name for name, value in attr.items() if value is not None
        )

        # Allow inheritance for some properties
        INHERITED_ALLOWED_PROPERTIES = (
            "label",
            "value_type",
            "entity",
            "definition_period",
        )

        for property_name in INHERITED_ALLOWED_PROPERTIES:
            if not attr.get(property_name) and property_name in dir(self.__class__):
                attr[property_name] = getattr(self, property_name)

        self.baseline_variable = baseline_variable
        self.value_type = self.set(
            attr,
            "value_type",
            required=True,
            allowed_values=config.VALUE_TYPES.keys(),
        )
        self.dtype = config.VALUE_TYPES[self.value_type]["dtype"]
        self.json_type = config.VALUE_TYPES[self.value_type]["json_type"]
        if self.value_type == Enum:
            self.possible_values: type[Enum] = self.set(
                attr,
                "possible_values",
                required=True,
                setter=self.set_possible_values,
            )
        if self.value_type == str:
            self.max_length = self.set(attr, "max_length", allowed_type=int)
            if self.max_length:
                self.dtype = f"|S{self.max_length}"
        if self.value_type == Enum:
            self.default_value = self.set(
                attr,
                "default_value",
                allowed_type=self.possible_values,
                required=True,
            )
        else:
            self.default_value = self.set(
                attr,
                "default_value",
                allowed_type=self.value_type,
                default=config.VALUE_TYPES[self.value_type].get("default"),
            )
        self.entity = self.set(attr, "entity", required=True, setter=self.set_entity)
        self.definition_period = self.set(
            attr,
            "definition_period",
            required=True,
            allowed_values=(
                periods.DAY,
                periods.MONTH,
                periods.YEAR,
                periods.ETERNITY,
            ),
        )
        self.label = self.set(attr, "label", allowed_type=str, setter=self.set_label)

        if self.label is None:
            raise ValueError(f'Variable "{self.name}" has no label')

        self.end = self.set(attr, "end", allowed_type=str, setter=self.set_end)
        self.reference = self.set(attr, "reference", setter=self.set_reference)
        self.cerfa_field = self.set(attr, "cerfa_field", allowed_type=(str, dict))
        self.unit = self.set(attr, "unit", allowed_type=str)
        self.quantity_type = self.set(
            attr,
            "quantity_type",
            required=False,
            allowed_values=(QuantityType.STOCK, QuantityType.FLOW),
            default=(
                QuantityType.STOCK
                if (
                    self.value_type in (bool, int, Enum, str, datetime.date)
                    or self.unit == "/1"
                )
                else QuantityType.FLOW
            ),
        )
        self.documentation = self.set(
            attr,
            "documentation",
            allowed_type=str,
            setter=self.set_documentation,
        )
        self.set_input = self.set_set_input(
            attr.pop(
                "set_input",
                (
                    set_input_dispatch_by_period
                    if self.quantity_type == QuantityType.STOCK
                    else set_input_divide_by_period
                ),
            )
        )
        if self.definition_period in (DAY, ETERNITY):
            self.set_input = None
        self.calculate_output = self.set_calculate_output(
            attr.pop("calculate_output", None)
        )
        self.is_period_size_independent = self.set(
            attr,
            "is_period_size_independent",
            allowed_type=bool,
            default=config.VALUE_TYPES[self.value_type]["is_period_size_independent"],
        )

        self.defined_for = self.set_defined_for(attr.pop("defined_for", None))

        self.metadata = self.set(attr, "metadata", allowed_type=dict)

        self.category = self.set(
            attr,
            "category",
            allowed_type=str,
            default=None,
        )

        self.module_name = self.set(
            attr,
            "module_name",
            allowed_type=str,
            default=None,
        )

        self.index_in_module = self.set(
            attr,
            "index_in_module",
            allowed_type=int,
            default=None,
        )

        self.adds = self.set(attr, "adds")
        self.subtracts = self.set(attr, "subtracts")
        self.uprating = self.set(attr, "uprating", allowed_type=str)
        self.hidden_input = self.set(
            attr, "hidden_input", allowed_type=bool, default=False
        )
        self.current_law_read = self.set(
            attr, "current_law_read", allowed_type=bool, default=False
        )

        self.requires_computation_after = self.set(
            attr, "requires_computation_after", allowed_type=str
        )

        self.exhaustive_parameter_dependencies = self.set(
            attr, "exhaustive_parameter_dependencies"
        )
        if isinstance(self.exhaustive_parameter_dependencies, str):
            self.exhaustive_parameter_dependencies = [
                self.exhaustive_parameter_dependencies
            ]

        self.min_value = self.set(
            attr,
            "min_value",
            allowed_type=(float, int),
            setter=self.set_min_value,
        )
        self.max_value = self.set(
            attr,
            "max_value",
            allowed_type=(float, int),
            setter=self.set_max_value,
        )

        formulas_attr, unexpected_attrs = helpers._partition(
            attr,
            lambda name, value: name.startswith(config.FORMULA_NAME_PREFIX),
        )
        self.formulas = self.set_formulas(formulas_attr)

        self.check_computation_modes()
        self.check_uprating_value_type()
        check_formula_determinism(self)

        if unexpected_attrs:
            raise ValueError(
                'Unexpected attributes in definition of variable "{}": {!r}'.format(
                    self.name, ", ".join(sorted(unexpected_attrs.keys()))
                )
            )

        self.is_neutralized = False

    # ----- Setters used to build the variable ----- #

    @property
    def uprating(self):
        return getattr(self, "_uprating", None)

    @uprating.setter
    def uprating(self, value):
        old_value = getattr(self, "_uprating", None)
        old_explicit = getattr(self, "_explicit_attribute_names", frozenset())
        self._uprating = value
        # During __init__ (before formulas exist) the assignment may carry a
        # value inherited from a baseline variable; only runtime assignments
        # count as explicit declarations.
        if hasattr(self, "formulas"):
            if value is not None:
                self._explicit_attribute_names = old_explicit | {"uprating"}
            try:
                self.check_computation_modes()
                self.check_uprating_value_type()
            except ValueError:
                self._uprating = old_value
                self._explicit_attribute_names = old_explicit
                raise

    def get_computation_modes(self):
        computation_modes = []
        if self.formulas:
            computation_modes.append("formula")
        if self.adds is not None or self.subtracts is not None:
            computation_modes.append("adds/subtracts")
        if self.uprating is not None:
            computation_modes.append("uprating")
        return computation_modes

    def get_explicit_computation_modes(self):
        """Computation modes the class declares itself.

        Excludes attributes inherited from a baseline variable when a
        reform updates it: a reform may, for example, redeclare a formula
        variable with ``adds``, and the inherited baseline formulas keep
        their runtime precedence rather than constituting a mixed-mode
        authoring error.
        """
        explicit = getattr(self, "_explicit_attribute_names", None)
        if explicit is None:
            return self.get_computation_modes()
        computation_modes = []
        if any(name.startswith(config.FORMULA_NAME_PREFIX) for name in explicit):
            computation_modes.append("formula")
        if "adds" in explicit or "subtracts" in explicit:
            computation_modes.append("adds/subtracts")
        if "uprating" in explicit:
            computation_modes.append("uprating")
        return computation_modes

    def check_computation_modes(self):
        computation_modes = self.get_explicit_computation_modes()
        if len(computation_modes) > 1:
            raise ValueError(
                f'Variable "{self.name}" mixes computation modes: '
                f"{' and '.join(computation_modes)}. Variables must use at "
                "most one of formula, adds/subtracts, or uprating; plain "
                "input or constant variables should use none."
            )

    def check_uprating_value_type(self):
        """Reject ``uprating`` on a variable whose values cannot be multiplied.

        Uprating multiplies the latest earlier input by a ratio of index
        values. Enum arrays allow only ``==`` and ``!=``, and ``str`` and date
        arrays cannot be multiplied by a float, so ``uprating`` on such a
        variable raised a ``TypeError`` the first time a later period was
        uprated. The check covers an ``uprating`` inherited from a baseline
        variable too, since the inherited one is what ``calculate`` uses.

        It runs when the variable is defined and when ``uprating`` is
        assigned. A class that declares ``uprating`` itself (even as
        ``None``) replaces the property that checks assignments, so
        ``calculate`` runs it again before it uprates.
        """
        if self.uprating is None:
            return
        value_type = getattr(self, "value_type", None)
        if value_type is None or value_type in NUMERIC_VALUE_TYPES:
            return
        explicit = getattr(self, "_explicit_attribute_names", frozenset())
        if self.baseline_variable is not None and "uprating" not in explicit:
            # ``update_variable`` keeps every attribute the new class leaves
            # unset, so the new class cannot drop the uprating itself.
            advice = (
                "The uprating is inherited from the variable this one "
                "updates: use replace_variable, which inherits nothing, to "
                "change its value_type."
            )
        else:
            advice = (
                "Remove uprating: with auto_carry_over_input_variables, an "
                "input without it carries over to later periods unchanged."
            )
        raise ValueError(
            f'Variable "{self.name}" has uprating "{self.uprating}", but its '
            f"value_type is {_value_type_name(value_type)}. Uprating "
            "multiplies the latest earlier input by an index ratio, so only "
            f"bool, int and float variables can be uprated. {advice}"
        )

    def check_defined_for_variable(self, defined_for_variable: "Variable") -> None:
        """Reject a ``defined_for`` variable that cannot be compared with zero.

        ``calculate`` keeps this variable's formula result where the
        ``defined_for`` variable is greater than zero, and uses the default
        value elsewhere. That needs a ``bool``, ``int`` or ``float`` variable:
        an Enum array allows only ``==`` and ``!=``, and ``str`` and date
        arrays cannot be compared with a number, so the comparison raised a
        ``TypeError`` in the middle of a calculation. For an Enum condition,
        define a ``bool`` variable that compares it with a member and name
        that variable instead.
        """
        value_type = getattr(defined_for_variable, "value_type", None)
        if value_type is None or value_type in NUMERIC_VALUE_TYPES:
            return
        raise ValueError(
            f'Variable "{self.name}" is defined_for "{defined_for_variable.name}", '
            f"whose value_type is {_value_type_name(value_type)}. defined_for "
            "keeps values where that variable is greater than zero, so it must "
            "name a bool, int or float variable. For an Enum condition, define "
            "a bool variable that compares it with a member (for example "
            "`state == State.present`) and name that variable instead."
        )

    def set(
        self,
        attributes,
        attribute_name,
        required=False,
        allowed_values=None,
        allowed_type=None,
        setter=None,
        default=None,
    ):
        value = attributes.pop(attribute_name, None)
        if value is None and self.baseline_variable:
            return getattr(self.baseline_variable, attribute_name)
        if required and value is None:
            raise ValueError(
                f"Missing attribute '{attribute_name}' in definition of variable '{self.name}'."
            )
        if required and allowed_values is not None and value not in allowed_values:
            raise ValueError(
                f"Invalid value '{value}' for attribute '{attribute_name}' in variable '{self.name}'. Allowed values are '{allowed_values}'."
            )
        if (
            allowed_type is not None
            and value is not None
            and not isinstance(value, allowed_type)
        ):
            if allowed_type == float and isinstance(value, int):
                value = float(value)
            else:
                raise ValueError(
                    f"Invalid value '{value}' for attribute '{attribute_name}' in variable '{self.name}'. Must be of type '{allowed_type}'."
                )
        if setter is not None:
            value = setter(value)
        if value is None and default is not None:
            return default
        return value

    def set_entity(self, entity):
        if not isinstance(entity, Entity):
            raise ValueError(
                f"Invalid value '{entity}' for attribute 'entity' in variable '{self.name}'. Must be an instance of Entity."
            )
        return entity

    def set_possible_values(self, possible_values):
        if not issubclass(possible_values, Enum):
            raise ValueError(
                f"Invalid value '{possible_values}' for attribute 'possible_values' in variable '{self.name}'. Must be a subclass of {Enum}."
            )
        return possible_values

    def set_label(self, label):
        if label:
            return label

    def set_end(self, end):
        if end:
            try:
                return datetime.datetime.strptime(end, "%Y-%m-%d").date()
            except ValueError:
                raise ValueError(
                    f"Incorrect 'end' attribute format in '{self.name}'. 'YYYY-MM-DD' expected where YYYY, MM and DD are year, month and day. Found: {end}"
                )

    def set_reference(self, reference):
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

    def set_documentation(self, documentation):
        if documentation:
            return textwrap.dedent(documentation)

    def set_set_input(self, set_input):
        if not set_input and self.baseline_variable:
            return self.baseline_variable.set_input
        return set_input

    def set_calculate_output(self, calculate_output):
        if not calculate_output and self.baseline_variable:
            return self.baseline_variable.calculate_output
        return calculate_output

    def set_formulas(self, formulas_attr):
        formulas = sortedcontainers.sorteddict.SortedDict()
        for formula_name, formula in formulas_attr.items():
            starting_date = self.parse_formula_name(formula_name)

            if self.end is not None and starting_date > self.end:
                raise ValueError(
                    f'You declared that "{self.name}" ends on "{self.end}", but you wrote a formula to calculate it from "{starting_date}" ({formula_name}). The "end" attribute of a variable must be posterior to the start dates of all its formulas.'
                )

            formulas[str(starting_date)] = formula

        # If the variable is reforming a baseline variable, keep the formulas from the latter when they are not overridden by new formulas.
        if self.baseline_variable is not None:
            first_reform_formula_date = formulas.peekitem(0)[0] if formulas else None
            formulas.update(
                {
                    baseline_start_date: baseline_formula
                    for baseline_start_date, baseline_formula in self.baseline_variable.formulas.items()
                    if first_reform_formula_date is None
                    or baseline_start_date < first_reform_formula_date
                }
            )

        return formulas

    def set_defined_for(self, defined_for):
        if isinstance(defined_for, Enum):
            defined_for = defined_for.value
        return defined_for

    def set_min_value(self, min_value):
        if min_value is not None:
            if self.max_value is not None and min_value > self.max_value:
                raise ValueError("min_value cannot be greater than max_value")
            return min_value

    def set_max_value(self, max_value):
        if max_value is not None:
            if self.min_value is not None and max_value < self.min_value:
                raise ValueError("max_value cannot be smaller than min_value")
            return max_value

    def parse_formula_name(self, attribute_name):
        """Returns the starting date of a formula based on its name.

        Valid dated name formats are : 'formula', 'formula_YYYY', 'formula_YYYY_MM' and 'formula_YYYY_MM_DD' where YYYY, MM and DD are a year, month and day.

        By convention, the starting date of:
            - `formula` is `0001-01-01` (minimal date in Python)
            - `formula_YYYY` is `YYYY-01-01`
            - `formula_YYYY_MM` is `YYYY-MM-01`
        """

        def raise_error():
            raise ValueError(
                f'Unrecognized formula name in variable "{self.name}". Expecting "formula_YYYY" or "formula_YYYY_MM" or "formula_YYYY_MM_DD where YYYY, MM and DD are year, month and day. Found: "{attribute_name}".'
            )

        if attribute_name == config.FORMULA_NAME_PREFIX:
            return datetime.date.min

        FORMULA_REGEX = r"formula_(\d{4})(?:_(\d{2}))?(?:_(\d{2}))?$"  # YYYY or YYYY_MM or YYYY_MM_DD

        match = re.match(FORMULA_REGEX, attribute_name)
        if not match:
            raise_error()
        date_str = "-".join(
            [match.group(1), match.group(2) or "01", match.group(3) or "01"]
        )

        try:
            return datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:  # formula_2005_99_99 for instance
            raise_error()

    # ----- Methods ----- #

    def is_input_variable(self):
        """Returns True if the variable is an input variable."""
        no_specified_formulas = len(self.formulas) == 0
        no_adds_or_subtracts = self.adds is None and self.subtracts is None
        return no_specified_formulas and no_adds_or_subtracts

    @classmethod
    def get_introspection_data(cls, tax_benefit_system):
        """Get instrospection data about the code of the variable.

        :returns: (comments, source file path, source code, start line number)
        :rtype: tuple

        """
        comments = inspect.getcomments(cls)

        # Handle dynamically generated variable classes or Jupyter Notebooks, which have no source.
        try:
            absolute_file_path = inspect.getsourcefile(cls)
        except TypeError:
            source_file_path = None
        else:
            source_file_path = absolute_file_path.replace(
                tax_benefit_system.get_package_metadata()["location"], ""
            )
        try:
            source_lines, start_line_number = inspect.getsourcelines(cls)
            source_code = textwrap.dedent("".join(source_lines))
        except (OSError, TypeError):
            source_code, start_line_number = None, None

        return comments, source_file_path, source_code, start_line_number

    def get_formula(self, period=None):
        """Returns the formula used to compute the variable at the given period.

        If no period is given and the variable has several formula, return the oldest formula.

        :returns: Formula used to compute the variable

        """
        if not self.formulas:
            return None

        if period is None:
            return self.formulas.peekitem(
                index=0
            )[
                1
            ]  # peekitem gets the 1st key-value tuple (the oldest start_date and formula). Return the formula.

        if isinstance(period, Period):
            instant = period.start
        else:
            try:
                instant = periods.period(period).start
            except ValueError:
                instant = periods.instant(period)

        if self.end and instant.date > self.end:
            return None

        instant = str(instant)
        for start_date in reversed(self.formulas):
            if start_date <= instant:
                return self.formulas[start_date]

        return None

    def clone(self):
        """Return a copy that preserves the variable's merged state.

        Uses ``empty_clone`` + a ``__dict__`` copy (the ``TaxBenefitSystem.clone``
        pattern) rather than re-running ``__init__``, so a variable registered
        via a reform's ``update_variable`` keeps the attributes it inherited
        from its baseline (``value_type``, ``entity``, ``formulas``,
        ``baseline_variable``, ...). ``formulas`` and ``metadata`` are copied so
        mutating them on the clone does not affect the original; other
        containers (``adds``/``subtracts``) are shared, as they were before.
        """
        clone = empty_clone(self)
        clone.__dict__.update(self.__dict__)
        clone.formulas = self.formulas.copy()
        if self.metadata is not None:
            clone.metadata = dict(self.metadata)
        return clone

    def parse_boolean_input(self, value: ArrayLike) -> NDArray[numpy.bool_]:
        """Read boolean inputs without treating missing values or text as truthy."""
        missing = (
            f'Unable to set value for variable "{self.name}", '
            "as the input contains NaN values."
        )
        # asarray discards the mask and exposes the data under it.
        if numpy.ma.is_masked(value):
            raise ValueError(missing)
        if isinstance(value, numpy.ndarray) and value.dtype == bool:
            return value
        # Keep mixed lists from turning numbers and NaN into strings.
        dtype = object if isinstance(value, (list, tuple)) else None
        array = numpy.asarray(value, dtype=dtype)
        if array.dtype.names is not None:
            message = (
                f'Unable to set value for variable "{self.name}" from a structured '
                "array. Pass the flag column on its own."
            )
            raise ValueError(message)
        if array.dtype.kind not in "OUST":
            if array.dtype.kind not in "biuV" and numpy.any(pd.isna(array)):
                raise ValueError(missing)
            return array.astype(bool, copy=False)
        return self._parse_boolean_cells(array, missing)

    def _parse_boolean_cells(
        self, array: numpy.ndarray, missing: str
    ) -> NDArray[numpy.bool_]:
        result = numpy.empty(array.shape, dtype=bool)
        # StringDType returns its declared missing object when indexed.
        na_object = getattr(array.dtype, "na_object", None)
        for index, raw in enumerate(array.flat):
            if raw is na_object or numpy.ma.is_masked(raw):
                raise ValueError(missing)
            item = raw[()] if isinstance(raw, numpy.ndarray) and raw.ndim == 0 else raw
            if isinstance(item, bytes):
                item = item.decode(errors="replace")
            if isinstance(item, str):
                text = item.strip().lower()
                if text not in ("true", "false", "1", "0"):
                    message = (
                        f'Unable to set value for variable "{self.name}": '
                        f"{str(item)!r} is not true, false, 1 or 0."
                    )
                    raise ValueError(message)
                item = text in ("true", "1")
            elif pd.isna(item):
                raise ValueError(missing)
            result.flat[index] = item
        return result

    def check_set_value(self, value):
        if self.value_type is bool:
            return self.parse_boolean_input([value])[0]
        if self.value_type == Enum and isinstance(value, str):
            try:
                value = self.possible_values[value].index
            except KeyError:
                possible_values = [item.name for item in self.possible_values]
                raise ValueError(
                    "'{}' is not a known value for '{}'. Possible values are ['{}'].".format(
                        value, self.name, "', '".join(possible_values)
                    )
                )
        if self.value_type in (float, int) and isinstance(value, str):
            try:
                value = tools.eval_expression(value)
            except (SyntaxError, ArithmeticError):
                raise ValueError(
                    f"I couldn't understand '{value}' as a value for '{self.name}'"
                )

        try:
            value = numpy.array([value], dtype=self.dtype)[0]
        except (TypeError, ValueError):
            if self.value_type == datetime.date:
                error_message = f"Can't deal with date: '{value}'."
            else:
                error_message = f"Can't deal with value: expected type {self.json_type}, received '{value}'."
            raise ValueError(error_message)
        except OverflowError:
            error_message = f"Can't deal with value: '{value}', it's too large for type '{self.json_type}'."
            raise ValueError(error_message)

        return value

    def default_array(self, array_size):
        array = numpy.empty(array_size, dtype=self.dtype)
        if self.value_type == Enum:
            array.fill(self.default_value.index)
            return EnumArray(array, self.possible_values)
        array.fill(self.default_value)
        return array
