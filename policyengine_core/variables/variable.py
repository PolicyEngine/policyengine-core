"""Define the ``Variable`` base class that country models subclass for each variable.

A subclass declares a variable in its class attributes: its value type,
entity, definition period, label, formulas and metadata. ``Variable.__init__``
reads and checks them. The module also holds the string constants for the
``quantity_type`` and ``category`` attributes.
"""

import datetime
import inspect
import textwrap
from collections.abc import Callable
from typing import TYPE_CHECKING, List, Self, Type

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from policyengine_core import _text_helpers, periods
from policyengine_core._public_names.deprecation import warn_deprecated
from policyengine_core._public_names.internal import internal
from policyengine_core.commons.misc import empty_clone
from policyengine_core.enums import Enum, EnumArray
from policyengine_core.holders import (
    set_input_dispatch_by_period,
    set_input_divide_by_period,
)
from policyengine_core.periods import DAY, ETERNITY, Instant, Period
from policyengine_core.variables._variable_attributes import _VariableAttributes

from . import config, helpers
from .boolean_input import read_boolean_input
from .formula_randomness import check_formula_determinism

if TYPE_CHECKING:
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem


class QuantityType:
    """String values of ``Variable.quantity_type``: a stock or a flow.

    ``Variable`` makes ``bool``, ``int``, Enum, ``str`` and date variables, and
    variables whose unit is ``"/1"``, stocks by default, and other variables
    flows. Unless a variable sets ``set_input``, an input for a longer period
    is copied to each of a stock's own periods in it, and divided between a
    flow's.
    """

    STOCK = "stock"
    FLOW = "flow"


class VariableStage:
    """String names of a variable's stage: input, intermediate or output.

    No ``Variable`` attribute takes these values, and nothing in Core reads
    them.
    """

    INPUT = "input"
    INTERMEDIATE = "intermediate"
    OUTPUT = "output"


class VariableCategory:
    """String values for ``Variable.category``, such as tax, benefit or income.

    ``model_api`` exports each as a constant. ``Variable`` accepts any string
    as its ``category``, not only these.
    """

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


class Variable(_VariableAttributes):
    """A `variable`_ of the legislation.

    .. _variable: https://openfisca.org/doc/key-concepts/variables.html
    """

    current_law_read: bool = False
    """Whether formulas may read the variable's current-law value with
    ``Population.current_law``. In a simulation with a reform, that call returns the
    value calculated under current law; without a reform, the simulation's own value.
    Reading the current-law value of a variable that does not declare this raises
    ``UndeclaredCurrentLawReadError``. A reform's ``update_variable`` keeps it unless
    the new class sets it.
    """

    def __init__(self, baseline_variable: "Variable | None" = None) -> None:
        """Read the variable's definition from its class attributes and check it.

        The variable's ``name`` is its class's name. ``baseline_variable`` is
        the variable that a reform's ``update_variable`` replaces, or ``None``:
        an attribute the class doesn't set takes the baseline variable's value.
        ``label``, ``value_type``, ``entity``, ``definition_period`` and
        ``dtype`` can also come from a parent class. Methods whose names start
        with ``formula`` become the formulas, keyed by start date.

        Raises ``ValueError`` when a required attribute is missing
        (``value_type``, ``entity``, ``definition_period``, the label, and for
        an Enum ``possible_values`` and ``default_value``), when a value has
        the wrong type or isn't allowed, when the class mixes computation
        modes or sets ``uprating`` on a non-numeric variable, and when the
        class has an attribute ``Variable`` doesn't know. Raises
        ``NonDeterministicFormulaError`` when a formula references randomness.
        """
        self.name = self.__class__.__name__
        attr = self._read_declared_attributes()
        self.baseline_variable = baseline_variable
        self._set_value_type_attributes(attr)
        self._set_description_attributes(attr)
        self._set_input_and_output_attributes(attr)
        self._set_computation_attributes(attr)

        formulas_attr, unexpected_attrs = helpers._partition(
            attr,
            lambda name, _value: name.startswith(config.FORMULA_NAME_PREFIX),
        )
        self.formulas = self.set_formulas(formulas_attr)

        self.check_computation_modes()
        self.check_uprating_value_type()
        check_formula_determinism(self)

        if unexpected_attrs:
            msg = 'Unexpected attributes in definition of variable "{}": {!r}'.format(
                self.name, ", ".join(sorted(unexpected_attrs.keys()))
            )
            raise ValueError(msg)

        self.is_neutralized = False

    def _read_declared_attributes(self) -> dict:
        """Return the attributes the class declares, with the ones it may inherit."""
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
        inherited_allowed_properties = (
            "label",
            "value_type",
            "entity",
            "definition_period",
        )

        for property_name in inherited_allowed_properties:
            if not attr.get(property_name) and property_name in dir(self.__class__):
                attr[property_name] = getattr(self, property_name)
        return attr

    def _set_value_type_attributes(self, attr: dict) -> None:
        """Set the value type and the attributes that depend on it."""
        self.value_type = self.set(
            attr,
            "value_type",
            required=True,
            allowed_values=config.VALUE_TYPES.keys(),
        )
        self.dtype = self._declared_dtype(attr)
        self.json_type = config.VALUE_TYPES[self.value_type]["json_type"]
        if self.value_type == Enum:
            self.possible_values: type[Enum] = self.set(
                attr,
                "possible_values",
                required=True,
                setter=self.set_possible_values,
            )
        if self.value_type is str:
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

    def _declared_dtype(self, attr: dict) -> DTypeLike:
        """Return the number type that the class declares, or its value type's own.

        A ``float`` variable can declare one, also through a parent class. Without a
        declaration it takes that of the variable that it replaces.
        """
        declared = attr.pop("dtype", None)
        if self.value_type is float:
            declared = getattr(type(self), "dtype", None)
            allowed = declared is np.float32 or declared is np.float64
            needed = "Must be np.float32 or np.float64"
        else:
            allowed = False
            needed = "Only a variable with value_type = float can declare one"
        if declared is not None and not allowed:
            msg = (
                f"Invalid value {declared!r} for attribute 'dtype' in variable "
                f"'{self.name}'. {needed}."
            )
            raise ValueError(msg)
        if declared is not None:
            return declared
        replaced = self.baseline_variable
        if (
            isinstance(replaced, Variable)
            and self.value_type is float
            and replaced.value_type is float
        ):
            return replaced.dtype
        return config.VALUE_TYPES[self.value_type]["dtype"]

    def _set_description_attributes(self, attr: dict) -> None:
        """Set the entity, the period, the label and the other descriptions."""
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
            msg = f'Variable "{self.name}" has no label'
            raise ValueError(msg)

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

    def _set_input_and_output_attributes(self, attr: dict) -> None:
        """Set how inputs are stored and outputs computed, and the metadata."""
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

    def _set_computation_attributes(self, attr: dict) -> None:
        """Set how the variable is computed, apart from its formulas, and its bounds."""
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

        if "exhaustive_parameter_dependencies" in self._explicit_attribute_names:
            # Core builds the variable, so point at the package that adds it.
            warn_deprecated(
                "policyengine_core.Variable.exhaustive_parameter_dependencies",
                outside_core=True,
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

    # ----- Setters used to build the variable ----- #

    @property
    def uprating(self) -> str | None:
        """Name of the parameter that uprates the variable, or ``None``.

        Only ``bool``, ``int`` and ``float`` variables can be uprated; ``uprating`` on
        an Enum, ``str`` or date variable raises a ``ValueError`` when the variable is
        defined or the attribute is assigned. When the variable has no value for a
        requested period, its value in the latest earlier input period this branch reads
        is multiplied by the ratio of this parameter at the two period starts, or
        carried over unchanged if the parameter is zero at the earlier start. Calculated
        and defaulted cached values are not used as sources. Where the parameter has no
        value it is held flat: before its first value it takes that first value, and
        after an explicit null it keeps the last value before the null. The variable
        therefore carries over unchanged across any span the parameter does not cover.

        Assigning it after the variable is built checks the variable again with
        ``check_computation_modes`` and ``check_uprating_value_type``, and
        restores the earlier value if either raises ``ValueError``. An assigned
        value other than ``None`` then counts as declared by the class itself.
        """
        return getattr(self, "_uprating", None)

    @uprating.setter
    def uprating(self, value: str | None) -> None:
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

    def get_computation_modes(self) -> list[str]:
        """Return the computation modes the variable uses, inherited ones included.

        Lists ``"formula"`` when it has formulas, ``"adds/subtracts"`` when it
        sets ``adds`` or ``subtracts``, and ``"uprating"`` when it sets
        ``uprating``.
        """
        computation_modes = []
        if self.formulas:
            computation_modes.append("formula")
        if self.adds is not None or self.subtracts is not None:
            computation_modes.append("adds/subtracts")
        if self.uprating is not None:
            computation_modes.append("uprating")
        return computation_modes

    def get_explicit_computation_modes(self) -> list[str]:
        """Return the computation modes the class declares itself.

        Excludes attributes inherited from a baseline variable when a
        reform updates it: a reform may, for example, redeclare a formula
        variable with ``adds``, and the inherited baseline formulas keep
        their runtime precedence rather than constituting a mixed-mode
        authoring error. When the variable has no record of the attributes
        its class declared, returns ``get_computation_modes()``.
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

    def check_computation_modes(self) -> None:
        """Raise ``ValueError`` if the class declares more than one computation mode.

        Reads them with ``get_explicit_computation_modes``: a variable may use at
        most one of formulas, ``adds``/``subtracts`` and ``uprating``.
        """
        computation_modes = self.get_explicit_computation_modes()
        if len(computation_modes) > 1:
            msg = (
                f'Variable "{self.name}" mixes computation modes: '
                f"{' and '.join(computation_modes)}. Variables must use at "
                "most one of formula, adds/subtracts, or uprating; plain "
                "input or constant variables should use none."
            )
            raise ValueError(msg)

    def check_uprating_value_type(self) -> None:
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
        msg = (
            f'Variable "{self.name}" has uprating "{self.uprating}", but its '
            f"value_type is {_value_type_name(value_type)}. Uprating "
            "multiplies the latest earlier input by an index ratio, so only "
            f"bool, int and float variables can be uprated. {advice}"
        )
        raise ValueError(msg)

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
        msg = (
            f'Variable "{self.name}" is defined_for "{defined_for_variable.name}", '
            f"whose value_type is {_value_type_name(value_type)}. defined_for "
            "keeps values where that variable is greater than zero, so it must "
            "name a bool, int or float variable. For an Enum condition, define "
            "a bool variable that compares it with a member (for example "
            "`state == State.present`) and name that variable instead."
        )
        raise ValueError(msg)

    # ----- Methods ----- #

    def is_input_variable(self) -> bool:
        """Return True if the variable is an input variable.

        A variable is an input variable when it has no formulas and sets neither
        ``adds`` nor ``subtracts``. A variable with ``uprating`` counts as one.
        """
        no_specified_formulas = len(self.formulas) == 0
        no_adds_or_subtracts = self.adds is None and self.subtracts is None
        return no_specified_formulas and no_adds_or_subtracts

    @classmethod
    def get_introspection_data(
        cls, tax_benefit_system: "TaxBenefitSystem"
    ) -> tuple[str | None, str | None, str | None, int | None]:
        """Get instrospection data about the code of the variable.

        :returns: (comments, source file path, source code, start line number)
        :rtype: tuple

        """
        comments = inspect.getcomments(cls)

        # Handle dynamically generated variable classes or Jupyter Notebooks, which have
        # no source.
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

    def get_formula(
        self, period: Period | Instant | str | int | None = None
    ) -> Callable[..., ArrayLike] | None:
        """Return the formula used to compute the variable at the given period.

        If no period is given and the variable has several formula, return the oldest
        formula. Otherwise returns the formula with the latest start on or before the
        period's start. Returns ``None`` when the variable has no formula, when the
        period starts after the variable's ``end``, or when every formula starts later.

        :returns: Formula used to compute the variable

        """
        if not self.formulas:
            return None

        if period is None:
            return self.formulas.peekitem(index=0)[
                1
                # peekitem gets the 1st key-value tuple (the oldest start_date and
                # formula). Return the formula.
            ]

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

    def clone(self) -> Self:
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

    @internal
    def parse_boolean_input(self, value: ArrayLike) -> NDArray[np.bool_]:
        """Read boolean inputs without treating missing values or text as truthy."""
        return read_boolean_input(self.name, value)

    def check_set_value(self, value, *, dtype: np.dtype | None = None):
        """Convert one input value to the variable's value type and return it.

        A ``bool`` variable returns the value read by ``parse_boolean_input``.
        For an Enum variable, a string is the name of a member and becomes its
        index; for an ``int`` or ``float`` variable, a string is evaluated as a
        numeric expression. The value is then converted to ``dtype``, or to the
        variable's own dtype when ``dtype`` is ``None``. Raises ``ValueError``
        for an unknown member name, an expression that can't be evaluated, or
        a value that can't be converted or is too large for the type.
        """
        if self.value_type is bool:
            return self.parse_boolean_input([value])[0]
        if self.value_type == Enum and isinstance(value, str):
            try:
                value = self.possible_values[value].index
            except KeyError as error:
                possible_values = [item.name for item in self.possible_values]
                msg = (
                    "'{}' is not a known value for '{}'. Possible values "
                    "are ['{}'].".format(value, self.name, "', '".join(possible_values))
                )
                raise ValueError(msg) from error
        target_dtype = dtype or self.dtype
        if self.value_type in (float, int) and isinstance(value, str):
            try:
                value = _text_helpers.eval_expression(value)
            except (SyntaxError, ArithmeticError) as error:
                msg = f"I couldn't understand '{value}' as a value for '{self.name}'"
                raise ValueError(msg) from error
            # NumPy checks integer bounds for Python scalars but wraps array casts.
            if (
                isinstance(value, np.ndarray)
                and value.ndim == 0
                and np.issubdtype(value.dtype, np.integer)
                and np.issubdtype(target_dtype, np.integer)
            ):
                value = value.item()

        try:
            value = np.array([value], dtype=target_dtype)[0]
        except (TypeError, ValueError) as error:
            if self.value_type == datetime.date:
                error_message = f"Can't deal with date: '{value}'."
            else:
                error_message = (
                    f"Can't deal with value: expected type {self.json_type}, "
                    f"received '{value}'."
                )
            raise ValueError(error_message) from error
        except OverflowError as error:
            error_message = (
                f"Can't deal with value: '{value}', it's too large for type "
                f"'{self.json_type}'."
            )
            raise ValueError(error_message) from error

        return value

    def default_array(self, array_size: int) -> np.ndarray:
        """Return an array of ``array_size`` copies of the variable's default value.

        For an Enum variable, returns an ``EnumArray`` filled with the default
        member's index.
        """
        array = np.empty(array_size, dtype=self.dtype)
        if self.value_type == Enum:
            array.fill(self.default_value.index)
            return EnumArray(array, self.possible_values)
        array.fill(self.default_value)
        return array
