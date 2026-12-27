"""Tests for the class attribute ``dtype``, with which a variable keeps fifteen digits.

Core stores a ``float`` variable's values with about seven digits. A variable that
needs more declares ``dtype = np.float64``. Before core read the attribute, such a
variable replaced ``Variable.__init__`` to set it.
"""

import datetime
from collections.abc import Mapping

import numpy as np
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.country_template.entities import Person
from policyengine_core.enums import Enum
from policyengine_core.model_api import Reform
from policyengine_core.periods import YEAR, period
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import Variable

# Two amounts that are the same number when only seven digits are kept.
LIMIT = 272_880.00
ONE_CENT_OVER = 272_880.01
YEAR_2026 = period("2026")


class Colour(Enum):
    RED = "Red"


def variable_class(name: str, **attributes: object) -> type[Variable]:
    """Return a variable of the example country's persons."""
    declared = {
        "value_type": float,
        "entity": Person,
        "definition_period": YEAR,
        "label": "Amount",
        **attributes,
    }
    return type(name, (Variable,), declared)


def set_in_the_constructor(self: Variable, baseline_variable=None) -> None:
    """Set the number type as country packages did before they could declare it."""
    Variable.__init__(self, baseline_variable)
    self.dtype = np.dtype(np.float64)


def median_income(person, year, parameters):
    """Return a cent more than the limit, or the limit for the second person."""
    return np.array([ONE_CENT_OVER, LIMIT])


def is_over_the_limit(person, year, parameters):
    """Whether each person's amount is over the limit."""
    return person("amount", year) > LIMIT


WAYS_TO_KEEP_FIFTEEN_DIGITS = {
    "declared": {"dtype": np.float64},
    "constructor": {"__init__": set_in_the_constructor},
}


def values(source: str, **attributes: object) -> dict[str, np.ndarray]:
    """Return the values of an amount, given or calculated, and of what reads it."""
    formula = {"formula": median_income} if source == "calculated" else {}
    system = CountryTaxBenefitSystem()
    system.add_variable(variable_class("amount", **attributes, **formula))
    system.add_variable(
        variable_class("over", value_type=bool, formula=is_over_the_limit)
    )
    simulation = SimulationBuilder().build_default_simulation(system, count=2)
    if source == "given":
        simulation.set_input("amount", YEAR_2026, np.array([ONE_CENT_OVER, LIMIT]))
    return {
        name: np.asarray(simulation.calculate(name, YEAR_2026))
        for name in ("amount", "over")
    }


@pytest.mark.parametrize("source", ["calculated", "given"])
def test_a_declared_type_gives_what_the_constructor_gave(source):
    declared, constructor = (
        values(source, **attributes)
        for attributes in WAYS_TO_KEEP_FIFTEEN_DIGITS.values()
    )

    assert declared["amount"].dtype == constructor["amount"].dtype == np.float64
    assert declared["amount"].tolist() == [ONE_CENT_OVER, LIMIT]
    assert constructor["amount"].tolist() == [ONE_CENT_OVER, LIMIT]
    assert declared["over"].tolist() == constructor["over"].tolist() == [True, False]


def test_a_declared_variable_is_the_same_as_one_with_a_constructor():
    declared, constructor = (
        variable_class("amount", **attributes)()
        for attributes in WAYS_TO_KEEP_FIFTEEN_DIGITS.values()
    )

    assert declared.dtype == constructor.dtype == np.float64
    assert vars(declared).keys() == vars(constructor).keys()


@pytest.mark.parametrize("attributes", [{}, {"dtype": None}, {"dtype": np.float32}])
def test_a_variable_keeps_seven_digits_unless_it_declares_more(attributes):
    assert variable_class("amount", **attributes)().dtype == np.float32


@pytest.mark.parametrize(
    "number_type",
    [np.float16, np.int64, float, "float64", np.dtype("float64"), np.array([1.0])],
    ids=["float16", "int64", "python-float", "text", "dtype-object", "array"],
)
def test_another_number_type_is_refused(number_type):
    with pytest.raises(ValueError, match="'dtype' in variable 'amount'") as refused:
        variable_class("amount", dtype=number_type)()

    assert "np.float32 or np.float64" in str(refused.value)


@pytest.mark.parametrize(
    "attributes",
    [
        {"value_type": int},
        {"value_type": bool},
        {"value_type": str},
        {"value_type": datetime.date},
        {
            "value_type": Enum,
            "possible_values": Colour,
            "default_value": Colour.RED,
        },
    ],
    ids=["int", "bool", "str", "date", "enum"],
)
def test_only_a_float_variable_declares_a_number_type(attributes):
    with pytest.raises(ValueError, match="'dtype' in variable 'amount'") as refused:
        variable_class("amount", **attributes, dtype=np.float64)()

    assert "value_type = float" in str(refused.value)


@pytest.mark.parametrize("way", WAYS_TO_KEEP_FIFTEEN_DIGITS)
def test_a_variable_based_on_another_keeps_its_number_type(way):
    parent = variable_class("amount", **WAYS_TO_KEEP_FIFTEEN_DIGITS[way])

    child = type("certified_amount", (parent,), {"label": "Certified amount"})

    assert child().dtype == np.float64


def test_a_variable_based_on_another_can_have_another_value_type():
    parent = variable_class("amount", dtype=np.float64)

    child = type("has_amount", (parent,), {"value_type": bool})

    assert child().dtype == np.bool_


def replaced(before: Mapping[str, object], after: Mapping[str, object]) -> Variable:
    """Return the amount of a reform that replaces it."""
    system = CountryTaxBenefitSystem()
    system.add_variable(variable_class("amount", **before))

    class NewAmount(Reform):
        def apply(self):
            self.update_variable(variable_class("amount", **after))

    return NewAmount(system).get_variable("amount")


@pytest.mark.parametrize("way", WAYS_TO_KEEP_FIFTEEN_DIGITS)
def test_a_reform_keeps_the_number_type_of_the_variable_it_replaces(way):
    before = WAYS_TO_KEEP_FIFTEEN_DIGITS[way]

    assert replaced(before, {"label": "New amount"}).dtype == np.float64


def test_a_reform_can_declare_another_number_type():
    wide, narrow = {"dtype": np.float64}, {"dtype": np.float32}

    assert replaced(wide, narrow).dtype == np.float32
    assert replaced(narrow, wide).dtype == np.float64


def test_a_reform_that_changes_the_value_type_takes_that_types_number_type():
    wide = {"dtype": np.float64}

    assert replaced(wide, {"value_type": int}).dtype == np.int32
    assert replaced({"value_type": int}, {"value_type": float}).dtype == np.float32
