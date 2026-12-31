"""Steps that run again after a reform given to a system that is already built.

A country's ``ParameterStep`` with ``runs_again_after_changes=True`` then writes what
it writes when the system is built with the reform.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import TYPE_CHECKING, Any

import pytest

from policyengine_core.parameters import ParameterAtInstant
from policyengine_core.reforms import Reform
from policyengine_core.taxbenefitsystems import ParameterStep
from tests.fixtures.index_parameters import person_variable
from tests.fixtures.recalculating_system import (
    INDEXED_AS_IN_CURRENT_LAW,
    MIDDLE_OF_2021,
    THE_INDEX,
    WAYS,
    WHAT_NOTHING_FOLLOWS,
    dated_values,
    recalculating_class,
    start_in_april,
    with_a_new_top_node,
)
from tests.fixtures.small_parameter_system import parameters_of

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def double(path: str) -> Callable[[Any, list[str] | None], None]:
    """Return a step's function that doubles one parameter's values."""

    def double_values(system: Any, paths: list[str] | None) -> None:
        if paths is None or path in paths:
            for dated_value in system.parameters.get_child(path).values_list:
                dated_value.value *= 2

    return double_values


def double_the_amount_and_add_one(system: Any, paths: list[str] | None) -> None:
    double("amount")(system, paths)
    if paths is None or "amount" in paths:
        amount = system.parameters.amount
        amount.values_list = [
            ParameterAtInstant("amount", "2025-01-01", {"value": 5000}),
            *amount.values_list,
        ]


def put_a_copy_in_place_and_double(system: Any, paths: list[str] | None) -> None:
    system.parameters = system.parameters.clone()
    double("amount")(system, paths)


def put_a_new_top_node_in_place(system: Any, _paths: list[str] | None) -> None:
    system.parameters = with_a_new_top_node(system.parameters)


def put_the_amount_in_place_twice(system: Any) -> None:
    system.parameters.children["amount_again"] = system.parameters.amount


def calculate_the_flat_amount(system: Any, paths: list[str] | None) -> None:
    """Write ten times the index, in the place of a parameter that doesn't grow."""
    if paths is None or "price_index" in paths:
        system.parameters.flat.values_list = [
            ParameterAtInstant(
                "flat", dated_value.instant_str, {"value": dated_value.value * 10}
            )
            for dated_value in system.parameters.price_index.values_list
        ]


def apply_a_reform(system: Any, _paths: list[str] | None) -> None:
    system.apply_reform_set({"flat": {"2021-01-01": 7}})


def read_an_added_variable(system: Any, paths: list[str] | None) -> None:
    if paths is not None:
        assert "added" in system.variables
        double("amount")(system, None)


class AddsAVariableAndChangesTheIndex(Reform):
    def apply(self) -> None:
        self.add_variable(person_variable("added", lambda *_arguments: 1.0))
        parameters_of(self).price_index.update(start="2021-01-01", value=240)


@dataclasses.dataclass(frozen=True)
class RepeatedStep:
    """A step that runs again after changes, reforms, and what they leave in 2021."""

    function: Callable[[Any, list[str] | None], None]
    given_later: tuple[Any, ...]
    values: dict[str, float]
    given_at_the_build: tuple[Any, ...] = ()
    runs_once_before: Callable[[Any], None] | None = None

    def steps(self) -> tuple[ParameterStep, ...]:
        """Return the step, after one that runs once if there is one."""
        repeated = ParameterStep(
            "repeated", self.function, after="backdate", runs_again_after_changes=True
        )
        if self.runs_once_before is None:
            return (repeated,)
        once = ParameterStep("once", self.runs_once_before, after="backdate")
        return (once, dataclasses.replace(repeated, after="once"))


class ChangesAValueInPlace(Reform):
    def apply(self) -> None:
        parameters_of(self).amount.values_list[0].value = 7


class AssignsAList(Reform):
    """Leave out 2022, which the amount had a value for, grown with the index."""

    def apply(self) -> None:
        parameters_of(self).amount.values_list = [
            ParameterAtInstant("amount", "2021-01-01", {"value": 700}),
            ParameterAtInstant("amount", "2020-01-01", {"value": 500}),
        ]


class LeavesOutTheLastValue(Reform):
    def apply(self) -> None:
        amount = parameters_of(self).amount
        amount.values_list = amount.values_list[1:]


class LeavesOutTheMiddleValue(Reform):
    def apply(self) -> None:
        amount = parameters_of(self).amount
        amount.values_list = [
            dated_value
            for dated_value in amount.values_list
            if not dated_value.instant_str.startswith("2022")
        ]


class PutsAnAmountBeforeTheTaxYear(Reform):
    """Leave out 2022, and add a value between the first of January and of the year."""

    def apply(self) -> None:
        amount = parameters_of(self).amount
        amount.values_list = [
            amount.values_list[1],
            ParameterAtInstant("amount", "2021-02-01", {"value": 700}),
            amount.values_list[2],
        ]


THE_AMOUNT_THAT_THE_STEP_WROTE = {"amount": {"2021-01-01.2021-12-31": 2400}}
THE_LAWS_AMOUNT_INDEXED = {"amount": {"2020-01-01": {"value": 1000, "indexing": {}}}}


REPEATED_STEPS = {
    "a value that the step wrote": RepeatedStep(
        double("amount"), (THE_AMOUNT_THAT_THE_STEP_WROTE,), {"amount": 2400}
    ),
    "a value that the step wrote, then another parameter": RepeatedStep(
        double("amount"),
        (THE_AMOUNT_THAT_THE_STEP_WROTE, WHAT_NOTHING_FOLLOWS),
        {"amount": 2400},
    ),
    "a value that the step wrote, then its index": RepeatedStep(
        double("amount"),
        (THE_AMOUNT_THAT_THE_STEP_WROTE, THE_INDEX),
        {"amount": 4800},
    ),
    "the value from before the step": RepeatedStep(
        double("flat"), ({"flat": {"2020-01-01": 10}},), {"flat": 20}
    ),
    "the value from before the step, indexed as in current law": RepeatedStep(
        double("amount"), (THE_LAWS_AMOUNT_INDEXED,), {"amount": 2400}
    ),
    "a value changed in place, then another parameter": RepeatedStep(
        double("amount"),
        (ChangesAValueInPlace, WHAT_NOTHING_FOLLOWS),
        {"amount": 2400},
    ),
    "a list, then its index": RepeatedStep(
        double("amount"), (AssignsAList, THE_INDEX), {"amount": 1400}
    ),
    "a list of values that the step wrote": RepeatedStep(
        double("amount"), (LeavesOutTheLastValue, THE_INDEX), {"amount": 2400}
    ),
    "a list of values that a reform and the step wrote": RepeatedStep(
        double("amount"),
        ({"amount": {"2021-01-01.2021-12-31": 700}}, LeavesOutTheLastValue),
        {"amount": 1400},
    ),
    "a list of values that the step moved": RepeatedStep(
        start_in_april, (LeavesOutTheLastValue, THE_INDEX), {"amount": 1200}
    ),
    "a list of values from a step that adds one": RepeatedStep(
        double_the_amount_and_add_one, (LeavesOutTheMiddleValue,), {"amount": 2400}
    ),
    "a list with a value before one that the step moved": RepeatedStep(
        start_in_april, (PutsAnAmountBeforeTheTaxYear,), {"amount": 700}
    ),
    "a copy in place": RepeatedStep(
        put_a_copy_in_place_and_double, (THE_INDEX,), {"amount": 4800}
    ),
    "a new top node in place": RepeatedStep(
        put_a_new_top_node_in_place,
        (INDEXED_AS_IN_CURRENT_LAW,),
        {"amount": 600},
        given_at_the_build=(THE_INDEX,),
    ),
    "a parameter at two paths": RepeatedStep(
        start_in_april,
        (THE_INDEX,),
        {"amount": 2400, "amount_again": 2400},
        runs_once_before=put_the_amount_in_place_twice,
    ),
    "a value from another parameter": RepeatedStep(
        calculate_the_flat_amount, (THE_INDEX,), {"flat": 2400}
    ),
    "a reform": RepeatedStep(apply_a_reform, (THE_INDEX,), {"amount": 2400, "flat": 7}),
    "a variable that the reform adds": RepeatedStep(
        read_an_added_variable, (AddsAVariableAndChangesTheIndex,), {"amount": 4800}
    ),
}


def amounts_kept_as(kept: str, system: Any) -> list[tuple[str, float]]:
    """Return the amount's dates and values in one of the lists that core keeps."""
    return [
        (dated_value.instant_str, dated_value.value)
        for dated_value in getattr(parameters_of(system).amount, kept)
    ]


@pytest.mark.parametrize("step", REPEATED_STEPS.values(), ids=REPEATED_STEPS)
@pytest.mark.parametrize("give", WAYS)
def test_a_step_that_runs_again_gives_the_same_parameters(
    tmp_path: Path, give: Callable[[Any, Any], Any], step: RepeatedStep
):
    system_class = recalculating_class(tmp_path, parameter_steps=step.steps())
    built = system_class(reform=(*step.given_at_the_build, *step.given_later))

    system = system_class(reform=step.given_at_the_build or None)
    for reform in step.given_later:
        system = give(system, reform)

    parameters = parameters_of(system)
    for path, value in step.values.items():
        assert parameters.get_child(path)(MIDDLE_OF_2021) == pytest.approx(value)
    assert dated_values(system) == dated_values(built)
    for kept in ("stated_values", "values_before_steps"):
        assert amounts_kept_as(kept, system) == amounts_kept_as(kept, built)


@pytest.mark.parametrize(
    ("function", "path", "laws_value"),
    [(double("amount"), "amount", 2400), (calculate_the_flat_amount, "flat", 1200)],
)
@pytest.mark.parametrize("give", WAYS)
def test_the_laws_value_of_what_a_step_wrote_stays_without_the_reform(
    tmp_path: Path,
    give: Callable[[Any, Any], Any],
    function: Callable[[Any, list[str] | None], None],
    path: str,
    laws_value: float,
):
    steps = RepeatedStep(function, (), {}).steps()
    system = recalculating_class(tmp_path, parameter_steps=steps)()

    parameters = parameters_of(give(system, THE_INDEX))

    assert parameters.get_child(path)(MIDDLE_OF_2021) == pytest.approx(2 * laws_value)
    assert parameters.baseline.get_child(path)(MIDDLE_OF_2021) == laws_value


@pytest.mark.parametrize("give", WAYS)
def test_a_step_refuses_the_same_value_each_time(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """The parameter keeps the reform's value, which the step hasn't doubled."""

    def double_low_amounts(system: Any, paths: list[str] | None) -> None:
        if paths and system.parameters.amount(MIDDLE_OF_2021) > 2400:
            message = "The amount is too high."
            raise ValueError(message)
        double("amount")(system, paths)

    steps = RepeatedStep(double_low_amounts, (), {}).steps()
    system = recalculating_class(tmp_path, parameter_steps=steps)()

    for _ in range(2):
        with pytest.raises(ValueError, match="too high"):
            give(system, {"amount": {"2021-01-01.2021-12-31": 2401}})


def test_a_tree_that_an_earlier_core_pickled_can_be_read(tmp_path: Path):
    """Its records say whether a step changed a parameter, and not what it left.

    A deep copy reads a record's attributes as unpickling does.
    """
    steps = RepeatedStep(double("amount"), (), {}).steps()
    system_class = recalculating_class(tmp_path, parameter_steps=steps)
    tree = parameters_of(system_class(reform=WHAT_NOTHING_FOLLOWS))
    for parameter in (tree.amount, tree.flat):
        record = vars(vars(parameter)["_value_record"])
        record["changed_by_steps"] = record.pop("after_steps") is not None

    restored = copy.deepcopy(tree)

    assert [value.value for value in restored.amount.values_before_steps] == [
        1300,
        1200,
        1000,
    ]
    assert restored.clone().amount(MIDDLE_OF_2021) == 2400
    assert restored.flat.update(start="2022-01-01", value=8)("2022-07-01") == 8


@pytest.mark.parametrize("function", [double("amount"), start_in_april])
@pytest.mark.parametrize("give", WAYS)
def test_a_list_holds_after_a_step_that_runs_again(
    tmp_path: Path,
    give: Callable[[Any, Any], Any],
    function: Callable[[Any, list[str] | None], None],
):
    """The value that the list lacks doesn't come back."""
    steps = RepeatedStep(function, (), {}).steps()
    system = recalculating_class(tmp_path, parameter_steps=steps)()
    amount_of_2021 = parameters_of(system).amount(MIDDLE_OF_2021)

    system = give(give(system, LeavesOutTheLastValue), THE_INDEX)

    assert parameters_of(system).amount("2022-07-01") == amount_of_2021
    assert len(parameters_of(system).amount.reform_values) == 2
