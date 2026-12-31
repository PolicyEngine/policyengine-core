"""Whose a parameter's dated values are once a reform assigned or removed some.

A ``values_list`` that a reform assigns, and that lacks a date the parameter had, holds
the reform's values, which don't grow. Values that a reform removes in another way
leave the law's, which grow again.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, cast

import pytest

from policyengine_core import CoreDeprecationWarning
from policyengine_core.parameters import Parameter, ParameterAtInstant
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation
from policyengine_core.taxbenefitsystems import ParameterStep, parameter_build
from tests.fixtures.recalculating_system import (
    AN_INDEXED_VALUE,
    MIDDLE_OF_2021,
    SYSTEM_SETTINGS,
    THE_INDEX,
    WAYS,
    WHAT_NOTHING_FOLLOWS,
    amount_in,
    apply_to_the_system,
    dated_values,
    recalculating_class,
)
from tests.fixtures.small_parameter_system import (
    INTERPOLATED_FILE,
    ONE_PERSON,
    parameters_of,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def reform_that(change: Callable[[Any], Any]) -> Any:
    """Return a reform that calls ``change`` with the system's parameters."""

    class ChangesParameters(Reform):
        def apply(self) -> None:
            change(parameters_of(self))

    return ChangesParameters


def assign(path: str, values_by_date: dict[str, float]) -> Callable[[Any], None]:
    """Return a function that assigns a parameter a list of these values."""

    def assign_the_list(parameters: Any) -> None:
        parameters.get_child(path).values_list = [
            ParameterAtInstant(path, date, {"value": value})
            for date, value in sorted(values_by_date.items(), reverse=True)
        ]

    return assign_the_list


# Growth gave the amount a value for 2022 too.
assign_two_amounts = assign("amount", {"2020-01-01": 500, "2021-01-01": 700})


def amounts_in(system: Any, years: tuple[int, ...] = (2020, 2021, 2022)) -> list[float]:
    amount = parameters_of(system).amount
    return [amount(f"{year}-07-01") for year in years]


# ----- Values that a reform removes without assigning a list ----- #


def end_the_values_in_2021(parameters: Any) -> None:
    parameters.amount.update(start="2021-01-01", value=600, remove_after=True)


def assign_and_end_the_values(parameters: Any) -> None:
    assign_two_amounts(parameters)
    end_the_values_in_2021(parameters)


def take_the_newest_value_out(parameters: Any) -> None:
    parameters.amount.values_list.pop(0)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (end_the_values_in_2021, [1000, 600, 650]),
        (assign_and_end_the_values, [500, 600, 650]),
        (take_the_newest_value_out, [1000, 1200, 1300]),
    ],
)
def test_the_amount_grows_again_after_values_that_a_reform_removes(
    tmp_path: Path, change: Callable[[Any], None], expected: list[float]
):
    system = recalculating_class(tmp_path)(reform=reform_that(change))

    assert amounts_in(system) == pytest.approx(expected)
    assert parameters_of(system).amount.reform_values == ()


def test_current_law_does_not_take_the_removal_of_an_indexs_values(tmp_path: Path):
    def end_the_index_in_2021(parameters: Any) -> None:
        parameters.price_index.update(start="2021-01-01", value=240, remove_after=True)

    class RecalculatingSimulation(Simulation):
        default_tax_benefit_system = recalculating_class(tmp_path)
        default_tax_benefit_system_instance = default_tax_benefit_system()

    simulation = RecalculatingSimulation(
        situation=ONE_PERSON, reform=reform_that(end_the_index_in_2021)
    )

    assert amount_in(simulation.tax_benefit_system) == 2400
    assert amount_in(simulation.current_law_system) == 1200


# ----- Values that belong to more than one parameter ----- #


@pytest.mark.parametrize("settings", [{}, {"recalculates_after_reforms": False}])
def test_a_parameter_grows_after_a_reform_gave_its_values_to_another(
    tmp_path: Path, settings: dict[str, Any]
):
    def share_the_amounts_values(parameters: Any) -> None:
        parameters.other.values_list = list(parameters.amount.values_list)
        parameters.price_index.update(start="2021-01-01", value=240)

    system_class = recalculating_class(tmp_path, **settings)
    (tmp_path / "other.yaml").write_text("values: {2018-01-01: 1}")

    system = system_class(reform=reform_that(share_the_amounts_values))

    assert amount_in(system) == 2400
    assert parameters_of(system).other(MIDDLE_OF_2021) == 1200


# ----- Parameters of a tree that a modifier returns ----- #


def put_another_amount_in_place(parameters: Any) -> None:
    another_file = {
        "values": {"2020-01-01": 2000},
        "metadata": {"uprating": "price_index"},
    }
    cast("Any", parameters)._replace_child("amount", Parameter("amount", another_file))


def clone_of(parameters: Any) -> Any:
    return parameters.clone()


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (put_another_amount_in_place, [2000, 2400, 2600]),
        (assign_two_amounts, [500, 700, 700]),
    ],
)
@pytest.mark.parametrize("make_copy", [clone_of, copy.deepcopy])
def test_a_change_in_a_copy_of_the_tree_counts_as_in_the_tree(
    tmp_path: Path,
    make_copy: Callable[[Any], Any],
    change: Callable[[Any], None],
    expected: list[float],
):
    """Only a list that the reform assigned holds: a new parameter's values grow."""

    def change_a_copy(parameters: Any) -> Any:
        copied = make_copy(parameters)
        change(copied)
        return copied

    class ReturnsACopy(Reform):
        def apply(self) -> None:
            self.modify_parameters(change_a_copy)

    system = recalculating_class(tmp_path)(reform=ReturnsACopy)

    assert amounts_in(system) == pytest.approx(expected)


# ----- What an assigned list leaves ----- #


@pytest.mark.parametrize("give", [None, *WAYS])
def test_the_grown_values_that_a_list_keeps_are_stated(
    tmp_path: Path, give: Callable[[Any, Any], Any] | None
):
    def leave_out_2022(parameters: Any) -> None:
        parameters.amount.values_list = parameters.amount.values_list[1:]

    system_class = recalculating_class(tmp_path)
    reform = reform_that(leave_out_2022)

    system = (
        system_class(reform=reform) if give is None else give(system_class(), reform)
    )

    amount = parameters_of(system).amount
    assert [value.value for value in amount.stated_values] == [1200, 1000]
    assert amounts_in(system) == [1000, 1200, 1200]


@pytest.mark.parametrize("give", [None, *WAYS])
def test_an_update_after_a_list_leaves_the_values_that_the_list_states(
    tmp_path: Path, give: Callable[[Any, Any], Any] | None
):
    """The law's dates, which growth reads, have none of the update's."""

    def assign_and_update(parameters: Any) -> None:
        assign_two_amounts(parameters)
        parameters.amount.values_list[-1].value = 400
        parameters.amount.update(period="2021", value=600)

    system_class = recalculating_class(tmp_path)
    reform = reform_that(assign_and_update)

    system = (
        system_class(reform=reform) if give is None else give(system_class(), reform)
    )

    amount = parameters_of(system).amount
    assert [(value.instant_str, value.value) for value in amount.stated_values] == [
        ("2021-01-01", 700),
        ("2020-01-01", 400),
    ]
    assert [change.value for change in amount.reform_values] == [400, 700, 600]
    assert amounts_in(system) == [400, 600, 700]


@pytest.mark.parametrize("make_copy", [clone_of, copy.deepcopy])
@pytest.mark.parametrize("give", [None, *WAYS])
def test_a_value_changed_in_a_copy_of_the_list_holds(
    tmp_path: Path,
    give: Callable[[Any, Any], Any] | None,
    make_copy: Callable[[Any], Any],
):
    def assign_and_change_a_copy(parameters: Any) -> Any:
        assign_two_amounts(parameters)
        copied = make_copy(parameters)
        copied.amount.values_list[0].value = 800
        return copied

    class ReturnsACopy(Reform):
        def apply(self) -> None:
            self.modify_parameters(assign_and_change_a_copy)

    system_class = recalculating_class(tmp_path)
    system = (
        system_class(reform=ReturnsACopy)
        if give is None
        else give(system_class(), ReturnsACopy)
    )

    assert amounts_in(system) == [500, 800, 800]


@pytest.mark.parametrize("give", WAYS)
def test_a_lists_first_value_is_copied_to_the_first_date(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """Nothing grows from the parameter."""
    system_class = recalculating_class(tmp_path, first_parameter_instant="2010-01-01")
    reform = reform_that(assign("flat", {"2021-01-01": 7}))

    system = give(system_class(), reform)

    assert parameters_of(system).flat("2015-07-01") == 7
    assert dated_values(system) == dated_values(system_class(reform=reform))


def test_a_reform_of_a_system_with_an_assigned_list_starts_from_the_list(
    tmp_path: Path,
):
    """The later build counts the list as the law's that it starts from."""
    system = recalculating_class(tmp_path, recalculates_after_reforms=False)()
    system.apply_reform_set(reform_that(assign_two_amounts))
    index_and_amount = {
        "price_index": {"2022-01-01": 240},
        "amount": {"2020-01-01.2020-12-31": 900},
    }

    parameter_build.apply_parameter_changes(system, index_and_amount)

    assert amounts_in(system) == [900, 700, 1400]
    assert len(parameters_of(system).amount.reform_values) == 1


@pytest.mark.parametrize("give", WAYS)
def test_an_interpolated_parameters_list_gives_the_dates_that_a_build_gives(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """Growth reads the index's dates, which interpolation adds to."""
    system_class = recalculating_class(tmp_path)
    (tmp_path / "interpolated.yaml").write_text(INTERPOLATED_FILE)
    (tmp_path / "grows_with_it.yaml").write_text(
        "metadata: {uprating: interpolated}\nvalues: {2021-01-01: 100}\n"
    )
    reform = reform_that(assign("interpolated", {"2020-01-01": 5, "2023-01-01": 25}))

    system = give(system_class(), reform)

    interpolated = parameters_of(system).interpolated
    assert [interpolated(f"{year}-07-01") for year in range(2020, 2025)] == [
        5,
        5,
        5,
        25,
        25,
    ]
    assert dated_values(system) == dated_values(system_class(reform=reform))


@pytest.mark.parametrize("give", WAYS)
def test_the_last_list_that_a_reform_assigns_holds(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """It has the dates of the first one, and lacks one of the law's."""

    def assign_two_lists(parameters: Any) -> None:
        assign("amount", {"2020-01-01": 1, "2021-01-01": 2})(parameters)
        assign_two_amounts(parameters)
        parameters.price_index.update(start="2021-01-01", value=240)

    system_class = recalculating_class(tmp_path)
    reform = reform_that(assign_two_lists)

    for system in (system_class(reform=reform), give(system_class(), reform)):
        assert amounts_in(system) == [500, 700, 700]
        with pytest.warns(CoreDeprecationWarning):
            baseline = parameters_of(system).baseline
        assert baseline.amount("2022-07-01") == 1300


@pytest.mark.parametrize("give", WAYS)
def test_a_value_indexed_after_a_list_follows_its_index(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """The index changes later. The last update keeps its value for one year."""
    system_class = recalculating_class(tmp_path)
    indexed_and_updated = {
        "flat": {
            **AN_INDEXED_VALUE["flat"],
            "2022-01-01.2022-12-31": 7,
        }
    }
    reforms = (
        (
            {"flat": {"2021-01-01": 3}},
            reform_that(assign("flat", {"2020-01-01": 1})),
            indexed_and_updated,
        ),
        THE_INDEX,
    )

    built = system_class(reform=(*reforms[0], THE_INDEX))
    system = give(give(system_class(), reforms[0]), reforms[1])

    for each_system in (built, system):
        flat = parameters_of(each_system).flat
        assert [flat(f"{year}-07-01") for year in (2020, 2021, 2022)] == [50, 120, 7]


@pytest.mark.parametrize("give", WAYS)
def test_nothing_grows_in_the_years_that_an_indexs_list_lacks(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """The index has its own value for the year that the list has."""
    system_class = recalculating_class(tmp_path)
    reform = reform_that(assign("price_index", {"2020-01-01": 100}))

    system = give(system_class(), reform)

    assert amounts_in(system) == [1000, 1000, 1000]
    assert dated_values(system) == dated_values(system_class(reform=reform))


@pytest.mark.parametrize("settings", SYSTEM_SETTINGS.values(), ids=SYSTEM_SETTINGS)
@pytest.mark.parametrize("give", [None, *WAYS])
def test_a_list_with_every_date_is_the_laws(
    tmp_path: Path,
    give: Callable[[Any, Any], Any] | None,
    settings: dict[str, Any],
):
    """A step can have moved the dates, which the list then has as it left them."""

    def assign_the_same_list(parameters: Any) -> None:
        parameters.amount.values_list = list(parameters.amount.values_list)

    system_class = recalculating_class(tmp_path, **settings)
    reforms = (reform_that(assign_the_same_list), THE_INDEX)

    if give is None:
        system = system_class(reform=reforms)
    else:
        system = give(give(system_class(), reforms[0]), reforms[1])

    assert parameters_of(system).amount.reform_values == ()
    assert amounts_in(system) == [1000, 2400, 2400]


# ----- After an error ----- #


@pytest.mark.parametrize("next_reform", [None, WHAT_NOTHING_FOLLOWS])
@pytest.mark.parametrize("give", WAYS[:3])
def test_an_index_of_zero_in_a_list_raises_each_time(
    tmp_path: Path, give: Callable[[Any, Any], Any], next_reform: Any
):
    system = recalculating_class(tmp_path)()
    reform = reform_that(assign("price_index", {"2020-01-01": 100, "2021-01-01": 0}))

    for each_reform in (reform, next_reform or reform):
        with pytest.raises(ValueError, match="price_index is 0 in 2021"):
            give(system, each_reform)
        assert parameters_of(system).price_index.reform_values == ()

    assert amount_in(system) == 1200
    system = give(
        system,
        reform_that(assign("price_index", {"2020-01-01": 100, "2021-01-01": 240})),
    )
    assert amount_in(system) == 2400


@pytest.mark.parametrize("give", WAYS)
def test_a_list_from_a_step_that_failed_is_not_the_next_reforms(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    def double_low_amounts_of_january(system: Any, paths: list[str] | None) -> None:
        if paths is not None and "amount" not in paths:
            return
        amount = system.parameters.amount
        is_too_high = amount("2022-07-01") > 2500
        doubled = {
            dated_value.instant_str: dated_value.value * 2
            for dated_value in amount.values_list
            if dated_value.instant_str.endswith("-01-01")
        }
        assign("amount", doubled)(system.parameters)
        if is_too_high:
            message = "The amount is too high."
            raise ValueError(message)

    step = ParameterStep(
        "double_january",
        double_low_amounts_of_january,
        after="backdate",
        runs_again_after_changes=True,
    )
    system_class = recalculating_class(tmp_path, parameter_steps=(step,))
    too_high = {"price_index": {"2022-07-01": 1000}}
    reform = {"price_index": {"2022-07-01": 140}}
    system = system_class()

    with pytest.raises(ValueError, match="too high"):
        give(system, too_high)
    system = give(system, reform)

    assert parameters_of(system).amount.reform_values == ()
    assert dated_values(system) == dated_values(system_class(reform=reform))


def test_the_tree_from_before_a_step_failed_stays(tmp_path: Path):
    def put_a_copy_in_place(system: Any, paths: list[str] | None) -> None:
        system.parameters = system.parameters.clone()
        if paths is not None:
            message = "The step failed."
            raise ValueError(message)

    step = ParameterStep(
        "copy", put_a_copy_in_place, after="backdate", runs_again_after_changes=True
    )
    system = recalculating_class(tmp_path, parameter_steps=(step,))()
    tree = system.parameters

    with pytest.raises(ValueError, match="step failed"):
        apply_to_the_system(system, THE_INDEX)

    assert system.parameters is tree
