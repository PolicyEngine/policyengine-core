"""A country's step that runs again, when something else writes to its parameters.

Such a step works on the values from before it ran, so a reform's edit of what
the step wrote has to reach those values, and no step may change them after it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from policyengine_core.parameters import ParameterAtInstant, ParameterChange
from policyengine_core.periods import instant
from policyengine_core.reforms import Reform
from policyengine_core.taxbenefitsystems import ParameterStep, TaxBenefitSystem
from policyengine_core.taxbenefitsystems.parameter_build import (
    apply_parameter_changes,
)
from tests.fixtures.small_parameter_system import (
    parameters_of,
    small_system_class,
    yearly_values,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def add_one(system: TaxBenefitSystem, paths: list[str] | None) -> None:
    """Raise the two amounts by 1, so a second run on the same values shows."""
    for path in ["amount", "flat"] if paths is None else paths:
        if path == "price_index":
            continue
        parameter = parameters_of(system).get_child(path)
        parameter.values_list = [
            ParameterAtInstant(
                path, dated_value.instant_str, {"value": dated_value.value + 1}
            )
            for dated_value in parameter.values_list
        ]


ADD_ONE = ParameterStep(
    "add_one", add_one, after="backdate", runs_again_after_changes=True
)


def with_steps(system_class: Any, *steps: ParameterStep) -> Any:
    class WithSteps(system_class):
        parameter_steps = steps

    return WithSteps


@pytest.fixture
def system_class(tmp_path: Path) -> Any:
    return with_steps(small_system_class(tmp_path), ADD_ONE)


def reform_that(change: Callable[[Any], None]) -> Any:
    """Return a reform that calls ``change`` with the system's parameters."""

    class ChangesParameters(Reform):
        def apply(self) -> None:
            change(parameters_of(self))

    return ChangesParameters


def add_a_dated_value(parameters: Any) -> None:
    flat = parameters.flat
    flat.values_list = [
        ParameterAtInstant("flat", "2022-01-01", {"value": 50}),
        *flat.values_list,
    ]


def assign_another_list(parameters: Any) -> None:
    parameters.flat.values_list = [
        ParameterAtInstant("flat", "2022-01-01", {"value": 50}),
        ParameterAtInstant("flat", "2021-01-01", {"value": 40}),
    ]


def set_the_first_value(parameters: Any) -> None:
    parameters.flat.values_list[-1].value = 30


FLAT_IN_2023 = {"flat": {"2023-01-01.2023-12-31": 60}}


@pytest.mark.parametrize(
    ("reform", "expected"),
    [
        (reform_that(add_a_dated_value), [11, 11, 51, 51, 51, 51]),
        (reform_that(assign_another_list), [None, 41, 51, 51, 51, 51]),
        (reform_that(set_the_first_value), [31, 31, 31, 31, 31, 31]),
        (
            (FLAT_IN_2023, reform_that(add_a_dated_value)),
            [11, 11, 51, 61, 51, 51],
        ),
        (
            (FLAT_IN_2023, reform_that(set_the_first_value)),
            [31, 31, 31, 61, 31, 31],
        ),
        (
            (reform_that(set_the_first_value), FLAT_IN_2023),
            [31, 31, 31, 61, 31, 31],
        ),
    ],
)
def test_direct_edit_of_what_the_step_wrote(system_class, reform, expected):
    """The step runs once on the edited values, not again on its own."""
    system = system_class(reform=reform)

    assert list(yearly_values(system, "flat").values()) == expected


def test_direct_edit_of_a_grown_parameter(system_class):
    """The law's value grows first, and then the step runs."""

    def set_the_first_amount(parameters: Any) -> None:
        parameters.amount.values_list[-1].value = 200

    system = system_class(
        reform=(
            {"amount": {"2022-01-01.2022-12-31": 5}},
            reform_that(set_the_first_amount),
        )
    )

    assert list(yearly_values(system, "amount").values()) == [
        201,
        401,
        6,
        1601,
        3201,
        3201,
    ]
    assert parameters_of(system).amount.reform_values == (
        ParameterChange("amount", "2022-01-01", "2022-12-31", value=5),
    )


def test_first_values_copied_before_the_step(system_class):
    """The copies to the first instant are converted with the other values, once."""

    class Backdated(system_class):
        first_parameter_instant = "2015-01-01"

    system = Backdated(reform={"flat": {"2022-01-01": 50}})
    apply_parameter_changes(system, {"price_index": {"2021-01-01.2021-12-31": 3}})

    assert list(yearly_values(system, "flat", 2018).values()) == [
        *[11] * 4,
        *[51] * 4,
    ]
    assert list(yearly_values(system, "amount", 2018).values()) == [
        *[101] * 3,
        301,
        401,
        801,
        1601,
        1601,
    ]


def test_step_that_runs_again_follows_the_copies(tmp_path: Path):
    """Copies made after it would be converted for a reform and not for the law."""
    too_early = ParameterStep(
        "too_early", add_one, after="grow", runs_again_after_changes=True
    )

    with pytest.raises(ValueError, match=r"'too_early' runs again .* 'backdate'"):
        with_steps(small_system_class(tmp_path), too_early)()


def test_later_step_that_would_be_lost_is_refused(tmp_path: Path):
    """A reform's values would go back to those from before the later step."""

    def double_the_flat_amount(system: TaxBenefitSystem) -> None:
        for dated_value in parameters_of(system).flat.values_list:
            dated_value.value *= 2

    later = ParameterStep("double", double_the_flat_amount, after="add_one")

    with pytest.raises(ValueError, match="'double' changes 'flat'"):
        with_steps(small_system_class(tmp_path), ADD_ONE, later)()


def test_later_step_can_change_what_the_repeated_one_left(tmp_path: Path):
    """Only a parameter the repeated step changed has values from before it."""

    def raise_the_index(system: TaxBenefitSystem) -> None:
        parameters_of(system).price_index.update(start="2024-01-01", value=20)

    later = ParameterStep("raise_index", raise_the_index, after="add_one")
    system = with_steps(small_system_class(tmp_path), ADD_ONE, later)()

    assert parameters_of(system).price_index("2024-01-01") == 20


def test_step_reads_the_values_from_before_it(tmp_path: Path):
    """The system's cache gives no value from before the reform or the last run."""
    seen: list[float] = []

    def read_through_the_system(
        system: TaxBenefitSystem, paths: list[str] | None
    ) -> None:
        at_2020: Any = system.get_parameters_at_instant(instant("2020-01-01"))
        seen.append(at_2020.flat)
        add_one(system, paths)

    def read_and_update(self: Any) -> None:
        parameters_of(self).flat.update(start="2022-01-01", value=50)
        assert self.get_parameters_at_instant(instant("2020-01-01")).flat == 11

    class ReadsFirst(Reform):
        apply = read_and_update

    step = ParameterStep(
        "reads",
        read_through_the_system,
        after="backdate",
        runs_again_after_changes=True,
    )
    system = with_steps(small_system_class(tmp_path), step)(reform=ReadsFirst)

    assert seen == [10, 10]
    assert parameters_of(system).flat("2020-01-01") == 11


def test_values_added_between_two_dates_are_read(tmp_path: Path):
    """A step can read the tree before core interpolates it."""
    ramp = """
metadata:
  interpolation:
    interval: year
values:
  2020-01-01: 0
  2024-01-01: 40
"""

    def read_the_tree(system: TaxBenefitSystem) -> None:
        early: Any = system.get_parameters_at_instant(instant("2022-01-01"))
        assert early.ramp == 0

    class WithEarlyRead(small_system_class(tmp_path, {"ramp": ramp})):
        parameter_steps = (ParameterStep("read", read_the_tree, after="load"),)
        skipped_parameter_steps = ("grow", "backdate", "add_abolition_switches")

    at_2022: Any = WithEarlyRead().get_parameters_at_instant(instant("2022-01-01"))

    assert at_2022.ramp == 20
