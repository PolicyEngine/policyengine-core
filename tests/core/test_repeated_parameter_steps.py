"""A country's step that runs again, when something else writes to its parameters.

Such a step works on the values from before it ran, so a reform's edit of what
the step wrote has to reach those values, and no step may change them after it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from policyengine_core.parameters import (
    ParameterAtInstant,
    ParameterChange,
    uprate_parameters,
)
from policyengine_core.periods import instant
from policyengine_core.reforms import Reform
from policyengine_core.taxbenefitsystems import (
    ParameterStep,
    TaxBenefitSystem,
    TaxYear,
)
from policyengine_core.taxbenefitsystems.parameter_build import (
    apply_parameter_changes,
    parameter_steps_of,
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
APRIL_FILE = """
description: An amount that rises on 6 April.
values:
  2020-01-01: 3
  2021-04-06: 5
"""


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


def test_growing_a_built_system_keeps_what_the_step_wrote(system_class):
    """Growth run by hand treats a reformed parameter as it does the others."""
    reform = {"amount": {"2022-01-01.2022-12-31": 7}}
    system = system_class(reform=reform)
    before = yearly_values(system, "amount")

    uprate_parameters(parameters_of(system))

    assert before[2022] == 8
    assert yearly_values(system, "amount") == before


# ----- A step that changes the dates as well ----- #

FISCAL_FILE = """
values:
  2020-04-06: 10
  2022-04-06: 20
  2024-04-06: 30
"""
GROWN_FISCAL_FILE = """
metadata:
  uprating: price_index
values:
  2020-04-06: 10
"""


def read_the_fiscal_year(system: TaxBenefitSystem, paths: list[str] | None) -> None:
    """Give each calendar year the value of its 30 April, and drop other dates."""
    for path in ["fiscal", "grown"] if paths is None else paths:
        if path not in ("fiscal", "grown"):
            continue
        parameter = parameters_of(system).get_child(path)
        by_year = {year: parameter(f"{year}-04-30") for year in range(2020, 2026)}
        for year, value in by_year.items():
            parameter.update(start=f"{year}-01-01", value=value)


@pytest.fixture
def fiscal_system_class(tmp_path: Path) -> Any:
    files = {"fiscal": FISCAL_FILE, "grown": GROWN_FISCAL_FILE}
    step = ParameterStep(
        "fiscal_year",
        read_the_fiscal_year,
        after="backdate",
        runs_again_after_changes=True,
    )
    return with_steps(small_system_class(tmp_path, files), step)


def without_the_values_from_2024(parameter: Any) -> None:
    parameter.values_list = [
        value for value in parameter.values_list if value.instant_str < "2024"
    ]


def without_the_value_of(year: int) -> Callable[[Any], None]:
    def remove(parameter: Any) -> None:
        parameter.values_list = [
            value
            for value in parameter.values_list
            if not value.instant_str.startswith(str(year))
        ]

    return remove


def last_value_in_2023(parameter: Any) -> None:
    parameter.update(start="2023-01-01", value=77, remove_after=True)


def doubled_in_new_objects(parameter: Any) -> None:
    parameter.values_list = [
        ParameterAtInstant(
            parameter.name, value.instant_str, {"value": value.value * 2}
        )
        for value in parameter.values_list
    ]


def new_object_for_2022(parameter: Any) -> None:
    parameter.values_list = [
        ParameterAtInstant(parameter.name, "2022-01-01", {"value": 50})
        if value.instant_str == "2022-01-01"
        else value
        for value in parameter.values_list
    ]


def value_from_february_2022(parameter: Any) -> None:
    february = ParameterAtInstant(parameter.name, "2022-02-01", {"value": 50})
    parameter.values_list = sorted(
        [february, *parameter.values_list],
        key=lambda value: value.instant_str,
        reverse=True,
    )


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (without_the_values_from_2024, [10, 10, 20, 20, 20, 20]),
        (without_the_value_of(2020), [None, 10, 20, 20, 30, 30]),
        (without_the_value_of(2022), [10, 10, 10, 20, 30, 30]),
        (last_value_in_2023, [10, 10, 20, 77, 77, 77]),
        (doubled_in_new_objects, [20, 20, 40, 40, 60, 60]),
        (new_object_for_2022, [10, 10, 50, 20, 30, 30]),
        (value_from_february_2022, [10, 10, 50, 20, 30, 30]),
    ],
)
def test_edited_list_reads_the_same_after_the_step(
    fiscal_system_class, change, expected
):
    """The step runs again on values that stand for the edited list."""
    system = fiscal_system_class(
        reform=reform_that(lambda parameters: change(parameters.fiscal))
    )

    assert list(yearly_values(system, "fiscal").values()) == expected


def test_list_without_the_last_grown_values_holds(fiscal_system_class):
    """The last value in a list that a reform assigns applies in the later years."""

    def shorten_the_list(parameters: Any) -> None:
        without_the_values_from_2024(parameters.grown)

    system = fiscal_system_class(reform=reform_that(shorten_the_list))

    law_values = yearly_values(fiscal_system_class(), "grown")
    assert law_values[2024] == 160
    assert yearly_values(system, "grown") == {**law_values, 2024: 80, 2025: 80}


# ----- Where a repeated step stands among the others ----- #


def test_step_that_runs_again_follows_the_copies(tmp_path: Path):
    """Copies made after it would be converted for a reform and not for the law."""
    too_early = ParameterStep(
        "too_early", add_one, after="grow", runs_again_after_changes=True
    )

    with pytest.raises(ValueError, match=r"'too_early' runs again .* 'backdate'"):
        with_steps(small_system_class(tmp_path), too_early)()


def add_a_value_on_1_may(system: TaxBenefitSystem, paths: list[str] | None) -> None:
    """Give ``april`` another value from 1 May 2021, after its reading day."""
    if paths is None or "april" in paths:
        april = parameters_of(system).april
        april.values_list = [
            ParameterAtInstant("april", "2021-05-01", {"value": 7}),
            *april.values_list,
        ]


def test_a_countrys_step_after_the_copies_runs_before_the_tax_year(tmp_path: Path):
    """Core's conversion to the tax year gets the values that the step wrote."""
    on_1_may = ParameterStep(
        "on_1_may",
        add_a_value_on_1_may,
        after="backdate",
        runs_again_after_changes=True,
    )
    after_the_conversion = ParameterStep(
        "after_the_conversion",
        add_one,
        after="convert_to_tax_year",
        runs_again_after_changes=True,
    )

    class WithTaxYear(small_system_class(tmp_path, {"april": APRIL_FILE})):
        tax_year = TaxYear(starts=(4, 6), read_on=(4, 30))
        parameter_steps = (ADD_ONE, on_1_may, after_the_conversion)

    system = WithTaxYear()
    names = [step.name for step in parameter_steps_of(system)]

    assert names[names.index("backdate") :] == [
        "backdate",
        "add_one",
        "on_1_may",
        "convert_to_tax_year",
        "after_the_conversion",
        "add_abolition_switches",
    ]
    # Added once before the conversion, which reads 30 April, and once after.
    assert parameters_of(system).flat("2021-01-01") == 12
    # Converted, 1 May's value is tax year 2022's. Unconverted, it would be read
    # from 1 May 2021.
    april = parameters_of(system).april
    assert [april(day) for day in ("2021-01-01", "2021-06-01", "2022-01-01")] == [
        5,
        5,
        7,
    ]


def test_a_step_cant_follow_a_tax_year_that_isnt_declared(tmp_path: Path):
    after_the_conversion = ParameterStep(
        "after_the_conversion", add_one, after="convert_to_tax_year"
    )

    with pytest.raises(
        ValueError,
        match="'after_the_conversion' follows 'convert_to_tax_year', which is a step "
        "only of a system that declares tax_year",
    ):
        with_steps(small_system_class(tmp_path), after_the_conversion)()


CHAINED_FILES = {
    "source": """
description: The amount that the first step works from.
values:
  2020-01-01: 10
""",
    "derived": """
description: Twice the source.
values:
  2020-01-01: 0
""",
    "more": """
description: One more than the derived amount.
values:
  2020-01-01: 0
""",
}


def write_from(source: str, target: str, change: Callable[[Any], Any]) -> Any:
    """Return a step that writes ``target`` from ``source`` when ``source`` changed."""

    def step(system: TaxBenefitSystem, paths: list[str] | None) -> None:
        if paths is not None and source not in paths:
            return
        parameters = parameters_of(system)
        parameters.get_child(target).values_list = [
            ParameterAtInstant(
                target, dated_value.instant_str, {"value": change(dated_value.value)}
            )
            for dated_value in parameters.get_child(source).values_list
        ]

    return step


def test_a_later_step_gets_the_paths_that_an_earlier_one_changed(tmp_path: Path):
    """After a reform, the second step works from what the first wrote again."""
    doubled = ParameterStep(
        "double",
        write_from("source", "derived", lambda value: 2 * value),
        after="backdate",
        runs_again_after_changes=True,
    )
    one_more = ParameterStep(
        "one_more",
        write_from("derived", "more", lambda value: value + 1),
        after="double",
        runs_again_after_changes=True,
    )
    system_class = with_steps(
        small_system_class(tmp_path, CHAINED_FILES), doubled, one_more
    )

    system = system_class(reform={"source": {"2023-01-01.onward": 30}})

    assert yearly_values(system_class(), "more", 2022) == {
        2022: 21,
        2023: 21,
        2024: 21,
        2025: 21,
    }
    assert yearly_values(system, "more", 2022) == {
        2022: 21,
        2023: 61,
        2024: 61,
        2025: 61,
    }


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
