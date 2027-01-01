"""A country's tax year, and the build step that gives each parameter its value for it.

A system that declares ``tax_year`` gets, on 1 January of each year, the value
that stands for the tax year with that number: the one in force on the tax year's
reading day, or an average over its days for a parameter marked
``fiscal_year_blend``.
"""

from __future__ import annotations

import copy
import datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from policyengine_core.parameters import Parameter, ParameterAtInstant, ParameterNode
from policyengine_core.periods import DAY, Instant, Period
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation
from policyengine_core.taxbenefitsystems import ParameterStep, TaxYear, tax_year
from policyengine_core.taxbenefitsystems.parameter_build import (
    PARAMETER_BUILD_STEPS,
    apply_parameter_changes,
    parameter_steps_of,
)
from tests.fixtures.index_parameters import person_variable
from tests.fixtures.small_parameter_system import (
    ONE_PERSON,
    parameters_of,
    small_system_class,
)

if TYPE_CHECKING:
    from pathlib import Path

# A tax year that starts on 6 April and is read on 30 April, and the same one with
# the folder and the years that always get a value of their own.
APRIL_TAX_YEAR = TaxYear(starts=(4, 6), read_on=(4, 30))
WITH_YEARS = TaxYear(
    starts=(4, 6), read_on=(4, 30), folders=("gov",), years=(2015, 2041)
)

ALLOWANCE_FILE = """
description: An allowance that rises at the start of a tax year.
values:
  2020-04-06: 100
  2022-04-06: 120
  2024-04-06: 150
"""


def system_class_with(
    folder: Path, declared: TaxYear | None, more_files: dict[str, str] | None = None
) -> Any:
    """Return a small system class that declares ``declared`` as its tax year."""
    small_system: Any = small_system_class(
        folder, {"allowance": ALLOWANCE_FILE, **(more_files or {})}
    )

    class WithTaxYear(small_system):
        tax_year = declared

    return WithTaxYear


def on_1_january(parameter: Any, first: int = 2019, last: int = 2026) -> dict:
    """Return the parameter's value on 1 January of each year."""
    return {year: parameter(f"{year}-01-01") for year in range(first, last + 1)}


def convert(tree: ParameterNode, declared: TaxYear = WITH_YEARS) -> ParameterNode:
    """Convert a tree that no system holds, as the build step converts a system's."""
    holder = cast("Any", SimpleNamespace(tax_year=declared, parameters=tree))
    tax_year.convert_parameters(holder, None)
    return tree


def tree_with(
    values: dict,
    *,
    blend: bool = False,
    preserve: bool = False,
    also_read_on: str | None = None,
) -> ParameterNode:
    """Return a tree with one parameter in ``gov`` and the same one outside it."""
    metadata: dict[str, Any] = {
        "fiscal_year_blend": blend,
        "preserve_calendar_dates": preserve,
    }
    if also_read_on is not None:
        metadata["also_read_on"] = also_read_on
    parameter = {"description": "An invented amount.", "metadata": metadata}
    parameter["values"] = values
    return ParameterNode("", data={"gov": {"amount": parameter}, "market": parameter})


def records(parameter: Any) -> list[tuple]:
    return [
        (
            dated_value.name,
            dated_value.instant_str,
            copy.deepcopy(dated_value.value),
            copy.deepcopy(dated_value.metadata),
        )
        for dated_value in parameter.values_list
    ]


# ----- Declaring a tax year ----- #


def test_a_declared_tax_year_converts_every_parameter(tmp_path: Path):
    """Each year takes the value in force on its tax year's reading day."""
    calendar_system = system_class_with(tmp_path, None)()
    system = system_class_with(tmp_path, APRIL_TAX_YEAR)()

    parameters = [
        parameter
        for parameter in parameters_of(calendar_system).get_descendants()
        if isinstance(parameter, Parameter)
    ]
    assert {parameter.name for parameter in parameters} >= {
        "allowance",
        "amount",
        "flat",
        "price_index",
    }
    for parameter in parameters:
        converted = parameters_of(system).get_child(parameter.name)
        for year in range(2020, 2027):
            assert converted(f"{year}-01-01") == parameter(f"{year}-04-30")
    assert on_1_january(parameters_of(system).allowance) == {
        2019: None,
        2020: 100,
        2021: 100,
        2022: 120,
        2023: 120,
        2024: 150,
        2025: 150,
        2026: 150,
    }


def test_a_formula_reads_the_value_of_its_tax_year(tmp_path: Path):
    """In January a formula reads the tax year's value, which starts in April."""
    system = system_class_with(tmp_path, APRIL_TAX_YEAR)()
    system.add_variable(
        person_variable(
            "allowance_read",
            lambda person, period, parameters: parameters(period).allowance,
        )
    )
    simulation = Simulation(tax_benefit_system=system, situation=ONE_PERSON)

    assert simulation.calculate("allowance_read", "2022-01") == [120]
    assert simulation.calculate("allowance_read", "2021-12") == [100]


def test_no_tax_year_adds_no_step(tmp_path: Path):
    """A system that declares none builds with core's other steps, as before."""
    system = system_class_with(tmp_path, None)()

    names = [step.name for step in parameter_steps_of(system)]
    assert names == [
        step.name
        for step in PARAMETER_BUILD_STEPS
        if step.name != "convert_to_tax_year"
    ]
    assert "convert_to_tax_year" in [step.name for step in PARAMETER_BUILD_STEPS]
    assert [
        (dated_value.instant_str, dated_value.value)
        for dated_value in parameters_of(system).allowance.values_list
    ] == [("2024-04-06", 150), ("2022-04-06", 120), ("2020-04-06", 100)]


def test_a_declared_tax_year_adds_the_step_after_the_copies(tmp_path: Path):
    """The step follows ``backdate``, before the abolition switches are added."""
    system = system_class_with(tmp_path, APRIL_TAX_YEAR)()

    names = [step.name for step in parameter_steps_of(system)]
    assert names[names.index("backdate") + 1] == "convert_to_tax_year"
    assert names[-1] == "add_abolition_switches"
    step = next(
        step
        for step in parameter_steps_of(system)
        if step.name == "convert_to_tax_year"
    )
    assert step.runs_again_after_changes


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"starts": (2, 29), "read_on": (4, 30)}, "starts"),
        ({"starts": (13, 1), "read_on": (4, 30)}, "starts"),
        ({"starts": (4, 6), "read_on": (4, 31)}, "read_on"),
        (
            {"starts": (4, 6), "read_on": (4, 30), "named_after": "middle"},
            "named_after",
        ),
        ({"starts": (1, 1), "read_on": (4, 30), "named_after": "end"}, "named_after"),
        ({"starts": (4, 6), "read_on": (4, 30), "folders": "gov"}, "folders"),
        ({"starts": (4, 6), "read_on": (4, 30), "folders": ()}, "folders"),
        ({"starts": (4, 6), "read_on": (4, 30), "years": (2041, 2015)}, "years"),
        ({"starts": (4, 6), "read_on": (4, 30), "years": (2015, 10000)}, "years"),
        (
            {
                "starts": (7, 1),
                "read_on": (7, 1),
                "named_after": "end",
                "years": (1, 2041),
            },
            "years",
        ),
        ({"starts": (10, 1), "read_on": (1, 31), "years": (2015, 9999)}, "years"),
        ({"starts": (4, 6), "read_on": (4, 30), "years": (2015, 9999)}, "years"),
        ({"starts": (4, 6), "read_on": (4, 30), "years": [2015, 2041]}, "tuple"),
        ({"starts": [4, 6], "read_on": (4, 30)}, "tuple"),
    ],
)
def test_a_declaration_that_cant_be_read_is_refused(arguments: dict, message: str):
    with pytest.raises(ValueError, match=message):
        TaxYear(**arguments)


def test_a_tax_year_is_one_value():
    """Two declarations with the same fields are equal, and neither can change."""
    assert TaxYear(starts=(4, 6), read_on=(4, 30)) == APRIL_TAX_YEAR
    with pytest.raises(AttributeError):
        cast("Any", APRIL_TAX_YEAR).starts = (1, 1)


# ----- The days of a tax year ----- #


@pytest.mark.parametrize(
    ("declared", "year", "first_day", "days"),
    [
        (APRIL_TAX_YEAR, 2026, (2026, 4, 6), 365),
        (APRIL_TAX_YEAR, 2027, (2027, 4, 6), 366),
        (
            TaxYear(starts=(7, 1), read_on=(7, 1), named_after="end"),
            2026,
            (2025, 7, 1),
            365,
        ),
        (TaxYear(starts=(1, 1), read_on=(1, 1)), 2024, (2024, 1, 1), 366),
    ],
)
def test_period_gives_the_days_of_the_tax_year(
    declared: TaxYear, year: int, first_day: tuple, days: int
):
    assert declared.period(year) == Period((DAY, Instant(first_day), days))


def test_period_past_9999_is_refused():
    """``period`` needs the next tax year's first day, 6 April 10000."""
    with pytest.raises(ValueError, match="9999"):
        APRIL_TAX_YEAR.period(9999)


@pytest.mark.parametrize(
    ("declared", "year", "marks"),
    [
        (TaxYear(starts=(7, 1), read_on=(7, 1), named_after="end"), 1, {}),
        (APRIL_TAX_YEAR, 9999, {"blend": True}),
    ],
    ids=["reading_day_in_year_0", "blend_past_9999"],
)
def test_value_for_a_tax_year_outside_the_years_1_to_9999_is_refused(
    declared: TaxYear, year: int, marks: dict
):
    """A blend needs the tax year's last day."""
    amount = tree_with({"2010-01-01": 10}, **marks).gov.amount

    with pytest.raises(ValueError, match="9999"):
        declared.value_for(amount, year)


def test_a_tax_year_that_starts_on_1_january_reaches_9999():
    """Its tax year 9999 ends on 31 December 9999, the last day there is."""
    declared = TaxYear(starts=(1, 1), read_on=(1, 1), years=(2015, 9999))

    assert declared.period(9999) == Period((DAY, Instant((9999, 1, 1)), 365))


def test_a_blend_of_a_tax_year_from_1_january_reaches_9999():
    """Tax year 2020 has 183 days of 10 and 183 of 20, and 9999 only 20."""
    declared = TaxYear(starts=(1, 1), read_on=(1, 1), years=(2015, 9999))
    tree = tree_with({"2010-01-01": 10, "2020-07-02": 20}, blend=True)
    amount = convert(tree, declared).gov.amount

    assert amount("2020-01-01") == 15
    assert amount("9999-01-01") == 20


def test_a_folder_with_no_parameter_is_refused():
    """A folder that holds nothing, such as a misspelt one, would convert nothing."""
    misspelt = TaxYear(starts=(4, 6), read_on=(4, 30), folders=("gov", "gvo"))

    with pytest.raises(ValueError, match="'gvo'"):
        convert(tree_with({"2010-01-01": 10}), misspelt)


# ----- A reform's changes ----- #


def test_a_change_from_6_april_lands_in_its_tax_year(tmp_path: Path):
    """The reform changes the values from before the conversion."""
    system_class = system_class_with(tmp_path, APRIL_TAX_YEAR)
    system = system_class(reform={"allowance": {"2025-04-06.onward": 130}})

    assert on_1_january(parameters_of(system).allowance, 2024) == {
        2024: 150,
        2025: 130,
        2026: 130,
    }
    assert on_1_january(parameters_of(system_class()).allowance, 2024) == {
        2024: 150,
        2025: 150,
        2026: 150,
    }


def test_a_change_to_a_built_system_lands_in_its_tax_year(tmp_path: Path):
    """In a system that recalculates after reforms, as in one given the reform."""
    system_class = system_class_with(tmp_path, APRIL_TAX_YEAR)
    system_class.recalculates_after_reforms = True
    simulation = Simulation(tax_benefit_system=system_class(), situation=ONE_PERSON)

    simulation.apply_reform(
        Reform.from_dict({"allowance": {"2025-04-06.2026-04-05": 130}})
    )

    allowance = parameters_of(simulation.tax_benefit_system).allowance
    assert on_1_january(allowance, 2024) == {2024: 150, 2025: 130, 2026: 150}


def test_a_change_to_a_built_system_that_doesnt_recalculate_keeps_its_dates(
    tmp_path: Path,
):
    """Without ``recalculates_after_reforms``, the value from 6 April 2025 is 2026's."""
    system_class = system_class_with(tmp_path, APRIL_TAX_YEAR)
    simulation = Simulation(tax_benefit_system=system_class(), situation=ONE_PERSON)

    simulation.apply_reform(Reform.from_dict({"allowance": {"2025-04-06.onward": 130}}))

    allowance = parameters_of(simulation.tax_benefit_system).allowance
    assert on_1_january(allowance, 2024) == {2024: 150, 2025: 150, 2026: 130}


@pytest.mark.parametrize(
    ("reform", "converted_again"),
    [
        ({"allowance": {"2025-04-06.onward": 130}}, ["allowance"]),
        ({"price_index": {"2021-01-01": 3}}, ["amount", "price_index"]),
    ],
)
def test_a_reform_converts_only_what_changed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reform: dict,
    converted_again: list[str],
):
    """Growth moves the amount with its index, so both are converted again."""
    system = system_class_with(tmp_path, APRIL_TAX_YEAR)()
    converted: list[str] = []
    convert_one = tax_year._converted_values

    def recording(
        declared: TaxYear, path: str, parameter: Parameter, values: list
    ) -> Any:
        converted.append(path)
        return convert_one(declared, path, parameter, values)

    monkeypatch.setattr(tax_year, "_converted_values", recording)
    apply_parameter_changes(system, reform)

    assert sorted(converted) == converted_again


SOURCE_FILES = {
    "source": """
description: An amount that another is worked out from.
values:
  2020-04-06: 100
  2022-04-06: 120
""",
    "derived": """
description: Twice the source, which a step of the country's writes.
values:
  2020-04-06: 0
""",
}


def write_twice_the_source(system: Any, changed_paths: list[str] | None) -> None:
    """Work ``derived`` out from ``source``, as a step of the country's."""
    if changed_paths is not None and "source" not in changed_paths:
        return
    parameters = parameters_of(system)
    parameters.derived.values_list = [
        ParameterAtInstant(
            "derived", dated_value.instant_str, {"value": 2 * dated_value.value}
        )
        for dated_value in parameters.source.values_list
    ]


@pytest.mark.parametrize("given", ["at_the_build", "to_the_built_system"])
def test_what_a_countrys_step_rewrites_after_a_reform_is_converted(
    tmp_path: Path, given: str
):
    """The step runs before the conversion, which then gets what it wrote."""

    class WithStep(system_class_with(tmp_path, APRIL_TAX_YEAR, SOURCE_FILES)):
        recalculates_after_reforms = True
        parameter_steps = (
            ParameterStep(
                "twice_the_source",
                write_twice_the_source,
                after="backdate",
                runs_again_after_changes=True,
            ),
        )

    reform = {"source": {"2023-04-06.onward": 200}}
    if given == "at_the_build":
        system = WithStep(reform=reform)
    else:
        simulation = Simulation(tax_benefit_system=WithStep(), situation=ONE_PERSON)
        simulation.apply_reform(Reform.from_dict(reform))
        system = simulation.tax_benefit_system

    assert on_1_january(parameters_of(WithStep()).derived, 2021, 2024) == {
        2021: 200,
        2022: 240,
        2023: 240,
        2024: 240,
    }
    assert on_1_january(parameters_of(system).derived, 2021, 2024) == {
        2021: 200,
        2022: 240,
        2023: 400,
        2024: 400,
    }


def test_value_for_reads_the_values_from_before_the_conversion(tmp_path: Path):
    system = system_class_with(tmp_path, APRIL_TAX_YEAR)(
        reform={"allowance": {"2025-04-06.onward": 130}}
    )
    allowance = parameters_of(system).allowance

    assert [
        APRIL_TAX_YEAR.value_for(allowance, year) for year in range(2023, 2027)
    ] == [
        120,
        150,
        130,
        130,
    ]
    assert allowance.values_before_steps[0].instant_str == "2025-04-06"


def test_a_reform_system_is_converted(tmp_path: Path):
    """``Reform(system)`` takes the tax year from the system it is made from.

    It works out what follows from its changes only in a system that recalculates
    after reforms.
    """
    system_class = system_class_with(tmp_path, APRIL_TAX_YEAR)
    system_class.recalculates_after_reforms = True
    system = system_class()
    reform: Any = Reform.from_dict({"allowance": {"2025-04-06.onward": 130}})
    reformed = reform(system)

    assert reformed.tax_year == APRIL_TAX_YEAR
    assert parameters_of(reformed).allowance("2025-01-01") == 130


# ----- The marks in a parameter's metadata ----- #


def test_a_blended_parameter_takes_the_average_over_its_days():
    """A rate that changes on 30 October counts 207 days before it and 158 after."""
    tree = convert(tree_with({"2010-01-01": 0.10, "2024-10-30": 0.18}, blend=True))

    rate = tree.gov.amount
    assert rate("2023-01-01") == pytest.approx(0.10)
    assert rate("2024-01-01") == pytest.approx((0.10 * 207 + 0.18 * 158) / 365)
    assert rate("2024-12-31") == rate("2024-01-01")
    assert rate("2025-01-01") == pytest.approx(0.18)


@pytest.mark.parametrize(
    ("year", "after", "total"), [(2041, 187, 365), (2043, 188, 366)]
)
def test_a_blend_counts_the_days_of_each_tax_year(year: int, after: int, total: int):
    tree = convert(
        tree_with(
            {"2010-01-01": 50, f"{year}-04-06": 200, f"{year}-10-01": 300}, blend=True
        )
    )

    expected = (178 * 200 + after * 300) / total
    for month_day in ("12-31", "01-01", "04-06", "10-01"):
        assert tree.gov.amount(f"{year}-{month_day}") == pytest.approx(expected)
    assert tree.gov.amount(f"{year + 1}-01-01") == 300


@pytest.mark.parametrize(
    "value",
    [0, False, None, ["employment_income"]],
    ids=["zero", "false", "null", "list"],
)
def test_a_blend_of_a_value_that_isnt_a_number_reads_the_reading_day(value: object):
    tree = convert(tree_with({"2010-01-01": 11, "2041-04-06": value}, blend=True))

    # Zero is a number, so it is averaged, as a float. False isn't.
    expected = 0.0 if type(value) is int else value
    for day in ("2041-01-01", "2041-12-31", "2042-01-01"):
        actual = tree.gov.amount(day)
        assert actual == expected
        assert type(actual) is type(expected)


def test_a_value_in_year_zero_is_kept_and_changes_nothing():
    tree = tree_with(
        {"0000-01-01": 7, "2041-04-06": 200, "2041-10-01": 300}, blend=True
    )
    first = tree.gov.amount.values_list[-1]

    convert(tree)

    assert tree.gov.amount.values_list[-1] is first
    assert tree.gov.amount("2040-01-01") == 7
    assert tree.gov.amount("2041-01-01") == pytest.approx((178 * 200 + 187 * 300) / 365)
    assert tree.gov.amount("2042-01-01") == 300


def test_preserved_dates_and_other_folders_keep_their_values():
    tree = tree_with(
        {"2010-01-01": 50, "2041-01-01": 100, "2041-04-06": 200, "2041-10-01": 300},
        preserve=True,
    )
    preserved, elsewhere = tree.gov.amount.values_list, tree.market.values_list

    convert(tree)

    assert tree.gov.amount.values_list is preserved
    assert tree.market.values_list is elsewhere
    for day, expected in (
        ("2041-01-01", 100),
        ("2041-04-06", 200),
        ("2041-10-01", 300),
    ):
        assert tree.gov.amount(day) == expected
        assert tree.market(day) == expected


def test_a_folder_is_matched_by_its_whole_name():
    """``gov`` doesn't reach ``government``, and reaches the brackets of its scales."""
    amount = {"description": "An invented amount.", "values": {"2020-04-06": 10}}
    scale = {
        "description": "An invented scale.",
        "brackets": [{"threshold": {"values": {"2020-04-06": 0}}, "amount": amount}],
    }
    tree = convert(
        ParameterNode(
            "", data={"gov": {"scale": scale}, "government": {"amount": amount}}
        )
    )

    assert tree.gov.scale.brackets[0].amount.values_list[0].instant_str == "2041-01-01"
    assert [
        dated_value.instant_str for dated_value in tree.government.amount.values_list
    ] == ["2020-04-06"]


def test_every_day_of_a_year_reads_the_value_of_its_tax_year():
    tree = convert(
        tree_with(
            {"2010-01-01": 50, "2041-01-01": 100, "2041-04-06": 200, "2041-10-01": 300}
        )
    )

    days = ("01-01", "04-05", "04-06", "04-30", "10-01", "12-31")
    for year, expected in ((2041, 200), (2042, 300)):
        for month_day in (*days, *reversed(days)):
            day = f"{year}-{month_day}"
            assert tree.gov.amount(day) == expected
            assert tree.get_child("gov.amount")(day) == expected
            assert tree(day).gov.amount == expected


def test_the_reading_day_decides_between_changes_near_it():
    tree = convert(
        tree_with(
            {
                "2010-01-01": 50,
                "2041-04-05": 120,
                "2041-04-06": 200,
                "2041-04-30": 220,
                "2041-05-01": 230,
                "2041-10-01": 300,
            }
        )
    )

    assert tree.gov.amount("2041-01-01") == 220
    assert tree.gov.amount("2041-12-31") == 220
    assert tree.gov.amount("2042-01-01") == 300


def test_a_mark_on_a_folder_is_not_one_of_the_three():
    tree = tree_with({"2010-01-01": 50, "2041-04-06": 200, "2041-10-01": 300})
    tree.gov.metadata["calendar_year_series"] = True

    convert(tree)

    assert tree.gov.amount("2041-01-01") == 200
    assert tree.gov.amount("2041-10-01") == 200
    assert tree.gov.metadata["calendar_year_series"] is True


# ----- A second reading day ----- #


def october_parameter(values: dict) -> Any:
    return convert(tree_with(values, also_read_on="10-06")).gov.amount


def test_a_second_reading_day_holds_to_the_end_of_the_year():
    amount = october_parameter(
        {"2010-01-01": 12, "2050-07-01": 15, "2051-01-01": 12, "9998-07-01": 20}
    )

    for day, value in {
        "2049-12-31": 12,
        "2050-01-01": 12,
        "2050-10-05": 12,
        "2050-10-06": 15,
        "2050-12-31": 15,
        "2051-01-01": 12,
        "9998-10-05": 12,
        "9998-10-06": 20,
        "9999-01-01": 20,
    }.items():
        assert amount(day) == value, day


def test_a_second_reading_day_past_9999_is_refused():
    with pytest.raises(ValueError, match="9999"):
        october_parameter({"2010-01-01": 12, "9999-07-01": 15})


@pytest.mark.parametrize("day", ["01-01", "13-01", "02-29", "October"])
def test_a_second_reading_day_that_cant_be_read_is_refused(day: str):
    with pytest.raises(ValueError, match="also_read_on"):
        convert(tree_with({"2010-01-01": 12}, also_read_on=day))


def test_a_second_reading_day_after_the_next_reading_day_holds_in_its_year_only():
    """Tax year 2031 runs from 1 July 2030, so it has the value from before August."""
    declared = TaxYear(
        starts=(7, 1), read_on=(7, 1), named_after="end", folders=("gov",)
    )
    tree = tree_with({"2010-01-01": 10, "2030-08-01": 20}, also_read_on="10-06")
    amount = convert(tree, declared).gov.amount

    for day, value in {
        "2030-01-01": 10,
        "2030-10-05": 10,
        "2030-10-06": 20,
        "2030-12-31": 20,
        "2031-01-01": 10,
        "2031-10-06": 20,
        "2032-01-01": 20,
    }.items():
        assert amount(day) == value, day


def test_a_blends_second_reading_day_holds_in_its_year_only():
    """The second reading day's value doesn't reach the next year's average.

    Without ``years``, no other value is written after 2030.
    """
    tree = tree_with(
        {"2010-01-01": 50, "2030-03-01": 100}, blend=True, also_read_on="02-01"
    )
    amount = convert(tree, TaxYear(starts=(4, 6), read_on=(4, 30))).gov.amount

    assert amount("2030-02-01") == 50
    for year in range(2031, 2036):
        assert amount(f"{year}-01-01") == 100, year
        assert amount(f"{year}-02-01") == 100, year


def test_a_value_before_the_years_can_affect_a_tax_year_after_them():
    """Named after its end, tax year 2016 is read on 1 July 2015, after the change."""
    declared = TaxYear(
        starts=(7, 1), read_on=(7, 1), named_after="end", years=(2015, 2015)
    )
    amount = convert(tree_with({"2010-01-01": 10, "2014-09-01": 20}), declared)

    assert on_1_january(amount.gov.amount, 2015, 2017) == {
        2015: 10,
        2016: 20,
        2017: 20,
    }


def test_a_small_change_read_on_a_second_day_holds_in_its_year_only():
    """Tax year 2031 is read on 1 July 2030, before the change of 1 August 2030."""
    declared = TaxYear(starts=(7, 1), read_on=(7, 1), named_after="end")
    tree = tree_with(
        {"2010-01-01": 1_000_000_000, "2030-08-01": 1_000_000_000.5},
        also_read_on="10-06",
    )
    amount = convert(tree, declared).gov.amount

    assert amount("2030-10-06") == 1_000_000_000.5
    assert amount("2031-01-01") == 1_000_000_000
    assert amount("2032-01-01") == 1_000_000_000.5


@pytest.mark.parametrize("years", [None, (2015, 2041)], ids=["no_years", "years"])
def test_a_blends_rounding_doesnt_add_years_read_on_a_second_day(years: Any):
    """An average of 0.19 over 365 days is 0.18999999999999997."""
    declared = TaxYear(starts=(4, 6), read_on=(4, 30), years=years)
    tree = tree_with({"2010-01-01": 0.19}, blend=True, also_read_on="10-06")
    amount = convert(tree, declared).gov.amount

    assert len(amount.values_list) < 100
    for day in ("2030-01-01", "2030-10-06", "2050-01-01", "9000-01-01"):
        assert amount(day) == pytest.approx(0.19), day


def test_a_value_that_isnt_equal_to_itself_adds_no_years():
    """A value that is NaN on both reading days is the same value."""
    tree = tree_with(
        {"2010-01-01": float("nan"), "2030-01-01": 5}, also_read_on="10-06"
    )
    amount = convert(tree, TaxYear(starts=(4, 6), read_on=(4, 30))).gov.amount

    assert len(amount.values_list) < 10
    assert amount("2031-01-01") == 5


SECOND_READING_DAYS = {
    "named_after_the_end": (
        TaxYear(starts=(7, 1), read_on=(7, 1), named_after="end", years=(2015, 2041)),
        "10-06",
        False,
    ),
    "read_in_the_next_calendar_year": (
        TaxYear(starts=(10, 1), read_on=(1, 31), years=(2015, 2041)),
        "11-15",
        False,
    ),
    "blend_read_before_the_start": (WITH_YEARS, "02-01", True),
    "blend_named_after_the_end": (
        TaxYear(starts=(4, 6), read_on=(4, 30), named_after="end", years=(2015, 2041)),
        "10-06",
        True,
    ),
}


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("configuration", sorted(SECOND_READING_DAYS))
def test_drawn_histories_of_other_tax_years_are_read_on_both_days(
    configuration: str, seed: int
):
    """Each year has its tax year's value, and from the second day that day's value.

    The values expected are worked out day by day from the stated values, which
    have a fraction.
    """
    declared, second_day, blend = SECOND_READING_DAYS[configuration]
    draw = np.random.default_rng(seed)
    values: dict[str, float] = {"2010-01-01": 0.19}
    for number in range(1, int(draw.integers(2, 13))):
        day = datetime.date(int(draw.integers(2015, 2101)), 1, 1) + datetime.timedelta(
            int(draw.integers(365))
        )
        values[day.isoformat()] = number + 0.19

    def stated(day: datetime.date) -> float:
        return values[max(start for start in values if start <= day.isoformat())]

    def first_day(year: int) -> datetime.date:
        start_year = year if declared.named_after == "start" else year - 1
        return datetime.date(start_year, *declared.starts)

    def tax_year_value(year: int) -> float:
        start, end = first_day(year), first_day(year + 1)
        if blend:
            days = (end - start).days
            return (
                sum(
                    stated(start + datetime.timedelta(number)) for number in range(days)
                )
                / days
            )
        reading_day = datetime.date(start.year, *declared.read_on)
        if reading_day < start:
            reading_day = datetime.date(start.year + 1, *declared.read_on)
        return stated(reading_day)

    tree = tree_with(values, blend=blend, also_read_on=second_day)
    amount = convert(tree, declared).gov.amount
    for year in range(2016, 2103):
        second = datetime.date(year, *(int(part) for part in second_day.split("-")))
        expected = tax_year_value(year)
        for day in (datetime.date(year, 1, 1), second - datetime.timedelta(1)):
            assert amount(day.isoformat()) == pytest.approx(expected), (values, day)
        for day in (second, datetime.date(year, 12, 31)):
            assert amount(day.isoformat()) == stated(second), (values, day)


@pytest.mark.parametrize("seed", range(20))
def test_drawn_histories_are_read_on_both_reading_days(seed: int):
    """Up to 12 changes, on days next to a reading day or drawn, from 2015 to 2110."""
    draw = np.random.default_rng(seed)
    values: dict[str, int] = {"2010-01-01": 0}
    for number in range(1, int(draw.integers(2, 13))):
        year = int(draw.integers(2015, 2111))
        near = ["01-01", "04-06", "04-30", "05-01", "10-05", "10-06", "10-07"]
        month_day = str(draw.choice([*near, "12-31", "07-01"]))
        if draw.random() < 0.4:
            drawn_day = datetime.date(year, 1, 1) + datetime.timedelta(
                int(draw.integers(365))
            )
            month_day = drawn_day.isoformat()[5:]
        values[f"{year}-{month_day}"] = number

    def stated(day: str) -> int:
        return values[max(start for start in values if start <= day)]

    amount = october_parameter(values)
    for year in range(2015, 2115):
        april, october = stated(f"{year}-04-30"), stated(f"{year}-10-06")
        for month_day in ("01-01", "02-01", "04-30", "10-05"):
            assert amount(f"{year}-{month_day}") == april, (values, year, month_day)
        for month_day in ("10-06", "11-15", "12-31"):
            assert amount(f"{year}-{month_day}") == october, (values, year, month_day)


# ----- The years that are written ----- #


def one_value_a_year(values: list, *, blend: bool) -> list:
    """Return what the conversion writes for 2015 to 2040, worked out day by day."""
    entries = [(dated_value.instant_str, dated_value.value) for dated_value in values]

    def stated(day: datetime.date) -> object:
        eligible = [(key, value) for key, value in entries if key <= str(day)]
        return max(eligible, key=lambda item: item[0])[1] if eligible else None

    written = {}
    for year in range(2015, 2041):
        if blend:
            day = first = datetime.date(year, 4, 6)
            end = datetime.date(year + 1, 4, 6)
            total = 0.0
            while day < end:
                total += cast("float", stated(day))
                day += datetime.timedelta(days=1)
            written[year] = total / (end - first).days
        else:
            written[year] = stated(datetime.date(year, 4, 30))
    return [
        (f"{year}-01-01", value)
        for year, value in sorted(written.items(), reverse=True)
    ]


@pytest.mark.parametrize("marks", [{}, {"blend": True}], ids=["reading_day", "blend"])
def test_each_listed_year_gets_a_value_of_its_own(marks: dict):
    tree = tree_with(
        {
            "2010-01-01": {"value": 50, "metadata": {"note": "kept as it is"}},
            "2022-04-06": 75,
            "2024-10-30": 100,
            "2041-04-06": 200,
        },
        **marks,
    )
    amount = tree.gov.amount
    first = amount.values_list[-1]
    metadata = copy.deepcopy(amount.metadata)
    expected = one_value_a_year(amount.values_list, blend=bool(marks))

    convert(tree)

    written = [
        (dated_value.instant_str, dated_value.value)
        for dated_value in amount.values_list
        if "2015-01-01" <= dated_value.instant_str < "2041-01-01"
    ]
    assert len(written) == 26
    assert [date for date, _ in written] == [date for date, _ in expected]
    assert [value for _, value in written] == pytest.approx(
        [value for _, value in expected]
    )
    assert amount.metadata == metadata
    assert amount.values_list[-1] is first


def test_without_years_only_the_years_of_changes_are_written():
    tree = convert(
        tree_with({"2010-01-01": 50, "2022-04-06": 75, "2024-10-30": 100}),
        APRIL_TAX_YEAR,
    )

    assert [
        (dated_value.instant_str, dated_value.value)
        for dated_value in tree.gov.amount.values_list
    ] == [("2025-01-01", 100), ("2022-01-01", 75), ("2010-01-01", 50)]


def test_the_last_tax_year_that_fits_before_10000_is_converted():
    tree = convert(tree_with({"2010-01-01": 100, "9999-04-30": 200}))

    assert tree.gov.amount("9999-01-01") == 200
    assert tree.gov.amount("9999-12-31") == 200
    assert all(
        not dated_value.instant_str.startswith("10000")
        for dated_value in tree.gov.amount.values_list
    )


@pytest.mark.parametrize(
    ("marks", "date"),
    [({}, "9999-05-01"), ({"fiscal_year_blend": True}, "9999-04-06")],
    ids=["reading_day_in_10000", "tax_year_ends_in_10000"],
)
def test_a_year_past_9999_is_refused_before_anything_is_written(marks: dict, date: str):
    tree = tree_with({"2010-01-01": 50, "2041-04-06": 200})
    tree.gov.add_child(
        "last",
        ParameterNode(
            "last",
            data={
                "amount": {
                    "metadata": marks,
                    "values": {"2010-01-01": 50, date: 200},
                }
            },
        ),
    )
    good, refused = tree.gov.amount, tree.gov.last.amount
    cached = tree("2020-01-01")
    lists = [parameter.values_list for parameter in (good, refused)]
    before = [records(parameter) for parameter in (good, refused)]

    with pytest.raises(ValueError, match=r"gov\.last\.amount"):
        convert(tree)

    assert all(
        parameter.values_list is kept
        for parameter, kept in zip((good, refused), lists, strict=True)
    )
    assert [records(parameter) for parameter in (good, refused)] == before
    assert tree("2020-01-01") is cached


def test_the_last_tax_year_blend_has_its_own_days():
    tree = tree_with(
        {"2010-01-01": 100, "9998-04-06": 200, "9998-10-01": 300}, blend=True
    )

    assert WITH_YEARS.value_for(tree.gov.amount, 9998) == pytest.approx(
        (178 * 200 + 187 * 300) / 365
    )


def test_a_conversion_reaches_no_copy_and_no_earlier_reading():
    tree = tree_with({"2010-01-01": 50, "2041-01-01": 100, "2041-04-06": 200})
    copied = tree.clone()
    earlier = tree.gov.amount.values_list
    cached = tree("2041-01-01")
    assert cached.gov.amount == 100

    convert(tree)

    assert tree.gov.amount.values_list is not earlier
    assert tree("2041-01-01") is not cached
    assert tree("2041-01-01").gov.amount == 200
    assert copied.gov.amount("2041-01-01") == 100
    copied.gov.amount.update(start="2041-01-01", value=999)
    assert tree.gov.amount("2041-01-01") == 200


# ----- A tax year named after the year it ends in ----- #


def test_a_tax_year_named_after_its_end_reads_the_year_it_ends_in():
    """Tax year 2026 runs from 1 July 2025 to 30 June 2026, and is read on 1 July."""
    ends_in_june = TaxYear(starts=(7, 1), read_on=(7, 1), named_after="end")
    values = {"2020-01-01": 10, "2025-07-01": 20, "2026-07-01": 30}
    tree = convert(tree_with(values), ends_in_june)

    assert on_1_january(tree.gov.amount, 2024, 2027) == {
        2024: 10,
        2025: 10,
        2026: 20,
        2027: 30,
    }
    assert ends_in_june.value_for(tree_with(values).gov.amount, 2026) == 20
    assert ends_in_june.period(2026) == Period((DAY, Instant((2025, 7, 1)), 365))


def test_a_blend_named_after_its_end_averages_the_days_it_ends_with():
    ends_in_june = TaxYear(starts=(7, 1), read_on=(7, 1), named_after="end")
    tree = convert(
        tree_with({"2020-01-01": 10, "2026-01-01": 20}, blend=True), ends_in_june
    )

    # 1 July 2025 to 31 December 2025 is 184 days, and to 30 June 2026 181 more.
    assert tree.gov.amount("2026-01-01") == pytest.approx((184 * 10 + 181 * 20) / 365)
    assert tree.gov.amount("2027-01-01") == pytest.approx(20)
