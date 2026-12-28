"""Reforms that change parameters without ``Parameter.update``, or only their growth.

A reform given to a system's constructor applies to parameters that have grown,
been interpolated and been copied to earlier dates already.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from policyengine_core.parameters import (
    Parameter,
    ParameterAtInstant,
    ParameterChange,
    ValueSource,
)
from policyengine_core.periods import instant
from policyengine_core.reforms import Reform
from tests.fixtures.small_parameter_system import (
    INTERPOLATED_FILE,
    parameters_of,
    small_system_class,
    yearly_values,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def reform_that(change: Callable[[Any], None]) -> Any:
    """Return a reform that calls ``change`` with the system's parameters."""

    class ChangesParameters(Reform):
        def apply(self) -> None:
            change(parameters_of(self))

    return ChangesParameters


# ----- Values set in place ----- #


def set_values_from_2022(parameters: Any) -> None:
    for dated_value in parameters.amount.values_list:
        if dated_value.instant_str >= "2022-01-01":
            dated_value.value = 5


def set_value_of_2022(parameters: Any) -> None:
    for dated_value in parameters.amount.values_list:
        if dated_value.instant_str == "2022-01-01":
            dated_value.value = 5


def set_the_laws_value(parameters: Any) -> None:
    parameters.amount.values_list[-1].value = 50


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (set_values_from_2022, [100, 200, 5, 5, 5, 5]),
        (set_value_of_2022, [100, 200, 5, 800, 1600, 1600]),
        # The law's own value is what the parameter grows from.
        (set_the_laws_value, [50, 100, 200, 400, 800, 800]),
    ],
)
def test_value_set_in_place_is_read(tmp_path: Path, change, expected):
    """A grown value a reform changed itself isn't grown over again."""
    system = small_system_class(tmp_path)(reform=reform_that(change))

    assert list(yearly_values(system, "amount").values()) == expected


FIVE_IN_2022 = {"amount": {"2022-01-01.2022-12-31": 5}}


def set_the_laws_value_to_200(parameters: Any) -> None:
    parameters.amount.values_list[-1].value = 200


def add_a_law_value(parameters: Any) -> None:
    amount = parameters.amount
    amount.values_list = sorted(
        [
            *amount.values_list,
            ParameterAtInstant("amount", "2020-07-01", {"value": 200}),
        ],
        key=lambda dated_value: dated_value.instant_str,
        reverse=True,
    )


@pytest.mark.parametrize("change", [set_the_laws_value_to_200, add_a_law_value])
@pytest.mark.parametrize("edits_first", [True, False])
def test_edit_of_the_law_beside_an_update(tmp_path: Path, change, edits_first):
    """The update stays the reform's: it ends, and nothing grows from it."""
    reforms = (reform_that(change), FIVE_IN_2022)
    system = small_system_class(tmp_path)(
        reform=reforms if edits_first else reforms[::-1]
    )
    amount = parameters_of(system).amount

    assert [amount(f"{year}-12-31") for year in range(2020, 2025)] == [
        200,
        400,
        5,
        1600,
        3200,
    ]
    assert amount.reform_values == (
        ParameterChange("amount", "2022-01-01", "2022-12-31", value=5),
    )


def test_edit_of_a_value_the_reform_gave(tmp_path: Path):
    """The new value holds for the dates of the one it takes the place of."""
    system = small_system_class(tmp_path)(
        reform=(FIVE_IN_2022, reform_that(set_value_of_2022_to_7))
    )

    assert list(yearly_values(system, "amount").values()) == [
        100,
        200,
        7,
        800,
        1600,
        1600,
    ]


def set_value_of_2022_to_7(parameters: Any) -> None:
    for dated_value in parameters.amount.values_list:
        if dated_value.instant_str == "2022-01-01":
            dated_value.value = 7


def add_a_value_for_2024(parameters: Any) -> None:
    flat = parameters.flat
    newest_first = sorted(
        [ParameterAtInstant("flat", "2024-01-01", {"value": 9}), *flat.values_list],
        key=lambda dated_value: dated_value.instant_str,
        reverse=True,
    )
    flat.values_list = newest_first


@pytest.mark.parametrize(
    ("dates", "expected"),
    [
        ("2022-01-01", [10, 10, 5, 5, 9, 9]),
        ("2022-01-01.2024-12-31", [10, 10, 5, 5, 9, 10]),
        ("2022-01-01.2022-12-31", [10, 10, 5, 10, 9, 9]),
    ],
)
def test_value_added_after_a_change_of_the_same_reform(tmp_path: Path, dates, expected):
    """It applies from its date to the next one, also where the change applied."""
    system = small_system_class(tmp_path)(
        reform=({"flat": {dates: 5}}, reform_that(add_a_value_for_2024))
    )

    assert list(yearly_values(system, "flat").values()) == expected


@pytest.mark.parametrize("year", [2020, 2022])
def test_value_in_front_of_one_with_its_date(tmp_path: Path, year):
    """A parameter reads the first value of a date, before and after an update."""

    def put_a_value_in_front(parameters: Any) -> None:
        amount = parameters.amount
        in_front = ParameterAtInstant("amount", f"{year}-01-01", {"value": 50})
        amount.values_list = sorted(
            [in_front, *amount.values_list],
            key=lambda dated_value: dated_value.instant_str,
            reverse=True,
        )
        assert amount(f"{year}-01-01") == 50
        amount.update(start="2024-01-01", value=1)

    system = small_system_class(tmp_path)(reform=reform_that(put_a_value_in_front))

    values = yearly_values(system, "amount")
    assert values[year] == 50
    assert values[2023] == 50 * 2 ** (2023 - year)
    assert values[2024] == 1


def test_edited_value_is_marked_as_the_reforms(tmp_path: Path):
    """Its source says so too when the reform updated the parameter before."""
    system = small_system_class(tmp_path)()
    amount = parameters_of(system).amount

    class UpdatesAndEdits(Reform):
        def apply(self) -> None:
            reformed = parameters_of(self).amount
            reformed.update(period="2021", value=5)
            reformed.values_list[0].value = 7

    system.apply_reform_set(UpdatesAndEdits)

    assert amount.reform_values[-1] == ParameterChange(
        "amount", "2024-01-01", None, value=7
    )
    assert amount.values_list[0].source is ValueSource.REFORM


def test_list_without_the_reforms_value_replaces_it(tmp_path: Path):
    """Nothing the parameter held before comes back, and the list doesn't grow."""

    def assign_one_value(parameters: Any) -> None:
        parameters.amount.values_list = [
            ParameterAtInstant("amount", "2020-01-01", {"value": 1})
        ]

    system = small_system_class(tmp_path)(
        reform=(FIVE_IN_2022, reform_that(assign_one_value))
    )

    assert list(yearly_values(system, "amount").values()) == [1, 1, 1, 1, 1, 1]
    assert parameters_of(system).amount.reform_values == (
        ParameterChange("amount", "2020-01-01", value=1),
    )


def test_list_that_keeps_only_the_reforms_value_and_the_laws(tmp_path: Path):
    """Without the value that ended the change, the change has no end."""

    def leave_out_the_end(parameters: Any) -> None:
        flat = parameters.flat
        flat.values_list = [
            dated_value
            for dated_value in flat.values_list
            if dated_value.instant_str != "2023-01-01"
        ]

    system = small_system_class(tmp_path)(
        reform=(
            {"flat": {"2022-01-01.2022-12-31": 5}},
            reform_that(leave_out_the_end),
        )
    )

    assert list(yearly_values(system, "flat").values()) == [10, 10, 5, 5, 5, 5]
    assert parameters_of(system).flat.reform_values == (
        ParameterChange("flat", "2020-01-01", "2021-12-31", value=10),
        ParameterChange("flat", "2022-01-01", value=5),
    )


@pytest.mark.parametrize("first_date", ["0000-01-01", "0001-01-01"])
@pytest.mark.parametrize(
    "reform",
    [
        {"switch": {"2022-01-01": True}},
        {"switch": {"2022-01-01.2022-12-31": True}},
        {"switch": True},
        reform_that(
            lambda parameters: parameters.switch.update(period="2022", value=True)
        ),
    ],
)
def test_parameter_dated_from_the_first_years(tmp_path: Path, first_date, reform):
    """Core dates its own abolition switches ``0000-01-01``."""
    system_class = small_system_class(
        tmp_path, {"switch": f"values:\n  {first_date}: false\n"}
    )
    system = system_class(reform=reform)

    assert parameters_of(system).switch("2022-06-01") is True


# ----- Growth settings ----- #


def remove_growth(parameters: Any) -> None:
    del parameters.amount.metadata["uprating"]


def grow_from_2022(parameters: Any) -> None:
    parameters.amount.metadata["uprating"] = {
        "parameter": "price_index",
        "start_instant": "2022-01-01",
    }


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (remove_growth, [100, 100, 100, 100, 100, 100]),
        (grow_from_2022, [100, 100, 100, 200, 400, 400]),
    ],
)
def test_changed_growth_settings_change_the_grown_values(
    tmp_path: Path, change, expected
):
    """Values that only the earlier settings gave don't stay."""
    system = small_system_class(tmp_path)(reform=reform_that(change))

    assert list(yearly_values(system, "amount").values()) == expected


def test_removed_start_of_growth_removes_what_it_placed(tmp_path: Path):
    """Growth between two law values goes with the setting that placed it there."""
    early_growth = """
metadata:
  uprating:
    parameter: price_index
    start_instant: 2020-01-01
values:
  2020-01-01: 100
  2023-01-01: 300
"""

    def grow_after_the_last_value(parameters: Any) -> None:
        parameters.early_growth.metadata["uprating"] = "price_index"

    system_class = small_system_class(tmp_path, {"early_growth": early_growth})
    system = system_class(reform=reform_that(grow_after_the_last_value))

    law_values = list(yearly_values(system_class(), "early_growth").values())
    assert law_values[1:3] != [100, 100]
    assert list(yearly_values(system, "early_growth").values()) == [
        100,
        100,
        100,
        300,
        600,
        600,
    ]


CHAIN_FILE = """
metadata:
  uprating: price_index
values:
  2020-01-01: 10
"""
GROWS_WITH_CHAIN_FILE = """
metadata:
  uprating: chain
values:
  2020-01-01: 100
"""


@pytest.mark.parametrize("skipped", [(), ("interpolate",)])
def test_index_that_no_longer_grows(tmp_path: Path, skipped):
    """What grows with the index follows it, when only its settings changed."""

    class Skipping(
        small_system_class(
            tmp_path, {"chain": CHAIN_FILE, "dependent": GROWS_WITH_CHAIN_FILE}
        )
    ):
        skipped_parameter_steps = skipped

    def stop_the_growth(parameters: Any) -> None:
        del parameters.chain.metadata["uprating"]

    system = Skipping(reform=reform_that(stop_the_growth))

    assert yearly_values(Skipping(), "dependent")[2024] == 1600
    assert set(yearly_values(system, "chain").values()) == {10}
    assert set(yearly_values(system, "dependent").values()) == {100}


STEPS_INDEX = """
{metadata}values:
  2020-01-01: 1
  2024-01-01: 5
"""
INTERPOLATION = "metadata:\n  interpolation:\n    interval: year\n"


@pytest.mark.parametrize(
    ("metadata", "settings", "expected"),
    [
        ("", {"interpolation": {"interval": "year"}}, [100, 200, 300, 400, 500]),
        (INTERPOLATION, {}, [100, 100, 100, 100, 500]),
    ],
)
def test_index_that_is_interpolated_otherwise(
    tmp_path: Path, metadata, settings, expected
):
    """Interpolation added to an index, or taken from it, reaches what grows with it."""
    system_class = small_system_class(
        tmp_path,
        {
            "chain": STEPS_INDEX.format(metadata=metadata),
            "dependent": GROWS_WITH_CHAIN_FILE,
        },
    )

    def change_the_settings(parameters: Any) -> None:
        parameters.chain.metadata = settings

    system = system_class(reform=reform_that(change_the_settings))

    assert list(yearly_values(system, "dependent").values())[:5] == expected


def test_node_that_no_longer_passes_growth_on(tmp_path: Path):
    """Its members stop growing, as they do when their own setting goes."""
    (tmp_path / "group").mkdir()
    (tmp_path / "group" / "index.yaml").write_text(
        "metadata:\n  propagate_metadata_to_children: true\n  uprating: price_index\n"
    )
    (tmp_path / "group" / "member.yaml").write_text("values:\n  2020-01-01: 100\n")
    system_class = small_system_class(tmp_path)

    def stop_the_growth(parameters: Any) -> None:
        del parameters.group.metadata["uprating"]

    system = system_class(reform=reform_that(stop_the_growth))

    assert yearly_values(system_class(), "group.member")[2024] == 1600
    assert set(yearly_values(system, "group.member").values()) == {100}


@pytest.mark.parametrize(
    ("own_index", "expected"),
    [("price_index", [100, 200, 400]), ("slow_index", [100, 110, 120])],
)
def test_member_keeps_the_growth_its_own_file_states(
    tmp_path: Path, own_index, expected
):
    """Only what the node passed on goes, also where that replaced the member's."""
    (tmp_path / "group").mkdir()
    (tmp_path / "group" / "index.yaml").write_text(
        "metadata:\n  propagate_metadata_to_children: true\n  uprating: price_index\n"
    )
    (tmp_path / "group" / "member.yaml").write_text(
        f"metadata:\n  uprating: {own_index}\nvalues:\n  2020-01-01: 100\n"
    )
    slow_index = "values:\n  2020-01-01: 1\n  2021-01-01: 1.1\n  2022-01-01: 1.2\n"
    system_class = small_system_class(tmp_path, {"slow_index": slow_index})

    def stop_the_groups_growth(parameters: Any) -> None:
        del parameters.group.metadata["uprating"]

    system = system_class(reform=reform_that(stop_the_groups_growth))

    assert yearly_values(system_class(), "group.member")[2022] == 400
    values = list(yearly_values(system, "group.member").values())[:3]
    assert values == pytest.approx(expected)


def test_member_keeps_the_interpolation_its_own_file_states(tmp_path: Path):
    """The member's own setting applies again once the node's is gone."""
    (tmp_path / "group").mkdir()
    (tmp_path / "group" / "index.yaml").write_text(
        "metadata:\n"
        "  propagate_metadata_to_children: true\n"
        "  interpolation: {interval: month}\n"
    )
    (tmp_path / "group" / "member.yaml").write_text(
        "metadata:\n  interpolation: {interval: year}\n"
        "values:\n  2020-01-01: 100\n  2022-01-01: 300\n"
    )
    system_class = small_system_class(tmp_path)

    def stop_the_groups_interpolation(parameters: Any) -> None:
        del parameters.group.metadata["interpolation"]

    system = system_class(reform=reform_that(stop_the_groups_interpolation))

    assert parameters_of(system).group.member.metadata["interpolation"] == {
        "interval": "year"
    }
    values = list(yearly_values(system, "group.member").values())[:3]
    assert values == pytest.approx([100, 200, 300], abs=0.5)


SCALE_FILE = """
brackets:
  - threshold: {2020-01-01: 0}
    rate:
      metadata: {uprating: price_index}
      values: {2020-01-01: 1}
  - threshold: {2020-01-01: 10}
    rate:
      metadata: {uprating: price_index}
      values: {2020-01-01: 2}
"""


def test_brackets_that_a_reform_moves_follow_their_index(tmp_path: Path):
    """The second bracket, first now, isn't compared with the law's first."""

    def remove_the_first_bracket(parameters: Any) -> None:
        parameters.scale.brackets = parameters.scale.brackets[1:]

    index_change = {"price_index": {"2022-01-01.2022-12-31": 100}}
    system_class = small_system_class(tmp_path, {"scale": SCALE_FILE})
    system = system_class(reform=(reform_that(remove_the_first_bracket), index_change))

    rates = list(yearly_values(system, "scale[0].rate").values())[:4]
    assert rates == pytest.approx([2, 4, 200, 16])


# ----- Interpolated parameters ----- #


def assign_the_list(parameters: Any) -> None:
    ramp = parameters.ramp
    ramp.values_list = [
        ParameterAtInstant(ramp.name, "2024-01-01", {"value": 400}),
        ParameterAtInstant(ramp.name, "2020-01-01", {"value": 0}),
    ]


def set_the_last_value(parameters: Any) -> None:
    parameters.ramp.values_list[0].value = 400


def remove_interpolation(parameters: Any) -> None:
    del parameters.ramp.metadata["interpolation"]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        # Each value of a list that the reform assigns applies until the next one.
        (assign_the_list, [0, 0, 0, 0, 400, 400]),
        (set_the_last_value, [0, 100, 200, 300, 400, 400]),
        (remove_interpolation, [0, 0, 0, 0, 40, 40]),
        # A dated change leaves the law's interpolated values as they are.
        (
            lambda parameters: parameters.ramp.update(period="2024", value=400),
            [0, 10, 20, 30, 400, 40],
        ),
    ],
)
def test_changed_law_values_are_interpolated_again(tmp_path: Path, change, expected):
    system_class = small_system_class(tmp_path, {"ramp": INTERPOLATED_FILE})
    system = system_class(reform=reform_that(change))

    assert list(yearly_values(system, "ramp").values()) == expected


# ----- Values copied to earlier dates ----- #


def system_with_first_instant(system_class: Any, first_instant: str) -> Any:
    class Backdated(system_class):
        first_parameter_instant = first_instant

    return Backdated


def test_index_reform_grows_a_base_amount_that_was_copied_back(tmp_path: Path):
    """The value copied to an earlier date isn't the value of the base period."""
    base_amount = """
metadata:
  uprating:
    parameter: price_index
    base:
      period: 2020
      value: 50
values:
  2022-01-01: 210
"""
    system_class = system_with_first_instant(
        small_system_class(tmp_path, {"base_amount": base_amount}), "2019-01-01"
    )
    reformed = system_class(reform={"price_index": {"2024-01-01": 32}})

    law_values = yearly_values(system_class(), "base_amount", first_year=2019)
    reformed_values = yearly_values(reformed, "base_amount", first_year=2019)

    assert list(law_values.values()) == [210, 210, 210, 210, 400, 800, 800]
    assert list(reformed_values.values()) == [210, 210, 210, 210, 400, 1600, 1600]


def test_index_reform_leaves_earlier_years_of_a_cadence(tmp_path: Path):
    """Growth that starts before the first law value starts from the law's again."""
    long_index = "values:\n" + "".join(
        f"  {year}-01-01: {100 + 10 * (year - 2015)}\n" for year in range(2015, 2025)
    )
    cadence_amount = """
metadata:
  uprating:
    parameter: long_index
    at_defined_interval:
      start: 0001-01-01
      end: 0002-01-01
      enactment: 0002-04-01
      effective: 2020-04-01
values:
  2021-01-01: 100
"""
    files = {"long_index": long_index, "cadence_amount": cadence_amount}
    system_class = system_with_first_instant(
        small_system_class(tmp_path, files), "2019-01-01"
    )
    dates = [
        f"{year}-{month}-01" for year in range(2019, 2025) for month in ("01", "04")
    ]
    law = parameters_of(system_class()).cadence_amount
    reformed = parameters_of(
        system_class(reform={"long_index": {"2024-07-01": 300}})
    ).cadence_amount

    assert [reformed(date) for date in dates] == [law(date) for date in dates]


def test_bounded_value_of_a_parameter_only_a_reform_defines(tmp_path: Path):
    """The value is copied to the earlier dates, but nothing is read after its end."""

    def add_benefit(parameters: Any) -> None:
        parameters.add_child("benefit", Parameter("benefit", {}))
        parameters.benefit.update(
            start=instant("2022-01-01"), stop=instant("2022-12-31"), value=7
        )

    system_class = system_with_first_instant(small_system_class(tmp_path), "2015-01-01")
    benefit = parameters_of(system_class(reform=reform_that(add_benefit))).benefit

    dates = ("2015-01-01", "2021-12-31", "2022-12-31", "2023-01-01")
    assert [benefit(date) for date in dates] == [7, 7, 7, None]
    assert benefit.values_list[-1].source is ValueSource.BACKDATED


def test_copied_value_follows_the_first_law_value(tmp_path: Path):
    """A reform that changes the first law value itself changes its copy too."""

    def change_the_first_value(parameters: Any) -> None:
        first_law_value = parameters.flat.values_list[-2]
        assert first_law_value.instant_str == "2020-01-01"
        first_law_value.value = 99

    system_class = system_with_first_instant(small_system_class(tmp_path), "2015-01-01")
    system = system_class(reform=reform_that(change_the_first_value))

    assert parameters_of(system).flat("2015-01-01") == 99
