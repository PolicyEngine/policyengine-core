"""Partial inputs for people and their groups, where the country turns them on.

The examples of Anthony's review of policyengine-core#786: Ann supplies a
value and Bob gives ``null``. With ``takes_partial_inputs=True`` Bob's value is
calculated; without it, it is the default, as on master.
"""

from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from policyengine_core.entities import build_entity
from policyengine_core.enums import Enum
from policyengine_core.errors import PartialInputError
from policyengine_core.holders import set_input_divide_by_period
from policyengine_core.model_api import ETERNITY, MONTH, YEAR, Variable
from policyengine_core.periods import Period, period
from policyengine_core.simulations import Simulation, SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.tools import simulation_dumper

if TYPE_CHECKING:
    from pathlib import Path

YEAR_KEY = "2026"
_year = period(YEAR_KEY)
assert _year is not None
YEAR_2026: Period = _year
MARCH: Period = YEAR_2026.start.period("month").offset(2)
_eternal = period("ETERNITY")
assert _eternal is not None
ETERNAL: Period = _eternal
MEMBERS = [{"key": "member", "plural": "members", "label": "Member"}]


def system(*, partial: bool) -> TaxBenefitSystem:
    """People in households, with a formula variable of each kind for each."""
    person = build_entity(
        "person", "people", "Person", is_person=True, takes_partial_inputs=partial
    )
    household = build_entity(
        "household", "households", "Household", roles=MEMBERS,
        takes_partial_inputs=partial,
    )  # fmt: skip
    built = TaxBenefitSystem([person, household])
    for entity in (person, household):
        for name, unit, value, extra in (
            ("tax", YEAR, 100.0, {}),
            ("other", YEAR, 7.0, {}),
            ("monthly", MONTH, 10.0, {"set_input": set_input_divide_by_period}),
            ("eternal", ETERNITY, 1.0, {}),
        ):
            built.add_variable(
                type(
                    f"{entity.key}_{name}",
                    (Variable,),
                    {
                        "value_type": float,
                        "entity": entity,
                        "definition_period": unit,
                        "label": name,
                        "formula": _filled(value),
                        **extra,
                    },
                )
            )
    return built


def _filled(value: float) -> Any:
    return lambda population, period: population.filled_array(value)


def people(
    name: str, key: str = YEAR_KEY, *, partial: bool = True, **extra: Any
) -> Simulation:
    """Build Ann supplying ``name`` (5) and Bob giving ``null``."""
    situation = {
        "people": {"ann": {name: {key: 5.0}}, "bob": {name: {key: None}}},
        "households": {"one": {"members": ["ann"]}, "two": {"members": ["bob"]}},
        **extra,
    }
    return SimulationBuilder().build_from_entities(system(partial=partial), situation)


def values(sim: Simulation, name: str, when: Period = YEAR_2026) -> list:
    return np.asarray(sim.calculate(name, when)).tolist()


# 1. Periods with partial inputs are listed, and not read as no input.


def test_a_null_beside_a_value_is_calculated_and_listed_as_an_input():
    sim = people("person_tax")
    holder = sim.get_holder("person_tax")

    assert [str(when) for when in holder.get_known_periods()] == [YEAR_KEY]
    with pytest.raises(PartialInputError):
        holder.get_array(YEAR_2026)
    assert values(sim, "person_tax") == [5.0, 100.0]
    assert sim.persons.supplied("person_tax", YEAR_KEY).tolist() == [True, False]


def test_a_household_s_null_beside_a_value_is_calculated():
    situation = {
        "people": {"ann": {}, "bob": {}},
        "households": {
            "one": {"members": ["ann"], "household_tax": {YEAR_KEY: 5.0}},
            "two": {"members": ["bob"], "household_tax": {YEAR_KEY: None}},
        },
    }
    sim = SimulationBuilder().build_from_entities(system(partial=True), situation)

    assert values(sim, "household_tax") == [5.0, 100.0]


# 2. A monthly variable given a year's value.


def test_a_null_beside_a_year_s_value_of_a_monthly_variable_is_calculated():
    sim = people("person_monthly")

    assert values(sim, "person_monthly", MARCH) == pytest.approx([5.0 / 12, 10.0])
    assert np.asarray(sim.calculate_add("person_monthly", YEAR_2026)).tolist() == (
        pytest.approx([5.0, 120.0])
    )


# 3. Axes.


def axis_on(index: int, *, partial: bool = True) -> list:
    """Vary ``person_tax`` from 300 to 900 for the person at ``index``."""
    axes = [
        [
            {
                "name": "person_tax",
                "count": 3,
                "min": 300,
                "max": 900,
                "period": YEAR_KEY,
                "index": index,
            }
        ]
    ]
    return values(people("person_tax", partial=partial, axes=axes), "person_tax")


def test_an_axis_on_the_null_record_gives_it_the_axis_values():
    assert axis_on(1) == [5.0, 300.0, 5.0, 600.0, 5.0, 900.0]


def test_an_axis_on_another_record_keeps_the_null_calculated_at_every_point():
    assert axis_on(0) == [300.0, 100.0, 600.0, 100.0, 900.0, 100.0]


def test_perpendicular_axes_keep_the_null_calculated_in_every_cell():
    axes = [
        [{"name": "person_tax", "count": 2, "min": 1, "max": 2, "period": YEAR_KEY}],
        [{"name": "person_other", "count": 2, "min": 3, "max": 4, "period": YEAR_KEY}],
    ]
    sim = people("person_tax", axes=axes)

    # Ann's value varies along the first axis; Bob's is the formula's in all.
    assert values(sim, "person_tax") == [1.0, 100.0, 2.0, 100.0] * 2


def test_an_axis_on_a_household_keeps_a_person_s_null_calculated():
    # Three people in two households: the step differs by entity.
    situation = {
        "people": {
            "ann": {"person_tax": {YEAR_KEY: 5.0}},
            "bob": {"person_tax": {YEAR_KEY: None}},
            "cat": {"person_tax": {YEAR_KEY: 9.0}},
        },
        "households": {
            "one": {"members": ["ann", "bob"]},
            "two": {"members": ["cat"], "household_tax": {YEAR_KEY: None}},
        },
        "axes": [
            [
                {
                    "name": "household_other",
                    "count": 3,
                    "min": 1,
                    "max": 3,
                    "period": YEAR_KEY,
                }
            ]
        ],
    }
    sim = SimulationBuilder().build_from_entities(system(partial=True), situation)

    assert values(sim, "person_tax") == [5.0, 100.0, 9.0] * 3
    assert values(sim, "household_tax") == [100.0, 100.0] * 3


def test_an_axis_on_a_person_keeps_a_household_s_null_calculated():
    situation = {
        "people": {"ann": {}, "bob": {}},
        "households": {
            "one": {"members": ["ann"], "household_tax": {YEAR_KEY: 5.0}},
            "two": {"members": ["bob"], "household_tax": {YEAR_KEY: None}},
        },
        "axes": [
            [{"name": "person_tax", "count": 3, "min": 1, "max": 3, "period": YEAR_KEY}]
        ],
    }
    sim = SimulationBuilder().build_from_entities(system(partial=True), situation)

    assert values(sim, "household_tax") == [5.0, 100.0] * 3


def test_parallel_axes_on_two_entities_keep_each_null_calculated():
    # Three people in two households, so the two entities' steps differ.
    situation = {
        "people": {
            "ann": {"person_tax": {YEAR_KEY: 5.0}},
            "bob": {"person_tax": {YEAR_KEY: None}},
            "cat": {"person_tax": {YEAR_KEY: None}},
        },
        "households": {
            "one": {"members": ["ann", "bob"], "household_tax": {YEAR_KEY: None}},
            "two": {"members": ["cat"], "household_tax": {YEAR_KEY: None}},
        },
        "axes": [
            [
                {"name": "person_tax", "index": 1, "count": 2, "min": 1, "max": 2},
                {"name": "household_tax", "index": 1, "count": 2, "min": 3, "max": 4},
            ]
        ],
    }
    for group in situation["axes"]:
        for axis in group:
            axis["period"] = YEAR_KEY
    sim = SimulationBuilder().build_from_entities(system(partial=True), situation)

    assert values(sim, "person_tax") == [5.0, 1.0, 100.0, 5.0, 2.0, 100.0]
    assert values(sim, "household_tax") == [100.0, 3.0, 100.0, 4.0]


def test_axes_without_partial_inputs_give_the_default_as_before():
    assert axis_on(1, partial=False) == [5.0, 300.0, 5.0, 600.0, 5.0, 900.0]
    assert axis_on(0, partial=False) == [300.0, 0.0, 600.0, 0.0, 900.0, 0.0]


# 4. ETERNITY.


@pytest.mark.parametrize("key", ["ETERNITY", YEAR_KEY])
def test_a_null_beside_an_eternal_value_keeps_the_value(key: str):
    sim = people("person_eternal", key)

    assert values(sim, "person_eternal") == [5.0, 1.0]
    assert values(sim, "person_eternal", ETERNAL) == [5.0, 1.0]


# 5. A record left out of the situation (policyengine-core#810).


def apart(name: str, given: list[dict | None], *, partial: bool = True, **extra: Any):
    """Build people who live apart; ``None`` leaves ``name`` out for one."""
    situation = {
        "people": {
            f"p{row}": {} if inputs is None else {name: dict(inputs)}
            for row, inputs in enumerate(given)
        },
        "households": {
            f"h{row}": {"members": [f"p{row}"]} for row in range(len(given))
        },
        **extra,
    }
    return SimulationBuilder().build_from_entities(system(partial=partial), situation)


@pytest.mark.parametrize(
    ("name", "key", "expected"),
    [
        ("person_tax", YEAR_KEY, [5.0, 100.0]),
        ("person_eternal", "ETERNITY", [5.0, 1.0]),
    ],
)
def test_a_person_left_out_is_calculated(name: str, key: str, expected: list):
    sim = apart(name, [{key: 5.0}, None])

    assert values(sim, name) == expected
    assert sim.persons.supplied(name, YEAR_KEY).tolist() == [True, False]


def test_a_household_left_out_is_calculated():
    situation = {
        "people": {"ann": {}, "bob": {}},
        "households": {
            "one": {"members": ["ann"], "household_tax": {YEAR_KEY: 0.0}},
            "two": {"members": ["bob"]},
        },
    }
    sim = SimulationBuilder().build_from_entities(system(partial=True), situation)

    # The zero that the first household gives stands.
    assert values(sim, "household_tax") == [0.0, 100.0]


def test_an_axis_leaves_the_people_it_does_not_name_calculated():
    axis = {"name": "person_tax", "count": 2, "min": 1, "max": 2, "period": YEAR_KEY}
    sim = apart("person_tax", [None, None], axes=[[axis]])

    assert values(sim, "person_tax") == [1.0, 100.0, 2.0, 100.0]


def test_each_person_gets_the_months_they_would_get_alone():
    march = str(MARCH)
    options: list[dict | None] = [
        None,
        {YEAR_KEY: None},
        {march: None},
        {YEAR_KEY: 0.0},
        {YEAR_KEY: 1_200.0},
        {march: 7.0},
        {YEAR_KEY: 1_200.0, march: 7.0},
    ]
    months = [YEAR_2026.start.period("month").offset(count) for count in range(12)]

    def by_month(given: list[dict | None]) -> np.ndarray:
        sim = apart("person_monthly", given)
        return np.array([values(sim, "person_monthly", when) for when in months]).T

    alone = [by_month([option])[0] for option in options]
    for rows in product(range(len(options)), repeat=3):
        together = by_month([options[row] for row in rows])
        np.testing.assert_allclose(
            together, [alone[row] for row in rows], rtol=1e-6, err_msg=str(rows)
        )


class Status(Enum):
    """Two answers, the first of which is the default."""

    OWNER = "Owner"
    TENANT = "Tenant"


@pytest.mark.parametrize(
    ("extra", "given", "default", "calculated"),
    [
        ({"value_type": bool}, True, False, True),
        ({"value_type": int}, 4, 0, 3),
        (
            {
                "value_type": Enum,
                "possible_values": Status,
                "default_value": Status.OWNER,
            },
            "TENANT",
            "OWNER",
            "TENANT",
        ),
    ],
    ids=["yes or no", "count", "status"],
)
@pytest.mark.parametrize("has_formula", [True, False])
def test_a_left_out_flag_count_or_status(
    extra: dict, given: Any, default: Any, calculated: Any, *, has_formula: bool
):
    def formula(population: Any, _period: Period) -> Any:
        if extra["value_type"] is Enum:
            everyone = population.filled_array(value=True)
            return np.where(everyone, Status.TENANT, Status.OWNER)
        return population.filled_array(calculated)

    built = system(partial=True)
    fields = {
        "entity": built.person_entity,
        "definition_period": MONTH,
        "label": "answer",
        **extra,
        **({"formula": formula} if has_formula else {}),
    }
    built.add_variable(type("answer", (Variable,), fields))
    situation = {
        "people": {"ann": {"answer": {str(MARCH): given}}, "bob": {}},
        "households": {"one": {"members": ["ann", "bob"]}},
    }
    sim = SimulationBuilder().build_from_entities(built, situation)
    result = sim.calculate("answer", MARCH)
    if extra["value_type"] is Enum:
        result = result.decode_to_str()

    # Without a formula, the person left out keeps the default, as before.
    assert np.asarray(result).tolist() == [
        given,
        calculated if has_formula else default,
    ]
    assert sim.persons.supplied("answer", MARCH).tolist() == [True, False]


def test_without_the_flag_a_person_left_out_gets_the_default_as_before():
    sim = apart("person_tax", [{YEAR_KEY: 5.0}, None], partial=False)

    assert values(sim, "person_tax") == [5.0, 0.0]


# Missing values, and the default.


def test_a_missing_value_raises_unless_the_caller_opts_in():
    sim = people("person_other", partial=True)

    with pytest.raises(ValueError, match="NaN"):
        sim.set_input("person_tax", YEAR_2026, [5.0, np.nan])
    table = pd.DataFrame({"person_tax": [5.0, np.nan]})
    with pytest.raises(ValueError, match="missing values in person_tax"):
        sim.set_inputs_from_table("person", table, YEAR_KEY)

    sim.set_inputs_from_table("person", table, YEAR_KEY, missing="not_supplied")
    assert values(sim, "person_tax") == [5.0, 100.0]


@pytest.mark.parametrize(
    ("name", "key", "expected"),
    [
        ("person_tax", YEAR_KEY, [5.0, 0.0]),
        ("person_eternal", "ETERNITY", [5.0, 0.0]),
    ],
)
def test_without_the_flag_a_null_is_the_default_as_before(
    name: str, key: str, expected: list
):
    sim = people(name, key, partial=False)

    assert values(sim, name) == expected
    assert [str(when) for when in sim.get_holder(name).get_known_periods()] == [
        YEAR_KEY if key == YEAR_KEY else "ETERNITY"
    ]
    np.testing.assert_array_equal(sim.get_holder(name).get_array(YEAR_2026), expected)


def test_without_the_flag_a_mask_that_leaves_records_out_raises():
    sim = people("person_other", partial=False)

    with pytest.raises(ValueError, match="take no partial inputs"):
        sim.set_input("person_tax", YEAR_2026, [5.0, 0.0], supplied=[1, 0])
    table = pd.DataFrame({"person_tax": [5.0, np.nan]})
    with pytest.raises(ValueError, match="take no partial inputs"):
        sim.set_inputs_from_table("person", table, YEAR_KEY, missing="not_supplied")


def test_a_root_entity_always_takes_partial_inputs():
    with pytest.raises(ValueError, match="always takes partial inputs"):
        build_entity("firm", "firms", "Firm", is_root=True, takes_partial_inputs=False)


def test_an_opted_in_persons_partial_input_records_stay_right(tmp_path: Path):
    """The second review's points, for people who take partial inputs."""
    built = system(partial=True)
    situation = {
        "people": {"a": {}, "b": {}, "c": {}},
        "households": {"h": {"members": ["a", "b", "c"]}},
    }

    def sim() -> Simulation:
        return SimulationBuilder().build_from_entities(built, situation)

    def read(s: Simulation, name: str, when: Period) -> list:
        return np.asarray(s.calculate(name, when), dtype=float).tolist()

    year = YEAR_2026
    january = year.start.period("month")
    sales = [1_200.0, 0.0, 2_400.0]
    mask = [1, 0, 1]

    # A branch's partial year over a month its parent gave.
    parent = sim()
    parent.set_input("person_monthly", january, [100.0, 50.0, 200.0])
    branch = parent.get_branch("audit")
    branch.set_input("person_monthly", year, sales, supplied=mask)
    assert read(branch, "person_monthly", january) == [100.0, 10.0, 200.0]
    assert read(parent, "person_monthly", january) == [100.0, 50.0, 200.0]

    # A column with every value missing replaces an earlier input.
    given = sim()
    given.set_input("person_tax", year, [1.0, 2.0, 3.0])
    given.set_inputs_from_table(
        "person",
        pd.DataFrame({"person_tax": [np.nan] * 3}),
        year,
        missing="not_supplied",
    )
    assert read(given, "person_tax", year) == [100.0] * 3

    # Deleting a year deletes an eternal partial input.
    given.set_input("person_eternal", year, [2_000.0, 0.0, 2_002.0], supplied=mask)
    given.delete_arrays("person_eternal", year)
    assert read(given, "person_eternal", year) == [1.0] * 3

    # A restored dump takes a year over the partial input spread from it.
    spread = sim()
    spread.set_input("person_monthly", year, sales, supplied=mask)
    directory = str(tmp_path / "dump")
    simulation_dumper.dump_simulation(spread, directory)
    restored = simulation_dumper.restore_simulation(directory, built)
    restored.set_input("person_monthly", year, [12.0, 24.0, 36.0])
    assert read(restored, "person_monthly", january) == [1.0, 2.0, 3.0]
