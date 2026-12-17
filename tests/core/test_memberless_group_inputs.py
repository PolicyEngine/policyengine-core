"""One memberless group gives its inputs to the groups Core creates.

When an entity declares exactly one group and it lists no members, as country
tests do with a singular key such as ``spm_unit: {receives_snap: true}``, each
person lands in a group Core creates. Core 3.49.19 gave those groups the
declared group's numbers but left their flags at the default. These tests check
that both reach every created group, and that flags stay where they were set in
every other case.

The builder keeps such a flag one value long, as it keeps a number, and
finalization repeats it. So a builder used again needs no other record of it.
"""

import types

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import entities
from policyengine_core.errors import SituationParsingError
from policyengine_core.periods import Period
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable


class GetsHelp(Variable):
    entity = entities.Household
    definition_period = periods.YEAR
    value_type = bool
    default_value = False
    label = "Household gets help"


class PaysRent(Variable):
    entity = entities.Household
    definition_period = periods.YEAR
    value_type = bool
    default_value = True
    label = "Household pays rent"


class HelpAmount(Variable):
    entity = entities.Household
    definition_period = periods.YEAR
    value_type = float
    label = "Household help amount"


@pytest.fixture
def system(isolated_tax_benefit_system: TaxBenefitSystem) -> TaxBenefitSystem:
    isolated_tax_benefit_system.add_variable(GetsHelp)
    isolated_tax_benefit_system.add_variable(PaysRent)
    isolated_tax_benefit_system.add_variable(HelpAmount)
    return isolated_tax_benefit_system


def _period(value: int | str) -> Period:
    period = periods.period(value)
    assert period is not None
    return period


YEAR = _period(2026)
MONTH = _period("2026-01")
TWO = {"name": "salary", "period": "2026-01", "min": 0, "max": 100, "count": 2}
ZERO = {"name": "salary", "period": "2026-01", "min": 0, "max": 0, "count": 1}


@pytest.mark.parametrize("with_axis", [False, True], ids=["plain", "axis"])
@pytest.mark.parametrize("flag", [True, "true"], ids=["native", "text"])
@pytest.mark.parametrize("people", [1, 3])
def test_memberless_group_inputs_reach_created_groups(
    system: TaxBenefitSystem, *, people: int, flag: bool | str, with_axis: bool
) -> None:
    household = {"GetsHelp": {"2026": flag}, "HelpAmount": {"2026": 500}}
    situation: dict = {
        "persons": {f"person{index}": {} for index in range(people)},
        "household": household,
    }
    if with_axis:
        axis = {"name": "salary", "period": "2026-01", "min": 0, "max": 100, "count": 2}
        situation["axes"] = [[axis]]
    simulation = SimulationBuilder().build_from_dict(system, situation)
    year = periods.period(2026)
    assert year is not None
    groups = (people + 1) * (2 if with_axis else 1)
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", year), [True] * groups
    )
    np.testing.assert_array_equal(
        simulation.get_array("HelpAmount", year), [500] * groups
    )


def test_default_period_text_flag_reaches_created_groups(
    system: TaxBenefitSystem,
) -> None:
    # Pell's cases give a bare value under the test's default period.
    builder = SimulationBuilder()
    builder.set_default_period("2026")
    persons = {"person0": {}, "person1": {}}
    situation = {"persons": persons, "households": {"home": {"PaysRent": "false"}}}
    simulation = builder.build_from_dict(system, situation)
    year = periods.period(2026)
    assert year is not None
    np.testing.assert_array_equal(
        simulation.get_array("PaysRent", year), [False, False, False]
    )


def test_group_with_members_keeps_created_groups_flag_default(
    system: TaxBenefitSystem,
) -> None:
    household = {"parents": ["person0"], "GetsHelp": {"2026": True}}
    situation = {"persons": {"person0": {}, "person1": {}}, "household": household}
    simulation = SimulationBuilder().build_from_dict(system, situation)
    year = periods.period(2026)
    assert year is not None
    np.testing.assert_array_equal(simulation.get_array("GetsHelp", year), [True, False])


def test_two_memberless_groups_keep_created_groups_flag_default(
    system: TaxBenefitSystem,
) -> None:
    households = {"A": {"GetsHelp": {"2026": True}}, "B": {}}
    situation = {"persons": {"person0": {}, "person1": {}}, "households": households}
    simulation = SimulationBuilder().build_from_dict(system, situation)
    year = periods.period(2026)
    assert year is not None
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", year), [True, False, False, False]
    )


@pytest.mark.parametrize("earlier", [{}, {"2025": None}], ids=["omitted", "null"])
def test_rebuild_keeps_flags_for_periods_it_does_not_give(
    system: TaxBenefitSystem, earlier: dict
) -> None:
    builder = SimulationBuilder()
    persons = {"p": {}}
    households = {"household": {}, "p": {"parents": ["p"], "GetsHelp": {"2025": True}}}
    first = builder.build_from_dict(
        system, {"persons": persons, "households": households}
    )
    household = {"GetsHelp": {**earlier, "2026": True}}
    second = builder.build_from_dict(
        system, {"persons": persons, "household": household}, first
    )
    earlier_year, year = periods.period(2025), periods.period(2026)
    assert earlier_year is not None
    assert year is not None
    np.testing.assert_array_equal(
        second.get_array("GetsHelp", earlier_year), [False, True]
    )
    np.testing.assert_array_equal(second.get_array("GetsHelp", year), [True, True])


ANOTHER_LAYOUT = {
    "persons": {"a": {}},
    "households": {"h": {"parents": ["a"], "GetsHelp": {"2026": False}}, "k": {}},
}
EARLIER_BUILDS = {
    "other-layout": [ANOTHER_LAYOUT],
    "lone-then-other-layout": [
        {"persons": {"a": {}}, "household": {"GetsHelp": {"2026": False}}},
        ANOTHER_LAYOUT,
    ],
    # An earlier axis leaves its expanded groups on the builder: here household
    # IDs ["a0", "h0"], so the declared "h0" isn't the first group.
    "one-point-axis": [
        {
            "persons": {"a": {}},
            "households": {"a": {"parents": ["a"]}, "h": {}},
            "axes": [[ZERO]],
        }
    ],
    "two-point-axis": [
        {
            "persons": {"a": {}},
            "households": {"h": {"GetsHelp": {"2026": False}}, "k": {}},
            "axes": [[TWO]],
        }
    ],
    "four-groups": [
        {
            "persons": {"a": {}},
            "households": {
                "h": {"parents": ["a"]},
                "k": {},
                "l": {"GetsHelp": {"2026": False}},
                "m": {},
            },
        }
    ],
}


@pytest.mark.parametrize("flag", [True, False])
@pytest.mark.parametrize("earlier", EARLIER_BUILDS.values(), ids=EARLIER_BUILDS)
def test_flag_reaches_every_group_whatever_the_builder_held(
    system: TaxBenefitSystem, earlier: list[dict], *, flag: bool
) -> None:
    builder = SimulationBuilder()
    for situation in earlier:
        builder.build_from_dict(system, situation)
    households = {"h0": {"GetsHelp": {"2026": flag}, "PaysRent": {"2026": flag}}}
    simulation = builder.build_from_dict(
        system, {"persons": {"a0": {}}, "households": households}
    )
    count = simulation.populations["household"].count
    for name in ("GetsHelp", "PaysRent"):
        np.testing.assert_array_equal(simulation.get_array(name, YEAR), [flag] * count)


def test_kept_flag_takes_the_next_builds_size(system: TaxBenefitSystem) -> None:
    # The flag of two created groups stays with the first of the next build's
    # three, and the others get the default.
    builder = SimulationBuilder()
    household = {"GetsHelp": {"2026": True}, "PaysRent": {"2026": False}}
    builder.build_from_dict(system, {"persons": {"a": {}}, "household": household})
    households = {"h": {"parents": ["a"]}, "k": {}, "l": {}}
    simulation = builder.build_from_dict(
        system, {"persons": {"a": {}}, "households": households}
    )
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", YEAR), [True, False, False]
    )
    np.testing.assert_array_equal(
        simulation.get_array("PaysRent", YEAR), [False, True, True]
    )


def test_rebuild_after_axis_without_flags_keeps_salary(
    system: TaxBenefitSystem,
) -> None:
    builder = SimulationBuilder()
    situation = {"persons": {"a": {}}, "household": {}, "axes": [[TWO]]}
    builder.build_from_dict(system, situation)
    simulation = builder.build_from_dict(
        system, {"persons": {"a": {}}, "household": {}}
    )
    assert simulation.populations["household"].count == 4
    np.testing.assert_array_equal(simulation.get_array("salary", MONTH), [0, 100])


def test_update_that_resizes_groups_keeps_resize_error(
    system: TaxBenefitSystem,
) -> None:
    builder = SimulationBuilder()
    households = {"h": {"parents": ["a"], "GetsHelp": {"2026": True}}}
    first = builder.build_from_dict(
        system, {"persons": {"a": {}}, "households": households}
    )
    households = {"h": {"GetsHelp": {"2026": False}}}
    with pytest.raises(ValueError, match="new simulation"):
        builder.build_from_dict(
            system, {"persons": {"a": {}}, "households": households}, first
        )


def test_group_sharing_a_person_id_gives_its_flag_to_their_group(
    system: TaxBenefitSystem,
) -> None:
    household = {"GetsHelp": {"2026": True}, "HelpAmount": {"2026": 500}}
    situation = {"persons": {"p": {}}, "households": {"p": household}}
    simulation = SimulationBuilder().build_from_dict(system, situation)
    np.testing.assert_array_equal(simulation.get_array("GetsHelp", YEAR), [True, True])
    np.testing.assert_array_equal(simulation.get_array("HelpAmount", YEAR), [500, 500])


@pytest.mark.parametrize("earlier", [{}, {"2025": None}], ids=["omitted", "null"])
def test_update_of_the_same_simulation_keeps_earlier_copied_flags(
    system: TaxBenefitSystem, earlier: dict
) -> None:
    # Core 3.49.18 kept 2025's flag on both groups when an update gave only 2026.
    builder = SimulationBuilder()
    persons = {"a": {}}
    first = builder.build_from_dict(
        system, {"persons": persons, "household": {"GetsHelp": {"2025": True}}}
    )
    household = {"GetsHelp": {**earlier, "2026": True}}
    second = builder.build_from_dict(
        system, {"persons": persons, "household": household}, first
    )
    np.testing.assert_array_equal(
        second.get_array("GetsHelp", _period(2025)), [True, True]
    )
    np.testing.assert_array_equal(second.get_array("GetsHelp", YEAR), [True, True])


@pytest.mark.parametrize("value", [1, 0])
def test_negative_index_flag_axis_keeps_its_value(
    system: TaxBenefitSystem, value: int
) -> None:
    # The axis writes values[-1::2], the created group's position here.
    axis = {"name": "GetsHelp", "period": "2026", "index": -1, "count": 1}
    situation = {
        "persons": {"a": {}},
        "household": {"GetsHelp": {"2026": True}},
        "axes": [[{**axis, "min": value, "max": value}]],
    }
    builder = SimulationBuilder()
    simulation = builder.build_from_dict(system, situation)
    expected = [True, bool(value)]
    np.testing.assert_array_equal(simulation.get_array("GetsHelp", YEAR), expected)
    np.testing.assert_array_equal(builder.input_buffer["GetsHelp"]["2026"], expected)
    again = builder.build_from_dict(
        system, {"persons": {"a0": {}}, "households": {"household0": {}}}
    )
    np.testing.assert_array_equal(again.get_array("GetsHelp", YEAR), expected)


def test_flag_axis_on_a_created_group_in_a_grid_keeps_its_cell(
    system: TaxBenefitSystem,
) -> None:
    # On a two-cell grid, index -1 reaches only the last cell's created group.
    flag = {"name": "GetsHelp", "period": "2026", "index": -1, "count": 1}
    situation = {
        "persons": {"a": {}},
        "household": {"GetsHelp": {"2026": True}},
        "axes": [[TWO], [{**flag, "min": 0, "max": 0}]],
    }
    simulation = SimulationBuilder().build_from_dict(system, situation)
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", YEAR), [True, True, True, False]
    )


@pytest.mark.parametrize(
    ("index", "expected"),
    [(0, [False, True, True, True]), (1, [True, False, True, True])],
)
def test_flag_axis_varies_only_the_group_at_its_index(
    system: TaxBenefitSystem, index: int, expected: list[bool]
) -> None:
    # As an axis does for a flag the household did not declare. The groups Core
    # created keep the declared flag.
    axis = {"name": "GetsHelp", "period": "2026", "min": 0, "max": 1, "count": 2}
    situation = {
        "persons": {"a": {}},
        "household": {"GetsHelp": {"2026": True}},
        "axes": [[{**axis, "index": index}]],
    }
    simulation = SimulationBuilder().build_from_dict(system, situation)
    np.testing.assert_array_equal(simulation.get_array("GetsHelp", YEAR), expected)


@pytest.mark.parametrize("flag", [True, False])
def test_next_build_with_members_gives_the_created_group_its_default(
    system: TaxBenefitSystem, *, flag: bool
) -> None:
    # The second build's created group belongs to "b", not to the "a" who had
    # the first build's flag.
    builder = SimulationBuilder()
    household = {"GetsHelp": {"2025": True, "2026": True}}
    first = builder.build_from_dict(
        system, {"persons": {"a": {}}, "household": household}
    )
    household = {"parents": ["a"], "GetsHelp": {"2026": flag}}
    second = builder.build_from_dict(
        system, {"persons": {"a": {}, "b": {}}, "household": household}
    )
    np.testing.assert_array_equal(first.get_array("GetsHelp", YEAR), [True, True])
    np.testing.assert_array_equal(second.get_array("GetsHelp", YEAR), [flag, False])
    # A builder keeps a year the next build leaves out, for the first group.
    np.testing.assert_array_equal(
        second.get_array("GetsHelp", _period(2025)), [True, False]
    )


def test_flag_of_the_only_group_does_not_spread_to_a_second_group(
    system: TaxBenefitSystem,
) -> None:
    builder = SimulationBuilder()
    home = {"parents": ["a"], "GetsHelp": {"2026": True}}
    builder.build_from_dict(
        system, {"persons": {"a": {}}, "households": {"home": home}}
    )
    homes = {"home": {"parents": ["a"]}, "away": {"parents": ["b"]}}
    with pytest.raises(ValueError, match=r"length is 1 while there are 2"):
        builder.build_from_dict(
            system, {"persons": {"a": {}, "b": {}}, "households": homes}
        )


@pytest.mark.parametrize("flags", [(True, False), (False, True)])
def test_manual_group_additions_give_the_latest_flag(
    system: TaxBenefitSystem, flags: tuple[bool, bool]
) -> None:
    builder = SimulationBuilder()
    simulation = builder.build_from_dict(
        system, {"persons": {"a": {}}, "household": {}}
    )
    household = simulation.populations["household"]
    for flag in flags:
        builder.add_group_entity(
            "persons", ["a"], household.entity, {"h": {"GetsHelp": {"2026": flag}}}
        )
    builder.finalize_variables_init(household)
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", YEAR), [flags[1], flags[1]]
    )


def test_failed_manual_addition_keeps_each_groups_flag(
    system: TaxBenefitSystem,
) -> None:
    # The second addition installs two households before its bad value stops it.
    builder = SimulationBuilder()
    simulation = builder.build_from_dict(
        system, {"persons": {"a": {}}, "household": {}}
    )
    household = simulation.populations["household"]
    builder.add_group_entity(
        "persons", ["a"], household.entity, {"h": {"GetsHelp": {"2026": True}}}
    )
    homes = {
        "h": {"parents": ["a"], "GetsHelp": {"2026": False}},
        "k": {"GetsHelp": {"2026": True, "2027": "no"}},
    }
    with pytest.raises(SituationParsingError):
        builder.add_group_entity("persons", ["a"], household.entity, homes)
    builder.finalize_variables_init(household)
    np.testing.assert_array_equal(simulation.get_array("GetsHelp", YEAR), [False, True])


def test_build_after_a_failed_build_gives_only_its_own_flags(
    system: TaxBenefitSystem,
) -> None:
    builder = SimulationBuilder()
    flags = {"PaysRent": {"2026": False}, "GetsHelp": {"2026": True, "ETERNITY": True}}
    with pytest.raises(SituationParsingError):
        builder.build_from_dict(system, {"persons": {"a": {}}, "household": flags})
    simulation = builder.build_from_dict(
        system, {"persons": {"a": {}}, "household": {"GetsHelp": {"2026": True}}}
    )
    np.testing.assert_array_equal(simulation.get_array("GetsHelp", YEAR), [True, True])
    assert simulation.get_array("PaysRent", YEAR) is None


def test_builder_keeps_a_memberless_groups_flag_one_value_long(
    system: TaxBenefitSystem,
) -> None:
    household = {"GetsHelp": {"2026": True}, "HelpAmount": {"2026": 500}}
    builder = SimulationBuilder()
    builder.build_from_dict(
        system, {"persons": {"a": {}, "b": {}}, "household": household}
    )
    assert builder.input_buffer["GetsHelp"]["2026"].tolist() == [True]
    assert builder.input_buffer["HelpAmount"]["2026"].tolist() == [500]


def _public_builder() -> types.SimpleNamespace:
    """Return a builder with only a fresh builder's public fields and methods."""
    fresh = SimulationBuilder()
    builder = types.SimpleNamespace(
        **{name: value for name, value in vars(fresh).items() if name[0] != "_"}
    )
    for name, member in vars(SimulationBuilder).items():
        if name[0] != "_" and callable(member):
            setattr(builder, name, types.MethodType(member, builder))
    return builder


@pytest.mark.parametrize(
    "situation",
    [
        {"persons": {"a": {}}},
        {"persons": {"a": {}}, "households": {"h": {"GetsHelp": {"2026": True}}}},
        {"persons": {"a": {}}, "households": {"h": {"parents": ["a"]}}},
    ],
    ids=["no_groups", "memberless", "declared"],
)
def test_builder_with_only_public_fields_still_builds(
    system: TaxBenefitSystem, situation: dict
) -> None:
    # Country tests bind the build methods to builders with fewer fields.
    builder = _public_builder()
    simulation = builder.build_from_entities(system, situation)
    flags = simulation.get_array("GetsHelp", YEAR)
    if "GetsHelp" in situation.get("households", {}).get("h", {}):
        # The memberless group and the group Core creates for "a".
        np.testing.assert_array_equal(flags, [True, True])
    else:
        assert simulation.populations["household"].count == 1
