"""One memberless group gives its inputs to the groups Core creates.

When an entity declares exactly one group and it lists no members, as country
tests do with a singular key such as ``spm_unit: {receives_snap: true}``, each
person lands in a group Core creates. Core 3.49.19 gave those groups the
declared group's numbers but left their flags at the default. These tests
check that both reach every created group, and that flags stay where they
were set in every other case. A builder reused after an axis expansion keeps
Core 3.49.19's flags. The builder's input buffer never holds the copies: they
exist only in what finalization writes to the simulation.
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


def test_rebuild_with_retained_axis_ids_keeps_declared_flag(
    system: TaxBenefitSystem,
) -> None:
    # The first build's axis leaves household IDs ["a0", "h0"] on the builder,
    # so the declared group "h0" sits after the group Core creates for "a0".
    # A builder that keeps an earlier axis expansion copies nothing.
    builder = SimulationBuilder()
    households = {"a": {"parents": ["a"]}, "h": {}}
    situation = {"persons": {"a": {}}, "households": households, "axes": [[ZERO]]}
    builder.build_from_dict(system, situation)
    situation = {
        "persons": {"a0": {}},
        "households": {"h0": {"GetsHelp": {"2026": True}}},
    }
    simulation = builder.build_from_dict(system, situation)
    np.testing.assert_array_equal(simulation.get_array("GetsHelp", YEAR), [False, True])


def test_rebuild_after_axis_keeps_core_3_49_19_flags(
    system: TaxBenefitSystem,
) -> None:
    builder = SimulationBuilder()
    households = {"h": {"GetsHelp": {"2026": False}}, "k": {}}
    situation = {"persons": {"a": {}}, "households": households, "axes": [[TWO]]}
    builder.build_from_dict(system, situation)
    persons = {"a0": {}, "a1": {}}
    households = {"h0": {"GetsHelp": {"2026": True}}}
    simulation = builder.build_from_dict(
        system, {"persons": persons, "households": households}
    )
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", YEAR),
        [True, False, False, True, False, False],
    )


def test_rebuild_after_axis_leaves_other_groups_alone(
    system: TaxBenefitSystem,
) -> None:
    builder = SimulationBuilder()
    households = {
        "h": {},
        "a": {"GetsHelp": {"2026": False}},
        "q": {"parents": ["a", "b"]},
    }
    situation = {"persons": {"a": {}, "b": {}}, "households": households}
    builder.build_from_dict(system, {**situation, "axes": [[ZERO]]})
    persons = {"a0": {}, "b0": {}}
    households = {"h0": {"GetsHelp": {"2026": True}}}
    simulation = builder.build_from_dict(
        system, {"persons": persons, "households": households}
    )
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", YEAR), [True, False, False]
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


def test_flag_axis_on_the_declared_group_reaches_created_groups(
    system: TaxBenefitSystem,
) -> None:
    # Each cell's created group takes that cell's declared value, so the
    # axis varies the flag of "a"'s household too.
    axis = {"name": "GetsHelp", "period": "2026", "min": 0, "max": 1, "count": 2}
    situation = {
        "persons": {"a": {}},
        "household": {"GetsHelp": {"2026": True}},
        "axes": [[{**axis, "index": 0}]],
    }
    simulation = SimulationBuilder().build_from_dict(system, situation)
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", YEAR), [False, False, True, True]
    )


def test_reused_builder_keeps_copied_flags_out_of_the_next_build(
    system: TaxBenefitSystem,
) -> None:
    # The second build's created group belongs to "b", not to the "a" whose
    # household the first build copied the flag to.
    builder = SimulationBuilder()
    household = {"GetsHelp": {"2026": True}}
    first = builder.build_from_dict(
        system, {"persons": {"a": {}}, "household": household}
    )
    household = {"parents": ["a"], "GetsHelp": {"2026": False}}
    second = builder.build_from_dict(
        system, {"persons": {"a": {}, "b": {}}, "household": household}
    )
    np.testing.assert_array_equal(first.get_array("GetsHelp", YEAR), [True, True])
    np.testing.assert_array_equal(second.get_array("GetsHelp", YEAR), [False, False])


def test_builder_keeps_axis_values_but_not_copies_of_an_expanded_flag(
    system: TaxBenefitSystem,
) -> None:
    axis = {"name": "GetsHelp", "period": "2026", "min": 0, "max": 1, "count": 2}
    situation = {
        "persons": {"a": {}},
        "household": {"GetsHelp": {"2026": True}},
        "axes": [[{**axis, "index": 0}]],
    }
    builder = SimulationBuilder()
    simulation = builder.build_from_dict(system, situation)
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", YEAR), [False, False, True, True]
    )
    # Core 3.49.19 keeps the axis expansion of the given flags.
    np.testing.assert_array_equal(
        builder.input_buffer["GetsHelp"]["2026"], [False, False, True, False]
    )


def test_builder_keeps_given_flag_written_with_two_spellings_of_a_year(
    system: TaxBenefitSystem,
) -> None:
    household = {"GetsHelp": {"2026": True, "year:2026": True}}
    builder = SimulationBuilder()
    simulation = builder.build_from_dict(
        system, {"persons": {"a": {}}, "household": household}
    )
    np.testing.assert_array_equal(simulation.get_array("GetsHelp", YEAR), [True, True])
    np.testing.assert_array_equal(
        builder.input_buffer["GetsHelp"]["2026"], [True, False]
    )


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


def test_manual_group_additions_copy_the_latest_flag(
    system: TaxBenefitSystem,
) -> None:
    builder = SimulationBuilder()
    simulation = builder.build_from_dict(
        system, {"persons": {"a": {}}, "household": {}}
    )
    household = simulation.populations["household"]
    for flag in (True, False):
        builder.add_group_entity(
            "persons", ["a"], household.entity, {"h": {"GetsHelp": {"2026": flag}}}
        )
    builder.finalize_variables_init(household)
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", YEAR), [False, False]
    )


def test_failed_build_restores_the_flag_record(system: TaxBenefitSystem) -> None:
    builder = SimulationBuilder()
    before = builder._lone_flags
    axis = {"name": "HelpAmount", "period": "2026", "count": 2, "min": 0, "max": 1}
    situation = {
        "persons": {"a": {}},
        "household": {"GetsHelp": {"2026": True}},
        "axes": [[axis, dict(axis)]],
    }
    # The household's flag is recorded before the duplicate axes fail.
    with pytest.raises(ValueError, match="Duplicate axes"):
        builder.build_from_dict(system, situation)
    assert builder._lone_flags == before


def test_manual_add_after_a_failed_build_copies_the_flag(
    system: TaxBenefitSystem,
) -> None:
    builder = SimulationBuilder()
    simulation = builder.build_from_dict(
        system, {"persons": {"a": {}}, "household": {}}
    )
    flags = {"GetsHelp": {"2026": True, "ETERNITY": True}}
    with pytest.raises(SituationParsingError):
        builder.build_from_dict(system, {"persons": {"a": {}}, "household": flags})
    household = simulation.populations["household"]
    builder.add_group_entity(
        "persons", ["a"], household.entity, {"h": {"GetsHelp": {"2026": True}}}
    )
    builder.finalize_variables_init(household)
    np.testing.assert_array_equal(simulation.get_array("GetsHelp", YEAR), [True, True])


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
