"""A reform simulation's baseline branch uses the baseline system throughout.

The baseline branch (the current-law copy, which ``Simulation.__init__``
built and ``_build_current_law_simulation`` now builds when it is first
needed) is made with ``get_branch``, under the reform's system, and then given
the baseline's. The branch's
populations kept the reform system's entities, so they looked variables up in
the reform's system, and its holders kept the reform's ``Variable`` objects:
a variable the reform neutralized read as its default in the baseline too,
and an input variable whose default the reform changed took the reform's
default there. ``subsample``, which rebuilds the branch the same way, did the
same, and also gave the rebuilt branch a ``baseline`` of its own: the branch
it replaced, with the old population.
"""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

import numpy as np
import pytest

from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    Microsimulation,
    Simulation,
)
from policyengine_core.country_template.entities import Household, Person
from policyengine_core.country_template.variables.housing import HousingOccupancyStatus
from policyengine_core.enums import Enum
from policyengine_core.errors import VariableNotFoundError
from policyengine_core.holders import (
    Holder,
    set_input_dispatch_by_period,
    set_input_divide_by_period,
)
from policyengine_core.periods import ETERNITY, MONTH, Period, period
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation as CoreSimulation
from policyengine_core.simulations.current_law_values import export_current_law_values
from policyengine_core.variables import Variable
from tests.core.test_current_law_reads import _clone_announced_as_a_branch

if TYPE_CHECKING:
    from collections.abc import Callable


def _period(text: str) -> Period:
    result = period(text)
    assert result is not None
    return result


PERIOD = "2022-01"
JAN = _period(PERIOD)
FEB = _period("2022-02")
YEAR = _period("2022")
STATUS = "housing_occupancy_status"
BASELINE_RATE = 0.15
SALARY = [4000.0, 2500.0]
SITUATION = {
    "persons": {
        "a": {"salary": {PERIOD: SALARY[0]}},
        "b": {"salary": {PERIOD: SALARY[1]}},
        # No salary given: it takes the variable's default.
        "c": {},
    },
    "households": {"h": {"parents": ["a", "b"], "children": ["c"]}},
}
REFORM_DEFAULT_SALARY = 1000.0


class neutralize_income_tax(Reform):
    def apply(self):
        self.neutralize_variable("income_tax")


class salary(Variable):
    default_value = REFORM_DEFAULT_SALARY


class change_salary_default(Reform):
    def apply(self):
        self.update_variable(salary)


class household_salary(Variable):
    entity = Household


class move_salary_to_households(Reform):
    def apply(self):
        # ``update_variable`` matches by class name, and this module already
        # has a ``salary`` class (another reform's).
        self.update_variable(type("salary", (household_salary,), {}))


class doubled_salary(Variable):
    value_type = float
    entity = Person
    definition_period = MONTH
    label = "Salary times two"

    def formula(person, period, parameters):
        return person("salary", period) * 2


class add_doubled_salary(Reform):
    def apply(self):
        self.update_variable(doubled_salary)


def _reformed(situation: dict, reform) -> Simulation:
    return Simulation(situation=situation, reform=reform)


def _change_input(name: str, /, **attributes: object) -> type[Reform]:
    class ChangeInput(Reform):
        def apply(self) -> None:
            self.update_variable(type(name, (Variable,), attributes.copy()))

    return ChangeInput


def _baseline_of_new_simulation(reform):
    return _reformed(SITUATION, reform).baseline


def _baseline_after_subsample(reform):
    simulation = Microsimulation(reform=reform)
    simulation.subsample(n=1, seed="baseline-system", time_period="2022")
    return simulation.baseline


BASELINES = [
    pytest.param(_baseline_of_new_simulation, id="new-simulation"),
    pytest.param(_baseline_after_subsample, id="after-subsample"),
]


def _salary(baseline):
    return np.array(baseline.calculate("salary", PERIOD))


@pytest.mark.parametrize("make_baseline", BASELINES)
def test_a_variable_the_reform_neutralizes_is_calculated_in_the_baseline(
    make_baseline,
):
    baseline = make_baseline(neutralize_income_tax)
    reform = baseline.parent_branch

    np.testing.assert_allclose(
        baseline.calculate("income_tax", PERIOD), _salary(baseline) * BASELINE_RATE
    )
    assert baseline.calculate("income_tax", PERIOD).sum() > 0
    np.testing.assert_array_equal(reform.calculate("income_tax", PERIOD), 0)


def test_baseline_fills_only_missing_salaries_and_keeps_later_inputs() -> None:
    january = period(PERIOD)
    february = period("2022-02")
    assert january is not None
    assert february is not None
    simulation = _reformed(
        {
            "persons": {
                "a": {"salary": {PERIOD: 3000, "2022-02": 2000}},
                "b": {"salary": {PERIOD: REFORM_DEFAULT_SALARY}},
                "c": {},
            },
        },
        change_salary_default,
    )
    assert "baseline" not in simulation.branches
    simulation.set_input("salary", february, [10, 20, 30])
    baseline = simulation.current_law_simulation()

    np.testing.assert_array_equal(baseline.calculate("salary", february), [10, 20, 30])
    np.testing.assert_array_equal(
        baseline.calculate("salary", january), [3000, 1000, 0]
    )
    np.testing.assert_array_equal(
        simulation.calculate("salary", january), [3000, 1000, 1000]
    )


def test_baseline_divides_annual_salary_after_filling_monthly_gaps() -> None:
    simulation = _reformed(
        {
            "persons": {
                "a": {"salary": {"2022": 11000}},
                "b": {"salary": {PERIOD: 2200}},
            }
        },
        change_salary_default,
    )
    february = period("2022-02")
    assert february is not None
    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(baseline.calculate("salary", february), [1000, -200])


def _partial_january_salary() -> Simulation:
    return _reformed(
        {"persons": {"a": {"salary": {PERIOD: 3000}}, "b": {}}},
        change_salary_default,
    )


def test_baseline_divides_a_later_annual_salary_using_its_own_january() -> None:
    simulation = _partial_january_salary()
    year = period("2022")
    assert year is not None
    simulation.set_input("salary", year, [14000, 12000])

    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(_salary(baseline), [3000, 0])
    np.testing.assert_allclose(
        np.asarray(baseline.calculate("salary", FEB)), [1000, 12000 / 11], rtol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(baseline.calculate_add("salary", year)), [14000, 12000], rtol=1e-6
    )


def test_deleting_january_before_the_first_read_only_changes_the_clone() -> None:
    simulation = _partial_january_salary()
    clone = simulation.clone()
    january = period(PERIOD)
    assert january is not None
    clone.delete_arrays("salary", january)

    np.testing.assert_array_equal(_salary(clone.current_law_simulation()), [0, 0])
    np.testing.assert_array_equal(
        _salary(simulation.current_law_simulation()), [3000, 0]
    )


def test_reapplying_policy_does_not_turn_a_default_into_an_input() -> None:
    simulation = _partial_january_salary()
    simulation.apply_reform(())

    np.testing.assert_array_equal(
        _salary(simulation.current_law_simulation()), [3000, 0]
    )


@pytest.mark.parametrize("salaries", [[91, 92], [91]])
def test_replacing_populations_discards_the_old_salaries(salaries: list[int]) -> None:
    simulation = _partial_january_salary()
    replacement = Simulation(situation={"salary": salaries})
    simulation.build_from_populations(replacement.populations)
    np.testing.assert_array_equal(_salary(simulation), salaries)
    np.testing.assert_array_equal(
        _salary(simulation.current_law_simulation()), salaries
    )


def test_rebuilding_from_a_dataset_discards_the_old_household() -> None:
    simulation = _partial_january_salary()
    simulation.dataset = Microsimulation().dataset
    simulation.build_from_dataset()
    np.testing.assert_array_equal(
        _salary(simulation.current_law_simulation()), [100, 0, 200]
    )


def test_late_birth_input_preserves_datetime_units() -> None:
    reform = _change_input("birth", default_value=date(1980, 1, 1))
    simulation = _reformed({"salary": [100]}, reform)
    birth = np.array(["2000-01-01"], dtype="datetime64[ns]")
    simulation.set_input("birth", _period(ETERNITY), birth)
    for owner in (simulation, simulation.current_law_simulation()):
        np.testing.assert_array_equal(owner.calculate("age", JAN), [22])


@pytest.mark.parametrize(
    ("late", "change_default"), [(False, False), (True, False), (True, True)]
)
def test_annual_salary_uses_each_systems_input_rule(
    *, late: bool, change_default: bool
) -> None:
    attributes = {"default_value": 1000.0} if change_default else {}
    reform = _change_input(
        "salary", set_input=set_input_dispatch_by_period, **attributes
    )
    situation = {"age": [22]} if late else {"salary": {"2022": [12000]}}
    simulation = _reformed(situation, reform)
    if late:
        simulation.set_input("salary", YEAR, [12000])
    np.testing.assert_array_equal(_salary(simulation), [12000])
    np.testing.assert_array_equal(_salary(simulation.current_law_simulation()), [1000])


@pytest.mark.parametrize(
    "situation", [{"salary": [3000]}, {"persons": {"a": {"salary": 3000}}}]
)
def test_reform_end_date_does_not_hide_salary_from_current_law(situation: dict) -> None:
    simulation = _reformed(situation, _change_input("salary", end="2021-12-31"))
    np.testing.assert_array_equal(_salary(simulation), [0])
    np.testing.assert_array_equal(_salary(simulation.current_law_simulation()), [3000])


def test_extended_reform_end_date_does_not_extend_current_law() -> None:
    name = "housing_allowance"
    simulation = _reformed({name: [77]}, _change_input(name, end="2030-12-31"))
    np.testing.assert_array_equal(simulation.calculate(name, JAN), [77])
    np.testing.assert_array_equal(
        simulation.current_law_simulation().calculate(name, JAN), [0]
    )


def test_baseline_fills_salaries_off_an_axis() -> None:
    simulation = _reformed(
        {
            "persons": {"a": {}, "b": {}},
            "axes": [[{"name": "salary", "count": 2, "min": 1000, "max": 5000}]],
        },
        change_salary_default,
    )
    np.testing.assert_array_equal(
        _salary(simulation.current_law_simulation()), [1000, 0, 5000, 0]
    )


@pytest.mark.parametrize(
    "situation",
    [
        {"persons": {"a": {"income_tax": {PERIOD: 7}}}},
        # Flat inputs apply in order. February replaces its share of the year.
        {"income_tax": {"2022": 84, "2022-02": 18}},
    ],
)
def test_baseline_keeps_supplied_tax_when_reform_neutralizes_it(
    situation: dict,
) -> None:
    with pytest.warns(Warning, match="neutralized"):
        simulation = _reformed(situation, neutralize_income_tax)
    january = period(PERIOD)
    assert january is not None
    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(baseline.calculate("income_tax", january), [7])
    np.testing.assert_array_equal(simulation.calculate("income_tax", january), [0])
    assert "income_tax" in baseline.input_variables
    if "income_tax" in situation:
        np.testing.assert_array_equal(baseline.calculate("income_tax", FEB), [18])


class ExtendedStatus(Enum):
    student = "Student"
    owner = "Owner"
    tenant = "Tenant"


class ExtendStatus(Reform):
    def apply(self) -> None:
        self.update_variable(
            type(
                "housing_occupancy_status",
                (Variable,),
                {
                    "possible_values": ExtendedStatus,
                    "default_value": ExtendedStatus.tenant,
                },
            )
        )


class ReorderedStatus(Enum):
    student = "Student"
    tenant = "Tenant"
    owner = "Owner"


class AliasedStatus(Enum):
    student = "Student"
    pupil = "Student"
    owner = "Owner"
    tenant = "Tenant"


@pytest.mark.parametrize("values", [["student", "owner"], [0, 2]])
def test_enum_change_with_inherited_default_charges_both_households(
    values: list[str] | list[int],
) -> None:
    simulation = _reformed(
        {STATUS: values, "accommodation_size": [100, 100]},
        _change_input(STATUS, possible_values=ReorderedStatus),
    )
    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(baseline.calculate("housing_tax", YEAR), [1000, 1000])
    np.testing.assert_array_equal(
        baseline.calculate(STATUS, JAN, decode_enums=True), ["tenant", "owner"]
    )


def test_enum_alias_does_not_shift_the_owners_index() -> None:
    reform = _change_input(
        STATUS, possible_values=AliasedStatus, default_value=AliasedStatus.tenant
    )
    baseline = _reformed({STATUS: [1]}, reform).current_law_simulation()
    np.testing.assert_array_equal(
        baseline.calculate(STATUS, JAN, decode_enums=True), ["owner"]
    )


def test_law_encoded_input_keeps_its_own_enum_order() -> None:
    simulation = _reformed({"salary": [100, 100]}, ExtendStatus)
    values = HousingOccupancyStatus.encode(np.array(["owner", "tenant"]))
    simulation.set_input(STATUS, JAN, values)
    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(
        baseline.calculate(STATUS, JAN, decode_enums=True), ["owner", "tenant"]
    )


@pytest.mark.parametrize("perpendicular", [False, True])
def test_integral_enum_axis_points_use_reform_order(*, perpendicular: bool) -> None:
    axes = [[{"name": STATUS, "min": 0, "max": 1, "count": 2}]]
    if perpendicular:
        axes.append([{"name": "salary", "min": 0, "max": 100, "count": 2}])
    situation = {
        "persons": {"a": {}},
        "households": {"h": {"parents": ["a"]}},
        "axes": axes,
    }
    simulation = _reformed(situation, ExtendStatus)
    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(
        baseline.calculate(STATUS, JAN, decode_enums=True),
        ["tenant", "owner"] * len(axes),
    )


@pytest.mark.parametrize(
    "situation",
    [
        {"housing_occupancy_status": {PERIOD: ["student", "owner"]}},
        {"housing_occupancy_status": {PERIOD: [0, 1]}},
        {
            "persons": {"a": {}, "b": {}},
            "households": {
                "one": {"parents": ["a"], "housing_occupancy_status": "student"},
                "two": {"parents": ["b"], "housing_occupancy_status": "owner"},
            },
        },
    ],
)
def test_baseline_keeps_recognized_enum_members(situation: dict) -> None:
    simulation = _reformed(situation, ExtendStatus)
    january = period(PERIOD)
    assert january is not None
    name = "housing_occupancy_status"
    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(
        baseline.calculate(name, january, decode_enums=True), ["tenant", "owner"]
    )
    np.testing.assert_array_equal(
        simulation.calculate(name, january, decode_enums=True), ["student", "owner"]
    )


@pytest.mark.parametrize(
    "values", [["student", "owner"], [0, 1], ExtendedStatus.encode(np.array([0, 1]))]
)
def test_baseline_keeps_recognized_members_of_a_later_enum_input(
    values: list[str] | list[int] | np.ndarray,
) -> None:
    name = "housing_occupancy_status"
    simulation = _reformed({name: {PERIOD: ["owner", "tenant"]}}, ExtendStatus)
    january = period(PERIOD)
    assert january is not None
    simulation.set_input(name, january, values)

    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(
        baseline.calculate(name, january, decode_enums=True), ["tenant", "owner"]
    )


def test_an_input_default_the_reform_changes_is_the_baselines_in_the_baseline():
    situation = {
        "persons": {"a": {}, "b": {}},
        "households": {"h": {"parents": ["a", "b"]}},
    }
    reform = Simulation(situation=situation, reform=change_salary_default)
    baseline = reform.baseline

    np.testing.assert_array_equal(
        reform.calculate("salary", PERIOD), [REFORM_DEFAULT_SALARY] * 2
    )
    np.testing.assert_array_equal(baseline.calculate("salary", PERIOD), [0, 0])
    np.testing.assert_array_equal(baseline.calculate("income_tax", PERIOD), [0, 0])
    np.testing.assert_allclose(
        reform.calculate("income_tax", PERIOD),
        [REFORM_DEFAULT_SALARY * BASELINE_RATE] * 2,
    )


@pytest.mark.parametrize("make_baseline", BASELINES)
def test_the_baseline_has_nothing_for_a_variable_only_the_reform_has(
    make_baseline,
):
    baseline = make_baseline(add_doubled_salary)
    reform = baseline.parent_branch

    np.testing.assert_array_equal(
        reform.calculate("doubled_salary", PERIOD),
        2 * np.array(reform.calculate("salary", PERIOD)),
    )
    assert "doubled_salary" not in baseline.persons._holders
    assert "doubled_salary" not in baseline.input_variables
    assert all(key[0] != "doubled_salary" for key in baseline._user_input_keys)
    with pytest.raises(VariableNotFoundError):
        baseline.get_holder("doubled_salary")
    with pytest.raises(ValueError, match="does not exist"):
        baseline.calculate("doubled_salary", PERIOD)
    # The reform simulation keeps its own.
    assert "doubled_salary" in reform.persons._holders


@pytest.mark.parametrize("make_baseline", BASELINES)
@pytest.mark.parametrize(
    "reform",
    [neutralize_income_tax, change_salary_default, add_doubled_salary],
    ids=lambda reform: reform.__name__,
)
def test_the_baseline_uses_its_systems_entities_and_variables(make_baseline, reform):
    baseline = make_baseline(reform)
    system = baseline.tax_benefit_system
    entities = {
        entity.key: entity for entity in [system.person_entity, *system.group_entities]
    }

    assert system is not baseline.parent_branch.tax_benefit_system
    for key, population in baseline.populations.items():
        assert population.entity is entities[key]
        assert population.entity._tax_benefit_system is system
        for name, holder in population._holders.items():
            assert holder.variable is system.variables[name]


def test_the_baseline_drops_a_holder_built_for_another_entity():
    """A reform that moves an input to another entity.

    The reform simulation holds that variable in the other entity's
    population; a holder re-pointed at the baseline's variable there would
    sit in the wrong population, with arrays of the wrong length.
    """
    situation = {
        "persons": {"a": {}, "b": {}},
        "households": {"h": {"parents": ["a", "b"]}},
    }
    reform = Simulation(situation=situation, reform=move_salary_to_households)
    # Create the reform's household holder before the baseline branch is
    # built, so ``_bind_to_tax_benefit_system`` must drop the cross-entity
    # holder. Reading ``baseline`` builds the branch.
    reform.calculate("salary", PERIOD)
    baseline = reform.baseline

    assert "salary" in reform.household._holders
    assert "salary" not in baseline.household._holders
    for key, population in baseline.populations.items():
        for holder in population._holders.values():
            assert holder.variable.entity.key == key
    assert baseline.get_holder("salary").population is baseline.persons
    np.testing.assert_array_equal(baseline.calculate("salary", PERIOD), [0, 0])
    np.testing.assert_array_equal(baseline.calculate("income_tax", PERIOD), [0, 0])


def test_the_baselines_record_of_inputs_is_its_own():
    reform = Simulation(situation=SITUATION, reform=add_doubled_salary)

    assert reform.baseline.input_variables is not reform.input_variables
    assert reform.baseline._user_input_keys is not reform._user_input_keys
    assert "doubled_salary" in reform.tax_benefit_system.variables


def test_subsample_gives_the_rebuilt_baseline_its_own_record_of_inputs():
    simulation = Microsimulation(reform=neutralize_income_tax)

    simulation.subsample(n=1, seed="baseline-system", time_period="2022")

    assert simulation.baseline.input_variables is not simulation.input_variables
    assert simulation.baseline._user_input_keys is not simulation._user_input_keys


def test_subsample_leaves_the_baseline_without_a_baseline():
    simulation = Microsimulation(reform=neutralize_income_tax)
    assert simulation.baseline.baseline is None

    simulation.subsample(n=1, seed="baseline-system", time_period="2022")

    assert simulation.baseline.baseline is None
    assert simulation.baseline.parent_branch is simulation


@pytest.mark.parametrize("trace", [False, True])
def test_subsample_leaves_the_baseline_traced_in_its_simulation(trace):
    simulation = Microsimulation(reform=neutralize_income_tax, trace=trace)
    assert simulation.baseline.tracer is simulation.tracer

    simulation.subsample(n=1, seed="baseline-system", time_period="2022")

    assert simulation.baseline.tracer is simulation.tracer
    assert simulation.baseline.trace == trace
    # And so is a clone's copy of it.
    clone = simulation.clone()
    assert clone.baseline.tracer is clone.tracer


def test_a_reform_simulation_without_a_default_system_instance_still_builds():
    """With no instance to use, the baseline branch gets no system."""

    class SimulationWithoutInstance(CoreSimulation):
        default_tax_benefit_system = CountryTaxBenefitSystem
        default_role = "parent"
        default_calculation_period = PERIOD
        default_input_period = PERIOD

    simulation = SimulationWithoutInstance(
        situation=SITUATION, reform=neutralize_income_tax
    )

    assert simulation.baseline.tax_benefit_system is None
    np.testing.assert_array_equal(simulation.calculate("income_tax", PERIOD), 0)


@pytest.mark.parametrize("replacement", [[10, 20], [3000, 1000]])
def test_replacing_january_only_affects_current_law_until_first_read(
    replacement: list[int],
) -> None:
    simulation = _partial_january_salary()
    assert "baseline" not in simulation.branches
    original = simulation.clone()
    simulation.set_input("salary", JAN, replacement)
    np.testing.assert_array_equal(
        _salary(simulation.current_law_simulation()), replacement
    )
    simulation.set_input("salary", JAN, [23, 45])
    np.testing.assert_array_equal(
        _salary(simulation.current_law_simulation()), replacement
    )
    np.testing.assert_array_equal(_salary(original.current_law_simulation()), [3000, 0])
    rebuilt = _clone_announced_as_a_branch(simulation)
    np.testing.assert_array_equal(_salary(rebuilt.current_law_simulation()), [23, 45])


@pytest.mark.parametrize("on_clone", [True, False])
@pytest.mark.parametrize("when", [PERIOD, JAN, None])
def test_deleted_month_is_available_for_division_only_on_edited_side(
    when, *, on_clone: bool
) -> None:
    parent = _partial_january_salary()
    clone = parent.clone()
    edited, other = (clone, parent) if on_clone else (parent, clone)
    edited.delete_arrays("salary", when)
    divided = edited.clone()
    divided.set_input("salary", YEAR, [12000, 24000])
    np.testing.assert_array_equal(
        _salary(divided.current_law_simulation()), [1000, 2000]
    )
    empty = edited.current_law_simulation()
    np.testing.assert_array_equal(_salary(empty), [0, 0])
    assert "salary" not in empty.input_variables
    assert all(key[0] != "salary" for key in empty._user_input_keys)
    np.testing.assert_array_equal(_salary(other.current_law_simulation()), [3000, 0])


@pytest.mark.parametrize("name", ["salary", "income_tax"])
def test_sharing_clones_rebuild_before_and_after_parent_read(name: str) -> None:
    if name == "salary":
        parent, expected = _partial_january_salary(), [3000, 0]
    else:
        with pytest.warns(Warning, match="neutralized"):
            parent = _reformed({name: [7]}, neutralize_income_tax)
        expected = [7]
    before = _clone_announced_as_a_branch(parent)
    parent.current_law_simulation()
    after = _clone_announced_as_a_branch(parent)
    for simulation in (before, after, parent.clone()):
        baseline = simulation.current_law_simulation()
        np.testing.assert_array_equal(baseline.calculate(name, JAN), expected)


def test_neutralized_tax_can_be_deleted_but_not_overwritten() -> None:
    with pytest.warns(Warning, match="neutralized"):
        simulation = _reformed({"income_tax": [7]}, neutralize_income_tax)
    deleted = simulation.clone()
    with pytest.warns(Warning, match="neutralized"):
        simulation.set_input("income_tax", JAN, [19])
    deleted.get_holder("income_tax").delete_arrays(JAN)
    for owner, expected in ((deleted, 0), (simulation, 7)):
        baseline = owner.current_law_simulation()
        np.testing.assert_array_equal(baseline.calculate("income_tax", JAN), [expected])


def test_explicit_neutralized_tax_wins_over_supplied_current_law(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = Simulation(situation={"salary": [100]})
    monkeypatch.setattr(
        source.get_holder("income_tax").variable, "current_law_read", True
    )
    values = export_current_law_values(source, YEAR)
    with pytest.warns(Warning, match="neutralized"):
        simulation = _reformed(
            {"salary": [100], "income_tax": [7]}, neutralize_income_tax
        )
    simulation.supply_current_law_values(values)
    np.testing.assert_array_equal(
        simulation.persons.current_law("income_tax", JAN), [7]
    )
    assert simulation.supplied_current_law_value("income_tax", JAN) is None
    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(baseline.calculate("income_tax", JAN), [7])


def test_memory_usage_includes_detached_tax_once() -> None:
    with pytest.warns(Warning, match="neutralized"):
        simulation = _reformed({"income_tax": [7]}, neutralize_income_tax)
    usage = simulation.get_memory_usage(["income_tax"])
    assert usage["total_nb_bytes"] == 4
    assert usage["by_variable"]["income_tax"]["total_nb_bytes"] == 4
    assert simulation.get_memory_usage(["salary"])["total_nb_bytes"] == 0


@pytest.mark.parametrize(
    ("helper", "february"),
    [
        (set_input_divide_by_period, [1000, 12000 / 11]),
        (set_input_dispatch_by_period, [3000, 0]),
    ],
)
def test_direct_helper_uses_law_january_and_april_stays_deleted(
    helper: Callable, february: list[float]
) -> None:
    simulation = _partial_january_salary()
    holder = simulation.get_holder("salary")
    helper(holder, YEAR, np.array([14000, 12000], dtype=np.float32))
    april = JAN.offset(3)
    holder.delete_arrays(april)
    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(baseline.calculate("salary", april), [0, 0])
    np.testing.assert_allclose(np.asarray(baseline.calculate("salary", FEB)), february)
    np.testing.assert_array_equal(_salary(baseline), [3000, 0])


def test_clones_keep_their_own_february_and_share_no_edits_with_branches() -> None:
    parent = _partial_january_salary()
    child = parent.get_branch("alternative")
    child.set_input("salary", JAN, [101, 102])
    for owner, values in ((parent, [5, 6]), (parent.clone(), [7, 8])):
        owner.set_input("salary", FEB, values)
        baseline = owner.current_law_simulation()
        np.testing.assert_array_equal(baseline.calculate("salary", FEB), values)
        np.testing.assert_array_equal(_salary(baseline), [3000, 0])
    assert child.current_law_simulation() is parent.current_law_simulation()


def test_perpendicular_axes_tile_only_supplied_cells() -> None:
    simulation = _reformed(
        {
            "persons": {"a": {}, "b": {"salary": 1000}, "c": {}},
            "axes": [
                [{"name": "salary", "count": 2, "min": 1000, "max": 5000}],
                [
                    {
                        "name": "salary",
                        "period": "2022-02",
                        "count": 2,
                        "min": 10,
                        "max": 20,
                    }
                ],
            ],
        },
        change_salary_default,
    )
    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(_salary(baseline), [1000, 1000, 0, 5000, 1000, 0] * 2)
    np.testing.assert_array_equal(
        baseline.calculate("salary", FEB), [10, 0, 0] * 2 + [20, 0, 0] * 2
    )


@pytest.mark.parametrize(
    ("definition", "values", "expected"),
    [
        (
            {"value_type": str, "max_length": 16, "default_value": "tenant"},
            ["student", "owner"],
            ["tenant", "owner"],
        ),
        ({"value_type": int, "default_value": 0}, [0, 1], ["owner", "tenant"]),
    ],
)
def test_non_enum_occupancy_uses_law_names_or_law_indices(
    definition: dict, values: list, expected: list[str]
) -> None:
    class ChangeStatus(Reform):
        def apply(self) -> None:
            self.update_variable(type(STATUS, (Variable,), definition.copy()))

    simulation = _reformed({STATUS: {PERIOD: values}}, ChangeStatus)
    baseline = simulation.current_law_simulation()
    baseline.calculate("salary", JAN)
    np.testing.assert_array_equal(
        baseline.calculate(STATUS, JAN, decode_enums=True), expected
    )


@pytest.mark.parametrize("values", [["student", "owner"], [0, 1]])
def test_first_late_enum_input_sets_current_law_housing_tax(values: list) -> None:
    simulation = _reformed({"accommodation_size": {PERIOD: [100, 100]}}, ExtendStatus)
    simulation.set_input(STATUS, JAN, values)
    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(
        baseline.calculate(STATUS, JAN, decode_enums=True), ["tenant", "owner"]
    )
    np.testing.assert_array_equal(baseline.calculate("housing_tax", YEAR), [1000, 1000])


class HalfSalary(Reform):
    def apply(self) -> None:
        def formula(person, period, parameters):
            return person("salary", period) / 2

        self.update_variable(type("income_tax", (Variable,), {"formula": formula}))


@pytest.mark.parametrize(("when", "values"), [(FEB, [10, 20]), (YEAR, [14000, 26000])])
def test_second_reform_preserves_inputs_before_the_next_edit(
    when: Period, values: list[int]
) -> None:
    simulation = _reformed({"salary": [3000, 4000]}, HalfSalary)
    simulation.apply_reform((change_salary_default,))
    simulation.set_input("salary", when, values)
    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(_salary(baseline), [3000, 4000])
    np.testing.assert_array_equal(
        baseline.calculate("salary", FEB), values if when == FEB else [1000, 2000]
    )


@pytest.mark.parametrize(
    "reform", [HalfSalary, {"taxes.income_tax_rate": {"2022-01-01": 0.5}}]
)
def test_only_changed_definitions_get_private_holders(reform) -> None:
    situation = {"salary": [1000, 2000], STATUS: ["owner", "tenant"]}
    simulation = _reformed(situation, reform)
    assert simulation._current_law_inputs is not None
    assert not simulation._current_law_inputs.holders
    assert simulation._current_law_inputs.raw is None
    baseline = simulation.current_law_simulation()
    for owner, tax in ((simulation, [500, 1000]), (baseline, [150, 300])):
        np.testing.assert_array_equal(
            owner.calculate(STATUS, JAN, decode_enums=True), situation[STATUS]
        )
        np.testing.assert_array_equal(owner.calculate("income_tax", JAN), tax)


def test_empty_household_input_and_sampled_dataset_have_distinct_storage() -> None:
    empty = _reformed({"salary": {PERIOD: []}}, change_salary_default)
    np.testing.assert_array_equal(_salary(empty.current_law_simulation()), [])
    assert empty._current_law_inputs is not None
    assert "salary" in empty._current_law_inputs.holders
    sample = _baseline_after_subsample(change_salary_default)
    assert sample is not None
    np.testing.assert_array_equal(_salary(sample), [100, 0])
    assert sample.parent_branch is not None
    assert sample.parent_branch._current_law_inputs is None


class EnumSalary(Reform):
    def apply(self) -> None:
        self.update_variable(
            type(
                "salary",
                (Variable,),
                {
                    "value_type": Enum,
                    "possible_values": ExtendedStatus,
                    "default_value": ExtendedStatus.student,
                },
            )
        )


def test_affected_salary_cannot_be_reinterpreted_after_a_second_reform() -> None:
    simulation = _partial_january_salary()
    simulation.apply_reform((EnumSalary,))
    _assert_salary_refused(simulation, "definition changed")


def test_incompatible_shape_does_not_publish_a_baseline() -> None:
    simulation = _reformed({"salary": [[10], [20]]}, change_salary_default)
    _assert_salary_refused(simulation, "shape")


def test_salary_cannot_use_a_non_numeric_enum_member() -> None:
    simulation = _reformed({"salary": ["student"]}, EnumSalary)
    _assert_salary_refused(simulation, "student")


@pytest.mark.parametrize("index", [-1, 3])
def test_invalid_reform_indices_are_not_unknown_names(index: int) -> None:
    simulation = _reformed({STATUS: [index]}, ExtendStatus)
    with pytest.raises(ValueError, match=r"housing_occupancy_status.*2022-01.*index"):
        simulation.current_law_simulation()
    assert "baseline" not in simulation.branches


@pytest.mark.parametrize("delete", [False, True])
def test_correcting_invalid_status_allows_a_fresh_baseline(*, delete: bool) -> None:
    simulation = _reformed({STATUS: [3]}, ExtendStatus)
    if delete:
        with pytest.raises(ValueError, match="invalid index 3"):
            simulation.current_law_simulation()
        simulation.delete_arrays(STATUS)
    simulation.set_input(STATUS, JAN, ["owner"])
    baseline = simulation.current_law_simulation()
    np.testing.assert_array_equal(
        baseline.calculate(STATUS, JAN, decode_enums=True), ["owner"]
    )


def test_late_string_salary_cannot_publish_nan_under_current_law() -> None:
    reform = _change_input("salary", value_type=str, max_length=16, default_value="0")
    simulation = _reformed({"age": [22]}, reform)
    simulation.set_input("salary", JAN, ["nan"])
    _assert_salary_refused(simulation, "NaN")


def _monthly_salary(holder: Holder, year: Period, amount: np.ndarray) -> None:
    for month in year.get_subperiods(MONTH):
        if holder.variable.name == "income_tax":
            holder.set_input(month, amount / 12)
        holder.simulation.set_input("salary", month, amount / 12)


def _divide_in_place(holder: Holder, year: Period, amount: np.ndarray) -> None:
    amount /= 12
    for month in year.get_subperiods(MONTH):
        holder.set_input(month, amount)


@pytest.mark.parametrize(
    ("name", "handler", "edit", "expected"),
    [
        pytest.param("salary", _monthly_salary, "set", [77, 88], id="override"),
        pytest.param("salary", _monthly_salary, "delete", [0, 0], id="delete"),
        pytest.param("salary", _divide_in_place, None, [1000, 2000], id="in-place"),
        pytest.param(
            "income_tax", _monthly_salary, None, [1000, 2000], id="cross-variable"
        ),
    ],
)
def test_custom_handler_writes_replace_partial_salary_once(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    handler: Callable[[Holder, Period, np.ndarray], None],
    edit: str | None,
    expected: list[int],
) -> None:
    reform = _partial_january_salary()
    untouched = reform.clone()
    assert reform.situation_input is not None
    law = Simulation(situation=reform.situation_input)
    calls: list[CoreSimulation] = []

    def counted(holder: Holder, year: Period, amount: np.ndarray) -> None:
        calls.append(holder.simulation)
        handler(holder, year, amount)

    for simulation in (law, reform):
        monkeypatch.setattr(simulation.get_holder(name).variable, "set_input", counted)
        simulation.set_input(name, YEAR, np.array([12000, 24000], dtype=np.float32))
        if edit == "set":
            simulation.set_input("salary", JAN, [77, 88])
        elif edit == "delete":
            simulation.delete_arrays("salary", JAN)

    baseline = reform.current_law_simulation()
    np.testing.assert_array_equal(_salary(law), expected)
    np.testing.assert_array_equal(_salary(baseline), _salary(law))
    total = baseline.calculate_add("salary", YEAR)
    np.testing.assert_array_equal(total, law.calculate_add("salary", YEAR))
    if edit is None:
        np.testing.assert_array_equal(total, [12000, 24000])
    np.testing.assert_array_equal(
        _salary(untouched.current_law_simulation()), [3000, 0]
    )
    assert calls == [law, reform]


def _assert_salary_refused(simulation: CoreSimulation, reason: str) -> None:
    for _ in range(2):
        with pytest.raises(ValueError, match=reason) as error:
            simulation.current_law_simulation()
        assert "salary" in str(error.value)
        assert "2022" in str(error.value)
        assert "baseline" not in simulation.branches


@pytest.mark.parametrize("name", ["salary", "income_tax"])
def test_custom_expansion_at_construction_refuses_direct_or_nested_salary(
    name: str,
) -> None:
    class CustomExpansion(Reform):
        def apply(self) -> None:
            self.update_variable(salary)
            self.variables[name].set_input = _monthly_salary

    simulation = _reformed(
        {"persons": {"a": {name: {"2022": 12000}}, "b": {name: {"2022": 24000}}}},
        CustomExpansion,
    )
    np.testing.assert_array_equal(_salary(simulation), [1000, 2000])
    _assert_salary_refused(simulation, "construction")


def test_failed_handler_keeps_reform_writes_but_refuses_current_law() -> None:
    def fail_after_january(holder: Holder, year: Period, amount: np.ndarray) -> None:
        holder._set(year.first_month, amount / 12)
        message = "after January"
        raise RuntimeError(message)

    simulation = _partial_january_salary()
    simulation.get_holder("salary").variable.set_input = fail_after_january
    with pytest.raises(RuntimeError, match="after January"):
        simulation.set_input("salary", YEAR, np.array([12000, 24000], dtype=np.float32))
    np.testing.assert_array_equal(_salary(simulation), [1000, 2000])
    _assert_salary_refused(simulation, "failed")


def test_failed_handler_after_deletion_refuses_current_law() -> None:
    def delete_then_fail(holder: Holder, year: Period, amount: np.ndarray) -> None:
        holder.delete_arrays(year.first_month)
        message = "after deletion"
        raise RuntimeError(message)

    simulation = _partial_january_salary()
    simulation.get_holder("salary").variable.set_input = delete_then_fail
    with pytest.raises(RuntimeError, match="after deletion"):
        simulation.set_input("salary", YEAR, [12000, 24000])
    _assert_salary_refused(simulation, "failed")
