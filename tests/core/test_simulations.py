import importlib.metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import policyengine_core.simulations.simulation as simulation_module
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.country_template import Simulation as CountryTemplateSimulation
from policyengine_core.country_template.entities import Person
from policyengine_core.country_template.situation_examples import single
from policyengine_core.data import Dataset
from policyengine_core.model_api import Variable
from policyengine_core.parameters import Parameter, ParameterNode
from policyengine_core.periods import MONTH, YEAR, Instant, Period, period
from policyengine_core.populations import ADD, DIVIDE, Population
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.simulations.simulation_macro_cache import (
    SimulationMacroCache,
)
from policyengine_core.variables import QuantityType


def _abolition_simulation(
    variable: str,
    start: Instant,
    stop: Instant,
    *,
    dataset: type[Dataset] | None = None,
    abolished: bool = True,
) -> simulation_module.Simulation:
    monthly_benefits = ["basic_income"]

    class AnnualBenefit(Variable):
        value_type = float
        entity = Person
        definition_period = YEAR
        label = "Annual basic income"
        adds = monthly_benefits

    system = CountryTaxBenefitSystem()
    system.add_variable(AnnualBenefit)
    assert system.parameters is not None
    system.parameters.add_child("gov", ParameterNode("gov", data={}))
    system.add_abolition_parameters()
    switch = system.parameters.get_child("gov.abolitions").children[variable]
    assert isinstance(switch, Parameter)
    if abolished:
        switch.update(start=start, stop=stop, value=True)
    if dataset is not None:
        return CountryTemplateSimulation(tax_benefit_system=system, dataset=dataset)
    return SimulationBuilder().build_default_simulation(system)


@pytest.mark.parametrize("variable", ["basic_income", "AnnualBenefit"])
def test_annual_sum_checks_abolition_for_each_month(variable: str) -> None:
    year = period(2026)
    assert year is not None
    months = year.get_subperiods(MONTH)
    # Pay the month number so the two halves have different totals.
    for abolished, expected in ((months, 0), (months[6:], 21), (months[:6], 57)):
        simulation = _abolition_simulation(
            "basic_income", abolished[0].start, abolished[-1].stop
        )
        for month in months:
            simulation.set_input("basic_income", month, [month.start.month])

        total = simulation.calculate(variable, year)
        np.testing.assert_array_equal(
            total, simulation.calculate_add("basic_income", year)
        )
        np.testing.assert_array_equal(total, [expected])
        # A cached sum still includes active months after an abolished January.
        np.testing.assert_array_equal(
            simulation.calculate("basic_income", year), [expected]
        )


def test_abolition_applies_to_twelve_month_input_stored_as_year() -> None:
    months = period("month:2026-01:12")
    assert months is not None
    year = months.this_year
    simulation = _abolition_simulation("basic_income", year.start, year.stop)
    simulation.set_input("basic_income", months, [1200])

    np.testing.assert_array_equal(simulation.calculate("basic_income", months), [0])
    np.testing.assert_array_equal(simulation.calculate_add("basic_income", year), [0])
    np.testing.assert_array_equal(simulation.calculate("basic_income", year), [0])


@pytest.mark.parametrize("route", ["input", "calculate", "calculate_divide"])
def test_abolition_applies_to_exact_month_input(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    july = period("2026-07")
    assert july is not None
    simulation = _abolition_simulation("AnnualBenefit", july.start, july.stop)

    def supply_july(person: Population, year: Period) -> np.ndarray:
        person.simulation.set_input("AnnualBenefit", year.first_month.offset(6), [123])
        return np.array([1200.0])

    class AnnualBenefit(Variable):
        value_type = float
        entity = Person
        definition_period = YEAR
        label = "Annual benefit with a July override"

        formula = supply_july

    system = simulation.tax_benefit_system
    system.replace_variable(AnnualBenefit)
    monkeypatch.setattr(system.get_variable("AnnualBenefit"), "set_input", None)
    if route == "input":
        simulation.set_input("AnnualBenefit", july, [123])
    calculate = (
        simulation.calculate_divide
        if route == "calculate_divide"
        else simulation.calculate
    )
    for _ in range(2):
        np.testing.assert_array_equal(calculate("AnnualBenefit", july), [0])
    holder = simulation.get_holder("AnnualBenefit")
    np.testing.assert_array_equal(holder.get_array(july), [123])
    np.testing.assert_array_equal(simulation.calculate("AnnualBenefit", july), [0])


@pytest.mark.parametrize(
    "consumers",
    [(), ("First", "Second"), ("Second", "First")],
    ids=["direct", "first-second", "second-first"],
)
@pytest.mark.parametrize(
    ("option", "supplied", "abolished"),
    [(ADD, 600, True), (DIVIDE, 100, True), (ADD, 789, False), (DIVIDE, 123, False)],
)
def test_repeated_options_respect_formula_input(
    option: str, supplied: int, consumers: tuple[str, ...], *, abolished: bool
) -> None:
    july = period("2026-07")
    assert july is not None
    year = july.this_year
    if option == ADD:
        name, target = "basic_income", year
        start, stop = year.start, july.last_month.stop
    else:
        name, target = "AnnualBenefit", july
        start, stop = july.start, year.stop
    simulation = _abolition_simulation(name, start, stop, abolished=abolished)
    system = simulation.tax_benefit_system

    def source(person: Population, source_period: Period) -> np.ndarray:
        if option == DIVIDE or source_period.start.month == 12:
            person.simulation.set_input(name, target, [supplied])
        return person.filled_array(100.0 if option == ADD else 1200.0)

    def read(person: Population, requested: Period) -> np.ndarray:
        return np.asarray(person(name, requested, options=[option]))

    attributes = {
        "value_type": float,
        "entity": Person,
        "label": name,
        "definition_period": MONTH if option == ADD else YEAR,
        "set_input": None,
        "formula": source,
    }
    system.replace_variable(type(name, (Variable,), attributes))
    if consumers:
        for consumer in ("First", "Second"):
            reader = {
                "value_type": float,
                "entity": Person,
                "label": consumer,
                "definition_period": target.unit,
                "formula": read,
            }
            system.add_variable(type(consumer, (Variable,), reader))
        results = [simulation.calculate(consumer, target) for consumer in consumers]
    else:
        calculate = (
            simulation.calculate_add if option == ADD else simulation.calculate_divide
        )
        results = [calculate(name, target) for _ in range(2)]

    expected = 0 if abolished else supplied
    np.testing.assert_array_equal(results, [[expected], [expected]])
    np.testing.assert_array_equal(
        simulation.get_holder(name).get_array(target), [supplied]
    )


def test_annual_stock_checks_december_abolition() -> None:
    december = period("2026-12")
    assert december is not None
    year = december.this_year
    for abolished, expected in ((december, 0), (year.first_month, 42)):
        simulation = _abolition_simulation("age", abolished.start, abolished.stop)
        simulation.set_input("age", december, [42])
        np.testing.assert_array_equal(simulation.calculate("age", year), [expected])


@pytest.mark.parametrize(
    ("quantity", "amount", "expected"),
    [(QuantityType.FLOW, 1200, 100), (QuantityType.STOCK, 42, 42)],
)
def test_july_uses_annual_switch_before_prerequisite(
    quantity: str, amount: int, expected: int
) -> None:
    july = period("2026-07")
    assert july is not None
    year = july.this_year
    for start, stop, value in (
        (july.start, year.stop, expected),
        (year.start, july.last_month.stop, 0),
        (year.start, year.stop, 0),
    ):
        simulation = _abolition_simulation("AnnualBenefit", start, stop)
        variable = simulation.tax_benefit_system.get_variable("AnnualBenefit")
        variable.quantity_type = quantity
        variable.requires_computation_after = "salary"
        if value:
            with pytest.raises(ValueError, match="requires salary"):
                simulation.calculate("AnnualBenefit", july)
            simulation.calculate("salary", july)
        simulation.set_input("AnnualBenefit", year, [amount])

        np.testing.assert_array_equal(
            simulation.calculate("AnnualBenefit", july), [value]
        )
        share = amount / 12 if value else 0
        np.testing.assert_array_equal(
            simulation.calculate_divide("AnnualBenefit", july), [share]
        )
        np.testing.assert_array_equal(
            simulation.calculate("AnnualBenefit", july), [value]
        )


def test_monthly_prerequisite_only_applies_to_active_months() -> None:
    year = period(2026)
    assert year is not None
    for stop in (year.first_month.stop, year.stop):
        simulation = _abolition_simulation("basic_income", year.start, stop)
        variable = simulation.tax_benefit_system.get_variable("basic_income")
        variable.requires_computation_after = "salary"
        if stop != year.stop:
            with pytest.raises(ValueError, match="requires salary"):
                simulation.calculate("basic_income", year)
            continue
        np.testing.assert_array_equal(simulation.calculate("basic_income", year), [0])
        np.testing.assert_array_equal(
            simulation.calculate_add("basic_income", year), [0]
        )
        np.testing.assert_array_equal(simulation.calculate("basic_income", year), [0])


@pytest.mark.parametrize("abolished_first", [False, True])
def test_annual_sum_ignores_macro_cache_across_abolitions(
    tmp_path: Path, *, abolished_first: bool
) -> None:
    class OnePerson(Dataset):
        name = "one_person"
        label = "One person"
        file_path = tmp_path / "one_person.h5"
        data_format = Dataset.ARRAYS
        time_period = "2026"

    OnePerson().save_dataset(
        {
            "person_id": np.array([1]),
            "household_id": np.array([1]),
            "person_household_id": np.array([1]),
            "person_household_role": np.array([0]),
            "basic_income": np.array([1200.0]),
        }
    )
    year = period(2026)
    assert year is not None
    for abolished in (abolished_first, not abolished_first):
        simulation = _abolition_simulation(
            "basic_income",
            year.start,
            year.stop,
            dataset=OnePerson,
            abolished=abolished,
        )
        variable = simulation.tax_benefit_system.get_variable("basic_income")
        variable.exhaustive_parameter_dependencies = []
        simulation.macro_cache_read = True
        np.testing.assert_array_equal(
            simulation.calculate("basic_income", year), [0 if abolished else 1200]
        )

    assert not (
        tmp_path / "one_person_variable_cache" / "basic_income_2026_default.h5"
    ).exists()


def test_calculate_full_tracer(tax_benefit_system):
    simulation = SimulationBuilder().build_default_simulation(tax_benefit_system)
    simulation.trace = True
    simulation.calculate("income_tax", "2017-01")

    income_tax_node = simulation.tracer.trees[0]
    assert income_tax_node.name == "income_tax"
    assert str(income_tax_node.period) == "2017-01"
    assert income_tax_node.value == 0

    salary_node = income_tax_node.children[0]
    assert salary_node.name == "salary"
    assert str(salary_node.period) == "2017-01"


def test_get_entity_not_found(tax_benefit_system):
    simulation = SimulationBuilder().build_default_simulation(tax_benefit_system)
    assert simulation.get_entity(plural="no_such_entities") is None


def test_clone(tax_benefit_system):
    simulation = SimulationBuilder().build_from_entities(
        tax_benefit_system,
        {
            "persons": {
                "bill": {"salary": {"2017-01": 3000}},
            },
            "households": {"household": {"parents": ["bill"]}},
        },
    )

    simulation_clone = simulation.clone()
    assert simulation != simulation_clone

    for entity_id, entity in simulation.populations.items():
        assert entity != simulation_clone.populations[entity_id]

    assert simulation.persons != simulation_clone.persons

    salary_holder = simulation.person.get_holder("salary")
    salary_holder_clone = simulation_clone.person.get_holder("salary")

    assert salary_holder != salary_holder_clone
    assert salary_holder_clone.simulation == simulation_clone
    assert salary_holder_clone.population == simulation_clone.persons


@pytest.mark.parametrize(("fractional_delta", "whole_delta"), [(0.5, 1), (-0.5, -1.0)])
def test_integer_input_requires_whole_delta(
    tax_benefit_system, fractional_delta, whole_delta
):
    simulation = SimulationBuilder().build_default_simulation(tax_benefit_system)
    month = period("2017-01")
    assert month is not None
    simulation.set_input("age", month, [1])

    with pytest.raises(ValueError, match="'age' requires an integer delta"):
        simulation.derivative("age", "age", month, delta=fractional_delta)

    np.testing.assert_array_equal(
        simulation.derivative("age", "age", month, delta=whole_delta), [1.0]
    )


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(float).nmant,
    reason="numpy.longdouble has no extra precision on this platform",
)
@pytest.mark.parametrize(
    "delta",
    [np.longdouble("0.999999999999999999"), np.longdouble("-0.999999999999999999")],
)
def test_integer_input_rejects_fractional_longdouble(tax_benefit_system, delta):
    simulation = SimulationBuilder().build_default_simulation(tax_benefit_system)
    month = period("2017-01")
    assert month is not None
    simulation.set_input("age", month, [1])

    with pytest.raises(ValueError, match="'age' requires an integer delta"):
        simulation.derivative("age", "age", month, delta=delta)


@pytest.mark.parametrize("calculation_period", [period("2017"), period("2017-01")])
def test_derivative_with_unknown_input(tax_benefit_system, calculation_period):
    simulation = SimulationBuilder().build_default_simulation(tax_benefit_system)

    with pytest.raises(
        ValueError, match=r"\AVariable no_such_derivative_input does not exist\.\Z"
    ):
        simulation.derivative(
            "salary", "no_such_derivative_input", calculation_period, delta=1
        )


def test_get_memory_usage(tax_benefit_system):
    simulation = SimulationBuilder().build_from_entities(tax_benefit_system, single)
    simulation.calculate("disposable_income", "2017-01")
    memory_usage = simulation.get_memory_usage(variables=["salary"])
    assert memory_usage["total_nb_bytes"] > 0
    assert len(memory_usage["by_variable"]) == 1


def test_macro_cache(tax_benefit_system):
    simulation = SimulationBuilder().build_from_entities(tax_benefit_system, single)

    cache = SimulationMacroCache(tax_benefit_system)
    assert cache.core_version == importlib.metadata.version("policyengine-core")
    assert cache.country_version == "0.0.0"

    cache.set_cache_path(
        parent_path="tests/core",
        dataset_name="test_dataset",
        variable_name="test_variable",
        period="2020",
        branch_name="test_branch",
    )
    cache.set_cache_value(
        cache_file_path=cache.cache_file_path,
        value=np.array([1, 2, 3], dtype=np.float32),
    )
    assert cache.get_cache_path() == Path(
        "tests/core/test_dataset_variable_cache/test_variable_2020_test_branch.h5"
    )
    assert np.array_equal(
        cache.get_cache_value(cache.cache_file_path),
        np.array([1, 2, 3], dtype=np.float32),
    )
    cache.clear_cache(cache.cache_folder_path)
    assert not cache.cache_folder_path.exists()


def test_calculate_without_macro_cache_does_not_build_macro_cache(
    tax_benefit_system, monkeypatch
):
    class UnexpectedSimulationMacroCache:
        def __init__(self, tax_benefit_system):
            raise AssertionError(
                "SimulationMacroCache should not be constructed when "
                "macro cache reads are disabled"
            )

    monkeypatch.setattr(
        simulation_module,
        "SimulationMacroCache",
        UnexpectedSimulationMacroCache,
    )

    simulation = SimulationBuilder().build_default_simulation(tax_benefit_system)

    simulation.calculate("income_tax", "2017-01")


class formula_component_for_safe_export(Variable):
    value_type = float
    entity = Person
    definition_period = MONTH
    label = "Formula component for safe export tests."

    def formula(person, period):
        return person("salary", period) * 0


class pseudo_input_for_safe_export(Variable):
    value_type = float
    entity = Person
    definition_period = MONTH
    label = "Pseudo-input for safe export tests."
    adds = ["formula_component_for_safe_export"]


def _safe_export_dataset(dataframe):
    return Dataset.from_dataframe(dataframe, "2022-01")


def _safe_export_simulation(isolated_tax_benefit_system):
    isolated_tax_benefit_system.add_variable(formula_component_for_safe_export)
    isolated_tax_benefit_system.add_variable(pseudo_input_for_safe_export)

    dataframe = pd.DataFrame(
        {
            "person_id__2022": [0],
            "household_id__2022": [0],
            "person_household_id__2022": [0],
            "person_household_role__2022": ["parent"],
            "household_weight__2022": [1.0],
            "salary__2022-01": [0.0],
            "pseudo_input_for_safe_export__2022-01": [999.0],
        }
    )
    return CountryTemplateSimulation(
        tax_benefit_system=isolated_tax_benefit_system,
        dataset=_safe_export_dataset(dataframe),
    )


def test__given_pseudo_input_in_dataset__then_input_dataframe_excludes_it(
    isolated_tax_benefit_system,
):
    # Given
    simulation = _safe_export_simulation(isolated_tax_benefit_system)

    assert simulation.calculate("pseudo_input_for_safe_export", "2022-01")[0] == 999.0

    # When
    dataframe = simulation.to_input_dataframe()
    reloaded = CountryTemplateSimulation(
        tax_benefit_system=isolated_tax_benefit_system,
        dataset=_safe_export_dataset(dataframe),
    )

    # Then
    assert "salary__2022-01" in dataframe.columns
    assert "pseudo_input_for_safe_export__2022-01" not in dataframe.columns
    assert "salary" in simulation.true_input_variables
    assert "pseudo_input_for_safe_export" not in simulation.true_input_variables
    assert (
        "pseudo_input_for_safe_export__2022-01"
        in simulation.to_input_dataframe(include_computed_variables=True).columns
    )
    assert reloaded.calculate("pseudo_input_for_safe_export", "2022-01")[0] == 0.0


def test__given_pseudo_input_in_dataset__then_input_dict_h5_round_trip_excludes_it(
    isolated_tax_benefit_system, tmp_path
):
    # Given
    simulation = _safe_export_simulation(isolated_tax_benefit_system)
    exported_data = simulation.to_input_dict()
    h5_path = tmp_path / "safe_export.h5"

    class SafeExportDataset(Dataset):
        name = "safe_export"
        label = "Safe export"
        file_path = h5_path
        data_format = Dataset.TIME_PERIOD_ARRAYS

    # When
    SafeExportDataset().save_dataset(exported_data)
    reloaded = CountryTemplateSimulation(
        tax_benefit_system=isolated_tax_benefit_system,
        dataset=Dataset.from_file(h5_path),
    )

    # Then
    assert "salary" in exported_data
    assert "pseudo_input_for_safe_export" not in exported_data
    assert "pseudo_input_for_safe_export" in simulation.to_input_dict(
        include_computed_variables=True
    )
    assert reloaded.calculate("pseudo_input_for_safe_export", "2022-01")[0] == 0.0


def test__given_branch_inherits_dataset_inputs__then_safe_exports_include_them(
    isolated_tax_benefit_system,
):
    # Given
    simulation = _safe_export_simulation(isolated_tax_benefit_system)
    branch = simulation.get_branch("reform")

    assert branch.calculate("salary", "2022-01")[0] == 0.0

    # When
    dataframe = branch.to_input_dataframe()
    exported_data = branch.to_input_dict()

    # Then
    assert "person_id__ETERNITY" in dataframe.columns
    assert "household_id__ETERNITY" in dataframe.columns
    assert "household_weight__2022" in dataframe.columns
    assert "salary__2022-01" in dataframe.columns
    assert "pseudo_input_for_safe_export__2022-01" not in dataframe.columns
    assert "salary" in exported_data
    assert "pseudo_input_for_safe_export" not in exported_data
    assert "salary" in branch.true_input_variables


def test__given_situation_simulation__then_untouched_variables_have_no_holders(
    isolated_tax_benefit_system,
):
    situation = {
        "persons": {"Alicia": {"salary": {"2022-01": 1000}}},
        "households": {"_": {"parents": ["Alicia"]}},
    }

    built = SimulationBuilder().build_from_dict(isolated_tax_benefit_system, situation)
    simulation = CountryTemplateSimulation(
        tax_benefit_system=isolated_tax_benefit_system,
        situation=situation,
    )
    cloned = simulation.clone()

    for sim in (built, simulation, cloned):
        assert sim.input_variables == ["salary"]
        assert set(sim.persons._holders) == {"salary"}
        assert sim.household._holders == {}
        assert "income_tax" not in sim.persons._holders
        assert "rent" not in sim.household._holders


def test__given_dataset_simulation__then_untouched_variables_have_no_holders(
    isolated_tax_benefit_system,
):
    simulation = _safe_export_simulation(isolated_tax_benefit_system)

    assert "salary" in simulation.input_variables
    assert "income_tax" not in simulation.persons._holders
    assert "rent" not in simulation.household._holders


def test__given_reform_removing_input_variable__then_init_excludes_it_without_allocating_holders(
    isolated_tax_benefit_system,
):
    from policyengine_core.reforms import Reform

    class DropSalaryReform(Reform):
        def apply(self):
            del self.variables["salary"]

    situation = {
        "persons": {"Alicia": {"salary": {"2022-01": 1000}, "age": {"2022-01": 30}}},
        "households": {"_": {"parents": ["Alicia"]}},
    }

    simulation = CountryTemplateSimulation(
        tax_benefit_system=isolated_tax_benefit_system,
        situation=situation,
        reform=DropSalaryReform,
    )

    assert simulation.input_variables == ["age"]
    assert "income_tax" not in simulation.persons._holders
    assert "rent" not in simulation.household._holders


def test__given_dataset_simulation__then_input_variables_preserve_system_order(
    isolated_tax_benefit_system,
):
    system_variables = list(isolated_tax_benefit_system.variables)
    dataframe = pd.DataFrame(
        {
            "household_weight__2022": [1.0],
            "rent__2022-01": [1200.0],
            "salary__2022-01": [500.0],
            "age__2022-01": [30],
            "person_household_role__2022": ["parent"],
            "person_household_id__2022": [0],
            "household_id__2022": [0],
            "person_id__2022": [0],
        }
    )
    simulation = CountryTemplateSimulation(
        tax_benefit_system=isolated_tax_benefit_system,
        dataset=_safe_export_dataset(dataframe),
    )

    expected_names = {
        "person_id",
        "household_id",
        "person_household_id",
        "person_household_role",
        "household_weight",
        "salary",
        "age",
        "rent",
    }
    expected_order = [name for name in system_variables if name in expected_names]
    assert simulation.input_variables == expected_order
    assert "income_tax" not in simulation.persons._holders
    assert "accommodation_size" not in simulation.household._holders


def test__given_prepopulated_populations__then_input_variables_include_their_inputs(
    isolated_tax_benefit_system,
):
    situation = {
        "persons": {"Alicia": {"salary": {"2022-01": 1000}, "age": {"2022-01": 30}}},
        "households": {"_": {"parents": ["Alicia"]}},
    }
    built = SimulationBuilder().build_from_dict(isolated_tax_benefit_system, situation)

    # Fresh Simulation given pre-filled populations has an empty _user_input_keys
    # of its own, so __init__ must still discover existing holder inputs.
    simulation = CountryTemplateSimulation(
        tax_benefit_system=isolated_tax_benefit_system,
        populations=built.populations,
    )

    expected_order = [
        name
        for name in isolated_tax_benefit_system.variables
        if name in {"salary", "age"}
    ]
    assert simulation.input_variables == expected_order
    assert "income_tax" not in simulation.persons._holders
    assert "rent" not in simulation.household._holders


def test__given_reform_moving_input_variable_entity__then_init_excludes_it_without_allocating_holders(
    isolated_tax_benefit_system,
):
    from policyengine_core.country_template.entities import Household
    from policyengine_core.reforms import Reform

    class MoveSalaryToHousehold(Reform):
        def apply(self):
            class salary(Variable):
                entity = Household

            self.update_variable(salary)

    situation = {
        "persons": {"Alicia": {"salary": {"2022-01": 1000}, "age": {"2022-01": 30}}},
        "households": {"_": {"parents": ["Alicia"]}},
    }

    simulation = CountryTemplateSimulation(
        tax_benefit_system=isolated_tax_benefit_system,
        situation=situation,
        reform=MoveSalaryToHousehold,
    )

    assert simulation.input_variables == ["age"]
    assert "salary" not in simulation.household._holders
    assert "income_tax" not in simulation.persons._holders
    assert "rent" not in simulation.household._holders


def test__given_simulation_without_user_input_keys__then_build_from_dict_leaves_input_variables_empty(
    isolated_tax_benefit_system,
):
    from policyengine_core.simulations import Simulation

    class CustomInitSimulation(Simulation):
        def __init__(self, tax_benefit_system):
            self.tax_benefit_system = tax_benefit_system
            self.build_from_populations(tax_benefit_system.instantiate_entities())

    simulation = CustomInitSimulation(isolated_tax_benefit_system)
    situation = {
        "persons": {"Alicia": {"income_tax": {"2022-01": None}}},
        "households": {"_": {"parents": ["Alicia"]}},
    }

    built = SimulationBuilder().build_from_dict(
        isolated_tax_benefit_system, situation, simulation=simulation
    )

    assert built is simulation
    assert not hasattr(built, "_user_input_keys")
    assert built.input_variables == []
