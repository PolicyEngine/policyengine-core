import importlib.metadata
import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from numpy.typing import ArrayLike

import policyengine_core.simulations.simulation as simulation_module
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.country_template import Simulation as CountryTemplateSimulation
from policyengine_core.country_template.entities import Household, Person
from policyengine_core.country_template.reforms.add_new_tax import has_car, new_tax
from policyengine_core.country_template.situation_examples import single
from policyengine_core.data import Dataset
from policyengine_core.errors import PeriodMismatchError, SituationParsingError
from policyengine_core.model_api import Variable
from policyengine_core.parameters import Parameter, ParameterNode
from policyengine_core.periods import ETERNITY, MONTH, YEAR, Instant, Period, period
from policyengine_core.populations import ADD, DIVIDE, GroupPopulation, Population
from policyengine_core.reforms import Reform
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.simulations import (
    _simulation_cached_calculation as cached_calculation_module,
)
from policyengine_core.simulations import _simulation_calculation as calculation_module
from policyengine_core.simulations.dependency_record import DependencyKey
from policyengine_core.simulations.simulation_macro_cache import (
    SimulationMacroCache,
)
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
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


def _option_simulation(
    option: str,
    supplied: int,
    *,
    abolished: bool = False,
    consumers: bool = False,
    supply_year: bool = False,
) -> tuple[simulation_module.Simulation, str, Period]:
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
        if supply_year:
            person.simulation.set_input(name, year, [1200])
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
    return simulation, name, target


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
    simulation, name, target = _option_simulation(
        option, supplied, abolished=abolished, consumers=bool(consumers)
    )
    if consumers:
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


def test_divide_input_after_branch_purge() -> None:
    simulation, name, july = _option_simulation(DIVIDE, 123)
    branch = simulation.get_branch("named")
    np.testing.assert_array_equal(branch.calculate_divide(name, july), [123])
    branch.invalidate_cache_entry(name, july)
    branch.purge_cache_of_invalid_values()
    assert branch.get_array(name, july) is None
    np.testing.assert_array_equal(branch.calculate_divide(name, july), [100])


def test_divide_input_on_neutralized_clone() -> None:
    simulation, name, july = _option_simulation(DIVIDE, 123)
    np.testing.assert_array_equal(simulation.calculate_divide(name, july), [123])
    branch = simulation.get_branch("neutral", clone_system=True)
    branch.tax_benefit_system.neutralize_variable(name)
    branch.drop_computed_arrays()
    np.testing.assert_array_equal(branch.calculate(name, july), [0])
    np.testing.assert_array_equal(branch.calculate_divide(name, july), [0])


def test_divide_input_after_reform_replay() -> None:
    simulation, name, july = _option_simulation(
        DIVIDE, 123, abolished=True, supply_year=True
    )
    np.testing.assert_array_equal(simulation.calculate_divide(name, july), [0])
    simulation.apply_reform(Reform.from_dict({}))
    np.testing.assert_array_equal(simulation.calculate_divide(name, july), [0])


def test_divide_input_after_equal_replacement() -> None:
    simulation, name, july = _option_simulation(
        DIVIDE, 123, consumers=True, supply_year=True
    )
    np.testing.assert_array_equal(simulation.calculate_divide(name, july), [123])
    branch = simulation.get_branch("named")
    np.testing.assert_array_equal(branch.calculate("First", july), [123])
    branch.set_input(name, july, [123])
    np.testing.assert_array_equal(branch.calculate("First", july), [100])
    np.testing.assert_array_equal(branch.calculate("Second", july), [100])
    np.testing.assert_array_equal(branch.calculate(name, july), [123])
    np.testing.assert_array_equal(simulation.calculate_divide(name, july), [123])


def test_divide_input_recorded_as_dependency() -> None:
    simulation, name, july = _option_simulation(DIVIDE, 123, consumers=True)
    with simulation.record_dependencies() as recorder:
        first = simulation.calculate("First", july)
        second = simulation.calculate("Second", july)
    np.testing.assert_array_equal([first, second], [[123], [123]])
    consumer = DependencyKey.of(("default",), "Second", july)
    reads = recorder.record().keys[consumer].reads
    assert DependencyKey.of(("default",), name, july) in reads


@pytest.mark.parametrize(("option", "supplied"), [(DIVIDE, 100), (ADD, 600)])
def test_abolished_conversion_input_recorded_as_dependency(
    option: str, supplied: int
) -> None:
    simulation, name, target = _option_simulation(
        option, supplied, abolished=True, consumers=True
    )
    with simulation.record_dependencies() as recorder:
        first = simulation.calculate("First", target)
        second = simulation.calculate("Second", target)
    np.testing.assert_array_equal([first, second], [[0], [0]])
    consumer = DependencyKey.of(("default",), "Second", target)
    reads = recorder.record().keys[consumer].reads
    assert DependencyKey.of(("default",), name, target) in reads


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


def test_colon_branch_name_is_rejected_before_registration(
    tax_benefit_system: CountryTaxBenefitSystem,
) -> None:
    simulation = SimulationBuilder().build_default_simulation(tax_benefit_system)
    january = Period((MONTH, Instant((2024, 1, 1)), 1))
    simulation.set_input("salary", january, [1])
    branches_before = simulation.branches.copy()

    with (
        simulation.record_dependencies() as recorder,
        patch.object(simulation, "clone", wraps=simulation.clone) as clone,
        pytest.raises(ValueError, match="may not contain ':'"),
    ):
        simulation.get_branch("a:b")

    clone.assert_not_called()
    assert simulation.branches == branches_before
    assert not recorder.record().branch_creations

    empty = simulation.get_branch("")
    empty.set_input("salary", january, [10])
    np.testing.assert_array_equal(empty.calculate("salary", january), [10])
    np.testing.assert_array_equal(simulation.calculate("salary", january), [1])


def test_get_branch_resolves_existing_names_with_colons(
    tax_benefit_system: CountryTaxBenefitSystem,
) -> None:
    simulation = SimulationBuilder().build_default_simulation(tax_benefit_system)
    branch = simulation.clone()
    branch.branch_name = "a:b"
    simulation.branches["a:b"] = branch

    assert branch.get_branch("a:b") is branch
    assert simulation.get_branch("a:b") is branch

    del simulation.branches["a:b"]
    with pytest.raises(ValueError, match="may not contain ':'"):
        simulation.get_branch("a:b")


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
    SimulationBuilder().build_from_entities(tax_benefit_system, single)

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
    cached = cache.get_cache_value(cache.cache_file_path)
    assert cached is not None
    assert np.array_equal(cached, np.array([1, 2, 3], dtype=np.float32))
    cache.clear_cache(cache.cache_folder_path)
    assert not cache.cache_folder_path.exists()


def test_calculate_without_macro_cache_does_not_build_macro_cache(
    tax_benefit_system, monkeypatch
):
    class UnexpectedSimulationMacroCache:
        def __init__(self, tax_benefit_system):
            msg = (
                "SimulationMacroCache should not be constructed when "
                "macro cache reads are disabled"
            )
            raise AssertionError(msg)

    monkeypatch.setattr(
        calculation_module, "SimulationMacroCache", UnexpectedSimulationMacroCache
    )
    monkeypatch.setattr(
        cached_calculation_module,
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


@pytest.mark.parametrize("layout", [Dataset.ARRAYS, Dataset.TIME_PERIOD_ARRAYS])
@pytest.mark.parametrize("missing", [False, True])
def test_boolean_input_from_hdf5(
    isolated_tax_benefit_system, tmp_path, layout, missing
):
    isolated_tax_benefit_system.add_variable(has_car)

    class Flags(Dataset):
        name = "flags"
        label = "Flags"
        file_path = tmp_path / "flags.h5"
        data_format = layout
        time_period = "2022-01"

    data = {
        "person_id": np.array([0, 1]),
        "household_id": np.array([0]),
        "person_household_id": np.array([0, 0]),
        "has_car": np.array([0, np.nan]) if missing else np.array([b"0", b"True"]),
    }
    Flags().save_dataset(
        {key: {Flags.time_period: value} for key, value in data.items()}
        if layout == Dataset.TIME_PERIOD_ARRAYS
        else data
    )
    if missing:
        with pytest.raises(
            ValueError, match='variable "has_car", as the input contains NaN values'
        ):
            CountryTemplateSimulation(isolated_tax_benefit_system, dataset=Flags)
    else:
        simulation = CountryTemplateSimulation(
            isolated_tax_benefit_system, dataset=Flags
        )
        month = period(Flags.time_period)
        assert month is not None
        np.testing.assert_array_equal(
            simulation.get_array("has_car", month), [False, True]
        )


class Insured(Variable):
    value_type = bool
    entity = Household
    definition_period = MONTH
    label = "Household has insurance"


@pytest.mark.parametrize("name", ["has_car", "Insured"])
@pytest.mark.parametrize(
    ("values", "error"),
    [
        ([" 0 ", "True", "1"], None),
        (["no", "1", "0"], "'no' is not true, false, 1 or 0"),
        (
            pd.Series([True, pd.NA, False], dtype="boolean"),
            "as the input contains NaN values",
        ),
    ],
)
def test_boolean_input_from_flat_file(isolated_tax_benefit_system, name, values, error):
    isolated_tax_benefit_system.add_variables(has_car, Insured)
    frame = pd.DataFrame(
        {
            "person_id": [0, 1, 2],
            "person_household_id": [1, 0, 1],
            f"{name}__2022-01": values,
        }
    )
    simulation = CountryTemplateSimulation(isolated_tax_benefit_system)
    simulation.dataset = _safe_export_dataset(frame)
    if error:
        with pytest.raises(ValueError, match=rf'variable "{name}".*{error}'):
            simulation.build_from_dataset()
    else:
        simulation.build_from_dataset()
        month = period("2022-01")
        assert month is not None
        expected = [False, True, True] if name == "has_car" else [True, False]
        np.testing.assert_array_equal(simulation.get_array(name, month), expected)


def _car_simulation(
    system: TaxBenefitSystem, frame: pd.DataFrame
) -> CountryTemplateSimulation:
    simulation = CountryTemplateSimulation(system)
    simulation.dataset = Dataset.from_dataframe(frame, "2017-12")
    simulation.build_from_dataset()
    return simulation


def _eternal_car_export(system: TaxBenefitSystem, frame: pd.DataFrame) -> pd.DataFrame:
    other = system.clone()
    other.get_variable("has_car").definition_period = ETERNITY
    replacement = frame.assign(
        salary=[0, 0], person_household_id=[0, 1], has_car=[False, True]
    ).rename(columns={"has_car": "has_car__ETERNITY"})
    exported = _car_simulation(other, replacement).to_input_dataframe()
    assert "has_car__ETERNITY" in exported
    return exported


def _car_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "salary": [1000, 2000],
            "person_id": [10, 11],
            "person_household_id": [1, 0],
            "has_car": [True, False],
            "Insured": [True, False],
        }
    )


MISSING_CAR = 'variable "has_car", as the input contains NaN values'


def _blank_csv_cell() -> np.ndarray:
    return np.genfromtxt(
        io.StringIO("10,\n"), delimiter=",", usecols=(1,), dtype=int, usemask=True
    )


def test_blank_csv_field_names_person_variable_and_month(
    isolated_tax_benefit_system: TaxBenefitSystem,
) -> None:
    isolated_tax_benefit_system.add_variable(has_car)
    ann = {"salary": {"2017-12": 1000}, "has_car": {"2017-12": _blank_csv_cell()}}
    with pytest.raises(SituationParsingError) as error:
        SimulationBuilder().build_from_entities(
            isolated_tax_benefit_system, {"persons": {"Ann": ann}}
        )
    detail = error.value.error["persons"]["Ann"]["has_car"]["2017-12"]
    assert MISSING_CAR in detail


@pytest.mark.parametrize("on_branch", [False, True], ids=["root", "branch"])
@pytest.mark.parametrize(
    "route",
    [
        "masked",
        "csv_cell",
        "export",
        "variables",
        "entities",
        "partial_variables",
        "partial_entities",
    ],
)
def test_refused_car_input_preserves_populated_simulation(
    isolated_tax_benefit_system: TaxBenefitSystem, route: str, *, on_branch: bool
) -> None:
    system = isolated_tax_benefit_system
    system.add_variables(has_car, new_tax, Insured)
    frame = _car_frame()
    root = _car_simulation(system, frame)
    simulation = root.get_branch("cars") if on_branch else root
    month = period("2017-12")
    assert month is not None
    tax = simulation.calculate("new_tax", month)
    np.testing.assert_array_equal(tax, [250, 0])
    storage = simulation.get_holder("has_car")._memory_storage
    sequences = storage._sequence_numbers.copy()
    keys = simulation._user_input_keys.copy()
    writes = simulation._inputs_set
    span, mismatch = (
        ("day:2017-12-01:10", "has_car needs whole months")
        if route.startswith("partial_")
        else ("ETERNITY", r"variable has_car for periods\.ETERNITY")
    )
    if route == "csv_cell":
        with pytest.raises(ValueError, match=MISSING_CAR):
            simulation.set_input(
                "has_car", month, pd.Series([_blank_csv_cell(), False], dtype=object)
            )
    elif route == "masked":
        replacement = frame.assign(
            has_car=pd.Series([np.ma.masked, False], dtype=object)
        )
        simulation.dataset = Dataset.from_dataframe(replacement, str(month))
        with pytest.raises(ValueError, match=MISSING_CAR):
            simulation.build_from_dataset()
    elif route == "export":
        exported = _eternal_car_export(system, frame)
        simulation.dataset = Dataset.from_dataframe(exported, str(month))
        with pytest.raises(PeriodMismatchError, match=mismatch):
            simulation.build_from_dataset()
    elif route in ("variables", "partial_variables"):
        inputs = {"salary": {"2017-12": [0, 0]}, "has_car": {span: [False, True]}}
        with pytest.raises(PeriodMismatchError, match=mismatch):
            SimulationBuilder().build_from_variables(
                system, inputs, simulation=simulation
            )
    else:
        situation = {
            "persons": {
                "Ann": {"salary": {"2017-12": 0}, "has_car": {span: False}},
                "Bill": {},
            },
            "households": {"A": {"parents": ["Ann"]}, "B": {"parents": ["Bill"]}},
        }
        with pytest.raises(SituationParsingError, match=mismatch) as error:
            SimulationBuilder().build_from_entities(
                system, situation, simulation=simulation
            )
        assert span in error.value.error["persons"]["Ann"]["has_car"]

    household = simulation.populations["household"]
    assert isinstance(household, GroupPopulation)
    np.testing.assert_array_equal(simulation.persons.ids, [10, 11])
    np.testing.assert_array_equal(household.ids, [0, 1])
    np.testing.assert_array_equal(household.members_entity_id, [1, 0])
    np.testing.assert_array_equal(simulation.get_array("salary", month), [1000, 2000])
    np.testing.assert_array_equal(simulation.get_array("has_car", month), [True, False])
    np.testing.assert_array_equal(simulation.get_array("Insured", month), [False, True])
    assert simulation.get_array("new_tax", month) is tax
    np.testing.assert_array_equal(tax, [250, 0])
    np.testing.assert_array_equal(
        simulation.calculate("Insured", month, map_to="person"), [True, False]
    )
    assert simulation._user_input_keys == keys
    assert (
        simulation.get_holder("has_car")._memory_storage._sequence_numbers == sequences
    )
    assert simulation._inputs_set == writes


@pytest.mark.parametrize("on_branch", [False, True], ids=["root", "branch"])
@pytest.mark.parametrize("staged", [False, True], ids=["fresh", "short"])
def test_household_flags_on_rebuild(
    isolated_tax_benefit_system: TaxBenefitSystem, *, on_branch: bool, staged: bool
) -> None:
    system = isolated_tax_benefit_system
    system.add_variables(has_car, new_tax, Insured)
    frame = pd.DataFrame(
        {
            "salary": [1000, 2000, 3000],
            "person_id": [10, 11, 12],
            "person_household_id": [2, 1, 0],
            "has_car": [True, False, True],
            "Insured": [True, False, True],
        }
    )
    root = _car_simulation(system, frame)
    simulation = root.get_branch("cars") if on_branch else root
    month = period("2017-12")
    assert month is not None
    tax = simulation.calculate("new_tax", month)
    np.testing.assert_array_equal(tax, [250, 0, 550])
    writes = simulation._inputs_set
    households = {
        "A": {"parents": ["Ann"], "Insured": {"2017-12": True}},
        "B": {"parents": ["Bill"], "Insured": {"2017-12": False}},
    }
    people = {"Ann": {"salary": {"2017-12": 0}}, "Bill": {}, "Cy": {}}
    situation = {"persons": people, "households": households}
    builder = SimulationBuilder()
    if staged:
        # A reused builder can still have a two-household input staged.
        builder.build_from_entities(
            system, {"persons": {"Ann": {}, "Bill": {}}, "households": households}
        )
    # Core creates a third household for Cy. Two flags can't repeat evenly over
    # three households, so the rebuild is refused and changes nothing.
    with pytest.raises(
        ValueError, match=r'variable "Insured".*length is 2.*3 households'
    ):
        builder.build_from_entities(system, situation, simulation=simulation)

    household = simulation.populations["household"]
    assert isinstance(household, GroupPopulation)
    np.testing.assert_array_equal(simulation.persons.ids, [10, 11, 12])
    np.testing.assert_array_equal(household.ids, [0, 1, 2])
    np.testing.assert_array_equal(household.members_entity_id, [2, 1, 0])
    np.testing.assert_array_equal(
        simulation.get_array("salary", month), [1000, 2000, 3000]
    )
    np.testing.assert_array_equal(simulation.calculate("new_tax", month), [250, 0, 550])
    assert simulation._inputs_set == writes


def test_boolean_axis_without_base_field_on_populated_simulation(
    isolated_tax_benefit_system: TaxBenefitSystem,
) -> None:
    system = isolated_tax_benefit_system
    system.add_variables(has_car, new_tax, Insured)
    simulation = _car_simulation(system, _car_frame())
    month = period("2017-12")
    assert month is not None
    axis = {
        "name": "has_car",
        "period": "month:2017-12:1",
        "min": "False",
        "max": "False",
        "count": 1,
    }
    situation = {
        "persons": {"Ann": {"salary": {"2017-12": 0}}, "Bill": {}},
        "households": {"A": {"parents": ["Ann"]}, "B": {"parents": ["Bill"]}},
        "axes": [[axis]],
    }
    SimulationBuilder().build_from_entities(system, situation, simulation=simulation)
    np.testing.assert_array_equal(simulation.get_array("has_car", month), [False, True])
    np.testing.assert_array_equal(simulation.calculate("new_tax", month), [0, 100])


@pytest.mark.parametrize("on_branch", [False, True], ids=["root", "branch"])
def test_refused_variables_preserve_membership(
    isolated_tax_benefit_system, *, on_branch: bool
) -> None:
    isolated_tax_benefit_system.add_variables(has_car, Insured)
    frame = pd.DataFrame(
        {
            "person_id": [10, 11],
            "person_household_id": [1, 0],
            "Insured": [False, True],
        }
    )
    root = CountryTemplateSimulation(isolated_tax_benefit_system)
    root.dataset = _safe_export_dataset(frame)
    root.build_from_dataset()
    simulation = root.get_branch("cars") if on_branch else root
    month = period("2022-01")
    assert month is not None
    inputs = {
        "salary": {"2022-01": [1000, 2000]},
        "has_car": {"2022-01": [True, False], "2022-02": [True, np.nan]},
    }
    with pytest.raises(ValueError, match=r'variable "has_car".*contains NaN values'):
        SimulationBuilder().build_from_variables(
            isolated_tax_benefit_system, inputs, simulation=simulation
        )
    household = simulation.populations["household"]
    assert isinstance(household, GroupPopulation)
    np.testing.assert_array_equal(simulation.persons.ids, [10, 11])
    np.testing.assert_array_equal(household.members_entity_id, [1, 0])
    np.testing.assert_array_equal(
        simulation.calculate("Insured", month, map_to="person"), [False, True]
    )
    assert simulation.get_array("salary", month) is None
    assert simulation.get_array("has_car", month) is None


def test_refused_dataset_reload_preserves_inputs_and_tax(
    isolated_tax_benefit_system,
) -> None:
    isolated_tax_benefit_system.add_variables(has_car, new_tax, Insured)
    frame = pd.DataFrame(
        {
            "person_id": [10, 11],
            "person_household_id": [1, 1],
            "salary": [2000, 1000],
            "Insured": [True, None],
            "has_car": [False, True],
        }
    )
    simulation = CountryTemplateSimulation(isolated_tax_benefit_system)
    simulation.dataset = _safe_export_dataset(frame)
    simulation.build_from_dataset()
    month = period("2022-01")
    assert month is not None
    np.testing.assert_array_equal(simulation.get_array("Insured", month), [True])
    tax = simulation.calculate("new_tax", month)
    np.testing.assert_array_equal(tax, [0, 250])
    writes = simulation._inputs_set
    keys = simulation._user_input_keys.copy()
    simulation.dataset = _safe_export_dataset(
        frame.assign(salary=[0, 0], age=[30, 40], has_car=[True, None])
    )
    with pytest.raises(ValueError, match=r'variable "has_car".*contains NaN values'):
        simulation.build_from_dataset()
    np.testing.assert_array_equal(simulation.get_array("has_car", month), [False, True])
    np.testing.assert_array_equal(simulation.get_array("salary", month), [2000, 1000])
    assert simulation.get_array("new_tax", month) is tax
    assert simulation._fast_cache["new_tax", month] is tax
    assert simulation._inputs_set == writes
    assert simulation._user_input_keys == keys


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


def test__given_reform_removing_input__then_init_excludes_it_without_allocating_holders(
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


def test__given_reform_moving_input_entity__then_init_excludes_it_allocating_no_holders(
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


def test__given_no_user_input_keys__then_build_from_dict_leaves_input_variables_empty(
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


class _PeriodRecorder(CountryTemplateSimulation):
    """Records each input's period and value as a country's ``set_input`` gets them."""

    given: tuple[tuple[str, object, ArrayLike], ...] = ()

    def set_input(
        self,
        variable_name: str,
        period: Period,
        value: ArrayLike,
        supplied: ArrayLike | None = None,
    ) -> None:
        self.given = (*self.given, (variable_name, period, value))
        super().set_input(variable_name, period, value, supplied)


def test_flat_situation_reaches_set_input_as_written(tax_benefit_system):
    simulation = _PeriodRecorder(
        tax_benefit_system=tax_benefit_system,
        situation={"salary": {"month:2022-01": 1_000, "2022-02": 2_000}},
    )
    salary_periods = [when for name, when, _ in simulation.given if name == "salary"]
    assert salary_periods == ["month:2022-01", "2022-02"]
    january = period("2022-01")
    assert january is not None
    np.testing.assert_array_equal(simulation.get_array("salary", january), [1_000])


def test_flat_boolean_input_reaches_set_input_prepared(isolated_tax_benefit_system):
    isolated_tax_benefit_system.add_variable(has_car)
    simulation = _PeriodRecorder(
        tax_benefit_system=isolated_tax_benefit_system,
        situation={"has_car": {"month:2022-01": ["0", "True"]}},
    )
    [(when, value)] = [(w, v) for name, w, v in simulation.given if name == "has_car"]
    assert when == "month:2022-01"
    assert isinstance(value, np.ndarray)
    assert value.dtype == np.bool_
    np.testing.assert_array_equal(value, [False, True])


def test_dataset_columns_reach_set_input_as_written(tax_benefit_system):
    # The dataset's own period is 2022-01, so a column for another month,
    # written in its long form, shows whether set_input gets the text.
    frame = pd.DataFrame(
        {
            "person_id": [0, 1],
            "person_household_id": [0, 0],
            "salary__month:2022-02": [1_000.0, 2_000.0],
        }
    )
    simulation = _PeriodRecorder(tax_benefit_system=tax_benefit_system)
    simulation.dataset = _safe_export_dataset(frame)
    simulation.build_from_dataset()
    salary_periods = [when for name, when, _ in simulation.given if name == "salary"]
    assert salary_periods == ["month:2022-02"]
    february = period("2022-02")
    assert february is not None
    np.testing.assert_array_equal(
        simulation.get_array("salary", february), [1_000, 2_000]
    )


def test_build_from_populations_links_the_populations_once(monkeypatch):
    simulation = CountryTemplateSimulation(situation=single)
    called = []

    def recording(method_name):
        original = getattr(CountryTemplateSimulation, method_name)

        def record_then_call(self):
            called.append(method_name)
            return original(self)

        return record_then_call

    for method_name in ("link_to_entities_instances", "create_shortcuts"):
        monkeypatch.setattr(
            CountryTemplateSimulation, method_name, recording(method_name)
        )
    system = simulation.tax_benefit_system
    populations = system.instantiate_entities()

    simulation.build_from_populations(populations)

    assert called == ["link_to_entities_instances", "create_shortcuts"]
    assert simulation.persons is populations[system.person_entity.key]
    for population in populations.values():
        assert population.simulation is simulation
