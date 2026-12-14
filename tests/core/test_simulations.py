import importlib.metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import policyengine_core.simulations.simulation as simulation_module
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.country_template import Simulation as CountryTemplateSimulation
from policyengine_core.country_template.entities import Household, Person
from policyengine_core.country_template.situation_examples import single
from policyengine_core.data import Dataset
from policyengine_core.entities import build_entity
from policyengine_core.enums import EnumArray
from policyengine_core.model_api import Variable
from policyengine_core.periods import MONTH, YEAR, period
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.simulations.simulation_macro_cache import (
    SimulationMacroCache,
)
from tests.fixtures.microsimulation_option_reads import yearly_tenure


def test_flat_file_numbers_people_in_row_order(tmp_path: Path) -> None:
    path = tmp_path / "people.csv"
    path.write_text("household_id,salary\n9,100\n7,200\n9,300\n", encoding="utf-8")
    simulation = CountryTemplateSimulation(dataset=str(path))

    np.testing.assert_array_equal(simulation.persons.ids, [0, 1, 2])
    month = period("2022-01")
    assert month is not None
    totals = simulation.calculate("salary", month, map_to="household")
    np.testing.assert_array_equal(totals, [200, 400])


@pytest.fixture
def mapping_system() -> CountryTaxBenefitSystem:
    class ZipCode(Variable):
        value_type = str
        entity = Household
        label = "ZIP code"
        definition_period = YEAR

    family = build_entity(
        "family", "families", "Family", roles=[{"key": "member", "plural": "members"}]
    )
    system = CountryTaxBenefitSystem(entities=[Person, Household, family])
    system.add_variable(yearly_tenure)
    system.add_variable(ZipCode)
    return system


@pytest.fixture
def mapping_simulation(
    mapping_system: CountryTaxBenefitSystem,
) -> CountryTemplateSimulation:
    return CountryTemplateSimulation(
        tax_benefit_system=mapping_system,
        situation={
            "persons": {"a": {}, "b": {}, "c": {}},
            "households": {
                "first": {"parents": ["a", "c"]},
                "second": {"parents": ["b"]},
            },
            "families": {"one": {"members": ["a", "b"]}, "two": {"members": ["c"]}},
        },
    )


def test_map_shared_enum_to_households(
    mapping_simulation: CountryTemplateSimulation,
) -> None:
    year = period("2022")
    assert year is not None
    sim = mapping_simulation
    sim.set_input("yearly_tenure", year, np.array(["RENTER", "OWNER", "RENTER"]))
    mapped = sim.calculate("yearly_tenure", year, map_to="household")
    assert isinstance(mapped, EnumArray)
    np.testing.assert_array_equal(mapped.decode_to_str(), ["RENTER", "OWNER"])
    copied = sim.map_result(mapped, "household", "person")
    assert isinstance(copied, EnumArray)
    np.testing.assert_array_equal(copied.decode_to_str(), ["RENTER", "OWNER", "RENTER"])


def test_map_enum_between_groups(mapping_simulation: CountryTemplateSimulation) -> None:
    month = period("2022-01")
    assert month is not None
    sim = mapping_simulation
    name = "housing_occupancy_status"
    sim.set_input(name, month, np.array(["tenant", "tenant"]))
    mapped = sim.calculate(name, month, map_to="family")
    assert isinstance(mapped, EnumArray)
    np.testing.assert_array_equal(mapped.decode_to_str(), ["tenant", "tenant"])
    decoded = sim.calculate(name, month, map_to="family", decode_enums=True)
    np.testing.assert_array_equal(decoded, ["tenant", "tenant"])


def test_map_text_to_households(mapping_simulation: CountryTemplateSimulation) -> None:
    sim = mapping_simulation
    eternity = period("ETERNITY")
    assert eternity is not None
    name = "person_household_role"
    sim.set_input(name, eternity, np.array(["parent", "child", "parent"], dtype=object))
    mapped = sim.calculate(name, eternity, map_to="household")
    np.testing.assert_array_equal(mapped, ["parent", "child"])


def test_map_blank_csv_role_to_household(tmp_path: Path) -> None:
    path = tmp_path / "roles.csv"
    path.write_text(
        "person_id,person_household_id,person_household_role__2024\n"
        "1,10,child\n2,20,\n",
        encoding="utf-8",
    )
    sim = CountryTemplateSimulation(dataset=str(path))
    eternity = period("ETERNITY")
    assert eternity is not None
    roles = sim.calculate("person_household_role", eternity, map_to="household")
    role, missing = np.asarray(roles)
    assert role == "child"
    assert np.isnan(missing)


@pytest.mark.parametrize("present", ["", 0])
def test_missing_roles_agree_only_with_missing_roles(
    mapping_simulation: CountryTemplateSimulation, present: str | int
) -> None:
    sim = mapping_simulation
    eternity = period("ETERNITY")
    assert eternity is not None
    name = "person_household_role"
    sim.set_input(name, eternity, np.array([np.nan, present, None], dtype=object))
    # The first and third people share a household, but the first two share a family.
    missing, role = np.asarray(sim.calculate(name, eternity, map_to="household"))
    assert np.isnan(missing)
    assert role == present
    with pytest.raises(
        ValueError, match="Members of a family disagree on person_household_role"
    ):
        sim.calculate(name, eternity, map_to="family")


def test_mapping_numeric_role_indices_reports_conflict(tmp_path: Path) -> None:
    path = tmp_path / "roles.csv"
    path.write_text(
        "person_id,person_household_id,person_household_role__2024\n"
        "1,10,0\n2,10,2\n3,10,2\n",
        encoding="utf-8",
    )
    sim = CountryTemplateSimulation(dataset=str(path))
    eternity = period("ETERNITY")
    assert eternity is not None
    with pytest.raises(ValueError, match="person_household_role"):
        sim.calculate("person_household_role", eternity, map_to="household")


def test_map_shared_numeric_zip_code_between_groups(
    mapping_simulation: CountryTemplateSimulation,
) -> None:
    sim = mapping_simulation
    year = period("2022")
    assert year is not None
    sim.set_input("ZipCode", year, np.array([50309, 50309]))
    mapped = sim.calculate("ZipCode", year, map_to="family")
    np.testing.assert_array_equal(mapped, [50309, 50309])


def test_map_missing_zip_code_between_groups(
    mapping_system: CountryTaxBenefitSystem, tmp_path: Path
) -> None:
    path = tmp_path / "zips.csv"
    path.write_text(
        "person_id,person_household_id,person_family_id,ZipCode__2022\n"
        "1,10,1,50309\n2,20,2,\n",
        encoding="utf-8",
    )
    sim = CountryTemplateSimulation(
        tax_benefit_system=mapping_system, dataset=str(path)
    )
    year = period("2022")
    assert year is not None
    code, missing = np.asarray(sim.calculate("ZipCode", year, map_to="family"))
    assert code == 50309.0
    assert np.isnan(missing)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (np.float16(50304), 50309),
        (50309, np.float16(50304)),
        (np.float32(503091232), 503091233),
    ],
)
def test_map_distinct_zip_codes_with_a_missing_zip_in_another_family(
    mapping_system: CountryTaxBenefitSystem,
    first: int | np.float16 | np.float32,
    second: int | np.float16 | np.float32,
) -> None:
    frame = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "person_household_id": [10, 20, 30, 40],
            "person_family_id": [1, 1, 2, 3],
            "ZipCode__2022": [first, second, np.nan, "02139-1234"],
        }
    )

    class ZipCodeSimulation(CountryTemplateSimulation):
        default_dataset: Dataset = Dataset.from_dataframe(frame, "2022")

    sim = ZipCodeSimulation(tax_benefit_system=mapping_system)
    year = period("2022")
    assert year is not None
    codes = np.asarray(sim.calculate("ZipCode", year))
    assert [int(code) for code in codes[:2]] == [int(first), int(second)]
    with pytest.raises(ValueError, match="Members of a family disagree on ZipCode"):
        sim.calculate("ZipCode", year, map_to="family")


@pytest.mark.parametrize(
    ("name", "when", "values"),
    [
        ("yearly_tenure", "2022", ["RENTER", "OWNER", "RENTER"]),
        ("housing_occupancy_status", "2022-01", ["tenant", "owner"]),
        ("person_household_role", "ETERNITY", ["parent", "child", "parent"]),
    ],
)
def test_mapping_conflict_names_variable(
    mapping_simulation: CountryTemplateSimulation,
    name: str,
    when: str,
    values: list[str],
) -> None:
    at = period(when)
    assert at is not None
    mapping_simulation.set_input(name, at, np.array(values))
    with pytest.raises(ValueError, match=name):
        mapping_simulation.calculate(name, at, map_to="family")


def test_map_result_distinguishes_text_and_numbers(
    mapping_simulation: CountryTemplateSimulation,
) -> None:
    sim = mapping_simulation
    labels = np.array(["IA", "MO", "IA"])
    np.testing.assert_array_equal(
        sim.map_result(labels, "person", "household"), ["IA", "MO"]
    )
    np.testing.assert_array_equal(
        sim.map_result(labels == "IA", "person", "household"), [2, 0]
    )
    np.testing.assert_array_equal(
        sim.map_result(np.array([20, 30]), "household", "family"), [40, 10]
    )
    # The existing numeric sum uses bincount, which rejects object weights.
    with pytest.raises(TypeError, match="cast"):
        sim.map_result(np.array([1, 2, 3], dtype=object), "person", "household")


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
