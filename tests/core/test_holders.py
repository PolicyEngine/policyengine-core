import numpy
import pytest

from policyengine_core import holders, periods, tools
from policyengine_core.country_template import situation_examples
from policyengine_core.country_template.variables import housing
from policyengine_core.entities import build_entity
from policyengine_core.experimental import MemoryConfig
from policyengine_core.holders import Holder
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable


@pytest.fixture
def single(tax_benefit_system):
    return SimulationBuilder().build_from_entities(
        tax_benefit_system, situation_examples.single
    )


@pytest.fixture
def couple(tax_benefit_system):
    return SimulationBuilder().build_from_entities(
        tax_benefit_system, situation_examples.couple
    )


period = periods.period("2017-12")


def test_set_input_enum_string(couple):
    simulation = couple
    status_occupancy = numpy.asarray(["free_lodger"])
    simulation.household.get_holder("housing_occupancy_status").set_input(
        period, status_occupancy
    )
    result = simulation.calculate("housing_occupancy_status", period)
    assert result == housing.HousingOccupancyStatus.free_lodger


def test_set_input_enum_int(couple):
    simulation = couple
    status_occupancy = numpy.asarray([2], dtype=numpy.int16)
    simulation.household.get_holder("housing_occupancy_status").set_input(
        period, status_occupancy
    )
    result = simulation.calculate("housing_occupancy_status", period)
    assert result == housing.HousingOccupancyStatus.free_lodger


def test_set_input_enum_item(couple):
    simulation = couple
    status_occupancy = numpy.asarray([housing.HousingOccupancyStatus.free_lodger])
    simulation.household.get_holder("housing_occupancy_status").set_input(
        period, status_occupancy
    )
    result = simulation.calculate("housing_occupancy_status", period)
    assert result == housing.HousingOccupancyStatus.free_lodger


def test_enum_dtype(couple):
    simulation = couple
    status_occupancy = numpy.asarray([2], dtype=numpy.int16)
    simulation.household.get_holder("housing_occupancy_status").set_input(
        period, status_occupancy
    )
    result = simulation.calculate("housing_occupancy_status", period)
    assert result.dtype.kind is not None


def test_permanent_variable_empty(single):
    simulation = single
    holder = simulation.person.get_holder("birth")
    assert holder.get_array(None) is None


def test_permanent_variable_filled(single):
    simulation = single
    holder = simulation.person.get_holder("birth")
    value = numpy.asarray(["1980-01-01"], dtype=holder.variable.dtype)
    holder.set_input(periods.period(periods.ETERNITY), value)
    assert holder.get_array(None) == value
    assert holder.get_array(periods.ETERNITY) == value
    assert holder.get_array("2016-01") == value


def test_delete_arrays(single):
    simulation = single
    salary_holder = simulation.person.get_holder("salary")
    salary_holder.set_input(periods.period(2017), numpy.asarray([30000]))
    salary_holder.set_input(periods.period(2018), numpy.asarray([60000]))
    assert simulation.person("salary", "2017-01") == 2500
    assert simulation.person("salary", "2018-01") == 5000
    salary_holder.delete_arrays(period=2018)

    salary_array = simulation.get_array("salary", "2017-01")
    assert salary_array is not None
    salary_array = simulation.get_array("salary", "2018-01")
    assert salary_array is None

    salary_holder.set_input(periods.period(2018), numpy.asarray([15000]))
    assert simulation.person("salary", "2017-01") == 2500
    assert simulation.person("salary", "2018-01") == 1250


def test_get_memory_usage(single):
    simulation = single
    salary_holder = simulation.person.get_holder("salary")
    memory_usage = salary_holder.get_memory_usage()
    assert memory_usage["total_nb_bytes"] == 0
    salary_holder.set_input(periods.period(2017), numpy.asarray([30000]))
    memory_usage = salary_holder.get_memory_usage()
    assert memory_usage["nb_cells_by_array"] == 1
    assert memory_usage["cell_size"] == 4  # float 32
    assert memory_usage["nb_cells_by_array"] == 1  # one person
    assert memory_usage["nb_arrays"] == 12  # 12 months
    # The year's input is divided into one array, stored for each month.
    assert memory_usage["total_nb_bytes"] == 4 * 1


def test_get_memory_usage_with_trace(single):
    simulation = single
    simulation.trace = True
    salary_holder = simulation.person.get_holder("salary")
    salary_holder.set_input(periods.period(2017), numpy.asarray([30000]))
    simulation.calculate("salary", "2017-01")
    simulation.calculate("salary", "2017-01")
    simulation.calculate("salary", "2017-02")
    simulation.calculate_add("salary", "2017")  # 12 calculations
    memory_usage = salary_holder.get_memory_usage()
    assert memory_usage["nb_requests"] == 15
    assert (
        memory_usage["nb_requests_by_array"] == 15 / 13
    )  # 15 calculations / 13 arrays (12 months plus the year is cached too)


def test_set_input_dispatch_by_period(single):
    simulation = single
    variable = simulation.tax_benefit_system.get_variable("housing_occupancy_status")
    entity = simulation.household
    holder = Holder(variable, entity)
    holders.set_input_dispatch_by_period(holder, periods.period(2019), "owner")
    assert holder.get_array("2019-01") == holder.get_array(
        "2019-12"
    )  # Check the feature
    assert holder.get_array("2019-01") is holder.get_array(
        "2019-12"
    )  # Check that the vectors are the same in memory, to avoid duplication


force_storage_on_disk = MemoryConfig(max_memory_occupation=0)


def test_delete_arrays_on_disk(single):
    simulation = single
    simulation.memory_config = force_storage_on_disk
    salary_holder = simulation.person.get_holder("salary")
    salary_holder.set_input(periods.period(2017), numpy.asarray([30000]))
    salary_holder.set_input(periods.period(2018), numpy.asarray([60000]))
    assert simulation.person("salary", "2017-01") == 2500
    assert simulation.person("salary", "2018-01") == 5000
    salary_holder.delete_arrays(period=2018)
    salary_holder.set_input(periods.period(2018), numpy.asarray([15000]))
    assert simulation.person("salary", "2017-01") == 2500
    assert simulation.person("salary", "2018-01") == 1250


def test_cache_disk(couple):
    simulation = couple
    simulation.memory_config = force_storage_on_disk
    month = periods.period("2017-01")
    holder = simulation.person.get_holder("disposable_income")
    data = numpy.asarray([2000, 3000])
    holder.put_in_cache(data, month)
    stored_data = holder.get_array(month)
    tools.assert_near(data, stored_data)


def test_known_periods(couple):
    simulation = couple
    simulation.memory_config = force_storage_on_disk
    month = periods.period("2017-01")
    month_2 = periods.period("2017-02")
    holder = simulation.person.get_holder("disposable_income")
    data = numpy.asarray([2000, 3000])
    holder.put_in_cache(data, month)
    holder._memory_storage.put(data, month_2)

    assert sorted(holder.get_known_periods()) == [month, month_2]


def test_cache_enum_on_disk(single):
    simulation = single
    simulation.memory_config = force_storage_on_disk
    month = periods.period("2017-01")
    simulation.calculate("housing_occupancy_status", month)  # First calculation
    housing_occupancy_status = simulation.calculate(
        "housing_occupancy_status", month
    )  # Read from cache
    assert housing_occupancy_status == housing.HousingOccupancyStatus.tenant


def test_set_not_cached_variable(single):
    dont_cache_variable = MemoryConfig(
        max_memory_occupation=1, variables_to_drop=["salary"]
    )
    simulation = single
    simulation.memory_config = dont_cache_variable
    holder = simulation.person.get_holder("salary")
    array = numpy.asarray([2000])
    holder.set_input("2015-01", array)
    assert simulation.calculate("salary", "2015-01") == array


def test_set_input_float_to_int(single):
    simulation = single
    age = numpy.asarray([50.6])
    simulation.person.get_holder("age").set_input(period, age)
    result = simulation.calculate("age", period)
    assert result == numpy.asarray([50])


def test__given_nan_float_array__then_set_input_raises_value_error(single):
    simulation = single

    with pytest.raises(ValueError, match='variable "salary".*NaN'):
        simulation.set_input("salary", period, numpy.asarray([numpy.nan]))


def test__given_nan_int_array__then_set_input_raises_value_error(single):
    simulation = single

    with pytest.raises(ValueError, match='variable "age".*NaN'):
        simulation.set_input("age", period, numpy.asarray([numpy.nan]))


def test__given_object_array_containing_nan__then_set_input_raises_value_error(
    single,
):
    simulation = single
    age = numpy.asarray([numpy.nan], dtype=object)

    with pytest.raises(ValueError, match='variable "age".*NaN'):
        simulation.set_input("age", period, age)


def test__given_nan_yearly_input__then_set_input_divide_by_period_raises_value_error(
    single,
):
    simulation = single
    salary_holder = simulation.person.get_holder("salary")

    with pytest.raises(ValueError, match='variable "salary".*NaN'):
        holders.set_input_divide_by_period(
            salary_holder,
            periods.period(2017),
            numpy.asarray([numpy.nan]),
        )


@pytest.fixture
def integer_divide_simulation():
    person = build_entity("person", "persons", "Person", is_person=True)

    class MonthlyCount(Variable):
        value_type = int
        label = "Monthly count"
        entity = person
        definition_period = periods.MONTH
        set_input = holders.set_input_divide_by_period

    system = TaxBenefitSystem([person])
    system.add_variable(MonthlyCount)
    return SimulationBuilder().build_from_dict(system, {"persons": {"p": {}}})


@pytest.mark.parametrize("amount", [100, 1, -100])
def test_integer_divide_rejects_indivisible_input(integer_divide_simulation, amount):
    simulation = integer_divide_simulation

    with pytest.raises(ValueError, match="equal representable"):
        simulation.set_input("MonthlyCount", "2024", [amount])

    assert not simulation.get_holder("MonthlyCount").get_input_periods()


@pytest.mark.parametrize(("amount", "share"), [(120, 10), (-120, -10)])
def test_integer_divide_preserves_divisible_input(
    integer_divide_simulation, amount, share
):
    simulation = integer_divide_simulation
    simulation.set_input("MonthlyCount", "2024", [amount])

    for month in range(1, 13):
        assert simulation.calculate("MonthlyCount", f"2024-{month:02d}").item() == share


def test_integer_divide_rejects_out_of_range_share(integer_divide_simulation):
    simulation = integer_divide_simulation
    simulation.set_input("MonthlyCount", "2024-01", [-(2**31)])
    holder = simulation.get_holder("MonthlyCount")
    input_period = periods.period("month:2024-01:2")
    assert input_period is not None

    with pytest.raises(ValueError, match="equal representable"):
        holders.set_input_divide_by_period(holder, input_period, [2**31 - 1])

    assert list(map(str, holder.get_input_periods())) == ["2024-01"]
    assert simulation.calculate("MonthlyCount", "2024-01").item() == -(2**31)


def test__given_nan_period_dispatch_input__then_helper_raises_value_error(
    single,
):
    simulation = single
    age_holder = simulation.person.get_holder("age")

    with pytest.raises(ValueError, match='variable "age".*NaN'):
        holders.set_input_dispatch_by_period(
            age_holder,
            periods.period(2017),
            numpy.asarray([numpy.nan]),
        )


def test__given_nan_cache_value__then_put_in_cache_keeps_internal_write_allowed(
    single,
):
    simulation = single
    salary_holder = simulation.person.get_holder("salary")

    salary_holder.put_in_cache(numpy.asarray([numpy.nan]), period)

    assert numpy.isnan(salary_holder.get_array(period)).all()
