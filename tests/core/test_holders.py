from collections.abc import Callable
from functools import partial

import numpy
import pytest

from policyengine_core import holders, periods, tools
from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    situation_examples,
)
from policyengine_core.country_template.reforms.add_new_tax import add_new_tax
from policyengine_core.country_template.variables import housing
from policyengine_core.errors import PeriodMismatchError
from policyengine_core.experimental import MemoryConfig
from policyengine_core.holders import Holder
from policyengine_core.simulations import Simulation, SimulationBuilder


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


def _boolean_setter(
    simulation: Simulation, target: str
) -> Callable[[periods.Period, numpy.typing.ArrayLike], None]:
    holder = simulation.get_holder("has_car")
    return {
        "simulation": partial(simulation.set_input, "has_car"),
        "holder": holder.set_input,
        "dispatch": partial(holders.set_input_dispatch_by_period, holder),
        "divide": partial(holders.set_input_divide_by_period, holder),
    }[target]


@pytest.mark.parametrize(
    ("target", "values"),
    [
        ("simulation", ["false", "true"]),
        ("holder", ("false", "true")),
        ("dispatch", numpy.array(["false", "true"])),
        ("divide", numpy.array([b"false", b"true"])),
        ("simulation", numpy.array([b" 0 ", " TrUe "], dtype=object)),
        ("holder", numpy.array(["FALSE", "1"], dtype=numpy.dtypes.StringDType())),
    ],
)
def test_boolean_text_sets_values(
    tax_benefit_system: CountryTaxBenefitSystem,
    target: str,
    values: numpy.typing.ArrayLike,
) -> None:
    simulation = SimulationBuilder().build_default_simulation(
        add_new_tax(tax_benefit_system), 2
    )
    january = periods.period("2024-01")
    assert january is not None
    original = numpy.array(values, dtype=object, copy=True)
    _boolean_setter(simulation, target)(january, values)
    numpy.testing.assert_array_equal(
        simulation.get_array("has_car", january), [False, True]
    )
    numpy.testing.assert_array_equal(numpy.asarray(values, dtype=object), original)


def test_boolean_text_preserves_shape_and_mask(
    tax_benefit_system: CountryTaxBenefitSystem,
) -> None:
    simulation = SimulationBuilder().build_default_simulation(
        add_new_tax(tax_benefit_system), 2
    )
    january = periods.period("2024-01")
    assert january is not None
    text = numpy.array([["false", "maybe"], [-2, b" 1 "]], dtype=object)
    hidden = numpy.array([[False, True], [False, False]])
    values = numpy.ma.array(text, mask=hidden)
    simulation.set_input("has_car", january, values)
    stored = simulation.get_array("has_car", january)
    assert isinstance(stored, numpy.ma.MaskedArray)
    assert stored.tolist() == [[False, None], [True, True]]
    assert values.tolist() == [["false", None], [-2, b" 1 "]]


@pytest.mark.parametrize(
    ("target", "value"),
    [
        ("simulation", "maybe"),
        ("simulation", [b"maybe"]),
        ("simulation", numpy.array(["maybe"], dtype=object)),
        ("holder", b"maybe"),
        ("holder", ("maybe",)),
        ("holder", numpy.array(["maybe"])),
        ("holder", numpy.array(["maybe"], dtype=numpy.dtypes.StringDType())),
        ("dispatch", ["maybe"]),
        ("divide", [b"maybe"]),
    ],
)
def test_boolean_text_leaves_inputs_and_cache_intact(
    tax_benefit_system: CountryTaxBenefitSystem,
    target: str,
    value: numpy.typing.ArrayLike,
) -> None:
    system = add_new_tax(tax_benefit_system)
    parent = SimulationBuilder().build_default_simulation(system)
    simulation = parent.get_branch()
    january = periods.period("2024-01")
    february = periods.period("2024-02")
    assert january is not None
    assert february is not None
    simulation.set_input("has_car", february, [0])
    cached = simulation.calculate("new_tax", january)
    original = simulation.get_array("has_car", january)
    inputs = simulation._user_input_keys.copy()
    simulation.macro_cache_read = True
    set_input = _boolean_setter(simulation, target)

    with pytest.raises(ValueError, match=r"has_car.*2024-01.*maybe.*true or false"):
        set_input(january, value)

    assert simulation.start_instant == february.start
    assert simulation._user_input_keys == inputs
    assert simulation.get_array("has_car", january) is original
    numpy.testing.assert_array_equal(simulation.get_array("has_car", february), [False])
    assert simulation.get_array("new_tax", january) is cached
    assert simulation._fast_cache["new_tax", january] is cached
    assert simulation.macro_cache_read


def test_replacing_a_masked_input_recalculates(
    tax_benefit_system: CountryTaxBenefitSystem,
) -> None:
    system = add_new_tax(tax_benefit_system)
    simulation = SimulationBuilder().build_default_simulation(system).get_branch()
    january = periods.period("2024-01")
    assert january is not None
    hidden = numpy.ma.array(numpy.array([True]), mask=numpy.array([True]))
    simulation.set_input("has_car", january, hidden)
    simulation.calculate("new_tax", january)
    simulation.set_input("has_car", january, [True])
    tax = simulation.calculate("new_tax", january)
    assert numpy.ma.getmaskarray(numpy.ma.asanyarray(tax)).tolist() == [False]
    assert tax == pytest.approx([100])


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


def test_annual_salary_accepts_its_own_float32_total(single: Simulation) -> None:
    year = periods.period(2024)
    assert year is not None
    months = year.get_subperiods(periods.MONTH)
    for month in months:
        single.set_input(
            "salary", month, [6_000.16 if month == year.first_month else 6_000]
        )
    stored = [single.get_array("salary", month) for month in months]
    total = single.calculate("salary", year)
    assert isinstance(total, numpy.ndarray)
    numpy.testing.assert_array_equal(
        total, numpy.array([72_000.15625], dtype=numpy.float32), strict=True
    )

    single.set_input("salary", year, total)
    for month, original in zip(months, stored, strict=True):
        assert single.get_array("salary", month) is original
    with pytest.raises(PeriodMismatchError, match="Inconsistent input"):
        single.set_input("salary", year, total.astype(numpy.float64))


@pytest.mark.parametrize(
    ("monthly", "inconsistent"),
    [(15_000, 180_000.01), (16_384, 196_607.99), (-16_384, -196_607.99)],
)
def test_stored_salaries_reject_an_extra_cent(
    couple: Simulation, monthly: int, inconsistent: float
) -> None:
    year = periods.period(2024)
    assert year is not None
    for month in year.get_subperiods(periods.MONTH):
        couple.set_input("salary", month, [monthly, 6_000.10])

    couple.set_input("salary", year, [12 * monthly, 72_001.20])
    with pytest.raises(PeriodMismatchError, match="Inconsistent input"):
        couple.set_input("salary", year, [inconsistent, 72_001.20])


@pytest.mark.parametrize("name", ["salary", "age"])
def test_add_consumes_each_month_as_it_arrives(
    single: Simulation, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    year = periods.period(2024)
    assert year is not None
    buffer = numpy.zeros(1, dtype=numpy.float32 if name == "salary" else numpy.int32)

    def load_month(variable_name: str, month: periods.Period) -> numpy.ndarray:
        buffer.fill(month.start.month)
        return buffer

    monkeypatch.setattr(single, "calculate", load_month)
    result = single.calculate_add(name, year)
    numpy.testing.assert_array_equal(
        result, numpy.array([78], dtype=buffer.dtype), strict=True
    )


@pytest.mark.parametrize("explicit_add", [True, False], ids=["add", "flow"])
@pytest.mark.parametrize("masked", [False, True])
def test_annual_salary_rounds_once(
    couple: Simulation, *, explicit_add: bool, masked: bool
) -> None:
    year = periods.period(2024)
    assert year is not None
    for month in year.get_subperiods(periods.MONTH):
        amounts = numpy.array([6_000.10, 5_500.90])
        if masked and month.start.month == 12:
            amounts = numpy.ma.array(amounts, mask=[False, True])
        couple.set_input("salary", month, amounts)

    calculate = couple.calculate_add if explicit_add else couple.calculate
    total = calculate("salary", year)
    expected = numpy.array([72_001.20, 66_010.80], dtype=numpy.float32)
    if masked:
        expected = numpy.ma.array(expected, mask=[False, True])
    cached = couple.get_array("salary", year)
    for result in (total, cached):
        assert isinstance(result, numpy.ndarray)
        numpy.testing.assert_array_equal(result, expected, strict=True)
        numpy.testing.assert_array_equal(numpy.ma.getmaskarray(result), [False, masked])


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
