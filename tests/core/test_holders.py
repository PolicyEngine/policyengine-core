import io
from collections.abc import Callable
from functools import partial

import numpy as np
import pandas as pd
import pytest

from policyengine_core import holders, periods, tools
from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    situation_examples,
)
from policyengine_core.country_template.reforms.add_new_tax import (
    add_new_tax,
    has_car,
    new_tax,
)
from policyengine_core.country_template.variables import housing
from policyengine_core.errors import PeriodMismatchError, SituationParsingError
from policyengine_core.experimental import MemoryConfig
from policyengine_core.holders import Holder
from policyengine_core.simulations import Simulation, SimulationBuilder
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


def _boolean_setter(
    simulation: Simulation, target: str
) -> Callable[[periods.Period, np.typing.ArrayLike], None]:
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
        ("dispatch", np.array(["false", "true"])),
        ("divide", np.array([b"false", b"true"])),
        ("simulation", np.array([b" 0 ", " TrUe "], dtype=object)),
        ("holder", np.array(["FALSE", "1"], dtype=np.dtypes.StringDType())),
    ],
)
def test_boolean_text_sets_values(
    tax_benefit_system: CountryTaxBenefitSystem,
    target: str,
    values: np.typing.ArrayLike,
) -> None:
    simulation = SimulationBuilder().build_default_simulation(
        add_new_tax(tax_benefit_system), 2
    )
    january = periods.period("2024-01")
    assert january is not None
    original = np.array(values, dtype=object, copy=True)
    _boolean_setter(simulation, target)(january, values)
    np.testing.assert_array_equal(
        simulation.get_array("has_car", january), [False, True]
    )
    np.testing.assert_array_equal(np.asarray(values, dtype=object), original)


@pytest.mark.parametrize(
    ("target", "value"),
    [
        ("simulation", "maybe"),
        ("simulation", [b"maybe"]),
        ("simulation", np.array(["maybe"], dtype=object)),
        ("holder", b"maybe"),
        ("holder", ("maybe",)),
        ("holder", np.array(["maybe"])),
        ("holder", np.array(["maybe"], dtype=np.dtypes.StringDType())),
        ("dispatch", ["maybe"]),
        ("divide", [b"maybe"]),
    ],
)
def test_boolean_text_leaves_inputs_and_cache_intact(
    tax_benefit_system: CountryTaxBenefitSystem,
    target: str,
    value: np.typing.ArrayLike,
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
    np.testing.assert_array_equal(simulation.get_array("has_car", february), [False])
    assert simulation.get_array("new_tax", january) is cached
    assert simulation._fast_cache["new_tax", january] is cached
    assert simulation.macro_cache_read


def test_set_input_enum_string(couple):
    simulation = couple
    status_occupancy = np.asarray(["free_lodger"])
    simulation.household.get_holder("housing_occupancy_status").set_input(
        period, status_occupancy
    )
    result = simulation.calculate("housing_occupancy_status", period)
    assert result == housing.HousingOccupancyStatus.free_lodger


def test_set_input_enum_int(couple):
    simulation = couple
    status_occupancy = np.asarray([2], dtype=np.int16)
    simulation.household.get_holder("housing_occupancy_status").set_input(
        period, status_occupancy
    )
    result = simulation.calculate("housing_occupancy_status", period)
    assert result == housing.HousingOccupancyStatus.free_lodger


def test_set_input_enum_item(couple):
    simulation = couple
    status_occupancy = np.asarray([housing.HousingOccupancyStatus.free_lodger])
    simulation.household.get_holder("housing_occupancy_status").set_input(
        period, status_occupancy
    )
    result = simulation.calculate("housing_occupancy_status", period)
    assert result == housing.HousingOccupancyStatus.free_lodger


def test_enum_dtype(couple):
    simulation = couple
    status_occupancy = np.asarray([2], dtype=np.int16)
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
    value = np.asarray(["1980-01-01"], dtype=holder.variable.dtype)
    holder.set_input(periods.period(periods.ETERNITY), value)
    assert holder.get_array(None) == value
    assert holder.get_array(periods.ETERNITY) == value
    assert holder.get_array("2016-01") == value


def test_delete_arrays(single):
    simulation = single
    salary_holder = simulation.person.get_holder("salary")
    salary_holder.set_input(periods.period(2017), np.asarray([30000]))
    salary_holder.set_input(periods.period(2018), np.asarray([60000]))
    assert simulation.person("salary", "2017-01") == 2500
    assert simulation.person("salary", "2018-01") == 5000
    salary_holder.delete_arrays(period=2018)

    salary_array = simulation.get_array("salary", "2017-01")
    assert salary_array is not None
    salary_array = simulation.get_array("salary", "2018-01")
    assert salary_array is None

    salary_holder.set_input(periods.period(2018), np.asarray([15000]))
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
    assert isinstance(total, np.ndarray)
    np.testing.assert_array_equal(
        total, np.array([72_000.15625], dtype=np.float32), strict=True
    )

    single.set_input("salary", year, total)
    for month, original in zip(months, stored, strict=True):
        assert single.get_array("salary", month) is original
    with pytest.raises(PeriodMismatchError, match="Inconsistent input"):
        single.set_input("salary", year, total.astype(np.float64))


def test_entity_salary_accepts_its_own_float32_total(
    tax_benefit_system: CountryTaxBenefitSystem,
) -> None:
    year = periods.period(2024)
    assert year is not None
    months = year.get_subperiods(periods.MONTH)
    amounts = {
        str(month): 6_000.16 if month == year.first_month else 6_000 for month in months
    }
    total = np.float32(72_000.15625)
    salary: dict[str, float | np.floating] = {**amounts, "2024": total}
    situation = {"persons": {"Ann": {"salary": salary}}}
    simulation = SimulationBuilder().build_from_entities(tax_benefit_system, situation)
    for month in months:
        np.testing.assert_array_equal(
            simulation.get_array("salary", month), [np.float32(amounts[str(month)])]
        )
    salary["2024"] = np.float64(total)
    with pytest.raises(SituationParsingError, match="Inconsistent input"):
        SimulationBuilder().build_from_entities(tax_benefit_system, situation)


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
    buffer = np.zeros(1, dtype=np.float32 if name == "salary" else np.int32)

    def load_month(variable_name: str, month: periods.Period) -> np.ndarray:
        buffer.fill(month.start.month)
        return buffer

    monkeypatch.setattr(single, "calculate", load_month)
    result = single.calculate_add(name, year)
    np.testing.assert_array_equal(
        result, np.array([78], dtype=buffer.dtype), strict=True
    )


@pytest.mark.parametrize("explicit_add", [True, False], ids=["add", "flow"])
@pytest.mark.parametrize("masked", [False, True])
def test_annual_salary_rounds_once(
    couple: Simulation, *, explicit_add: bool, masked: bool
) -> None:
    year = periods.period(2024)
    assert year is not None
    for month in year.get_subperiods(periods.MONTH):
        amounts = np.array([6_000.10, 5_500.90])
        if masked and month.start.month == 12:
            amounts = np.ma.array(amounts, mask=[False, True])
        couple.set_input("salary", month, amounts)

    calculate = couple.calculate_add if explicit_add else couple.calculate
    total = calculate("salary", year)
    expected = np.array([72_001.20, 66_010.80], dtype=np.float32)
    if masked:
        expected = np.ma.array(expected, mask=[False, True])
    cached = couple.get_array("salary", year)
    for result in (total, cached):
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, expected, strict=True)
        np.testing.assert_array_equal(np.ma.getmaskarray(result), [False, masked])


def test_get_memory_usage(single):
    simulation = single
    salary_holder = simulation.person.get_holder("salary")
    memory_usage = salary_holder.get_memory_usage()
    assert memory_usage["total_nb_bytes"] == 0
    salary_holder.set_input(periods.period(2017), np.asarray([30000]))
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
    salary_holder.set_input(periods.period(2017), np.asarray([30000]))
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
    salary_holder.set_input(periods.period(2017), np.asarray([30000]))
    salary_holder.set_input(periods.period(2018), np.asarray([60000]))
    assert simulation.person("salary", "2017-01") == 2500
    assert simulation.person("salary", "2018-01") == 5000
    salary_holder.delete_arrays(period=2018)
    salary_holder.set_input(periods.period(2018), np.asarray([15000]))
    assert simulation.person("salary", "2017-01") == 2500
    assert simulation.person("salary", "2018-01") == 1250


def test_cache_disk(couple):
    simulation = couple
    simulation.memory_config = force_storage_on_disk
    month = periods.period("2017-01")
    holder = simulation.person.get_holder("disposable_income")
    data = np.asarray([2000, 3000])
    holder.put_in_cache(data, month)
    stored_data = holder.get_array(month)
    tools.assert_near(data, stored_data)


def test_known_periods(couple):
    simulation = couple
    simulation.memory_config = force_storage_on_disk
    month = periods.period("2017-01")
    month_2 = periods.period("2017-02")
    holder = simulation.person.get_holder("disposable_income")
    data = np.asarray([2000, 3000])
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
    array = np.asarray([2000])
    holder.set_input("2015-01", array)
    assert simulation.calculate("salary", "2015-01") == array


def test_set_input_float_to_int(single):
    simulation = single
    age = np.asarray([50.6])
    simulation.person.get_holder("age").set_input(period, age)
    result = simulation.calculate("age", period)
    assert result == np.asarray([50])


def test__given_nan_float_array__then_set_input_raises_value_error(single):
    simulation = single

    with pytest.raises(ValueError, match=r'variable "salary".*NaN'):
        simulation.set_input("salary", period, np.asarray([np.nan]))


def test__given_nan_int_array__then_set_input_raises_value_error(single):
    simulation = single

    with pytest.raises(ValueError, match=r'variable "age".*NaN'):
        simulation.set_input("age", period, np.asarray([np.nan]))


def test__given_object_array_containing_nan__then_set_input_raises_value_error(
    single,
):
    simulation = single
    age = np.asarray([np.nan], dtype=object)

    with pytest.raises(ValueError, match=r'variable "age".*NaN'):
        simulation.set_input("age", period, age)


def test__given_nan_yearly_input__then_set_input_divide_by_period_raises_value_error(
    single,
):
    simulation = single
    salary_holder = simulation.person.get_holder("salary")

    with pytest.raises(ValueError, match=r'variable "salary".*NaN'):
        holders.set_input_divide_by_period(
            salary_holder,
            periods.period(2017),
            np.asarray([np.nan]),
        )


def test__given_nan_period_dispatch_input__then_helper_raises_value_error(
    single,
):
    simulation = single
    age_holder = simulation.person.get_holder("age")

    with pytest.raises(ValueError, match=r'variable "age".*NaN'):
        holders.set_input_dispatch_by_period(
            age_holder,
            periods.period(2017),
            np.asarray([np.nan]),
        )


def test__given_nan_cache_value__then_put_in_cache_keeps_internal_write_allowed(
    single,
):
    simulation = single
    salary_holder = simulation.person.get_holder("salary")

    salary_holder.put_in_cache(np.asarray([np.nan]), period)

    assert np.isnan(salary_holder.get_array(period)).all()


@pytest.fixture
def car_simulation(isolated_tax_benefit_system) -> Simulation:
    isolated_tax_benefit_system.add_variables(has_car, new_tax)
    return SimulationBuilder().build_default_simulation(isolated_tax_benefit_system, 2)


MISSING_CAR = 'variable "has_car", as the input contains NaN values'
BAD_CAR = """variable "has_car": 'no' is not true, false, 1 or 0"""


@pytest.mark.parametrize(
    "values",
    [
        np.array([1.0, np.nan]),
        [True, None],
        ["false", np.nan],
        pd.Series([False, pd.NA], dtype="boolean"),
        pd.Series([False, pd.NaT], dtype=object),
        np.array([0, "NaT"], dtype="datetime64[D]"),
        pd.Series([pd.NaT, pd.NaT]),
        pd.Series([True, None], dtype=object),
        pd.Series([0, pd.NA], dtype="Int64"),
        pd.Series(["True", pd.NA], dtype="string"),
        pd.Series([True, None], dtype="category"),
        pd.Series(["True", None], dtype="category"),
        np.array(["True", None], dtype=np.dtypes.StringDType(na_object=None)),
        np.array([None, "False"], dtype=object).astype(
            np.dtypes.StringDType(na_object=None)
        ),
        *(
            pd.Series([None, "False"]).to_numpy(
                dtype=np.dtypes.StringDType(na_object=sentinel), na_value=sentinel
            )
            for sentinel in (-1, object())
        ),
        [np.array(np.nan), False],
        *(np.array([True, x], dtype=object) for x in (None, np.nan, pd.NA, pd.NaT)),
    ],
)
def test_boolean_input_rejects_missing(car_simulation: Simulation, values):
    assert period is not None
    with pytest.raises(ValueError, match=MISSING_CAR):
        car_simulation.set_input("has_car", period, values)
    assert car_simulation.get_array("has_car", period) is None
    assert not car_simulation._user_input_keys
    assert car_simulation._inputs_set == 0


@pytest.mark.parametrize("on_branch", [False, True], ids=["root", "branch"])
@pytest.mark.parametrize(
    "route", ["csv", "boolean", "holder", "dispatch", "divide", "variables"]
)
def test_masked_boolean_input_preserves_state(
    car_simulation: Simulation, route: str, *, on_branch: bool
) -> None:
    assert period is not None
    year = periods.period(2017)
    assert year is not None
    car_simulation.set_input("salary", period, [1000, 2000])
    car_simulation.set_input("has_car", period, [False, False])
    simulation = car_simulation.get_branch("cars") if on_branch else car_simulation
    holder = simulation.get_holder("has_car")
    tax = simulation.calculate("new_tax", period)
    np.testing.assert_array_equal(tax, [0, 0])
    keys = simulation._user_input_keys.copy()
    writes = holder._memory_storage._sequence_numbers.copy()
    count = simulation._inputs_set
    values = np.ma.array([1, 0], mask=[True, False])
    if route == "csv":
        values = np.genfromtxt(
            io.StringIO("10,\n11,0\n"), delimiter=",", dtype=int, usemask=True
        )[:, 1]
    elif route == "boolean":
        values = values.astype(bool)

    def write_input(month: periods.Period) -> None:
        if route == "holder":
            holder.set_input(month, values, simulation.branch_name)
        elif route == "dispatch":
            holders.set_input_dispatch_by_period(holder, year, values)
        elif route == "divide":
            holders.set_input_divide_by_period(holder, year, values)
        elif route == "variables":
            SimulationBuilder().build_from_variables(
                simulation.tax_benefit_system,
                {"has_car": {str(month): values}},
                simulation=simulation,
            )
        else:
            simulation.set_input("has_car", month, values)

    with pytest.raises(ValueError, match=MISSING_CAR):
        write_input(period)

    np.testing.assert_array_equal(
        simulation.get_array("has_car", period), [False, False]
    )
    assert simulation.get_array("new_tax", period) is tax
    np.testing.assert_array_equal(tax, [0, 0])
    assert simulation._user_input_keys == keys
    assert holder._memory_storage._sequence_numbers == writes
    assert simulation._inputs_set == count


@pytest.mark.parametrize(
    "records",
    [
        np.array([(np.nan,), (0.0,)], dtype=[("has_car", "f8")]),
        np.array([(b"no",), (b"False",)], dtype=[("has_car", "S5")]),
        np.array([(1, np.nan), (2, 0.0)], dtype=[("id", "i4"), ("has_car", "f8")])[
            ["has_car"]
        ],
    ],
)
def test_structured_boolean_input_requires_a_column(
    car_simulation: Simulation, records: np.ndarray
) -> None:
    assert period is not None
    with pytest.raises(ValueError, match=r'variable "has_car".*structured array'):
        car_simulation.set_input("has_car", period, records)
    assert car_simulation._inputs_set == 0


def test_custom_handler_can_expand_compact_input(car_simulation: Simulation) -> None:
    year = periods.period(2017)
    assert year is not None
    salary = car_simulation.get_holder("salary").variable
    salary.set_input = lambda h, when, x: h._set(
        when.first_month, np.repeat(x, h.population.count)
    )
    car_simulation.set_input("salary", year, [1000])
    np.testing.assert_array_equal(
        car_simulation.get_array("salary", year.first_month), [1000, 1000]
    )


def test_assigned_string_na_keeps_previous_flags(car_simulation: Simulation) -> None:
    assert period is not None
    values = np.array(["1", "0"], dtype=np.dtypes.StringDType(na_object=None))
    car_simulation.set_input("has_car", period, values)
    values[0] = None
    with pytest.raises(ValueError, match=MISSING_CAR):
        car_simulation.set_input("has_car", period, values)
    np.testing.assert_array_equal(
        car_simulation.get_array("has_car", period), [True, False]
    )
    assert car_simulation._inputs_set == 1


@pytest.mark.parametrize(
    "values",
    [
        [np.array("False"), np.array(2)],
        np.array([b"\x00", b"1"], dtype="V1"),
    ],
)
def test_boolean_input_array_cells(
    car_simulation: Simulation, values: list | np.ndarray
) -> None:
    assert period is not None
    car_simulation.set_input("has_car", period, values)
    np.testing.assert_array_equal(
        car_simulation.get_array("has_car", period), [False, True]
    )


def test_input_wrapper_stores_plain_array(car_simulation: Simulation) -> None:
    class Column:
        def __array__(self, dtype=None, copy=None) -> np.ndarray:
            return np.ma.array([1, 2], mask=[True, False], dtype=np.float32)

    assert period is not None
    car_simulation.set_input("salary", period, Column())
    stored = car_simulation.get_array("salary", period)
    assert not np.ma.isMaskedArray(stored)
    np.testing.assert_array_equal(stored, [1, 2])


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        ([True, False], "bool"),
        ([True, False], "boolean"),
        ([True, False], "category"),
        ([1, 0], "Int64"),
        ([1.0, 0.0], "float"),
        (["True", "0"], "category"),
        (["1", "false"], "string"),
        ([True, "False"], object),
    ],
)
def test_boolean_input_reads_table_columns(
    car_simulation: Simulation, values: list, dtype
):
    """A country package can pass a table's column, with its rows reordered."""
    year = periods.period(2017)
    assert period is not None
    assert year is not None
    column = pd.DataFrame({"has_car": pd.Series(values, dtype=dtype)}).iloc[[1, 0]]
    for given in (column["has_car"], column["has_car"].array):
        car_simulation.set_input("has_car", year, given)
        np.testing.assert_array_equal(
            car_simulation.get_array("has_car", period), [False, True]
        )
        car_simulation.delete_arrays("has_car")


@pytest.mark.parametrize("invalid", ["no", "", "  yes ", "2"])
def test_boolean_input_reports_first_bad_text(car_simulation: Simulation, invalid: str):
    assert period is not None
    holder = car_simulation.get_holder("has_car")
    message = f'variable "has_car": {invalid!r} is not true, false, 1 or 0'
    with pytest.raises(ValueError, match=message):
        holder.set_input(period, np.array([invalid, "later"]))


@pytest.mark.parametrize("on_branch", [False, True], ids=["root", "branch"])
@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([False, np.nan], MISSING_CAR),
        ([False, "no"], BAD_CAR),
        ([False, np.array("no")], BAD_CAR),
        ([False], 'variable "has_car", as its length is 1 while there are 2 persons'),
    ],
)
def test_refused_boolean_input_preserves_state(
    car_simulation: Simulation, values: list, message: str, *, on_branch: bool
) -> None:
    assert period is not None
    simulation = car_simulation.get_branch("cars") if on_branch else car_simulation
    simulation.set_input("has_car", period, [True, False])
    tax = simulation.calculate("new_tax", period)
    cache = simulation._fast_cache.copy()
    assert cache["new_tax", period] is tax
    keys = simulation._user_input_keys.copy()
    counters = simulation._inputs_set, simulation._input_epoch
    year = periods.period(2017)
    assert year is not None

    for when in (period, year):
        with pytest.raises(ValueError, match=message):
            simulation.set_input("has_car", when, values)
        np.testing.assert_array_equal(
            simulation.get_array("has_car", period), [True, False]
        )
        assert simulation.get_array("new_tax", period) is tax
        assert simulation._fast_cache.keys() == cache.keys()
        assert all(simulation._fast_cache[k] is v for k, v in cache.items())
        assert simulation._user_input_keys == keys
        assert (simulation._inputs_set, simulation._input_epoch) == counters
        assert simulation.start_instant == period.start


def test_boolean_input_dispatch(car_simulation: Simulation):
    year = periods.period(2017)
    assert year is not None
    assert period is not None
    holder = car_simulation.get_holder("has_car")
    with pytest.raises(ValueError, match=MISSING_CAR):
        holders.set_input_dispatch_by_period(holder, year, np.array([True, None]))
    with pytest.raises(ValueError, match=BAD_CAR):
        car_simulation.set_input("has_car", year, ["1", "no"])
    with pytest.raises(ValueError, match=MISSING_CAR):
        car_simulation.set_input("has_car", year, np.array([0.0, np.nan]))
    holders.set_input_dispatch_by_period(holder, year, np.array([b" FaLse ", b"1"]))
    np.testing.assert_array_equal(holder.get_array(period), [False, True])


def test_boolean_divide_helper_keeps_mixed_inputs(car_simulation: Simulation) -> None:
    year = periods.period(2017)
    assert year is not None
    assert period is not None
    holder = car_simulation.get_holder("has_car")
    with pytest.raises(ValueError, match=MISSING_CAR):
        holders.set_input_divide_by_period(holder, year, ["False", np.nan])
    # A yearly true can be divided exactly when only December is missing.
    for month in year.get_subperiods(periods.MONTH)[:-1]:
        car_simulation.set_input("has_car", month, [False, False])
    holders.set_input_divide_by_period(holder, year, ["False", 2])
    np.testing.assert_array_equal(holder.get_array(period), [False, True])


def test_boolean_input_parsing_excludes_internal_writes(car_simulation: Simulation):
    class CalculatedFlag(Variable):
        value_type = bool
        entity = has_car.entity
        definition_period = periods.MONTH
        label = "Calculated flag"

        def formula(self, month):
            return np.array([np.nan, 0.0])

    assert period is not None
    car_simulation.tax_benefit_system.add_variable(CalculatedFlag)
    result = car_simulation.calculate("CalculatedFlag", period)
    np.testing.assert_array_equal(result, [True, False])
    holder = car_simulation.get_holder("has_car")
    holder.put_in_cache(np.array([np.nan, 0.0]), period)
    np.testing.assert_array_equal(holder.get_array(period), [True, False])
    with pytest.raises(ValueError, match=MISSING_CAR):
        holder.set_input(period, np.array([np.nan, 0.0]))
