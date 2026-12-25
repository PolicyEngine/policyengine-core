"""Stored current-law values: export, save, load and supply.

A simulation without a reform exports the values of every variable that
declares ``current_law_read = True``, for the calculation year (and its months
for monthly variables), with each entity's ID array. The values are saved to
one HDF5 file, whose JSON manifest names the format and its version, and
loaded back. A reform simulation given them (``current_law_values=`` or
``supply_current_law_values``) checks each entity's ID array against them and
returns them for declared reads before building a current-law copy. A copy
that is built starts from them as calculated values, never as inputs.
"""

from __future__ import annotations

import copy
import datetime
import functools
import importlib
import inspect
import json
import logging
import os
import pickle
import stat
from typing import cast

import h5py
import numpy as np
import pytest

from policyengine_core import errors
from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    Microsimulation,
    Simulation,
)
from policyengine_core.country_template.entities import Household, Person
from policyengine_core.enums import Enum, EnumArray
from policyengine_core.periods import ETERNITY, MONTH, YEAR, period
from policyengine_core.variables import Variable

YEAR_PERIOD = "2022"
MONTH_PERIOD = "2022-01"
MONTHS = [f"2022-{month:02d}" for month in range(1, 13)]
INSTANT = "2022-01-01"
REFORM = {"taxes.income_tax_rate": {INSTANT: 0.42}}
SOURCE_RUN_ID = "current-law-run-1"
VALUES_LOGGER = "policyengine_core.simulations.current_law_values"


def _situation(person_names=("a", "b"), households=None):
    salaries = {"a": 48000.0, "b": 30000.0}
    if households is None:
        households = {"h": list(person_names)}
    return {
        "persons": {
            name: {"salary": {YEAR_PERIOD: salaries[name]}} for name in person_names
        },
        "households": {
            household: {"parents": members} for household, members in households.items()
        },
    }


SITUATION = _situation()


class TaxBand(Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class ReorderedTaxBand(Enum):
    HIGH = "High"
    LOW = "Low"
    MEDIUM = "Medium"


class TaxBandWithoutMedium(Enum):
    LOW = "Low"
    HIGH = "High"


def _tax_band_variable(band_class):
    medium = getattr(band_class, "MEDIUM", band_class.HIGH)

    class stored_tax_band(Variable):
        label = "Band of the month's income tax"
        value_type = Enum
        possible_values = band_class
        default_value = band_class.LOW
        entity = Person
        definition_period = MONTH
        current_law_read = True

        def formula(person, period, parameters):
            tax = person("income_tax", period)
            return np.where(
                tax >= 1000,
                band_class.HIGH,
                np.where(tax >= 500, medium, band_class.LOW),
            )

    return stored_tax_band


# Registered variables of every value type core stores.


class stored_monthly_tax(Variable):
    label = "Income tax in the month"
    value_type = float
    entity = Person
    definition_period = MONTH
    current_law_read = True

    def formula(person, period, parameters):
        return person("income_tax", period)


class stored_household_yearly_tax(Variable):
    label = "Household income tax in the year"
    value_type = float
    entity = Household
    definition_period = YEAR
    current_law_read = True

    def formula(household, period, parameters):
        return household.sum(household.members("income_tax", period, options=["add"]))


class stored_pays_over_500(Variable):
    label = "Whether the month's income tax is over 500"
    value_type = bool
    entity = Person
    definition_period = MONTH
    current_law_read = True

    def formula(person, period, parameters):
        return person("income_tax", period) > 500


class stored_tax_thousands(Variable):
    label = "Whole thousands of the year's income tax"
    value_type = int
    entity = Person
    definition_period = YEAR
    current_law_read = True

    def formula(person, period, parameters):
        return person("income_tax", period, options=["add"]) // 1000


class stored_tax_label(Variable):
    label = "A label naming the year's income tax in thousands"
    value_type = str
    entity = Person
    definition_period = YEAR
    current_law_read = True

    def formula(person, period, parameters):
        thousands = person("stored_tax_thousands", period)
        return np.array([f"thousands-{number}" for number in thousands], dtype=object)


class stored_tax_due_date(Variable):
    label = "The day the year's income tax is due"
    value_type = datetime.date
    entity = Person
    definition_period = YEAR
    current_law_read = True

    def formula(person, period, parameters):
        thousands = person("stored_tax_thousands", period)
        return np.datetime64("2023-01-31") + thousands.astype("timedelta64[D]")


class stored_person_position(Variable):
    label = "Each person's position, for all time"
    value_type = int
    entity = Person
    definition_period = ETERNITY
    current_law_read = True

    def formula(person, period, parameters):
        return np.arange(person.count)


class stored_uprated_amount(Variable):
    label = "An amount uprated by the income tax rate, with no formula"
    value_type = float
    entity = Person
    definition_period = YEAR
    current_law_read = True
    uprating = "taxes.income_tax_rate"


class reads_a_supplied_value(Variable):
    label = "The supplied current-law tax, or zero"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        supplied = person.simulation.supplied_current_law_value(
            "stored_monthly_tax", period
        )
        return person.filled_array(0.0) if supplied is None else supplied


REGISTERED_VARIABLES = (
    stored_monthly_tax,
    stored_household_yearly_tax,
    stored_pays_over_500,
    stored_tax_thousands,
    stored_tax_label,
    stored_tax_due_date,
    stored_person_position,
    stored_uprated_amount,
)


def _system_class(band_class):
    class ValuesSystem(CountryTaxBenefitSystem):
        def __init__(self, reform=None):
            super().__init__(reform=reform)
            for variable in (
                *REGISTERED_VARIABLES,
                _tax_band_variable(band_class),
                reads_a_supplied_value,
            ):
                self.add_variable(variable)

    return ValuesSystem


def _values_module():
    """Import and return the new ``current_law_values`` module.

    Fail on an assertion, not an error, while the module, or the names it adds
    to ``errors`` and ``Simulation``, are missing.
    """
    try:
        module = importlib.import_module(
            "policyengine_core.simulations.current_law_values"
        )
    except ModuleNotFoundError:
        module = None
    assert module is not None, "policyengine_core.simulations.current_law_values"
    assert hasattr(errors, "CurrentLawValuesMismatchError")
    assert hasattr(Simulation, "supply_current_law_values")
    assert hasattr(Simulation, "supplied_current_law_value")
    assert "current_law_values" in inspect.signature(Simulation.__init__).parameters
    return module


@functools.cache
def _simulation_classes(band_class=TaxBand):
    system_class = _system_class(band_class)
    current_law_system = system_class()

    class ValuesSimulation(Simulation):
        default_tax_benefit_system = system_class
        default_tax_benefit_system_instance = current_law_system

    class ValuesMicrosimulation(Microsimulation):
        default_tax_benefit_system = system_class
        default_tax_benefit_system_instance = current_law_system

    return ValuesSimulation, ValuesMicrosimulation


def _simulation(reform=REFORM, situation=SITUATION, band_class=TaxBand, **options):
    simulation_class, _ = _simulation_classes(band_class)
    return simulation_class(situation=situation, reform=reform, **options)


def _microsimulation(reform=REFORM, **options):
    _, microsimulation_class = _simulation_classes()
    return microsimulation_class(reform=reform, **options)


def _exported(simulation=None, source_run_id=SOURCE_RUN_ID):
    module = _values_module()
    if simulation is None:
        simulation = _simulation(reform=None)
    return module.export_current_law_values(
        simulation, YEAR_PERIOD, source_run_id=source_run_id
    )


def _registered_reads():
    """Each registered variable's entity, name and every period export saves."""
    system = _simulation_classes()[0].default_tax_benefit_system_instance
    reads = []
    for variable in system.variables.values():
        if not variable.current_law_read:
            continue
        if variable.definition_period == MONTH:
            variable_periods = MONTHS
        elif variable.definition_period == YEAR:
            variable_periods = [YEAR_PERIOD]
        else:
            variable_periods = [ETERNITY]
        reads.extend(
            (variable.entity.key, variable.name, variable_period)
            for variable_period in variable_periods
        )
    return reads


def _assert_same_values(actual, expected):
    if isinstance(expected, EnumArray):
        assert isinstance(actual, EnumArray)
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
        assert actual.possible_values is expected.possible_values
        return
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def _names(enum_array):
    return [item.name for item in enum_array.decode()]


def test_export_save_load_and_supply_give_the_copys_values_for_each_registered_variable(
    tmp_path,
):
    module = _values_module()
    exported = _exported()
    path = tmp_path / "current_law_values.h5"
    exported.save(path)
    loaded = module.CurrentLawValues.load(path)
    assert loaded.source_run_id == SOURCE_RUN_ID

    supplied = _simulation(current_law_values=loaded)
    calculated = _simulation()
    reads = _registered_reads()
    assert len(reads) == 12 * 3 + 6  # three monthly, five yearly, one eternal

    for entity_key, variable, variable_period in reads:
        expected = calculated.populations[entity_key].current_law(
            variable, variable_period
        )
        actual = supplied.populations[entity_key].current_law(variable, variable_period)
        _assert_same_values(actual, expected)
    # The reform changes these, so the reads above did not return its values.
    assert not np.array_equal(
        supplied.persons("stored_monthly_tax", MONTH_PERIOD),
        supplied.persons.current_law("stored_monthly_tax", MONTH_PERIOD),
    )
    assert _names(supplied.persons.current_law("stored_tax_band", MONTH_PERIOD)) == [
        "MEDIUM",
        "LOW",
    ]
    assert list(supplied.persons.current_law("stored_tax_label", YEAR_PERIOD)) == [
        "thousands-7",
        "thousands-4",
    ]


def test_a_run_with_every_read_supplied_builds_no_copy():
    simulation = _simulation(current_law_values=_exported())

    for entity_key, variable, variable_period in _registered_reads():
        simulation.populations[entity_key].current_law(variable, variable_period)

    assert "baseline" not in simulation.branches
    # A run without the values builds the copy for the same reads.
    without = _simulation()
    without.persons.current_law("stored_monthly_tax", MONTH_PERIOD)
    assert "baseline" in without.branches


def test_a_period_that_was_not_supplied_is_calculated_by_the_copy():
    simulation = _simulation(current_law_values=_exported())
    calculated = _simulation()

    for variable, variable_period in [
        ("stored_monthly_tax", "2023-01"),
        ("stored_tax_thousands", "2023"),
    ]:
        _assert_same_values(
            simulation.persons.current_law(variable, variable_period),
            calculated.persons.current_law(variable, variable_period),
        )
    assert "baseline" in simulation.branches


@pytest.mark.parametrize("supplied_through", ["constructor", "method"])
@pytest.mark.parametrize(
    ("situation", "entity"),
    [
        pytest.param(
            _situation(households={"h1": ["a"], "h2": ["b"]}),
            "household",
            id="a-household-dropped",
        ),
        pytest.param(
            _situation(person_names=("b", "a")), "person", id="two-people-swapped"
        ),
    ],
)
def test_an_id_array_that_differs_is_refused_naming_the_entity(
    situation, entity, supplied_through
):
    _values_module()
    # The values come from a run with one household of two people, a then b.
    exported = _exported()

    if supplied_through == "constructor":
        with pytest.raises(errors.CurrentLawValuesMismatchError) as raised:
            _simulation(situation=situation, current_law_values=exported)
    else:
        simulation = _simulation(situation=situation)
        with pytest.raises(errors.CurrentLawValuesMismatchError) as raised:
            simulation.supply_current_law_values(exported)

    assert raised.value.entity == entity
    assert entity in str(raised.value)
    assert isinstance(raised.value, ValueError)


def test_values_supplied_after_construction_are_checked_and_read():
    simulation = _simulation()
    exported = _exported()

    simulation.supply_current_law_values(exported)

    expected = _simulation().persons.current_law("stored_monthly_tax", MONTH_PERIOD)
    np.testing.assert_array_equal(
        simulation.persons.current_law("stored_monthly_tax", MONTH_PERIOD), expected
    )
    assert "baseline" not in simulation.branches


def test_a_supplied_value_is_not_an_input_and_never_an_uprating_base():
    module = _values_module()
    current_law = _simulation(reform=None)
    supplied_amount = np.array([100.0, 200.0], dtype=np.float32)
    values = module.CurrentLawValues(
        arrays={
            (
                "stored_uprated_amount",
                module.PeriodKey.from_period(period(YEAR_PERIOD)),
            ): supplied_amount
        },
        entity_ids={
            key: np.asarray(population.ids)
            for key, population in current_law.populations.items()
        },
    )
    simulation = _simulation(current_law_values=values)

    np.testing.assert_array_equal(
        simulation.persons.current_law("stored_uprated_amount", YEAR_PERIOD),
        supplied_amount,
    )
    copy = simulation.current_law_simulation()
    # The copy starts from the supplied value, as a calculated value.
    np.testing.assert_array_equal(
        copy.calculate("stored_uprated_amount", YEAR_PERIOD), supplied_amount
    )
    assert "stored_uprated_amount" not in simulation.input_variables
    assert "stored_uprated_amount" not in copy.input_variables
    assert "stored_uprated_amount" not in copy.get_input_variables(
        include_computed_variables=False
    )
    # An input would be uprated into the next year; a calculated value is not.
    np.testing.assert_array_equal(
        simulation.persons.current_law("stored_uprated_amount", "2023"), [0.0, 0.0]
    )


def test_a_copy_built_with_supplied_values_starts_from_them():
    module = _values_module()
    exported = _exported()
    # Values that differ from what current law calculates, so a copy that
    # recalculated them would show it.
    month_key = (
        "stored_monthly_tax",
        module.PeriodKey.from_period(period(MONTH_PERIOD)),
    )
    altered_arrays = dict(exported.arrays)
    altered_arrays[month_key] = np.array([1.0, 2.0], dtype=np.float32)
    altered = module.CurrentLawValues(
        arrays=altered_arrays,
        entity_ids=exported.entity_ids,
        source_run_id=exported.source_run_id,
        enum_members=exported.enum_members,
    )
    simulation = _simulation(current_law_values=altered)

    copy = simulation.current_law_simulation()

    np.testing.assert_array_equal(
        copy.calculate("stored_monthly_tax", MONTH_PERIOD), [1.0, 2.0]
    )
    # A branch of the copy starts from them too.
    branch = copy.get_branch("scratch")
    np.testing.assert_array_equal(
        branch.calculate("stored_monthly_tax", MONTH_PERIOD), [1.0, 2.0]
    )


def test_a_supplied_read_returns_a_read_only_array():
    simulation = _simulation(current_law_values=_exported())

    values = simulation.persons.current_law("stored_monthly_tax", MONTH_PERIOD)

    assert not values.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        values[0] = 0.0


def test_supplied_current_law_value_returns_the_supplied_array_or_none():
    exported = _exported()
    simulation = _simulation(current_law_values=exported)
    expected = _simulation().persons.current_law("stored_monthly_tax", MONTH_PERIOD)

    np.testing.assert_array_equal(
        simulation.supplied_current_law_value("stored_monthly_tax", MONTH_PERIOD),
        expected,
    )
    assert (
        simulation.supplied_current_law_value("stored_monthly_tax", "2023-01") is None
    )
    assert "baseline" not in simulation.branches
    # Without supplied values, and without a reform, there is nothing supplied.
    assert (
        _simulation().supplied_current_law_value("stored_monthly_tax", MONTH_PERIOD)
        is None
    )
    no_reform = _simulation(reform=None, current_law_values=exported)
    assert (
        no_reform.supplied_current_law_value("stored_monthly_tax", MONTH_PERIOD) is None
    )
    # It is a declared call: an undeclared variable raises.
    with pytest.raises(errors.UndeclaredCurrentLawReadError, match="income_tax"):
        simulation.supplied_current_law_value("income_tax", MONTH_PERIOD)


def test_supplied_current_law_value_is_reported_to_the_tracer():
    simulation = _simulation(current_law_values=_exported(), trace=True)

    simulation.calculate("reads_a_supplied_value", MONTH_PERIOD)

    node = next(
        node
        for node in simulation.tracer.trees
        if node.name == "reads_a_supplied_value"
    )
    assert [
        (call.call, call.variable, str(call.period)) for call in node.current_law_calls
    ] == [("supplied_current_law_value", "stored_monthly_tax", MONTH_PERIOD)]


def test_enum_values_are_supplied_by_member_name():
    _values_module()
    exported = _exported()

    simulation = _simulation(band_class=ReorderedTaxBand, current_law_values=exported)
    # An enum variable's values are an EnumArray.
    bands = cast(
        "EnumArray", simulation.persons.current_law("stored_tax_band", MONTH_PERIOD)
    )

    assert bands.possible_values is ReorderedTaxBand
    assert _names(bands) == ["MEDIUM", "LOW"]
    assert "baseline" not in simulation.branches


def test_an_enum_member_the_current_class_lacks_is_refused_naming_the_variable():
    _values_module()
    exported = _exported()

    with pytest.raises(errors.CurrentLawValuesMismatchError) as raised:
        _simulation(band_class=TaxBandWithoutMedium, current_law_values=exported)

    assert raised.value.variable == "stored_tax_band"
    assert "stored_tax_band" in str(raised.value)
    assert "MEDIUM" in str(raised.value)


def test_branches_and_clones_made_with_the_copy_keep_the_supplied_values():
    simulation = _simulation(current_law_values=_exported())
    expected = _simulation().persons.current_law("stored_monthly_tax", MONTH_PERIOD)

    branch = simulation.get_branch("scratch")
    np.testing.assert_array_equal(
        branch.persons.current_law("stored_monthly_tax", MONTH_PERIOD), expected
    )
    assert "baseline" not in simulation.branches
    # A clone made once the copy exists keeps a copy of that copy, and the
    # values it started from.
    simulation.current_law_simulation()
    clone = simulation.clone()
    np.testing.assert_array_equal(
        clone.supplied_current_law_value("stored_monthly_tax", MONTH_PERIOD), expected
    )


def test_supplying_is_refused_once_the_copy_is_built():
    exported = _exported()
    simulation = _simulation()
    simulation.current_law_simulation()

    with pytest.raises(ValueError, match="current-law copy"):
        simulation.supply_current_law_values(exported)


def test_supplying_is_refused_on_a_read_only_simulation():
    exported = _exported()
    simulation = _simulation()
    simulation.make_read_only()

    with pytest.raises(errors.ReadOnlySimulationError):
        simulation.supply_current_law_values(exported)


def test_export_refuses_a_simulation_that_compares_with_current_law():
    module = _values_module()

    with pytest.raises(ValueError, match="compares with current law"):
        module.export_current_law_values(_simulation(), YEAR_PERIOD)


def test_the_file_is_one_hdf5_file_with_a_versioned_manifest(tmp_path):
    module = _values_module()
    path = tmp_path / "values.h5"

    _exported().save(path)

    assert [item.name for item in tmp_path.iterdir()] == ["values.h5"]
    with h5py.File(path, "r") as file:
        manifest = json.loads(file.attrs["manifest"])
    assert manifest["format"] == module.FORMAT_NAME
    assert manifest["format_version"] == module.FORMAT_VERSION == 1
    assert manifest["source_run_id"] == SOURCE_RUN_ID
    assert manifest["calculated_values"] is True
    listed = {
        (entry["variable"], entry["period"]["unit"], entry["period"]["start"])
        for entry in manifest["arrays"]
    }
    assert ("stored_monthly_tax", "month", "2022-03-01") in listed
    assert ("stored_person_position", "eternity", "0001-01-01") in listed
    band = next(
        entry for entry in manifest["arrays"] if entry["variable"] == "stored_tax_band"
    )
    assert band["enum_members"] == ["LOW", "MEDIUM", "HIGH"]
    assert {entity["key"] for entity in manifest["entities"]} == {"person", "household"}


def test_load_refuses_another_format_or_a_newer_version(tmp_path):
    module = _values_module()
    path = tmp_path / "values.h5"
    _exported().save(path)
    with h5py.File(path, "r") as file:
        manifest = json.loads(file.attrs["manifest"])

    for changes, message in [
        ({"format": "something else"}, "format"),
        ({"format_version": module.FORMAT_VERSION + 1}, "version"),
    ]:
        with h5py.File(path, "a") as file:
            file.attrs["manifest"] = json.dumps({**manifest, **changes})
        with pytest.raises(ValueError, match=message):
            module.CurrentLawValues.load(path)


def test_load_ignores_groups_it_does_not_know(tmp_path):
    module = _values_module()
    path = tmp_path / "values.h5"
    exported = _exported()
    exported.save(path)
    with h5py.File(path, "a") as file:
        file.create_group("seeds").create_dataset("extra", data=np.arange(3))

    loaded = module.CurrentLawValues.load(path)

    assert set(loaded.arrays) == set(exported.arrays)
    for key, array in exported.arrays.items():
        np.testing.assert_array_equal(loaded.arrays[key], array)


def test_a_subsampled_reform_simulation_drops_its_supplied_values_and_logs_it(
    tmp_path, caplog
):
    module = _values_module()
    path = tmp_path / "values.h5"
    module.export_current_law_values(
        _microsimulation(reform=None), YEAR_PERIOD, source_run_id=SOURCE_RUN_ID
    ).save(path)
    supplied = _microsimulation(current_law_values=module.CurrentLawValues.load(path))
    without = _microsimulation()

    with caplog.at_level(logging.WARNING, logger=VALUES_LOGGER):
        supplied.subsample(n=3, seed="current-law-values", time_period=YEAR_PERIOD)
    without.subsample(n=3, seed="current-law-values", time_period=YEAR_PERIOD)

    records = [record for record in caplog.records if record.name == VALUES_LOGGER]
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert SOURCE_RUN_ID in records[0].getMessage()
    assert (
        supplied.supplied_current_law_value("stored_monthly_tax", MONTH_PERIOD) is None
    )
    for variable, variable_period in [
        ("stored_monthly_tax", MONTH_PERIOD),
        ("stored_tax_thousands", YEAR_PERIOD),
    ]:
        np.testing.assert_array_equal(
            supplied.persons.current_law(variable, variable_period),
            without.persons.current_law(variable, variable_period),
        )


def _result_or_error(action):
    try:
        return action(), None
    except Exception as error:  # noqa: BLE001  # reported by the assertion that follows
        return None, error


def test_pickled_values_stay_equal_and_read_only():
    exported = _exported()

    restored, error = _result_or_error(lambda: pickle.loads(pickle.dumps(exported)))  # noqa: S301  # reads a pickle this test wrote itself

    assert error is None, f"pickling CurrentLawValues raised {error!r}"
    assert restored.source_run_id == exported.source_run_id
    assert dict(restored.enum_members) == dict(exported.enum_members)
    assert set(restored.arrays) == set(exported.arrays)
    for key, array in exported.arrays.items():
        np.testing.assert_array_equal(restored.arrays[key], array)
        assert not restored.arrays[key].flags.writeable
    for entity_key, ids in exported.entity_ids.items():
        np.testing.assert_array_equal(restored.entity_ids[entity_key], ids)
        assert not restored.entity_ids[entity_key].flags.writeable


def test_a_deep_copied_simulation_keeps_its_supplied_values():
    simulation = _simulation(current_law_values=_exported())
    expected = _simulation().persons.current_law("stored_tax_band", MONTH_PERIOD)

    restored, error = _result_or_error(lambda: copy.deepcopy(simulation))

    assert error is None, f"deep-copying the simulation raised {error!r}"
    bands = restored.persons.current_law("stored_tax_band", MONTH_PERIOD)
    _assert_same_values(bands, expected)
    assert not bands.flags.writeable
    assert "baseline" not in restored.branches


NEW_SALARIES = [100000.0, 10000.0]


def test_a_clone_made_before_the_copy_is_built_reads_current_law_of_its_own_inputs():
    simulation = _simulation(current_law_values=_exported())

    clone = simulation.clone()
    clone.delete_arrays("salary")
    clone.set_input("salary", YEAR_PERIOD, NEW_SALARIES)

    without_values = _simulation()
    without_values.delete_arrays("salary")
    without_values.set_input("salary", YEAR_PERIOD, NEW_SALARIES)
    expected = without_values.persons.current_law("stored_tax_thousands", YEAR_PERIOD)
    np.testing.assert_array_equal(expected, [15, 1])
    np.testing.assert_array_equal(
        clone.persons.current_law("stored_tax_thousands", YEAR_PERIOD), expected
    )
    assert clone.supplied_current_law_value("stored_tax_thousands", YEAR_PERIOD) is None
    # The simulation cloned keeps its values.
    np.testing.assert_array_equal(
        simulation.persons.current_law("stored_tax_thousands", YEAR_PERIOD), [7, 4]
    )
    assert "baseline" not in simulation.branches


def test_a_declared_read_of_a_variable_holding_an_input_reads_the_input():
    simulation = _simulation()
    simulation.set_input("stored_tax_thousands", YEAR_PERIOD, [99, 98])

    simulation.supply_current_law_values(_exported())

    np.testing.assert_array_equal(
        simulation.persons.current_law("stored_tax_thousands", YEAR_PERIOD), [99, 98]
    )
    assert (
        simulation.supplied_current_law_value("stored_tax_thousands", YEAR_PERIOD)
        is None
    )
    # Other supplied values still answer without building the copy.
    copies_before = "baseline" in simulation.branches
    simulation.persons.current_law("stored_monthly_tax", MONTH_PERIOD)
    assert ("baseline" in simulation.branches) == copies_before


def test_a_rebuilt_population_drops_the_supplied_values_and_logs_it(caplog):
    simulation = _simulation(current_law_values=_exported())
    one_person = _simulation(reform=None, situation=_situation(person_names=("a",)))

    with caplog.at_level(logging.WARNING, logger=VALUES_LOGGER):
        simulation.build_from_populations(one_person.populations)

    assert simulation.persons.count == 1
    assert (
        simulation.supplied_current_law_value("stored_monthly_tax", MONTH_PERIOD)
        is None
    )
    records = [record for record in caplog.records if record.name == VALUES_LOGGER]
    assert len(records) == 1
    assert SOURCE_RUN_ID in records[0].getMessage()


@pytest.mark.parametrize("positions", [[0, 5], [0, -1]], ids=["too-high", "negative"])
def test_an_enum_position_outside_the_saved_members_is_refused(positions):
    module = _values_module()
    exported = _exported()
    band_key = ("stored_tax_band", module.PeriodKey.from_period(period(MONTH_PERIOD)))
    arrays = dict(exported.arrays)
    arrays[band_key] = np.array(positions, dtype=np.int16)
    damaged = module.CurrentLawValues(
        arrays=arrays,
        entity_ids=exported.entity_ids,
        source_run_id=exported.source_run_id,
        enum_members=exported.enum_members,
    )

    _, error = _result_or_error(lambda: _simulation(current_law_values=damaged))

    assert isinstance(error, errors.CurrentLawValuesMismatchError), repr(error)
    assert error.variable == "stored_tax_band"


def test_an_array_whose_length_differs_from_its_entity_is_refused():
    module = _values_module()
    exported = _exported()
    month_key = (
        "stored_monthly_tax",
        module.PeriodKey.from_period(period(MONTH_PERIOD)),
    )
    arrays = dict(exported.arrays)
    arrays[month_key] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    damaged = module.CurrentLawValues(
        arrays=arrays,
        entity_ids=exported.entity_ids,
        source_run_id=exported.source_run_id,
        enum_members=exported.enum_members,
    )

    _, error = _result_or_error(lambda: _simulation(current_law_values=damaged))

    assert isinstance(error, errors.CurrentLawValuesMismatchError), repr(error)
    assert error.variable == "stored_monthly_tax"


def _with_byte_string_ids(simulation):
    for population in simulation.populations.values():
        population.ids = np.char.encode(np.asarray(population.ids).astype(str), "utf-8")
    return simulation


def test_byte_string_ids_are_accepted_after_save_and_load(tmp_path):
    module = _values_module()
    path = tmp_path / "values.h5"
    current_law = _with_byte_string_ids(_simulation(reform=None))
    module.export_current_law_values(current_law, YEAR_PERIOD).save(path)
    loaded = module.CurrentLawValues.load(path)
    simulation = _with_byte_string_ids(_simulation())

    _, error = _result_or_error(lambda: simulation.supply_current_law_values(loaded))

    assert error is None, repr(error)


def test_a_copy_built_through_the_baseline_alias_hands_out_writable_values():
    simulation = _simulation(current_law_values=_exported())
    expected = _simulation().persons.current_law("stored_monthly_tax", MONTH_PERIOD)

    values = simulation.baseline.calculate("stored_monthly_tax", MONTH_PERIOD)

    np.testing.assert_array_equal(values, expected)
    assert values.flags.writeable


def test_supplying_values_to_a_branch_is_refused():
    exported = _exported()
    branch = _simulation().get_branch("scratch")

    with pytest.raises(ValueError, match="branched from"):
        branch.supply_current_law_values(exported)


def test_a_failed_subsample_keeps_the_supplied_values(caplog):
    simulation = _simulation(current_law_values=_exported())

    # A simulation built from a situation has no dataset to subsample.
    with (
        caplog.at_level(logging.WARNING, logger=VALUES_LOGGER),
        pytest.raises(AttributeError),
    ):
        simulation.subsample(n=1)

    assert (
        simulation.supplied_current_law_value("stored_monthly_tax", MONTH_PERIOD)
        is not None
    )
    assert not [record for record in caplog.records if record.name == VALUES_LOGGER]


def test_a_simulation_assigned_to_baseline_is_not_filled():
    simulation = _simulation(current_law_values=_exported())
    assigned = _simulation(reform=None)
    simulation.baseline = assigned
    expected = _simulation().persons.current_law("stored_monthly_tax", MONTH_PERIOD)

    np.testing.assert_array_equal(
        simulation.persons.current_law("stored_monthly_tax", MONTH_PERIOD), expected
    )
    holder = assigned.get_holder("stored_monthly_tax")
    assert holder.get_array(period(MONTH_PERIOD)) is None


def test_add_and_divide_reads_go_to_the_copy_which_starts_from_the_supplied_months():
    simulation = _simulation(current_law_values=_exported())
    calculated = _simulation()

    np.testing.assert_array_equal(
        simulation.persons.current_law(
            "stored_monthly_tax", YEAR_PERIOD, options=["add"]
        ),
        calculated.persons.current_law(
            "stored_monthly_tax", YEAR_PERIOD, options=["add"]
        ),
    )
    assert "baseline" in simulation.branches


def _current_umask():
    umask = os.umask(0)
    os.umask(umask)
    return umask


def test_the_saved_file_has_the_mode_a_new_file_gets(tmp_path):
    path = tmp_path / "values.h5"

    _exported().save(path)

    assert stat.S_IMODE(path.stat().st_mode) == 0o666 & ~_current_umask()
    assert [item.name for item in tmp_path.iterdir()] == ["values.h5"]


def test_a_population_replaced_directly_drops_the_values_before_filling_a_copy(caplog):
    simulation = _simulation(current_law_values=_exported())
    one_person = _simulation(reform=None, situation=_situation(person_names=("a",)))
    # Replace the population the way build_from_populations does, without it.
    simulation.populations = one_person.populations
    simulation.link_to_entities_instances()
    simulation.create_shortcuts()
    simulation.persons = simulation.populations["person"]

    with caplog.at_level(logging.WARNING, logger=VALUES_LOGGER):
        copy, error = _result_or_error(simulation.current_law_simulation)

    assert error is None, repr(error)
    assert copy.persons.count == 1
    assert (
        simulation.supplied_current_law_value("stored_monthly_tax", MONTH_PERIOD)
        is None
    )
    records = [record for record in caplog.records if record.name == VALUES_LOGGER]
    assert len(records) == 1


def test_an_input_set_after_a_supplied_read_does_not_change_later_reads():
    def read_set_and_read_again(simulation):
        first = simulation.persons.current_law("stored_tax_thousands", YEAR_PERIOD)
        first = np.array(first, copy=True)
        simulation.set_input("stored_tax_thousands", YEAR_PERIOD, [99, 98])
        second = simulation.persons.current_law("stored_tax_thousands", YEAR_PERIOD)
        return first, second

    first, second = read_set_and_read_again(_simulation(current_law_values=_exported()))
    _, second_without_values = read_set_and_read_again(_simulation())

    # Without supplied values the first read built the copy, which the later
    # input does not reach; one run gives one current-law value.
    np.testing.assert_array_equal(second_without_values, [7, 4])
    np.testing.assert_array_equal(second, first)
    np.testing.assert_array_equal(second, second_without_values)


def test_saving_never_changes_the_process_umask(tmp_path, monkeypatch):
    path = tmp_path / "values.h5"
    exported = _exported()
    expected_mode = 0o666 & ~_current_umask()

    def refuse_umask(mask):
        msg = "save changed the process umask"
        raise AssertionError(msg)

    monkeypatch.setattr(os, "umask", refuse_umask)
    _, error = _result_or_error(lambda: exported.save(path))
    monkeypatch.undo()

    assert error is None, repr(error)
    assert stat.S_IMODE(path.stat().st_mode) == expected_mode
