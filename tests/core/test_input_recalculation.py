"""Replacing inputs on the original simulation."""

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import Simulation
from policyengine_core.data_storage.store_history import StoreHistory
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.tools.simulation_dumper import (
    dump_simulation,
    restore_simulation,
)
from tests.fixtures.branch_input_invalidation import (
    _one_person_system,
    _yearly_variable,
)

MONTH = periods.period("2022-01")


def _simulation(salary):
    return Simulation(situation={"persons": {"a": {"salary": {str(MONTH): salary}}}})


def test_replacing_salary_recalculates_tax():
    simulation = _simulation(3000)
    initial = simulation.calculate("income_tax", MONTH)
    assert np.asarray(initial)[0] == pytest.approx(450)
    simulation.set_input("salary", MONTH, [2000])
    tax = simulation.calculate("income_tax", MONTH)
    assert np.asarray(tax)[0] == pytest.approx(300)
    np.testing.assert_array_equal(tax, _simulation(2000).calculate("income_tax", MONTH))
    simulation.set_input("salary", MONTH, [2000])
    np.testing.assert_array_equal(simulation.calculate("income_tax", MONTH), tax)


def test_explicit_tax_and_unrelated_calculation_survive():
    simulation = _simulation(3000)
    simulation.set_input("income_tax", MONTH, [123])
    simulation.calculate("disposable_income", MONTH)
    simulation.set_input("salary", MONTH, [2000])
    age = simulation.calculate("age", MONTH)
    simulation.set_input("income_tax", periods.period("2023-01"), [456])
    np.testing.assert_array_equal(simulation.calculate("income_tax", MONTH), [123])
    np.testing.assert_array_equal(simulation.get_array("age", MONTH), age)


def test_formula_replacing_its_input_returns_the_stable_result():
    def result(person, period):
        source = person("source", period)
        person.simulation.set_input("source", period, [3.0])
        return source * 2

    system = _one_person_system(
        _yearly_variable("source", lambda person, period: np.ones(person.count)),
        _yearly_variable("result", result),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    np.testing.assert_array_equal(simulation.calculate("result", "2020"), [6.0])
    np.testing.assert_array_equal(simulation.calculate("result", "2020"), [6.0])


def test_loading_inputs_does_not_search_history(monkeypatch):
    def unexpected_search(*args):
        pytest.fail("No calculations to invalidate during input loading")

    monkeypatch.setattr(StoreHistory, "earliest_dependency", unexpected_search)
    simulation = _simulation(3000)
    simulation.set_input("salary", MONTH, [2000])
    np.testing.assert_array_equal(simulation.get_array("salary", MONTH), [2000])


def test_restored_calculations_drop_before_first_request(tmp_path):
    simulation = _simulation(3000)
    simulation.calculate("income_tax", MONTH)
    path = str(tmp_path / "dump")
    dump_simulation(simulation, path)
    restored = restore_simulation(path, simulation.tax_benefit_system)
    restored.set_input("salary", MONTH, [2000])
    np.testing.assert_array_equal(
        restored.calculate("income_tax", MONTH),
        _simulation(2000).calculate("income_tax", MONTH),
    )
