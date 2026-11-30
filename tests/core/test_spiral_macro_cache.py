"""Macro caches keep only results that finish without a recursion cut."""

from types import SimpleNamespace

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template.entities import Person
from policyengine_core.data import Dataset
from policyengine_core.simulations.simulation_macro_cache import SimulationMacroCache
from policyengine_core.variables import QuantityType, Variable
from tests.fixtures.spirals import build, make_recurrence


def _enable_macro_cache(simulation, tmp_path, name, variable, target):
    # Give a one-person simulation dataset metadata without loading any data.
    simulation.dataset = SimpleNamespace(
        file_path=tmp_path / f"{name}.h5",
        name=name,
        data_format=Dataset.TIME_PERIOD_ARRAYS,
    )
    simulation.is_over_dataset = True
    simulation.tax_benefit_system.data_modified = False
    simulation.macro_cache_read = True
    assert simulation.check_macro_cache(variable, target)
    cache = SimulationMacroCache(simulation.tax_benefit_system)
    cache.set_cache_path(tmp_path, name, variable, target, simulation.branch_name)
    return cache


def test_macro_cache_does_not_reuse_a_cut_result(tmp_path):
    recursive = make_recurrence("recursive", [("recursive", 1)])
    recursive.exhaustive_parameter_dependencies = []
    used = build([recursive], max_spiral_loops=1)
    fresh = build([recursive], max_spiral_loops=1)
    cache = _enable_macro_cache(used, tmp_path, "used", "recursive", "2020")
    _enable_macro_cache(fresh, tmp_path, "fresh", "recursive", "2021")

    np.testing.assert_array_equal(used.calculate("recursive", "2020"), [1.0])
    assert used.get_array("recursive", "2020") is None
    np.testing.assert_array_equal(fresh.calculate("recursive", "2021"), [1.0])
    np.testing.assert_array_equal(used.calculate("recursive", "2021"), [1.0])
    assert not list(cache.cache_folder_path.glob("*.h5"))


@pytest.mark.parametrize(
    "unit,target,expected",
    [(periods.MONTH, "2020", 78.0), (periods.YEAR, "2020-01", 1 / 12)],
    ids=["add", "divide"],
)
def test_macro_cache_does_not_keep_a_cut_conversion(tmp_path, unit, target, expected):
    class recursive(Variable):
        value_type = float
        entity = Person
        quantity_type = QuantityType.FLOW
        exhaustive_parameter_dependencies = []
        label = "Unanchored recurrence used through period conversion"

        def formula(person, period):
            return person("recursive", period.offset(-1, unit)) + 1

    recursive.definition_period = unit
    simulation = build([recursive], max_spiral_loops=2)
    cache = _enable_macro_cache(simulation, tmp_path, "converted", "recursive", target)

    np.testing.assert_allclose(simulation.calculate("recursive", target), [expected])
    assert simulation.get_array("recursive", target) is None
    assert not cache.get_cache_path().exists()


def test_macro_cache_does_not_keep_a_cut_result_after_inputs_settle(tmp_path):
    calls = []

    class cap(Variable):
        value_type = float
        entity = Person
        definition_period = periods.YEAR
        label = "Cap reset in a branch"

        def formula(person, period):
            return 1000.0

    class work(Variable):
        value_type = float
        entity = Person
        definition_period = periods.YEAR
        label = "Cap value"

        def formula(person, period):
            return 5.0

    class settled(Variable):
        value_type = float
        entity = Person
        definition_period = periods.YEAR
        exhaustive_parameter_dependencies = []
        label = "Cut recurrence returned after a branch reset"

        def formula(person, period):
            calls.append(period)
            person("cap", period)
            branch = person.simulation.get_branch("worker")
            branch.delete_arrays("cap")
            maximum = branch.calculate("work", period)
            branch.set_input("cap", period, maximum)
            return branch.calculate("cap", period) + person("recursive", period)

    recursive = make_recurrence("recursive", [("recursive", 1)])
    simulation = build([cap, work, recursive, settled], max_spiral_loops=1)
    cache = _enable_macro_cache(simulation, tmp_path, "settled", "settled", "2020")

    np.testing.assert_array_equal(simulation.calculate("settled", "2020"), [6.0])
    assert len(calls) == 2
    assert simulation.get_array("settled", "2020") is None
    assert not cache.get_cache_path().exists()


def test_macro_cache_still_keeps_a_finished_anchored_result(tmp_path):
    recursive = make_recurrence("recursive", [("recursive", 1)], start=2020)
    recursive.exhaustive_parameter_dependencies = []
    simulation = build([recursive], max_spiral_loops=1)
    cache = _enable_macro_cache(simulation, tmp_path, "anchored", "recursive", "2022")

    np.testing.assert_array_equal(simulation.calculate("recursive", "2022"), [3.0])
    np.testing.assert_array_equal(cache.get_cache_value(cache.get_cache_path()), [3.0])
