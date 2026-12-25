"""Only a missing requested variable can be replaced with zeros."""

import numpy as np
import pytest
from microdf import MicroSeries

from policyengine_core.country_template import Microsimulation, Simulation
from tests.core.test_microsimulation_weights import _weighted_dataset
from tests.fixtures.microsimulation_internal_calls import microsimulation, simulation


@pytest.mark.parametrize("factory", [Simulation, Microsimulation])
@pytest.mark.parametrize(
    ("entity", "weights"), [("household", [10, 20]), ("person", [10, 10, 20])]
)
def test_missing_variable_uses_target_population(factory, entity, weights):
    sim = factory(dataset=_weighted_dataset())
    result = sim.calculate("no_such_variable", "2022-01", map_to=entity, safe=True)

    np.testing.assert_array_equal(result, np.zeros(len(weights)))
    if factory is Microsimulation:
        assert isinstance(result, MicroSeries)
        np.testing.assert_array_equal(result.weights, weights)
        assert result.sum() == 0
        plain = sim.calc("ubi", "2022-01", map_to=entity, safe=True, use_weights=False)
        assert isinstance(plain, np.ndarray)
        np.testing.assert_array_equal(plain, result)


@pytest.mark.parametrize("factory", [Simulation, Microsimulation])
def test_only_safe_missing_variable_requires_map_to(factory):
    sim = factory(dataset=_weighted_dataset())
    with pytest.raises(ValueError, match="map_to"):
        sim.calc("ubi", "2022-01", safe=True)
    with pytest.raises(ValueError, match=r"^Variable ubi does not exist\.$"):
        sim.calc("ubi", "2022-01", map_to="household")


@pytest.mark.parametrize("factory", [Simulation, Microsimulation])
@pytest.mark.parametrize("entity", [None, "household"])
def test_safe_preserves_existing_values(factory, entity):
    sim = factory(dataset=_weighted_dataset())
    actual = sim.calc("salary", "2022-01", map_to=entity, safe=True)
    expected = sim.calc("salary", "2022-01", map_to=entity)
    np.testing.assert_array_equal(actual, expected, strict=True)
    if factory is Microsimulation:
        np.testing.assert_array_equal(actual.weights, expected.weights, strict=True)


@pytest.mark.parametrize("factory", [simulation, microsimulation])
def test_safe_propagates_formula_errors(factory):
    sim = factory()
    with pytest.raises(RuntimeError):
        sim.calc("probe_raises", "2022", map_to="person", safe=True)
