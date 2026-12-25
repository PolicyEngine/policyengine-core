"""Rebuilding a simulation transfers the inputs its new holders still store."""

import numpy as np

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.periods import period
from policyengine_core.simulations import Simulation, SimulationBuilder


def build(system, inputs, simulation=None):
    return SimulationBuilder().build_from_entities(
        system,
        {"persons": {"a": inputs}, "households": {"h": {"parents": ["a"]}}},
        **({} if simulation is None else {"simulation": simulation}),
    )


def test_rebuild_transfers_future_writes_and_clears_fast_cache():
    system = CountryTaxBenefitSystem()
    donor = build(system, {"salary": {"2018-01": 1000}})
    receiver = build(system, {"salary": {"2018-01": 500}})
    np.testing.assert_array_equal(receiver.calculate("salary", "2018-01"), [500])
    receiver.build_from_populations(donor.populations)
    assert receiver.get_holder("salary").simulation is receiver
    np.testing.assert_array_equal(receiver.calculate("salary", "2018-01"), [1000])
    receiver.set_input("salary", period("2018-02"), [700])
    key = ("salary", "default", period("2018-02"))
    assert key in receiver._user_input_keys
    assert key not in donor._user_input_keys
    for simulation in (receiver, receiver.clone()):
        assert simulation.to_input_dataframe().to_dict("list") == {
            "salary__2018-01": [1000],
            "salary__2018-02": [700],
        }


def test_inherited_input_survives_rebuild_clone_and_branch():
    system = CountryTaxBenefitSystem()
    donor = build(system, {"salary": {"2018-01": 1000}})
    receiver = build(system, {})
    receiver.build_from_populations(donor.populations)
    january = period("2018-01")
    for simulation in (receiver, receiver.clone(), receiver.get_branch("b")):
        holder = simulation.get_holder("salary")
        np.testing.assert_array_equal(
            holder.get_array(january, simulation.branch_name), [1000]
        )
        assert january in holder.get_input_periods(simulation.branch_name)
        assert simulation.to_input_dataframe().to_dict("list") == {
            "salary__2018-01": [1000]
        }


def test_rebuild_forgets_replaced_input_even_after_calculation():
    system = CountryTaxBenefitSystem()
    simulation = build(system, {"disposable_income": {"2018-02": 5000}})
    simulation.build_from_populations(system.instantiate_entities())
    build(system, {"salary": {"2018-01": 1000, "2018-02": 1000}}, simulation)
    key = ("disposable_income", "default", period("2018-02"))
    assert key not in simulation._user_input_keys
    np.testing.assert_array_equal(
        simulation.calculate("disposable_income", "2018-02"), [1430]
    )
    assert key not in simulation._user_input_keys


def test_given_populations_keep_inputs_and_cached_values_distinct():
    system = CountryTaxBenefitSystem()
    donor = build(system, {"salary": {"2018-01": 1000, "2018-02": 700}})
    february = period("2018-02")
    donor.get_holder("salary").put_in_cache(np.array([300]), february)
    simulation = Simulation(tax_benefit_system=system, populations=donor.populations)
    simulation.build_from_populations(simulation.populations)
    assert simulation.to_input_dataframe().to_dict("list") == {
        "salary__2018-01": [1000]
    }
    assert ("salary", "default", february) not in simulation._user_input_keys
    np.testing.assert_array_equal(simulation.calculate("salary", february), [300])
