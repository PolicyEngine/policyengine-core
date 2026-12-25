"""A formula can release a branch while its caller is still calculating."""

import gc
from typing import Any
from weakref import ref

import numpy as np
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem, Simulation
from policyengine_core.country_template.entities import Person
from policyengine_core.periods import MONTH, period
from policyengine_core.simulations._frames import _Frame
from policyengine_core.variables import Variable

MONTH_1 = "2022-01"
SITUATION = {
    "persons": {"a": {"salary": {MONTH_1: 4000}}},
    "households": {"h": {"parents": ["a"]}},
}


@pytest.mark.parametrize("mode", ["temporary", "deleted", "registered"])
def test_branch_lifetime_inside_formula(mode):
    class comparison(Variable):
        value_type = float
        entity = Person
        definition_period = MONTH
        label = "Salary on a comparison branch"

        def formula(person: Any, period, parameters):
            simulation = person.simulation
            if mode == "temporary":
                with simulation.temporary_branch("raised") as branch:
                    branch.set_input("salary", period, np.array([5000.0]))
                    value = branch.calculate("salary", period)
            else:
                branch = simulation.get_branch("raised")
                branch.set_input("salary", period, np.array([5000.0]))
                value = simulation.get_branch("raised").calculate("salary", period)
                if mode == "deleted":
                    del simulation.branches["raised"]
            reference = ref(branch)
            array = ref(value)
            result = value.copy()
            del branch, value
            gc.collect()
            assert (reference() is None) == (mode != "registered")
            assert (array() is None) == (mode != "registered")
            return result

    system = CountryTaxBenefitSystem()
    system.add_variable(comparison)
    simulation = Simulation(tax_benefit_system=system, situation=SITUATION)
    np.testing.assert_array_equal(simulation.calculate("comparison", MONTH_1), [5000])
    np.testing.assert_array_equal(simulation.calculate("salary", MONTH_1), [4000])


def test_collected_branch_still_proves_a_repeated_transition():
    simulation = Simulation(situation=SITUATION)
    with _Frame(simulation) as frame:
        signatures = []
        for _ in range(2):
            frame.restart()
            with simulation.temporary_branch("raised") as branch:
                result = branch.calculate("salary", MONTH_1)
                branch.set_input("salary", period(MONTH_1), np.array([5000.0]))
            reference = ref(branch)
            del branch
            gc.collect()
            assert reference() is None
            assert frame.is_stale()
            signatures.append(frame.transition_signature(result))
            frame.settle_reads()
            assert not frame.is_stale()
        assert signatures[0] is not None
        assert signatures[0] == signatures[1]


def test_collected_clone_and_successor_are_distinct():
    simulation = Simulation(situation=SITUATION)
    source = simulation.get_branch("source")
    with _Frame(simulation) as frame:
        for _ in range(2):
            clone = source.clone()
            clone.calculate("salary", MONTH_1)
            reference = ref(clone)
            del clone
            gc.collect()
            assert reference() is None
        assert len(frame.reads) == 2


def test_attempt_rejects_a_collected_registration():
    simulation = Simulation(situation=SITUATION)
    branch = simulation.get_branch("child")
    month = period(MONTH_1)
    with _Frame(simulation):
        with _Frame(simulation, stale_parent=True) as frame:
            value = simulation.get_branch("child").calculate("salary", month)
            frame.remember("salary", month, value)
            assert frame.recall("salary", month) is value
        reference = ref(branch)
        del simulation.branches["child"], branch
        gc.collect()
        assert reference() is None
        assert frame.recall("salary", month) is None


def test_shared_attempt_cache_releases_its_owner():
    simulation = Simulation(situation=SITUATION)
    branch = simulation.get_branch("child")
    month = period(MONTH_1)
    with _Frame(simulation) as outer:
        with _Frame(branch, stale_parent=True) as frame:
            value = simulation.calculate("salary", month)
            frame.remember("salary", month, value)
            assert frame.recall("salary", month) is value
        reference = ref(branch)
        del simulation.branches["child"], branch, frame
        gc.collect()
        assert outer.attempt_cache
        assert reference() is None
