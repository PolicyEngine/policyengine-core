"""What the dependency recorder notes when a holder stores a value.

``Holder._set`` tells the recorder about each value it keeps, and the recorder
files whether the value is an input and whether its key was stored twice
with different values. These tests record those results, so they hold when
the recorder's arguments change form.
"""

import numpy as np

from tests.fixtures.dependency_recorder import (
    JANUARY,
    ROOT,
    _key,
    _period,
    _recording,
    _simulation,
)

OVERRIDE = ("default", "override")
JANUARY_PERIOD = _period(JANUARY)


def _filed(recorder, branch_path, variable):
    """Return the is-input and stored-twice marks filed for ``variable`` in January."""
    record = recorder.record().keys[_key(branch_path, variable, JANUARY)]
    return record.is_input, record.stored_twice


def test_an_input_set_once_is_filed_as_an_input_stored_once():
    simulation = _simulation()
    with _recording(simulation) as recorder:
        simulation.set_input("rent", JANUARY_PERIOD, np.array([500.0]))
    assert _filed(recorder, ROOT, "rent") == (True, False)


def test_an_input_set_again_with_the_same_value_is_not_stored_twice():
    simulation = _simulation()
    with _recording(simulation) as recorder:
        simulation.set_input("rent", JANUARY_PERIOD, np.array([500.0]))
        simulation.set_input("rent", JANUARY_PERIOD, np.array([500.0]))
    assert _filed(recorder, ROOT, "rent") == (True, False)


def test_an_input_set_again_with_another_value_is_stored_twice():
    simulation = _simulation()
    with _recording(simulation) as recorder:
        simulation.set_input("rent", JANUARY_PERIOD, np.array([500.0]))
        simulation.set_input("rent", JANUARY_PERIOD, np.array([600.0]))
    assert _filed(recorder, ROOT, "rent") == (True, True)


def test_a_value_stored_before_recording_and_changed_during_it_is_stored_twice():
    simulation = _simulation()
    simulation.get_branch("override").set_input(
        "rent", JANUARY_PERIOD, np.array([500.0])
    )
    with _recording(simulation) as recorder:
        branch = simulation.get_branch("override")
        branch.set_input("rent", JANUARY_PERIOD, np.array([700.0]))
    assert _filed(recorder, OVERRIDE, "rent") == (True, True)


def test_a_value_stored_before_recording_and_set_again_unchanged_is_stored_once():
    simulation = _simulation()
    simulation.get_branch("override").set_input(
        "rent", JANUARY_PERIOD, np.array([500.0])
    )
    with _recording(simulation) as recorder:
        branch = simulation.get_branch("override")
        branch.set_input("rent", JANUARY_PERIOD, np.array([500.0]))
    assert _filed(recorder, OVERRIDE, "rent") == (True, False)


def test_a_calculated_value_is_filed_as_not_an_input():
    simulation = _simulation()
    with _recording(simulation) as recorder:
        simulation.calculate("income_tax", JANUARY_PERIOD)
    assert _filed(recorder, ROOT, "income_tax") == (False, False)
