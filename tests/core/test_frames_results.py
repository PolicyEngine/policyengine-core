"""Results of the module-wide counts in ``simulations._frames``.

These tests fix how ``_count_dependency_recording`` and
``_dependency_recordings_open`` count open ``record_dependencies`` blocks,
and how ``_note_unobserved_activity`` makes results remembered for a retry
out of date, so that keeping those counts in another form keeps every result.
"""

from typing import cast

import numpy as np

from policyengine_core.country_template import Simulation
from policyengine_core.periods import YEAR, Instant, Period
from policyengine_core.simulations._frames import (
    _count_dependency_recording,
    _dependency_recordings_open,
    _Frame,
    _note_unobserved_activity,
    _restricted_frames,
    _restricted_frames_lock,
    _track,
)

SITUATION = {"persons": {"a": {}}, "households": {"h": {"parents": ["a"]}}}


def test_recordings_are_open_while_the_count_is_above_zero():
    open_states = [_dependency_recordings_open()]
    _count_dependency_recording(2)
    try:
        open_states.append(_dependency_recordings_open())
        _count_dependency_recording(-1)
        open_states.append(_dependency_recordings_open())
    finally:
        _count_dependency_recording(-1)
    open_states.append(_dependency_recordings_open())
    assert open_states == [False, True, True, False]


def test_a_record_dependencies_block_counts_as_open_recording():
    simulation = Simulation(situation=SITUATION)
    with simulation.record_dependencies():
        open_inside = _dependency_recordings_open()
    assert open_inside is True
    assert _dependency_recordings_open() is False


class StandInSimulation:
    """A simulation with only what a frame reads, at its first epoch."""

    _input_epoch = 0
    _inputs_set = 0
    parent_branch = None


YEAR_2022 = Period((YEAR, Instant((2022, 1, 1)), 1))
REMEMBERED = np.array([1.0])


def remembering_frame():
    """Build a frame that remembered one result for a retry.

    The frame runs below a stale caller and read from another simulation.
    """
    frame = _Frame(cast("Simulation", StandInSimulation()), stale_parent=True)
    frame.restart()
    frame.reads[_track(cast("Simulation", StandInSimulation()))] = 0
    frame.remember("tax", YEAR_2022, REMEMBERED)
    return frame


def test_a_remembered_result_is_reused_until_unobserved_activity():
    frame = remembering_frame()
    assert frame.recall("tax", YEAR_2022) is REMEMBERED

    with _restricted_frames_lock:
        _restricted_frames.add(frame)
    try:
        _note_unobserved_activity()
    finally:
        with _restricted_frames_lock:
            _restricted_frames.discard(frame)

    assert frame.unobserved_activity is True
    assert frame.recall("tax", YEAR_2022) is None
    assert frame.attempt_cache == {}


def test_unobserved_activity_outdates_results_of_frames_not_listed():
    frame = remembering_frame()
    _note_unobserved_activity()
    assert frame.unobserved_activity is False
    assert frame.recall("tax", YEAR_2022) is None
