"""Results of ``DependencyRecorder._finish``, recorded before it was split.

Each test opens calculations on a recorder directly, sets what they read and
stored, closes them, and checks what the recorder and the calling calculation
hold afterwards.
"""

from policyengine_core import periods
from policyengine_core.simulations.dependency_record import NO_VALUE, StoreMark
from policyengine_core.tracers.dependency_recorder import (
    DependencyRecorder,
    _SystemChangeState,
)
from tests.fixtures.dependency_recorder import JANUARY, ROOT, _key, _simulation

OTHER = _key(ROOT, "age", JANUARY)
STORED_ELSEWHERE = _key(ROOT, "rent", JANUARY)
OWN = _key(ROOT, "salary", JANUARY)
CALLER = _key(ROOT, "income_tax", JANUARY)
BRANCH = ("default", "branch")


def open_calculation(recorder, simulation, variable="salary", *, own_key=True):
    return recorder._open(
        simulation, variable, periods.period(JANUARY), own_key=own_key
    )


def caller_and_calculation(recorder, *, own_key=True):
    simulation = _simulation()
    caller = open_calculation(recorder, simulation, "income_tax")
    calculation = open_calculation(recorder, simulation, own_key=own_key)
    return caller, calculation


def test_a_calculation_with_no_reads_files_its_own_key_for_its_caller():
    recorder = DependencyRecorder()
    caller, calculation = caller_and_calculation(recorder)
    calculation.data.parameter_paths["taxes.rate"] = None
    recorder._close(calculation)
    assert recorder._frames == [caller]
    assert calculation.key is None
    assert list(caller.data.reads) == [OWN]
    assert list(caller.data.parameter_paths) == ["taxes.rate"]
    assert OWN not in recorder._keys
    assert recorder.record().keys == {}


def test_a_calculation_whose_key_was_recorded_earlier_files_its_reads_there():
    recorder = DependencyRecorder()
    earlier = recorder._state(OWN)
    caller, calculation = caller_and_calculation(recorder)
    calculation.data.reads[OTHER] = None
    calculation.data.reads[OWN] = None
    calculation.data.parameter_paths["taxes.rate"] = None
    recorder._close(calculation)
    assert list(earlier.data.reads) == [OTHER]
    assert list(earlier.data.parameter_paths) == ["taxes.rate"]
    assert list(caller.data.reads) == [OWN]
    assert list(caller.data.parameter_paths) == []
    record = recorder.record().keys[OWN]
    assert record.reads == (OTHER,)
    assert record.store_marks == (StoreMark(NO_VALUE),)


def test_a_calculation_with_reads_and_no_stored_key_hands_them_to_its_caller():
    recorder = DependencyRecorder()
    caller, calculation = caller_and_calculation(recorder)
    calculation.data.reads[OTHER] = None
    calculation.data.created_simulation = True
    calculation.stores_made.append(STORED_ELSEWHERE)
    calculation.system_changes.append(BRANCH)
    recorder._close(calculation)
    assert list(caller.data.reads) == [OTHER]
    assert caller.data.created_simulation
    assert caller.stores_made == [STORED_ELSEWHERE]
    assert caller.system_changes == [BRANCH]
    assert recorder.record().keys == {}


def test_a_sum_or_share_hands_its_reads_to_its_caller():
    recorder = DependencyRecorder()
    caller, calculation = caller_and_calculation(recorder, own_key=False)
    recorder._close(calculation)
    assert list(caller.data.reads) == []
    assert caller.stores_made == []
    assert recorder.record().keys == {}


def test_an_outermost_calculation_with_no_key_leaves_nothing():
    recorder = DependencyRecorder()
    calculation = open_calculation(recorder, _simulation(), own_key=False)
    calculation.data.reads[OTHER] = None
    calculation.stores_made.append(STORED_ELSEWHERE)
    recorder._close(calculation)
    assert recorder._frames == []
    assert recorder.record().keys == {}


def test_a_calculation_that_stored_its_value_files_what_it_read_and_did():
    recorder = DependencyRecorder()
    stored_elsewhere = recorder._state(STORED_ELSEWHERE)
    own = recorder._state(OWN)
    change = recorder._system_changes[BRANCH] = _SystemChangeState()
    caller, calculation = caller_and_calculation(recorder)
    calculation.key = OWN
    calculation.data.reads[OTHER] = None
    calculation.data.order_only_reads[OWN] = None
    calculation.stores_made += [STORED_ELSEWHERE, OWN]
    calculation.system_changes.append(BRANCH)
    recorder._close(calculation)
    assert list(own.data.reads) == [OTHER]
    assert list(own.data.order_only_reads) == []
    assert list(stored_elsewhere.data.reads) == [OWN]
    assert list(change.changed_by) == [OWN]
    assert list(caller.data.reads) == [OWN]
    assert caller.stores_made == []
    assert caller.system_changes == []


def test_a_key_that_was_never_stored_hands_its_reads_to_its_caller():
    recorder = DependencyRecorder()
    caller, calculation = caller_and_calculation(recorder)
    calculation.key = OWN
    calculation.data.reads[OTHER] = None
    calculation.data.reads[OWN] = None
    recorder._close(calculation)
    assert list(caller.data.reads) == [OTHER, OWN]
    assert OWN not in recorder._keys


def test_an_outermost_calculation_files_its_key_with_no_caller():
    recorder = DependencyRecorder()
    own = recorder._state(OWN)
    calculation = open_calculation(recorder, _simulation())
    calculation.key = OWN
    calculation.data.reads[OTHER] = None
    recorder._close(calculation)
    assert recorder._frames == []
    assert list(own.data.reads) == [OTHER]


def test_calculations_an_error_left_open_end_first():
    recorder = DependencyRecorder()
    simulation = _simulation()
    caller = open_calculation(recorder, simulation, "income_tax")
    calculation = open_calculation(recorder, simulation)
    inner = open_calculation(recorder, simulation, "age", own_key=False)
    inner.data.reads[OTHER] = None
    recorder._close(calculation)
    assert recorder._frames == [caller]
    assert list(caller.data.reads) == [OTHER]
    recorder._close(caller)
    assert recorder._frames == []
    recorder._close(caller)
    assert recorder._frames == []


def test_a_calculation_of_an_unknown_variable_has_no_key_of_its_own():
    recorder = DependencyRecorder()
    simulation = _simulation()
    caller = open_calculation(recorder, simulation, "income_tax")
    calculation = open_calculation(recorder, simulation, "no_such_variable")
    recorder._close(calculation)
    # No holder: no key of its own, so its (empty) reads go to the caller.
    assert list(caller.data.reads) == []
    assert CALLER not in recorder._keys
