"""Results of ``Holder.set_input`` and ``Holder._set``, recorded before they are split.

Each test takes one path through the two methods and checks what it returns,
the error it raises and the state it leaves in the holder and simulation.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.experimental import MemoryConfig
from policyengine_core.holders import Holder
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import Variable

if TYPE_CHECKING:
    from policyengine_core.periods import Period

# Typed ``Any``: ``periods.period`` may return ``None`` for other arguments.
JANUARY: Any = periods.period("2020-01")
FEBRUARY: Any = periods.period("2020-02")
YEAR: Any = periods.period("2020")
ETERNITY: Any = periods.period(periods.ETERNITY)
COUNT = 2


def _variable(name: str, definition_period: str, **attributes: object) -> type:
    """Return a variable class of ``entities.Person`` named ``name``."""
    return type(
        name,
        (Variable,),
        {
            "value_type": float,
            "entity": entities.Person,
            "definition_period": definition_period,
            "label": name,
            **attributes,
        },
    )


def _doubled(person, period, parameters):
    return person("source_m", period) * 2


def _tripled(person, period, parameters):
    return person("calculated_m", period) * 3


def _store_each_month(holder: Any, period: Period, array: Any) -> tuple:
    """Store ``array`` for each month of ``period``, as a custom handler.

    Return the input branches and the input count the simulation shows while
    the handler runs.
    """
    simulation = holder.simulation
    seen = (list(simulation._user_input_contexts), simulation._inputs_set)
    for month in period.get_subperiods(periods.MONTH):
        holder._set(month, np.asarray(array, dtype=float))
    return seen


def _calculate_then_store(holder: Any, period: Period, array: Any) -> list:
    """Calculate from the variable, then store ``array`` for January.

    A custom handler: it fails after storing when the first value is negative.
    """
    tripled = holder.simulation.calculate("tripled_m", JANUARY)
    holder._set(JANUARY, np.asarray(array, dtype=float))
    if array[0] < 0:
        message = "stored, then failed"
        raise RuntimeError(message)
    return tripled.tolist()


def _system() -> CountryTaxBenefitSystem:
    system = CountryTaxBenefitSystem()
    system.add_variables(
        _variable("source_m", periods.MONTH),
        _variable("doubled_m", periods.MONTH, formula=_doubled),
        _variable("custom_m", periods.MONTH, set_input=_store_each_month),
        _variable("calculated_m", periods.MONTH, set_input=_calculate_then_store),
        _variable("tripled_m", periods.MONTH, formula=_tripled),
        _variable("eternal_e", periods.ETERNITY, value_type=int),
        _variable("neutralized_m", periods.MONTH),
    )
    system.neutralize_variable("neutralized_m")
    return system


def _simulation(*, on_disk: bool = False) -> Any:
    simulation = SimulationBuilder().build_default_simulation(_system(), count=COUNT)
    if on_disk:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            simulation.memory_config = MemoryConfig(max_memory_occupation=0)
        # Holders take their storage when created: drop the ones made so far.
        for population in simulation.populations.values():
            population._holders = {}
    return simulation


def _record_drops(simulation: Any, monkeypatch: pytest.MonkeyPatch) -> list:
    """Record each call to the simulation's ``_drop_values_that_may_depend_on``."""
    calls = []
    original = simulation._drop_values_that_may_depend_on

    def record(variable_name: str, period: Period) -> int:
        calls.append((variable_name, str(period)))
        return original(variable_name, period)

    monkeypatch.setattr(simulation, "_drop_values_that_may_depend_on", record)
    return calls


def _known(simulation: Any, name: str) -> list:
    holder = simulation.get_holder(name)
    return sorted(
        (branch, str(period)) for branch, period in holder.get_known_branch_periods()
    )


# set_input


def test_set_input_ignores_a_neutralized_variable_with_a_warning():
    simulation = _simulation()
    holder = simulation.get_holder("neutralized_m")

    with pytest.warns(Warning, match="neutralized_m, as it has been neutralized"):
        result = holder.set_input(JANUARY, [1.0, 2.0])

    assert result is None
    assert holder._memory_storage.get_known_periods() == []
    assert simulation._inputs_set == 0
    assert simulation._user_input_keys == set()


def test_set_input_reads_text_as_an_expression_for_a_number():
    simulation = _simulation()
    holder = simulation.get_holder("eternal_e")

    # The expression gives one value, which is too few for two people.
    with pytest.raises(ValueError, match='Unable to set value "7" for variable'):
        holder.set_input(YEAR, "3 + 4")

    assert holder.get_known_periods() == []


def test_set_input_refuses_nan_and_the_wrong_length_before_any_change():
    simulation = _simulation()
    holder = simulation.get_holder("source_m")

    with pytest.raises(ValueError, match="the input contains NaN values"):
        holder.set_input(JANUARY, [1.0, np.nan])
    with pytest.raises(ValueError, match="as its length is 3 while there are 2"):
        holder.set_input(JANUARY, [1.0, 2.0, 3.0])

    assert simulation._inputs_set == 0
    assert holder.get_known_periods() == []
    assert "_user_input_contexts" not in vars(simulation)


def test_set_input_on_the_main_simulation_counts_the_input_and_keeps_values(
    monkeypatch,
):
    simulation = _simulation()
    simulation.set_input("source_m", JANUARY, [1.0, 2.0])
    assert simulation.calculate("doubled_m", JANUARY).tolist() == [2.0, 4.0]
    drops = _record_drops(simulation, monkeypatch)
    inputs_set = simulation._inputs_set

    result = simulation.get_holder("source_m").set_input(JANUARY, [3.0, 4.0])

    assert result is None
    assert drops == [("source_m", "2020-01")]
    assert simulation._inputs_set == inputs_set + 1
    assert simulation.macro_cache_read is False
    # On the main simulation the holder drops nothing calculated from the input.
    assert _known(simulation, "doubled_m") == [("default", "2020-01")]
    assert simulation._user_input_contexts == []
    assert simulation._user_input_keys == {("source_m", "default", JANUARY)}
    assert simulation.calculate("doubled_m", JANUARY).tolist() == [2.0, 4.0]


def test_set_input_on_a_branch_keeps_values_for_an_unchanged_input(monkeypatch):
    simulation = _simulation()
    simulation.set_input("source_m", JANUARY, [1.0, 2.0])
    branch = simulation.get_branch("what_if")
    branch.macro_cache_read = True
    assert branch.calculate("doubled_m", JANUARY).tolist() == [2.0, 4.0]
    drops = _record_drops(branch, monkeypatch)
    inputs_set = branch._inputs_set

    branch.get_holder("source_m").set_input(JANUARY, np.array([1.0, 2.0]))

    assert drops == []
    assert branch.macro_cache_read is False
    assert branch._inputs_set == inputs_set + 1
    assert _known(branch, "doubled_m") == [("what_if", "2020-01")]


def test_set_input_on_a_branch_drops_values_for_a_changed_input(monkeypatch):
    simulation = _simulation()
    simulation.set_input("source_m", JANUARY, [1.0, 2.0])
    branch = simulation.get_branch("what_if")
    branch.macro_cache_read = True
    assert branch.calculate("doubled_m", JANUARY).tolist() == [2.0, 4.0]
    drops = _record_drops(branch, monkeypatch)
    inputs_set = branch._inputs_set
    epoch = branch._input_epoch

    branch.get_holder("source_m").set_input(JANUARY, [5.0, 6.0], "what_if")

    assert drops == [("source_m", "2020-01")]
    assert branch.macro_cache_read is False
    assert branch._inputs_set == inputs_set + 1
    assert branch._input_epoch == epoch + 1
    assert _known(branch, "doubled_m") == []
    assert _known(branch, "source_m") == [
        ("default", "2020-01"),
        ("what_if", "2020-01"),
    ]
    assert ("source_m", "what_if", JANUARY) in branch._user_input_keys
    assert branch.calculate("doubled_m", JANUARY).tolist() == [10.0, 12.0]


def test_set_input_without_a_simulation_stores_the_input():
    simulation = _simulation()
    holder: Any = Holder(
        simulation.tax_benefit_system.get_variable("source_m"), simulation.persons
    )
    holder.simulation = None

    result = holder.set_input(JANUARY, [7.0, 8.0])

    assert result is None
    assert holder.get_array(JANUARY).tolist() == [7.0, 8.0]
    assert holder._memory_storage.is_derived(JANUARY, "default") is False
    assert simulation._inputs_set == 0
    assert simulation._user_input_keys == set()


def test_set_input_creates_the_input_records_a_simulation_lacks():
    simulation = _simulation()
    del simulation._user_input_keys
    assert "_user_input_contexts" not in vars(simulation)

    simulation.get_holder("source_m").set_input(JANUARY, [1.0, 2.0])

    assert simulation._user_input_keys == {("source_m", "default", JANUARY)}
    assert simulation._user_input_contexts == []


def test_set_input_divides_a_longer_period_with_its_period_helper(monkeypatch):
    simulation = _simulation()
    branch = simulation.get_branch("what_if")
    assert branch.calculate("doubled_m", JANUARY).tolist() == [0.0, 0.0]
    drops = _record_drops(branch, monkeypatch)
    inputs_set = branch._inputs_set

    result = branch.get_holder("source_m").set_input(YEAR, [12.0, 24.0], "what_if")

    assert result is None
    assert drops == [("source_m", "2020")]
    assert branch._inputs_set == inputs_set + 1
    assert branch.get_holder("source_m").get_array(FEBRUARY, "what_if").tolist() == [
        1.0,
        2.0,
    ]
    assert len(_known(branch, "source_m")) == 12
    assert _known(branch, "doubled_m") == []
    assert branch._user_input_contexts == []


def test_set_input_runs_a_custom_handler_after_counting_the_input(monkeypatch):
    simulation = _simulation()
    drops = _record_drops(simulation, monkeypatch)
    holder = simulation.get_holder("custom_m")

    result = holder.set_input(YEAR, [1.0, 1.0], "what_if")

    # The handler ran with the branch pushed and the input already counted.
    assert result == (["what_if"], 1)
    assert drops == [("custom_m", "2020")]
    assert simulation._inputs_set == 1
    assert simulation._user_input_contexts == []
    assert len(_known(simulation, "custom_m")) == 12
    assert ("custom_m", "what_if", FEBRUARY) in simulation._user_input_keys
    assert holder.get_array(FEBRUARY, "what_if").tolist() == [1.0, 1.0]


def test_set_input_drops_what_a_custom_handler_calculated(monkeypatch):
    simulation = _simulation()
    branch = simulation.get_branch("what_if")
    drops = _record_drops(branch, monkeypatch)

    result = branch.get_holder("calculated_m").set_input(YEAR, [2.0, 3.0])

    assert result == [0.0, 0.0]
    assert drops == [("calculated_m", "2020"), ("calculated_m", "2020")]
    assert _known(branch, "tripled_m") == []
    assert branch.calculate("tripled_m", JANUARY).tolist() == [6.0, 9.0]


def test_set_input_drops_what_a_failing_custom_handler_calculated(monkeypatch):
    simulation = _simulation()
    branch = simulation.get_branch("what_if")
    drops = _record_drops(branch, monkeypatch)
    holder = branch.get_holder("calculated_m")

    with pytest.raises(RuntimeError, match="stored, then failed"):
        holder.set_input(YEAR, [-2.0, 3.0])

    assert drops == [("calculated_m", "2020"), ("calculated_m", "2020")]
    assert _known(branch, "tripled_m") == []
    assert holder.get_array(JANUARY).tolist() == [-2.0, 3.0]
    assert branch._user_input_contexts == []


def test_set_input_keeps_values_when_a_custom_handler_calculates_nothing(
    monkeypatch,
):
    simulation = _simulation()
    branch = simulation.get_branch("what_if")
    drops = _record_drops(branch, monkeypatch)

    branch.get_holder("custom_m").set_input(YEAR, [1.0, 1.0])

    assert drops == [("custom_m", "2020")]


def test_set_input_refuses_a_value_of_the_wrong_type_before_counting_it(
    monkeypatch,
):
    simulation = _simulation()
    drops = _record_drops(simulation, monkeypatch)
    holder = simulation.get_holder("source_m")

    with pytest.raises(ValueError, match='does not match the value dtype "<U1"'):
        holder.set_input(JANUARY, np.array(["a", "b"]))

    assert drops == []
    assert simulation._inputs_set == 0
    assert holder.get_known_periods() == []
    assert simulation._user_input_contexts == []


def test_set_input_refuses_a_branch_name_storage_cannot_key(monkeypatch):
    simulation = _simulation()
    drops = _record_drops(simulation, monkeypatch)
    holder = simulation.get_holder("source_m")

    with pytest.raises(ValueError, match="what:if"):
        holder.set_input(JANUARY, [1.0, 2.0], "what:if")

    assert drops == []
    assert simulation._inputs_set == 0
    assert holder.get_known_periods() == []
    assert simulation._user_input_contexts == []


def test_set_input_leaves_an_eternal_value_key_to_storage(monkeypatch):
    simulation = _simulation()
    drops = _record_drops(simulation, monkeypatch)
    holder = simulation.get_holder("eternal_e")

    with pytest.raises(ValueError, match="what:if"):
        holder.set_input(YEAR, [4, 5], "what:if")

    # Storage refuses the key after the input was counted.
    assert drops == [("eternal_e", "2020")]
    assert simulation._inputs_set == 1
    assert holder.get_known_periods() == []
    assert simulation._user_input_contexts == []

    holder.set_input(YEAR, [4, 5], "what_if")

    assert _known(simulation, "eternal_e") == [("what_if", "ETERNITY")]
    assert simulation._user_input_keys == {("eternal_e", "what_if", ETERNITY)}


def test_set_input_drops_a_sum_calculated_over_the_input_month():
    simulation = _simulation()
    simulation.set_input("source_m", JANUARY, [1.0, 2.0])
    assert simulation.calculate("source_m", YEAR).tolist() == [1.0, 2.0]
    assert ("default", "2020") in _known(simulation, "source_m")

    simulation.get_holder("source_m").set_input(FEBRUARY, [3.0, 3.0])

    # The months calculated for the sum stay; the sum over the year goes.
    assert _known(simulation, "source_m") == [
        ("default", f"2020-{month:02d}") for month in range(1, 13)
    ]
    assert simulation.calculate("source_m", YEAR).tolist() == [4.0, 5.0]


# _set


def test_set_outside_set_input_stores_a_value_that_is_not_an_input():
    simulation = _simulation()
    holder = simulation.get_holder("source_m")

    holder._set(FEBRUARY, np.array([1.0, 1.0]))

    assert simulation._user_input_keys == set()
    assert not hasattr(holder, "_user_input_storage")
    assert holder.get_input_periods() == [FEBRUARY]
    assert holder._memory_storage.is_derived(FEBRUARY, "default") is False


def test_set_as_an_input_records_it_on_the_simulation_and_holder():
    simulation = _simulation()
    holder = simulation.get_holder("source_m")

    holder._set(FEBRUARY, np.array([1.0, 1.0]), "what_if", is_input=True)

    assert simulation._user_input_keys == {("source_m", "what_if", FEBRUARY)}
    assert holder._user_input_storage == {
        ("what_if", "2020-02"): (FEBRUARY, frozenset({"memory"}))
    }


def test_set_as_an_input_creates_the_record_a_simulation_lacks():
    simulation = _simulation()
    del simulation._user_input_keys

    simulation.get_holder("source_m")._set(JANUARY, np.array([1.0, 1.0]), is_input=True)

    assert simulation._user_input_keys == {("source_m", "default", JANUARY)}


def test_set_records_twelve_months_under_the_year_storage_keys_them_by():
    simulation = _simulation()
    holder = simulation.get_holder("source_m")
    months = periods.period("month:2020-01:12")

    holder._set(months, np.array([1.0, 1.0]), is_input=True)

    assert simulation._user_input_keys == {("source_m", "default", YEAR)}
    assert holder._user_input_storage == {
        ("default", "2020"): (YEAR, frozenset({"memory"}))
    }


def test_set_a_cached_value_over_an_input_removes_its_storage_tier():
    simulation = _simulation()
    holder = simulation.get_holder("source_m")
    holder._set(JANUARY, np.array([1.0, 1.0]), is_input=True)
    holder._set(FEBRUARY, np.array([1.0, 1.0]))

    holder.put_in_cache(np.array([2.0, 2.0]), JANUARY)

    assert holder._user_input_storage == {
        ("default", "2020-01"): (JANUARY, frozenset()),
    }
    assert simulation._user_input_keys == {("source_m", "default", JANUARY)}


def test_set_while_set_input_runs_stores_an_input_on_its_branch():
    simulation = _simulation()
    holder = simulation.get_holder("source_m")
    simulation._user_input_contexts = ["what_if"]

    holder._set(JANUARY, np.array([1.0, 1.0]))
    holder._set(FEBRUARY, np.array([2.0, 2.0]), "other")

    assert _known(simulation, "source_m") == [
        ("other", "2020-02"),
        ("what_if", "2020-01"),
    ]
    assert simulation._user_input_keys == {
        ("source_m", "what_if", JANUARY),
        ("source_m", "other", FEBRUARY),
    }


def test_set_while_set_input_runs_keeps_a_value_said_not_to_be_an_input():
    simulation = _simulation()
    holder = simulation.get_holder("source_m")
    simulation._user_input_contexts = ["what_if"]

    holder._set(JANUARY, np.array([1.0, 1.0]), is_input=False)

    assert _known(simulation, "source_m") == [("default", "2020-01")]
    assert simulation._user_input_keys == set()


def test_set_a_derived_value_ignores_set_input_and_keeps_its_number():
    simulation = _simulation()
    holder = simulation.get_holder("source_m")
    simulation._user_input_contexts = ["what_if"]

    holder._set(JANUARY, np.array([1.0, 1.0]), derived=True, sequence_number=7)

    assert _known(simulation, "source_m") == [("default", "2020-01")]
    assert holder._memory_storage._sequence_numbers == {"default:2020-01": 7}
    assert holder._memory_storage.is_derived(JANUARY, "default") is True
    assert simulation._user_input_keys == set()


def test_set_numbers_a_value_that_is_not_derived():
    simulation = _simulation()
    holder = simulation.get_holder("source_m")

    holder._set(JANUARY, np.array([1.0, 1.0]), sequence_number=7)

    assert holder._memory_storage._sequence_numbers["default:2020-01"] > 7


def test_set_refuses_a_missing_period():
    holder = _simulation().get_holder("source_m")
    period: Any = None

    with pytest.raises(ValueError, match="A period must be specified to set values"):
        holder._set(period, np.array([1.0, 1.0]))

    assert holder._memory_storage.get_known_periods() == []


def test_set_forgets_the_conversion_input_of_the_slot_it_writes():
    simulation = _simulation()
    holder = simulation.get_holder("source_m")
    holder._conversion_inputs = frozenset(
        {("default", "2020-01", "memory"), ("default", "2020-02", "memory")}
    )

    holder._set(JANUARY, np.array([4.0, 4.0]), is_input=True)

    assert holder._conversion_inputs == frozenset({("default", "2020-02", "memory")})


def test_set_on_disk_records_the_disk_tier():
    simulation = _simulation(on_disk=True)
    holder = simulation.get_holder("source_m")
    holder._conversion_inputs = frozenset(
        {("default", "2020-01", "disk"), ("default", "2020-01", "memory")}
    )

    holder._set(JANUARY, np.array([4.0, 4.0]), is_input=True)

    assert holder._disk_storage is not None
    assert holder._memory_storage.get_known_periods() == []
    assert holder._disk_storage.get(JANUARY).tolist() == [4.0, 4.0]
    assert holder._conversion_inputs == frozenset({("default", "2020-01", "memory")})
    assert holder._user_input_storage == {
        ("default", "2020-01"): (JANUARY, frozenset({"disk"}))
    }
    assert simulation._user_input_keys == {("source_m", "default", JANUARY)}
