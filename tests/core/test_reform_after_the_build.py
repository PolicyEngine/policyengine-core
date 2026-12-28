"""Reforms given to something already built, in a system that recalculates after them.

``TaxBenefitSystem.recalculates_after_reforms`` is true in these systems, so the
amounts that follow from what a reform changes move however the reform is given.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import pytest

from policyengine_core.parameters import Parameter
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation
from policyengine_core.taxbenefitsystems import (
    ParameterStep,
    TaxBenefitSystem,
    parameter_build,
)
from tests.fixtures.index_parameters import person_variable
from tests.fixtures.small_parameter_system import (
    ONE_PERSON,
    parameters_of,
    small_system_class,
)
from tests.fixtures.tree_kept_elsewhere import keep_tree_elsewhere

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

FILES = {
    "price_index": """
description: An index that current law takes from the run.
metadata:
  index_parameter: true
values:
  2020-01-01: 100
  2021-01-01: 120
  2022-01-01: 130
""",
    "amount": """
description: An amount that grows with the index.
metadata:
  uprating: price_index
values:
  2020-01-01: 1000
""",
}
MIDDLE_OF_2021 = "2021-07-01"
MONTH_OF_2021 = "2021-07"
ALLOWANCE = person_variable(
    "allowance", lambda person, period, parameters: parameters(period).amount
)


def start_in_april(system: TaxBenefitSystem, paths: list[str] | None) -> None:
    """Move each value's first day from 1 January to 6 April, when a tax year starts."""
    parameters = parameters_of(system)
    for path in list(parameters.children) if paths is None else paths:
        parameter = parameters.get_child(path)
        moved_values = [dated_value.clone() for dated_value in parameter.values_list]
        for dated_value in moved_values:
            dated_value.instant_str = dated_value.instant_str.replace(
                "-01-01", "-04-06"
            )
        parameter.values_list = moved_values


SYSTEM_SETTINGS = {
    "core's own steps": {},
    "a step that runs again": {
        "parameter_steps": (
            ParameterStep(
                "start_in_april",
                start_in_april,
                after="backdate",
                runs_again_after_changes=True,
            ),
        )
    },
    "a first date": {"first_parameter_instant": "2010-01-01"},
}


def recalculating_class(folder: Path, **settings: Any) -> Any:
    """Return a system class that declares the recalculation, with other settings."""
    small_system: Any = small_system_class(folder, FILES)

    class RecalculatingSystem(small_system):
        recalculates_after_reforms = True

        def __init__(self, reform: Any = None) -> None:
            super().__init__(reform=reform)
            self.add_variable(ALLOWANCE)

    for name, value in settings.items():
        setattr(RecalculatingSystem, name, value)
    return RecalculatingSystem


def dated_values(system: TaxBenefitSystem) -> dict[str, list[tuple[str, Any]]]:
    """Return each parameter's dates and values."""
    return {
        parameter.name: [
            (dated_value.instant_str, dated_value.value)
            for dated_value in parameter.values_list
        ]
        for parameter in parameters_of(system).get_descendants()
        if isinstance(parameter, Parameter)
    }


def amount_in(system: TaxBenefitSystem) -> float:
    """Return the amount that grows with the index, in the middle of 2021."""
    return parameters_of(system).amount(MIDDLE_OF_2021)


# ----- The ways that give a reform to something already built ----- #


def apply_in_a_simulation(system: Any, reform: Any) -> Any:
    simulation: Any = Simulation(tax_benefit_system=system, situation=ONE_PERSON)
    simulation.apply_reform(reform)
    return simulation.tax_benefit_system


def apply_to_the_system(system: Any, reform: Any) -> Any:
    system.apply_reform_set(reform)
    return system


def give_a_simulation_both(system: Any, reform: Any) -> Any:
    simulation = Simulation(
        tax_benefit_system=system, reform=reform, situation=ONE_PERSON
    )
    return simulation.tax_benefit_system


def make_a_reform_system(system: Any, reform: Any) -> Any:
    for one_reform in reform if isinstance(reform, tuple) else (reform,):
        reform_class: Any = (
            Reform.from_dict(one_reform) if isinstance(one_reform, dict) else one_reform
        )
        system = reform_class(system)
    return system


WAYS = [
    apply_in_a_simulation,
    apply_to_the_system,
    give_a_simulation_both,
    make_a_reform_system,
]

# ----- What a reform changes ----- #

THE_INDEX = {"price_index": {"2021-01-01": 240}}
THE_INDEX_AGAIN = {"price_index": {"2021-01-01": 360}}
THE_AMOUNT = {"amount": {"2021-01-01.2021-12-31": 500}}
WHAT_NOTHING_FOLLOWS = {"flat": {"2021-01-01": 7}}
AN_INDEXED_VALUE = {
    "flat": {
        "2020-01-01": {
            "value": 50,
            "indexing": {"index": {"parameter": "price_index"}},
        }
    },
}


def copy_with_another_index(parameters: Any) -> Any:
    copied = parameters.clone()
    copied.price_index.update(start="2021-01-01", value=240)
    return copied


class ReturnsAnotherTree(Reform):
    def apply(self) -> None:
        self.modify_parameters(copy_with_another_index)


class UpdatesAndAddsAParameter(Reform):
    def apply(self) -> None:
        parameters = parameters_of(self)
        parameters.price_index.update(start="2021-01-01", value=240)
        added_file = {
            "values": {"2020-01-01": 10},
            "metadata": {"uprating": "price_index"},
        }
        parameters.add_child("added", Parameter("added", added_file))
        parameters.flat.update(start="2021-01-01", value=7)


@dataclasses.dataclass(frozen=True)
class KindOfChange:
    """Reforms given one after the other, and the amount they leave in 2021."""

    given_later: tuple[Any, ...]
    amount: float
    given_at_the_build: tuple[Any, ...] = ()


KINDS_OF_CHANGE = {
    "an index": KindOfChange((THE_INDEX,), 2400),
    "an amount that nothing follows": KindOfChange((WHAT_NOTHING_FOLLOWS,), 1200),
    "a tuple": KindOfChange(((THE_INDEX, WHAT_NOTHING_FOLLOWS),), 2400),
    "an index, then what follows it": KindOfChange((THE_INDEX, THE_AMOUNT), 500),
    "what follows an index, then it": KindOfChange((THE_AMOUNT, THE_INDEX), 500),
    "an index, then the index again": KindOfChange((THE_INDEX, THE_INDEX_AGAIN), 3600),
    "an index that a reform changed at the build": KindOfChange(
        (THE_INDEX_AGAIN,), 3600, given_at_the_build=(THE_INDEX,)
    ),
    "an indexed value, then its index": KindOfChange(
        (AN_INDEXED_VALUE, THE_INDEX), 2400
    ),
    "another tree": KindOfChange((ReturnsAnotherTree,), 2400),
    "two updates and an added parameter": KindOfChange(
        (UpdatesAndAddsAParameter,), 2400
    ),
}


@pytest.mark.parametrize("settings", SYSTEM_SETTINGS.values(), ids=SYSTEM_SETTINGS)
@pytest.mark.parametrize("change", KINDS_OF_CHANGE.values(), ids=KINDS_OF_CHANGE)
@pytest.mark.parametrize("give", WAYS)
def test_a_reform_gives_the_same_parameters_however_it_is_given(
    tmp_path: Path,
    give: Callable[[Any, Any], Any],
    change: KindOfChange,
    settings: dict[str, Any],
):
    system_class = recalculating_class(tmp_path, **settings)
    built = system_class(reform=(*change.given_at_the_build, *change.given_later))
    assert amount_in(built) == pytest.approx(change.amount)

    system = system_class(reform=change.given_at_the_build or None)
    for reform in change.given_later:
        system = give(system, reform)

    assert amount_in(system) == pytest.approx(change.amount)
    assert dated_values(system) == dated_values(built)


SECOND_AMOUNT = """
description: An amount that grows with the first one, in steps of 100.
metadata:
  uprating:
    index:
      parameter: amount
    rounding:
      type: nearest
      interval: 100
values:
  2020-01-01: 200
"""


@pytest.mark.parametrize("give", WAYS)
def test_an_index_adds_the_same_dates_however_it_is_given(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """The first reform hides the growth of what the second amount grows from."""
    (tmp_path / "second_amount.yaml").write_text(SECOND_AMOUNT)
    system_class = recalculating_class(tmp_path)
    own_amount = {"amount": {"2020-01-01.onward": 700}}
    index_in_a_new_year = {"price_index": {"2023-01-01": 240}}
    built = system_class(reform=(own_amount, index_in_a_new_year))

    system = give(give(system_class(), own_amount), index_in_a_new_year)

    assert dated_values(system) == dated_values(built)


@pytest.mark.parametrize("give", [apply_in_a_simulation, apply_to_the_system])
def test_a_variable_reform_reads_no_parameter(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """Reading ``parameters`` can copy the whole tree in a country's system."""

    class ChangesAVariable(Reform):
        def apply(self) -> None:
            self.update_variable(
                person_variable("allowance", lambda *_arguments: 1234.0)
            )

    system = keep_tree_elsewhere(recalculating_class(tmp_path)())
    reads_before = system.reads_of_parameters

    reformed = give(system, ChangesAVariable)

    assert system.reads_of_parameters == reads_before
    simulation = Simulation(tax_benefit_system=reformed, situation=ONE_PERSON)
    assert simulation.calculate("allowance", MONTH_OF_2021) == [1234.0]


# ----- When the recalculation runs ----- #


@pytest.fixture
def paths_worked_out_from(monkeypatch: pytest.MonkeyPatch) -> list[set[str]]:
    """Return a list that gets the changed paths of each recalculation from now on."""
    recalculations: list[set[str]] = []
    work_out_from = parameter_build._work_out_from

    def note_paths(*arguments: Any) -> None:
        _law_edited, value_changed = arguments[2]
        recalculations.append(set(value_changed))
        work_out_from(*arguments)

    monkeypatch.setattr(parameter_build, "_work_out_from", note_paths)
    return recalculations


@pytest.mark.parametrize("give", WAYS)
def test_a_change_that_nothing_follows_works_nothing_out(
    tmp_path: Path,
    give: Callable[[Any, Any], Any],
    paths_worked_out_from: list[set[str]],
):
    system = give(recalculating_class(tmp_path)(), WHAT_NOTHING_FOLLOWS)

    assert parameters_of(system).flat(MIDDLE_OF_2021) == 7
    assert paths_worked_out_from == []


@pytest.mark.parametrize(
    "give", [apply_in_a_simulation, apply_to_the_system, give_a_simulation_both]
)
def test_a_tuple_is_worked_out_once(
    tmp_path: Path,
    give: Callable[[Any, Any], Any],
    paths_worked_out_from: list[set[str]],
):
    give(recalculating_class(tmp_path)(), (THE_INDEX, (THE_AMOUNT, THE_INDEX_AGAIN)))

    assert paths_worked_out_from == [{"price_index", "amount"}]


def test_a_later_recalculation_takes_only_the_new_changes(
    tmp_path: Path, paths_worked_out_from: list[set[str]]
):
    system = recalculating_class(tmp_path)()

    system.apply_reform_set(THE_INDEX)
    system.apply_reform_set(AN_INDEXED_VALUE)

    assert paths_worked_out_from == [{"price_index"}, {"flat"}]


# ----- Errors ----- #

AN_INDEX_OF_ZERO = {"price_index": {"2020-01-01": 0}}
ZERO_INDEX_ERROR = "Cannot uprate a nonzero amount from a zero index"


@pytest.mark.parametrize("settings", SYSTEM_SETTINGS.values(), ids=SYSTEM_SETTINGS)
@pytest.mark.parametrize("give", WAYS)
def test_an_index_set_to_zero_raises_in_every_way(
    tmp_path: Path, give: Callable[[Any, Any], Any], settings: dict[str, Any]
):
    system_class = recalculating_class(tmp_path, **settings)
    with pytest.raises(ValueError, match=ZERO_INDEX_ERROR):
        system_class(reform=AN_INDEX_OF_ZERO)
    system = system_class()
    values_before = dated_values(system)

    for _ in range(2):
        with pytest.raises(ValueError, match=ZERO_INDEX_ERROR):
            give(system, AN_INDEX_OF_ZERO)

    values_after = dated_values(system)
    assert values_after["amount"] == values_before["amount"]
    assert values_after["flat"] == values_before["flat"]
    simulation: Any = Simulation(tax_benefit_system=system, situation=ONE_PERSON)
    assert simulation.calculate("allowance", MONTH_OF_2021) == [1200]


def test_a_simulation_calculates_after_an_index_was_set_to_zero(tmp_path: Path):
    system = recalculating_class(tmp_path)()
    simulation: Any = Simulation(tax_benefit_system=system, situation=ONE_PERSON)

    with pytest.raises(ValueError, match=ZERO_INDEX_ERROR):
        simulation.apply_reform(AN_INDEX_OF_ZERO)

    assert system.parameters.price_index(MIDDLE_OF_2021) == 0
    assert simulation.calculate("allowance", MONTH_OF_2021) == [1200]
    simulation.apply_reform({"price_index": {"2020-01-01": 100, "2021-01-01": 240}})
    assert simulation.calculate("allowance", MONTH_OF_2021) == [2400]


def refuse_a_high_index(system: TaxBenefitSystem, _paths: list[str] | None) -> None:
    """Double each amount in place, and only then refuse the index."""
    parameters = parameters_of(system)
    for dated_value in parameters.amount.values_list:
        dated_value.value *= 2
    if parameters.price_index(MIDDLE_OF_2021) > 200:
        message = "The index is too high."
        raise ValueError(message)


def test_an_error_in_a_step_puts_back_what_it_wrote(tmp_path: Path):
    step = ParameterStep(
        "refuse_a_high_index",
        refuse_a_high_index,
        after="backdate",
        runs_again_after_changes=True,
    )
    system = recalculating_class(tmp_path, parameter_steps=(step,))()
    assert amount_in(system) == pytest.approx(2400)

    for _ in range(2):
        with pytest.raises(ValueError, match="too high"):
            system.apply_reform_set(THE_INDEX)
        assert amount_in(system) == pytest.approx(2400)

    system.apply_reform_set({"price_index": {"2021-01-01": 180}})
    assert amount_in(system) == pytest.approx(3600)


def test_a_simulation_reads_what_a_failing_reform_left(tmp_path: Path):
    """What it had calculated from the values before the reform is dropped."""

    class ChangesTheAmountThenFails(Reform):
        def apply(self) -> None:
            parameters_of(self).amount.update(start="2021-01-01", value=500)
            message = "stopped"
            raise RuntimeError(message)

    system = recalculating_class(tmp_path)()
    simulation: Any = Simulation(tax_benefit_system=system, situation=ONE_PERSON)
    assert simulation.calculate("allowance", MONTH_OF_2021) == [1200]

    with pytest.raises(RuntimeError, match="stopped"):
        simulation.apply_reform(ChangesTheAmountThenFails)

    assert simulation.calculate("allowance", MONTH_OF_2021) == [500]


# ----- What a reform's system takes from the system it is made from ----- #


def test_a_reform_system_has_every_build_setting(tmp_path: Path):
    settings = {
        **SYSTEM_SETTINGS["a step that runs again"],
        "first_parameter_instant": "2010-01-01",
        "index_reading_day": (7, 1),
        "skipped_parameter_steps": ("add_abolition_switches",),
    }
    names_read: set[str] = set()

    class NotesWhatIsRead(recalculating_class(tmp_path, **settings)):
        def __getattribute__(self, name: str) -> Any:
            if name not in object.__getattribute__(self, "__dict__"):
                names_read.add(name)
            return super().__getattribute__(name)

    system: Any = NotesWhatIsRead()
    names_read.clear()
    parameter_build.build_parameters(system)
    parameter_build.apply_parameter_changes(system, THE_INDEX)
    system.apply_reform_set(AN_INDEXED_VALUE)

    # Only loading the files reads the first two, and Reform copies the last two
    # as dictionaries.
    copied_or_not_needed = {
        "parameters_dir",
        "preprocess_parameters",
        "parameter_aliases",
        "removed_parameters",
    }
    settings_read = {
        name
        for name, value in vars(TaxBenefitSystem).items()
        if name in names_read
        and not callable(value)
        and not isinstance(value, property)
    }
    assert settings_read - copied_or_not_needed == set(
        parameter_build.PARAMETER_BUILD_SETTINGS
    )
    reform_system = make_a_reform_system(system, THE_INDEX)
    for name in parameter_build.PARAMETER_BUILD_SETTINGS:
        assert getattr(reform_system, name) == getattr(system, name)
        assert getattr(system, name) != getattr(TaxBenefitSystem, name)


# ----- Current law in a run that changes an index ----- #


def simulation_with_current_law(folder: Path) -> Any:
    """Return a simulation of one person in a country with a marked index."""

    class RecalculatingSimulation(Simulation):
        default_tax_benefit_system = recalculating_class(folder)
        default_tax_benefit_system_instance = default_tax_benefit_system()

    return RecalculatingSimulation(situation=ONE_PERSON)


def test_current_law_follows_an_index_changed_after_the_build(tmp_path: Path):
    simulation = simulation_with_current_law(tmp_path)

    simulation.apply_reform(THE_INDEX)

    assert amount_in(simulation.tax_benefit_system) == pytest.approx(2400)
    assert amount_in(simulation.current_law_system) == pytest.approx(2400)


def test_current_law_does_not_move_alone(tmp_path: Path):
    """An update outside a reform moves no amount, in the run or in current law."""
    simulation = simulation_with_current_law(tmp_path)
    system = simulation.tax_benefit_system
    system.record_reform_writes()

    system.parameters.price_index.update(start="2021-01-01", value=240)

    assert system.parameters.price_index(MIDDLE_OF_2021) == 240
    assert simulation.current_law_system.parameters.price_index(MIDDLE_OF_2021) == 240
    assert amount_in(system) == pytest.approx(1200)
    assert amount_in(simulation.current_law_system) == pytest.approx(1200)
