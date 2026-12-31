"""Reforms given to something already built, in a system that recalculates after them.

``TaxBenefitSystem.recalculates_after_reforms`` is true in these systems, so the
amounts that follow from what a reform changes move however the reform is given.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, cast

import pytest

from policyengine_core import CoreDeprecationWarning
from policyengine_core.errors import ReadOnlySimulationError
from policyengine_core.parameters import (
    Parameter,
    ParameterAtInstant,
    ParameterChange,
    ParameterNode,
    ValueSource,
)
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
from tests.fixtures.tree_kept_elsewhere import (
    NamesItsTreeAtEachRead,
    keep_tree_elsewhere,
)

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
    "supplement": """
description: An amount that grows with the first amount from 2023.
metadata:
  uprating:
    index:
      parameter: amount
    grow_from:
      base:
        period: 2020
        first_year: 2023
values:
  2020-01-01: 200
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
INDEXED_AS_IN_CURRENT_LAW = {"amount": {"2020-01-01": {"value": 500, "indexing": {}}}}
AN_INDEX_IN_A_NEW_YEAR = {"price_index": {"2023-01-01": 240}}
# Current law has this value too, grown with an index of 130.
THE_LAWS_AMOUNT_FROM_2022 = {"amount": {"2022-01-01.onward": 1300}}


def copy_with_another_index(parameters: Any) -> Any:
    copied = parameters.clone()
    copied.price_index.update(start="2021-01-01", value=240)
    return copied


class ReturnsAnotherTree(Reform):
    def apply(self) -> None:
        self.modify_parameters(copy_with_another_index)


class AssignsAnotherTree(Reform):
    def apply(self) -> None:
        system: Any = self
        system.parameters = copy_with_another_index(system.parameters)


def with_a_new_top_node(parameters: Any) -> ParameterNode:
    """Return another top node, which has the same members."""
    top_node = ParameterNode("", data={})
    for name, member in parameters.children.items():
        top_node.add_child(name, member)
    return top_node


class PutsANewTopNode(Reform):
    def apply(self) -> None:
        self.modify_parameters(with_a_new_top_node)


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


def assign_two_amounts(system: Any) -> None:
    """Leave out 2022, which the amount had a value for, grown with the index."""
    parameters_of(system).amount.values_list = [
        ParameterAtInstant("amount", "2021-01-01", {"value": 700}),
        ParameterAtInstant("amount", "2020-01-01", {"value": 500}),
    ]


class AssignsAList(Reform):
    def apply(self) -> None:
        assign_two_amounts(self)


class AssignsAListAndChangesTheIndex(Reform):
    def apply(self) -> None:
        assign_two_amounts(self)
        parameters_of(self).price_index.update(start="2021-01-01", value=240)


class AssignsAListThenUpdates(Reform):
    def apply(self) -> None:
        assign_two_amounts(self)
        parameters_of(self).amount.update(period="2021", value=600)


class UpdatesThenAssignsAList(Reform):
    def apply(self) -> None:
        parameters_of(self).amount.update(period="2021", value=600)
        assign_two_amounts(self)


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
    "an index, then a value indexed as in current law": KindOfChange(
        (THE_INDEX, INDEXED_AS_IN_CURRENT_LAW), 600
    ),
    "a value indexed as in current law, and its index": KindOfChange(
        ({**INDEXED_AS_IN_CURRENT_LAW, **THE_INDEX},), 600
    ),
    "the law's own value, and an index in a new year": KindOfChange(
        ({**THE_LAWS_AMOUNT_FROM_2022, **AN_INDEX_IN_A_NEW_YEAR},), 1200
    ),
    "the law's own value, then an index in a new year": KindOfChange(
        (THE_LAWS_AMOUNT_FROM_2022, AN_INDEX_IN_A_NEW_YEAR), 1200
    ),
    "another value, then the law's own": KindOfChange(
        ({"amount": {"2022-01-01.onward": 900}}, THE_LAWS_AMOUNT_FROM_2022), 1200
    ),
    "an index in one year, then the law's own": KindOfChange(
        (
            {"price_index": {"2021-01-01.2021-12-31": 240}},
            {"price_index": {"2021-01-01.2021-12-31": 120}},
        ),
        1200,
    ),
    "another tree": KindOfChange((ReturnsAnotherTree,), 2400),
    "another tree that it assigns": KindOfChange((AssignsAnotherTree,), 2400),
    "a new top node, then a value indexed as in current law": KindOfChange(
        (PutsANewTopNode, INDEXED_AS_IN_CURRENT_LAW),
        600,
        given_at_the_build=(THE_INDEX,),
    ),
    "two updates and an added parameter": KindOfChange(
        (UpdatesAndAddsAParameter,), 2400
    ),
    "an assigned list": KindOfChange((AssignsAList,), 700),
    "an assigned list, then an index": KindOfChange((AssignsAList, THE_INDEX), 700),
    "an index, then an assigned list": KindOfChange((THE_INDEX, AssignsAList), 700),
    "an assigned list and an index in one reform": KindOfChange(
        (AssignsAListAndChangesTheIndex,), 700
    ),
    "an assigned list, an update, then an index": KindOfChange(
        (AssignsAListThenUpdates, THE_INDEX), 600
    ),
    "an update, an assigned list, then an index": KindOfChange(
        (UpdatesThenAssignsAList, THE_INDEX), 700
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


@pytest.mark.parametrize("give", WAYS)
@pytest.mark.parametrize("settings", SYSTEM_SETTINGS.values(), ids=SYSTEM_SETTINGS)
def test_each_value_of_an_assigned_list_applies_until_the_next(
    tmp_path: Path, give: Callable[[Any, Any], Any], settings: dict[str, Any]
):
    """Current law keeps the values that it had."""
    system_class = recalculating_class(tmp_path, **settings)
    law = parameters_of(system_class()).amount
    reform = AssignsAListAndChangesTheIndex

    for system in (system_class(reform=reform), give(system_class(), reform)):
        parameters = parameters_of(system)
        assert [parameters.amount(f"{year}-07-01") for year in (2020, 2021, 2024)] == [
            500,
            700,
            700,
        ]
        assert parameters.amount.reform_values == (
            ParameterChange("amount", "2020-01-01", "2020-12-31", value=500),
            ParameterChange("amount", "2021-01-01", value=700),
        )
        with pytest.warns(CoreDeprecationWarning):
            baseline = parameters.baseline
        assert baseline.amount(MIDDLE_OF_2021) == law(MIDDLE_OF_2021)


@pytest.mark.parametrize("give", WAYS)
def test_a_list_assigned_outside_a_reform_is_the_laws(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """The amount grows from its last value, as current law's does."""
    system = recalculating_class(tmp_path)()
    assign_two_amounts(system)

    system = give(system, AN_INDEX_IN_A_NEW_YEAR)

    assert parameters_of(system).amount.reform_values == ()
    assert parameters_of(system).amount("2023-07-01") == pytest.approx(1400)


class PutsAnotherAmountInPlace(Reform):
    """Its file has one dated value, where the law's amount has grown ones too."""

    def apply(self) -> None:
        another_file = {
            "values": {"2020-01-01": 2000},
            "metadata": {"uprating": "price_index"},
        }
        cast("Any", parameters_of(self))._replace_child(
            "amount", Parameter("amount", another_file)
        )


@pytest.mark.parametrize("settings", SYSTEM_SETTINGS.values(), ids=SYSTEM_SETTINGS)
def test_a_parameter_put_in_place_of_the_laws_grows(
    tmp_path: Path, settings: dict[str, Any]
):
    """Its values aren't a list that the reform assigned to the law's parameter."""
    system = recalculating_class(tmp_path, **settings)(reform=PutsAnotherAmountInPlace)

    amount = parameters_of(system).amount

    assert amount.reform_values == ()
    assert amount(MIDDLE_OF_2021) == pytest.approx(2400)


def test_a_list_that_a_countrys_step_assigns_is_calculated(tmp_path: Path):
    """The step assigns a list for each parameter, with other dates than before."""
    system = recalculating_class(
        tmp_path, **SYSTEM_SETTINGS["a step that runs again"]
    )()
    system.apply_reform_set(THE_INDEX)

    amount = parameters_of(system).amount

    assert amount.reform_values == ()
    assert {dated_value.source for dated_value in amount.values_list} == {
        ValueSource.CALCULATED
    }


def raise_the_amount_from_2022(system: TaxBenefitSystem) -> None:
    parameters_of(system).amount.update(start="2022-01-01", value=1500)


@pytest.mark.parametrize("give", WAYS)
def test_an_index_set_to_its_own_value_changes_nothing(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """Growth given again would replace what a country's step wrote after it."""
    step = ParameterStep("raise_the_amount", raise_the_amount_from_2022, after="grow")
    system_class = recalculating_class(tmp_path, parameter_steps=(step,))
    the_same_index = {"price_index": {"2021-01-01.2021-12-31": 120}}

    system = give(system_class(), the_same_index)

    assert parameters_of(system).amount("2022-07-01") == 1500
    built = system_class(reform=the_same_index)
    assert dated_values(system)["amount"] == dated_values(built)["amount"]


@pytest.mark.parametrize("give", WAYS)
def test_a_system_that_does_not_declare_it_keeps_its_amounts(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    system_class = recalculating_class(tmp_path, recalculates_after_reforms=False)
    built = system_class(reform={**THE_LAWS_AMOUNT_FROM_2022, **AN_INDEX_IN_A_NEW_YEAR})
    assert (
        dated_values(built)["supplement"] == dated_values(system_class())["supplement"]
    )

    system = give(system_class(), THE_INDEX)

    assert parameters_of(system).price_index(MIDDLE_OF_2021) == 240
    assert amount_in(system) == pytest.approx(1200)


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
    built = system_class(reform=(own_amount, AN_INDEX_IN_A_NEW_YEAR))

    system = give(give(system_class(), own_amount), AN_INDEX_IN_A_NEW_YEAR)

    assert dated_values(system) == dated_values(built)


class UpdatesAfterEachRead(Reform):
    """Reads the parameters again after it changed the index."""

    def apply(self) -> None:
        parameters_of(self).price_index.update(start="2021-01-01", value=240)
        parameters_of(self).flat.update(start="2021-01-01", value=7)


CHANGES_TO_A_TREE_NAMED_WHEN_READ = {
    **KINDS_OF_CHANGE,
    "an update after each read": KindOfChange((UpdatesAfterEachRead,), 2400),
}


@pytest.mark.parametrize("settings", SYSTEM_SETTINGS.values(), ids=SYSTEM_SETTINGS)
@pytest.mark.parametrize(
    "change",
    CHANGES_TO_A_TREE_NAMED_WHEN_READ.values(),
    ids=CHANGES_TO_A_TREE_NAMED_WHEN_READ,
)
@pytest.mark.parametrize("give", WAYS)
def test_a_tree_that_core_is_told_of_at_each_read_gives_the_same_parameters(
    tmp_path: Path,
    give: Callable[[Any, Any], Any],
    change: KindOfChange,
    settings: dict[str, Any],
):
    """policyengine-us keeps its tree under another name, and names it when read."""
    system_class = recalculating_class(tmp_path, **settings)
    built = system_class(reform=(*change.given_at_the_build, *change.given_later))
    system = keep_tree_elsewhere(
        system_class(reform=change.given_at_the_build or None), NamesItsTreeAtEachRead
    )

    for reform in change.given_later:
        system = give(system, reform)

    assert amount_in(system) == pytest.approx(change.amount)
    assert dated_values(system) == dated_values(built)


def test_a_reform_that_reads_no_parameter_names_no_tree(
    tmp_path: Path, paths_worked_out_from: list[set[str]]
):
    class AddsAVariable(Reform):
        def apply(self) -> None:
            self.add_variable(person_variable("added", lambda *_arguments: 1.0))

    system = keep_tree_elsewhere(
        recalculating_class(tmp_path)(), NamesItsTreeAtEachRead
    )
    tree = vars(system)["kept_tree"]
    tree.price_index.update(start="2021-01-01", value=240)

    system.apply_reform_set(AddsAVariable)

    assert not tree.price_index.reform_values
    assert paths_worked_out_from == []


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


@pytest.mark.parametrize("give", WAYS)
def test_the_laws_parameters_stay_without_the_reform(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """``ParameterNode.baseline`` gives the law's index and what grows from it."""
    system = give(give(recalculating_class(tmp_path)(), THE_INDEX), THE_INDEX_AGAIN)

    with pytest.warns(CoreDeprecationWarning, match="baseline"):
        law = parameters_of(system).baseline

    assert law.price_index(MIDDLE_OF_2021) == 120
    assert law.amount(MIDDLE_OF_2021) == pytest.approx(1200)


class CalculatesTheAllowance(Reform):
    """Calculates before the amounts move, and keeps the result as an input."""

    def apply(self) -> None:
        simulation: Any = self.simulation
        allowance = simulation.calculate("allowance", MONTH_OF_2021)
        simulation.set_input("allowance", "2021-08", allowance / 2)


def test_a_new_simulation_drops_what_its_reform_calculated(tmp_path: Path):
    reform: Any = (THE_INDEX, CalculatesTheAllowance)
    simulation: Any = Simulation(
        tax_benefit_system=recalculating_class(tmp_path)(),
        reform=reform,
        situation=ONE_PERSON,
    )

    assert simulation.calculate("allowance", MONTH_OF_2021) == [2400]
    assert simulation.calculate("allowance", "2021-08") == [600]


def test_branches_drop_what_the_reform_calculated_on_them(tmp_path: Path):
    branches = []

    class CalculatesOnBranches(Reform):
        def apply(self) -> None:
            branch = cast("Any", self).simulation.get_branch("outer")
            for branch_name in ("inner", "read_only"):
                branches.append(branch.get_branch(branch_name))
                branches[-1].calculate("allowance", MONTH_OF_2021)
            branches[-1].make_read_only()

    reform: Any = (THE_INDEX, CalculatesOnBranches)
    Simulation(
        tax_benefit_system=recalculating_class(tmp_path)(),
        reform=reform,
        situation=ONE_PERSON,
    )

    inner_branch, read_only_branch = branches
    assert inner_branch.calculate("allowance", MONTH_OF_2021) == [2400]
    with pytest.raises(ReadOnlySimulationError):
        read_only_branch.calculate("allowance", "2021-08")


def test_a_new_simulation_keeps_the_inputs_of_its_populations(tmp_path: Path):
    system = recalculating_class(tmp_path)()
    system.add_variable(person_variable("rent", lambda *_arguments: 0.0))
    reform: Any = THE_INDEX
    populations: Any = system.instantiate_entities()
    for population in populations.values():
        population.count = 1
        population.ids = ["only"]
    populations["person"].get_holder("rent").set_input(MONTH_OF_2021, [700])

    simulation: Any = Simulation(
        tax_benefit_system=system, populations=populations, reform=reform
    )

    assert simulation.calculate("rent", MONTH_OF_2021) == [700]
    assert simulation.calculate("allowance", MONTH_OF_2021) == [2400]


def test_a_new_simulation_can_get_its_population_later(tmp_path: Path):
    system = recalculating_class(tmp_path)()
    reform: Any = THE_INDEX

    simulation: Any = Simulation(tax_benefit_system=system, reform=reform)
    simulation.build_from_populations(
        Simulation(tax_benefit_system=system, situation=ONE_PERSON).populations
    )

    assert simulation.calculate("allowance", MONTH_OF_2021) == [2400]


def test_a_reform_removes_a_variable_that_has_an_input(tmp_path: Path):
    class ChangesTheIndexAndRemovesRent(Reform):
        def apply(self) -> None:
            parameters_of(self).price_index.update(start="2021-01-01", value=240)
            del self.variables["rent"]

    system = recalculating_class(tmp_path)()
    system.add_variable(person_variable("rent", lambda *_arguments: 0.0))
    reform: Any = ChangesTheIndexAndRemovesRent
    situation: Any = {"persons": {"person": {"rent": {MONTH_OF_2021: 700}}}}

    simulation: Any = Simulation(
        tax_benefit_system=system, situation=situation, reform=reform
    )

    assert simulation.calculate("allowance", MONTH_OF_2021) == [2400]


def test_a_copy_that_a_reform_makes_of_its_system_recalculates(tmp_path: Path):
    copies = []

    class CopiesItsSystem(Reform):
        def apply(self) -> None:
            copies.append(self.clone())

    recalculating_class(tmp_path)().apply_reform_set(CopiesItsSystem)

    copies[0].apply_reform_set(THE_INDEX)

    assert amount_in(copies[0]) == pytest.approx(2400)


def test_a_new_simulation_keeps_values_when_no_amount_moved(tmp_path: Path):
    reform: Any = (WHAT_NOTHING_FOLLOWS, CalculatesTheAllowance)
    simulation: Any = Simulation(
        tax_benefit_system=recalculating_class(tmp_path)(),
        reform=reform,
        situation=ONE_PERSON,
    )

    allowance = simulation.get_holder("allowance")
    assert allowance.get_array("2021-07") == [1200]


# ----- When the recalculation runs ----- #


@pytest.fixture
def paths_worked_out_from(monkeypatch: pytest.MonkeyPatch) -> list[set[str]]:
    """Return a list that gets the changed paths of each recalculation from now on."""
    recalculations: list[set[str]] = []
    work_out_from = parameter_build._work_out_changed_values

    def note_paths(*arguments: Any) -> None:
        _law_edited, value_changed = arguments[2]
        recalculations.append(set(value_changed))
        work_out_from(*arguments)

    monkeypatch.setattr(parameter_build, "_work_out_changed_values", note_paths)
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

AMOUNTS_THAT_GROW = {
    "an amount": """
metadata:
  uprating: price_index
values:
  2020-01-01: 1000
""",
    "an older form with rounding": """
metadata:
  uprating:
    parameter: price_index
    rounding:
      type: nearest
      interval: 10
values:
  2020-01-01: 1000
""",
    "each from the one before, at a defined interval": """
metadata:
  uprating:
    parameter: price_index
    at_defined_interval:
      start: 0001-01-01
      end: 0002-01-01
      enactment: 0002-07-01
values:
  2020-07-01: 1000
""",
    "each from the one before, unrounded": """
metadata:
  uprating:
    parameter: price_index
    at_defined_interval:
      start: 0001-01-01
      end: 0002-01-01
      enactment: 0002-07-01
    rounding:
      type: downwards
      interval: 1
      carry_unrounded: true
values:
  2020-07-01: 1000
""",
    "each from the one before, in four parts": """
metadata:
  uprating:
    index:
      parameter: price_index
    grow_from: previous_rounded_value
    rounding:
      type: nearest
      interval: 1
values:
  2020-01-01: 1000
""",
    "from a base amount, with a minimum": """
metadata:
  uprating:
    index:
      parameter: price_index
    grow_from:
      base:
        period: 2020
    limits:
      minimum: base
values:
  2020-01-01: 1000
""",
    "an infinite amount": """
metadata:
  uprating: price_index
values:
  2020-01-01: .inf
""",
    "an infinite amount in an older form": """
metadata:
  uprating:
    parameter: price_index
values:
  2020-01-01: .inf
""",
}


def index_of_zero(year: int) -> dict[str, dict[str, float]]:
    """Return a reform that sets the index to 0 for one year."""
    return {"price_index": {f"{year}-01-01.{year}-12-31": 0}}


def zero_index_error(year: int, action: str = "uprate") -> str:
    """Return the pattern of the error for an index of 0 in ``year``."""
    return (
        rf"^Failed to {action} (amount|flat) \(in .*\.yaml\): Cannot uprate a nonzero "
        rf"amount: the index price_index is 0 in {year}\.$"
    )


def class_with_one_amount(folder: Path, amount_file: str, **settings: Any) -> Any:
    """Return a recalculating class in which only one amount follows the index."""
    system_class = recalculating_class(folder, **settings)
    (folder / "amount.yaml").write_text(amount_file)
    (folder / "supplement.yaml").unlink()
    return system_class


@pytest.mark.parametrize("settings", SYSTEM_SETTINGS.values(), ids=SYSTEM_SETTINGS)
@pytest.mark.parametrize("year", [2020, 2021, 2022])
@pytest.mark.parametrize(
    "amount_file", AMOUNTS_THAT_GROW.values(), ids=AMOUNTS_THAT_GROW
)
@pytest.mark.parametrize("give", WAYS)
def test_an_index_set_to_zero_raises_in_every_way(
    tmp_path: Path,
    give: Callable[[Any, Any], Any],
    amount_file: str,
    year: int,
    settings: dict[str, Any],
):
    """2020 is the year of the newest stated value, and growth reads the others."""
    system_class = class_with_one_amount(tmp_path, amount_file, **settings)
    reform = index_of_zero(year)
    with pytest.raises(ValueError, match=zero_index_error(year)):
        system_class(reform=reform)
    system = system_class()
    values_before = dated_values(system)
    amount_before = amount_in(system)

    for _ in range(2):
        with pytest.raises(ValueError, match=zero_index_error(year)):
            give(system, reform)

    values_after = dated_values(system)
    assert values_after["amount"] == values_before["amount"]
    assert values_after["flat"] == values_before["flat"]
    simulation: Any = Simulation(tax_benefit_system=system, situation=ONE_PERSON)
    assert simulation.calculate("allowance", MONTH_OF_2021) == [amount_before]


def test_a_simulation_calculates_after_an_index_was_set_to_zero(tmp_path: Path):
    system = recalculating_class(tmp_path)()
    simulation: Any = Simulation(tax_benefit_system=system, situation=ONE_PERSON)

    with pytest.raises(ValueError, match=zero_index_error(2021)):
        simulation.apply_reform(index_of_zero(2021))

    assert system.parameters.price_index(MIDDLE_OF_2021) == 0
    assert simulation.calculate("allowance", MONTH_OF_2021) == [1200]
    simulation.apply_reform({"price_index": {"2021-01-01": 240}})
    assert simulation.calculate("allowance", MONTH_OF_2021) == [2400]


def test_the_error_names_the_year_in_which_the_index_is_zero(tmp_path: Path):
    """The amount for 2022 reads the index a half year earlier."""
    amount_file = """
metadata:
  uprating:
    index:
      parameter: price_index
      read:
        month: 7
        day: 1
        years_before: 1
      values_start:
        month: 1
        day: 1
values:
  2021-01-01: 1000
"""
    system = class_with_one_amount(tmp_path, amount_file)()

    with pytest.raises(ValueError, match="price_index is 0 in 2021"):
        system.apply_reform_set(index_of_zero(2021))


def test_an_amount_of_zero_takes_an_index_of_zero(tmp_path: Path):
    system_class = class_with_one_amount(
        tmp_path, AMOUNTS_THAT_GROW["an amount"].replace("1000", "0")
    )

    system = apply_to_the_system(system_class(), index_of_zero(2021))

    assert parameters_of(system).price_index(MIDDLE_OF_2021) == 0
    assert parameters_of(system).amount("2022-07-01") == 0


@pytest.mark.parametrize("year", [2020, 2022])
@pytest.mark.parametrize("give", WAYS)
def test_an_indexed_value_refuses_an_index_of_zero(
    tmp_path: Path, give: Callable[[Any, Any], Any], year: int
):
    """2020 is the year that the reform's value starts in."""
    system_class = class_with_one_amount(tmp_path, "values: {2020-01-01: 1}")
    reform = {**AN_INDEXED_VALUE, **index_of_zero(year)}

    error = zero_index_error(year, "index the reform value of")
    with pytest.raises(ValueError, match=error):
        system_class(reform=reform)
    with pytest.raises(ValueError, match=error):
        give(system_class(), reform)


def test_a_value_does_not_grow_on_from_a_current_law_of_zero(tmp_path: Path):
    """Its minimum keeps the value at 500 where current law falls to 0."""
    system_class = class_with_one_amount(
        tmp_path, "values: {2020-01-01: 100, 2022-01-01: 0, 2023-01-01: 50}"
    )
    indexing = {
        "grow_from": "previous_rounded_value",
        "limits": {"minimum": "previous_value"},
    }

    with pytest.raises(ValueError, match="amount is 0 in 2022"):
        system_class(
            reform={"amount": {"2020-01-01": {"value": 500, "indexing": indexing}}}
        )


@pytest.mark.parametrize("give", WAYS)
def test_a_value_indexed_as_in_current_law_falls_to_zero_with_it(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """No index is 0: the law's own amount ends, as a temporary credit does."""
    system_class = class_with_one_amount(
        tmp_path, "values: {2020-01-01: 100, 2022-01-01: 0}"
    )

    for system in (
        system_class(reform=INDEXED_AS_IN_CURRENT_LAW),
        give(system_class(), INDEXED_AS_IN_CURRENT_LAW),
    ):
        amount = parameters_of(system).amount
        assert [amount(f"{year}-07-01") for year in (2021, 2022, 2024)] == [500, 0, 0]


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


@pytest.mark.parametrize(("recalculates", "allowance"), [(True, 500), (False, 1200)])
def test_a_simulation_reads_what_a_failing_reform_left(
    tmp_path: Path, *, recalculates: bool, allowance: float
):
    """A system that doesn't recalculate keeps what it had calculated, as before."""

    class ChangesTheAmountThenFails(Reform):
        def apply(self) -> None:
            parameters_of(self).amount.update(start="2021-01-01", value=500)
            message = "stopped"
            raise RuntimeError(message)

    system = recalculating_class(tmp_path, recalculates_after_reforms=recalculates)()
    simulation: Any = Simulation(tax_benefit_system=system, situation=ONE_PERSON)
    assert simulation.calculate("allowance", MONTH_OF_2021) == [1200]

    with pytest.raises(RuntimeError, match="stopped"):
        simulation.apply_reform(ChangesTheAmountThenFails)

    assert simulation.calculate("allowance", MONTH_OF_2021) == [allowance]


class GivesTheAmountAWrongRule(Reform):
    def apply(self) -> None:
        parameters = parameters_of(self)
        parameters.price_index.update(start="2021-01-01", value=240)
        parameters.amount.metadata["uprating"] = {"unknown_setting": 1}


class Fails(Reform):
    def apply(self) -> None:
        message = "stopped"
        raise RuntimeError(message)


@pytest.mark.parametrize("give", WAYS)
def test_a_wrong_growth_rule_raises_each_time(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    system = recalculating_class(tmp_path)()

    for _ in range(2):
        with pytest.raises(ValueError, match="unknown_setting"):
            give(system, GivesTheAmountAWrongRule)


def test_a_reform_applies_again_after_a_later_one_failed(tmp_path: Path):
    """Nothing was worked out from the first one, so it doesn't count as applied."""
    system = recalculating_class(tmp_path)()
    with pytest.raises(RuntimeError, match="stopped"):
        give_a_simulation_both(system, (THE_INDEX, Fails))

    give_a_simulation_both(system, THE_INDEX)

    assert amount_in(system) == pytest.approx(2400)


def test_an_error_keeps_the_record_of_earlier_reforms(tmp_path: Path):
    """Adding a variable twice raises an error."""

    class AddsAVariable(Reform):
        def apply(self) -> None:
            self.add_variable(person_variable("added", lambda *_arguments: 1.0))

    system = recalculating_class(tmp_path)()
    system.apply_reform_set(AddsAVariable)
    with pytest.raises(ValueError, match=zero_index_error(2020)):
        system.apply_reform_set(index_of_zero(2020))

    give_a_simulation_both(system, AddsAVariable)


class ChangesTheIndexAndAddsAnInterpolatedParameter(Reform):
    def apply(self) -> None:
        parameters = parameters_of(self)
        parameters.price_index.update(start="2021-01-01", value=240)
        added_file = {
            "values": {"2020-01-01": 10, "2022-01-01": 30},
            "metadata": {"interpolation": {"interval": "year"}},
        }
        parameters.add_child("added", Parameter("added", added_file))


def test_the_next_reform_works_out_what_an_error_stopped(tmp_path: Path):
    """The step puts another tree in place, and raises an error the first time."""
    errors_to_raise = ["The first run fails."]

    def put_a_copy_in_place(system: Any, paths: list[str] | None) -> None:
        if paths is not None:
            system.parameters = system.parameters.clone()
        if paths is not None and errors_to_raise:
            raise RuntimeError(errors_to_raise.pop())

    step = ParameterStep(
        "put_a_copy_in_place",
        put_a_copy_in_place,
        after="backdate",
        runs_again_after_changes=True,
    )
    system = recalculating_class(tmp_path, parameter_steps=(step,))()
    with pytest.raises(RuntimeError, match="first run"):
        system.apply_reform_set(ChangesTheIndexAndAddsAnInterpolatedParameter)
    assert amount_in(system) == pytest.approx(1200)
    assert parameters_of(system).added(MIDDLE_OF_2021) == 10

    system.apply_reform_set(WHAT_NOTHING_FOLLOWS)

    assert amount_in(system) == pytest.approx(2400)
    assert parameters_of(system).added(MIDDLE_OF_2021) == 20


def test_the_parameters_at_a_date_follow_a_step_that_reads_them(tmp_path: Path):
    """Reading them keeps them, until core says that the tree has changed."""
    amounts_read = []

    def read_then_double(system: Any, _paths: list[str] | None) -> None:
        amounts_read.append(system.parameters(MIDDLE_OF_2021).amount)
        for dated_value in system.parameters.amount.values_list:
            dated_value.value *= 2
        if system.parameters.price_index(MIDDLE_OF_2021) > 300:
            message = "The index is too high."
            raise RuntimeError(message)

    step = ParameterStep(
        "read_then_double",
        read_then_double,
        after="backdate",
        runs_again_after_changes=True,
    )
    system = recalculating_class(tmp_path, parameter_steps=(step,))()

    system.apply_reform_set(THE_INDEX)
    assert system.parameters(MIDDLE_OF_2021).amount == pytest.approx(4800)
    with pytest.raises(RuntimeError, match="too high"):
        system.apply_reform_set(THE_INDEX_AGAIN)

    assert system.parameters(MIDDLE_OF_2021).amount == pytest.approx(4800)
    assert amounts_read == pytest.approx([1200, 2400, 3600])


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


class DoublesAmounts:
    """A country's own method, which its step calls."""

    def double(self, paths: list[str] | None) -> None:
        parameters: Any = vars(self)["parameters"]
        if paths is None or "amount" in paths:
            parameters.amount.values_list = [
                ParameterAtInstant(
                    "amount", dated_value.instant_str, {"value": dated_value.value * 2}
                )
                for dated_value in parameters.amount.values_list
            ]


def double_with_a_method(system: Any, paths: list[str] | None) -> None:
    system.double(paths)


def double_with_a_modifier(system: Any, paths: list[str] | None) -> None:
    def double(parameters: Any) -> Any:
        system_of_the_tree: Any = DoublesAmounts()
        system_of_the_tree.parameters = parameters
        system_of_the_tree.double(paths)
        return parameters

    system.modify_parameters(double)


@pytest.mark.parametrize("double", [double_with_a_method, double_with_a_modifier])
def test_a_step_writes_to_the_reforms_own_parameters(
    tmp_path: Path, double: Callable[[Any, Any], None]
):
    """It is given a system of the country's class, with the reform's parameters."""
    step = ParameterStep(
        "double", double, after="backdate", runs_again_after_changes=True
    )
    country_class = recalculating_class(tmp_path, parameter_steps=(step,))
    system_class: Any = type("DoublingSystem", (DoublesAmounts, country_class), {})
    system = system_class()

    first_reform_system = make_a_reform_system(system, THE_INDEX)
    second_reform_system = make_a_reform_system(first_reform_system, THE_INDEX_AGAIN)

    assert amount_in(system_class(reform=THE_INDEX)) == pytest.approx(4800)
    assert amount_in(first_reform_system) == pytest.approx(4800)
    assert parameters_of(first_reform_system).price_index(MIDDLE_OF_2021) == 240
    assert amount_in(second_reform_system) == pytest.approx(7200)
    assert amount_in(system) == pytest.approx(2400)


# ----- Steps that run again ----- #


def double(path: str) -> Callable[[Any, list[str] | None], None]:
    """Return a step's function that doubles one parameter's values."""

    def double_values(system: Any, paths: list[str] | None) -> None:
        if paths is None or path in paths:
            for dated_value in system.parameters.get_child(path).values_list:
                dated_value.value *= 2

    return double_values


def put_a_copy_in_place_and_double(system: Any, paths: list[str] | None) -> None:
    system.parameters = system.parameters.clone()
    double("amount")(system, paths)


def put_a_new_top_node_in_place(system: Any, _paths: list[str] | None) -> None:
    system.parameters = with_a_new_top_node(system.parameters)


def put_the_amount_in_place_twice(system: Any) -> None:
    system.parameters.children["amount_again"] = system.parameters.amount


def calculate_the_flat_amount(system: Any, paths: list[str] | None) -> None:
    """Write ten times the index, in the place of a parameter that doesn't grow."""
    if paths is None or "price_index" in paths:
        system.parameters.flat.values_list = [
            ParameterAtInstant(
                "flat", dated_value.instant_str, {"value": dated_value.value * 10}
            )
            for dated_value in system.parameters.price_index.values_list
        ]


def apply_a_reform(system: Any, _paths: list[str] | None) -> None:
    system.apply_reform_set({"flat": {"2021-01-01": 7}})


def read_an_added_variable(system: Any, paths: list[str] | None) -> None:
    if paths is not None:
        assert "added" in system.variables
        double("amount")(system, None)


class AddsAVariableAndChangesTheIndex(Reform):
    def apply(self) -> None:
        self.add_variable(person_variable("added", lambda *_arguments: 1.0))
        parameters_of(self).price_index.update(start="2021-01-01", value=240)


@dataclasses.dataclass(frozen=True)
class RepeatedStep:
    """A step that runs again after changes, reforms, and what they leave in 2021."""

    function: Callable[[Any, list[str] | None], None]
    given_later: tuple[Any, ...]
    values: dict[str, float]
    given_at_the_build: tuple[Any, ...] = ()
    runs_once_before: Callable[[Any], None] | None = None

    def steps(self) -> tuple[ParameterStep, ...]:
        """Return the step, after one that runs once if there is one."""
        repeated = ParameterStep(
            "repeated", self.function, after="backdate", runs_again_after_changes=True
        )
        if self.runs_once_before is None:
            return (repeated,)
        once = ParameterStep("once", self.runs_once_before, after="backdate")
        return (once, dataclasses.replace(repeated, after="once"))


THE_AMOUNT_THAT_THE_STEP_WROTE = {"amount": {"2021-01-01.2021-12-31": 2400}}
REPEATED_STEPS = {
    "a value that the step wrote": RepeatedStep(
        double("amount"), (THE_AMOUNT_THAT_THE_STEP_WROTE,), {"amount": 2400}
    ),
    "a value that the step wrote, then another parameter": RepeatedStep(
        double("amount"),
        (THE_AMOUNT_THAT_THE_STEP_WROTE, WHAT_NOTHING_FOLLOWS),
        {"amount": 2400},
    ),
    "a value that the step wrote, then its index": RepeatedStep(
        double("amount"),
        (THE_AMOUNT_THAT_THE_STEP_WROTE, THE_INDEX),
        {"amount": 4800},
    ),
    "the value from before the step": RepeatedStep(
        double("flat"), ({"flat": {"2020-01-01": 10}},), {"flat": 20}
    ),
    "a copy in place": RepeatedStep(
        put_a_copy_in_place_and_double, (THE_INDEX,), {"amount": 4800}
    ),
    "a new top node in place": RepeatedStep(
        put_a_new_top_node_in_place,
        (INDEXED_AS_IN_CURRENT_LAW,),
        {"amount": 600},
        given_at_the_build=(THE_INDEX,),
    ),
    "a parameter at two paths": RepeatedStep(
        double("flat"),
        (THE_INDEX,),
        {"amount": 2400, "amount_again": 2400},
        runs_once_before=put_the_amount_in_place_twice,
    ),
    "a value from another parameter": RepeatedStep(
        calculate_the_flat_amount, (THE_INDEX,), {"flat": 2400}
    ),
    "a reform": RepeatedStep(apply_a_reform, (THE_INDEX,), {"amount": 2400, "flat": 7}),
    "a variable that the reform adds": RepeatedStep(
        read_an_added_variable, (AddsAVariableAndChangesTheIndex,), {"amount": 4800}
    ),
}


@pytest.mark.parametrize("step", REPEATED_STEPS.values(), ids=REPEATED_STEPS)
@pytest.mark.parametrize("give", WAYS)
def test_a_step_that_runs_again_gives_the_same_parameters(
    tmp_path: Path, give: Callable[[Any, Any], Any], step: RepeatedStep
):
    system_class = recalculating_class(tmp_path, parameter_steps=step.steps())
    built = system_class(reform=(*step.given_at_the_build, *step.given_later))

    system = system_class(reform=step.given_at_the_build or None)
    for reform in step.given_later:
        system = give(system, reform)

    parameters = parameters_of(system)
    for path, value in step.values.items():
        assert parameters.get_child(path)(MIDDLE_OF_2021) == pytest.approx(value)
    assert dated_values(system) == dated_values(built)


@pytest.mark.parametrize(
    ("function", "path", "laws_value"),
    [(double("amount"), "amount", 2400), (calculate_the_flat_amount, "flat", 1200)],
)
@pytest.mark.parametrize("give", WAYS)
def test_the_laws_value_of_what_a_step_wrote_stays_without_the_reform(
    tmp_path: Path,
    give: Callable[[Any, Any], Any],
    function: Callable[[Any, list[str] | None], None],
    path: str,
    laws_value: float,
):
    steps = RepeatedStep(function, (), {}).steps()
    system = recalculating_class(tmp_path, parameter_steps=steps)()

    parameters = parameters_of(give(system, THE_INDEX))

    assert parameters.get_child(path)(MIDDLE_OF_2021) == pytest.approx(2 * laws_value)
    assert parameters.baseline.get_child(path)(MIDDLE_OF_2021) == laws_value


@pytest.mark.parametrize("give", WAYS)
def test_a_step_refuses_the_same_value_each_time(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """The parameter keeps the reform's value, which the step hasn't doubled."""

    def double_low_amounts(system: Any, paths: list[str] | None) -> None:
        if paths and system.parameters.amount(MIDDLE_OF_2021) > 2400:
            message = "The amount is too high."
            raise ValueError(message)
        double("amount")(system, paths)

    steps = RepeatedStep(double_low_amounts, (), {}).steps()
    system = recalculating_class(tmp_path, parameter_steps=steps)()

    for _ in range(2):
        with pytest.raises(ValueError, match="too high"):
            give(system, {"amount": {"2021-01-01.2021-12-31": 2401}})


# ----- Current law in a run that changes an index ----- #


def simulation_with_current_law(folder: Path) -> Any:
    """Return a run of a country with a marked index, which compares with its law."""

    class RecalculatingSimulation(Simulation):
        default_tax_benefit_system = recalculating_class(folder)
        default_tax_benefit_system_instance = default_tax_benefit_system()

    reform: Any = WHAT_NOTHING_FOLLOWS
    simulation = RecalculatingSimulation(situation=ONE_PERSON, reform=reform)
    assert simulation.current_law_system is not simulation.tax_benefit_system
    return simulation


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
