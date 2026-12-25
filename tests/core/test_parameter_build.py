"""The sequence that builds a system's parameter values, and reforms in it.

Core loads a country's parameters, matches their structure to the variables,
propagates metadata, interpolates, grows and backdates them, then adds the
abolition switches, in one named sequence
(``policyengine_core/taxbenefitsystems/parameter_build.py``). A reform's
changes are applied to the built tree, once, and only what they change is
grown again.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from policyengine_core import CoreDeprecationWarning
from policyengine_core.country_template import entities
from policyengine_core.country_template.variables.taxes import income_tax
from policyengine_core.parameters import (
    Parameter,
    ParameterAtInstant,
    ParameterChange,
    ParameterNode,
    ValueSource,
)
from policyengine_core.periods import instant
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation
from policyengine_core.taxbenefitsystems import ParameterStep, TaxBenefitSystem
from policyengine_core.taxbenefitsystems.parameter_build import (
    PARAMETER_BUILD_STEPS,
    apply_parameter_changes,
)

if TYPE_CHECKING:
    from pathlib import Path

# The index doubles every year, so a grown value shows which year it is for.
INDEX_FILE = """
description: An index that doubles every year.
values:
  2020-01-01: 1
  2021-01-01: 2
  2022-01-01: 4
  2023-01-01: 8
  2024-01-01: 16
"""
AMOUNT_FILE = """
description: An amount that grows with the index.
metadata:
  uprating: price_index
values:
  2020-01-01: 100
"""
FLAT_FILE = """
description: An amount that doesn't grow.
values:
  2020-01-01: 10
"""

ONE_PERSON = {
    "persons": {"person": {}},
    "households": {"household": {"parents": ["person"]}},
}


@pytest.fixture
def system_class(tmp_path: Path) -> type[TaxBenefitSystem]:
    """Return a system class that loads an index and two amounts."""
    folder = tmp_path / "parameters"
    folder.mkdir()
    (folder / "price_index.yaml").write_text(INDEX_FILE)
    (folder / "amount.yaml").write_text(AMOUNT_FILE)
    (folder / "flat.yaml").write_text(FLAT_FILE)

    class SmallSystem(TaxBenefitSystem):
        parameters_dir = str(folder)

        def __init__(self, reform: Any = None) -> None:
            super().__init__(entities.entities, reform=reform)

    return SmallSystem


def parameters_of(system: TaxBenefitSystem) -> Any:
    """Return a system's parameter tree, typed so that its children can be read."""
    assert system.parameters is not None
    return system.parameters


def yearly_values(system: TaxBenefitSystem, name: str) -> dict[int, float]:
    """Return the parameter's value on 1 January of each year of the index."""
    parameter = parameters_of(system).get_child(name)
    return {year: parameter(f"{year}-01-01") for year in range(2020, 2026)}


def test_future_reform_value_leaves_earlier_years_growing(system_class):
    """A reform value dated 2024 leaves 2021 to 2023 at current law's values."""
    reformed = system_class(reform={"amount": {"2024-01-01": 5}})

    assert yearly_values(system_class(), "amount") == {
        2020: 100,
        2021: 200,
        2022: 400,
        2023: 800,
        2024: 1600,
        2025: 1600,
    }
    assert yearly_values(reformed, "amount") == {
        2020: 100,
        2021: 200,
        2022: 400,
        2023: 800,
        2024: 5,
        2025: 5,
    }


class DoublesTheFlatAmount(Reform):
    """Sets the flat amount to twice what it is when the reform applies."""

    def apply(self) -> None:
        flat = parameters_of(self).flat
        flat.update(start="2020-01-01", value=2 * flat("2020-01-01"))


def test_reform_that_doubles_a_value_applies_once(system_class):
    """Building a simulation applies its reform once, not again to its system."""

    class SmallSimulation(Simulation):
        default_tax_benefit_system = system_class

    reform: Any = DoublesTheFlatAmount
    simulation = SmallSimulation(situation=ONE_PERSON, reform=reform)

    assert parameters_of(simulation.tax_benefit_system).flat("2020-01-01") == 20


def test_system_given_without_the_reform_gets_it_once(system_class):
    """A system the reform hasn't reached yet applies it in the simulation."""
    reform: Any = DoublesTheFlatAmount
    simulation = Simulation(
        tax_benefit_system=system_class(), situation=ONE_PERSON, reform=reform
    )

    assert parameters_of(simulation.tax_benefit_system).flat("2020-01-01") == 20


def test_tuple_of_applied_reforms_does_not_apply_again(system_class):
    """A tuple counts as applied when the system applied each of its members."""
    reform: Any = (DoublesTheFlatAmount, {"flat": {"2024-01-01": 7}})
    system = system_class(reform=reform)
    same_members: Any = (*reform,)
    simulation = Simulation(
        tax_benefit_system=system, situation=ONE_PERSON, reform=same_members
    )

    flat = parameters_of(simulation.tax_benefit_system).flat
    assert (flat("2020-01-01"), flat("2024-01-01")) == (20, 7)
    assert len(flat.reform_values) == 2


# ----- A country's own steps ----- #


def test_country_steps_run_at_their_named_place(system_class):
    """Each step runs after the one it names, and a skipped step doesn't run."""
    order: list[str] = []

    def record(name: str) -> Any:
        def function(system: TaxBenefitSystem) -> None:
            amount = parameters_of(system).children.get("amount")
            grown = amount is not None and len(amount.values_list) > 1
            order.append(f"{name}: {'grown' if grown else 'not grown'}")

        return function

    class WithSteps(system_class):
        parameter_steps = (
            ParameterStep("after_growth", record("after_growth"), after="grow"),
            ParameterStep("first", record("first"), after="load"),
            ParameterStep("second", record("second"), after="load"),
            ParameterStep("inside_first", record("inside_first"), after="first"),
        )

    WithSteps()

    assert order == [
        "first: not grown",
        "inside_first: not grown",
        "second: not grown",
        "after_growth: grown",
    ]

    class WithoutGrowth(WithSteps):
        skipped_parameter_steps = ("grow",)

    order.clear()
    system = WithoutGrowth()

    assert order[-1] == "after_growth: not grown"
    assert yearly_values(system, "amount")[2024] == 100


def do_nothing(system: TaxBenefitSystem, paths: Any = None) -> None:
    """Stand in for a country's step."""


@pytest.mark.parametrize(
    ("steps", "skipped", "message"),
    [
        ([ParameterStep("own", do_nothing, after="missing")], (), "follows 'missing'"),
        (
            [
                ParameterStep("own", do_nothing, after="later"),
                ParameterStep("later", do_nothing, after="grow"),
            ],
            (),
            "follows 'later'",
        ),
        ([ParameterStep("grow", do_nothing, after="load")], (), "are named 'grow'"),
        ([], ("growth",), "'growth' in skipped_parameter_steps"),
        (
            [
                ParameterStep(
                    "own", do_nothing, after="load", runs_again_after_changes=True
                )
            ],
            (),
            "has to follow 'grow'",
        ),
    ],
)
def test_steps_that_have_no_place_are_refused(system_class, steps, skipped, message):
    class WithSteps(system_class):
        parameter_steps = tuple(steps)
        skipped_parameter_steps = skipped

    with pytest.raises(ValueError, match=message):
        WithSteps()


def test_core_steps_are_named_in_the_order_they_run():
    assert [step.name for step in PARAMETER_BUILD_STEPS] == [
        "load",
        "match_variable_structure",
        "propagate_metadata",
        "interpolate",
        "grow",
        "propagate_metadata_again",
        "backdate",
        "add_abolition_switches",
    ]


def test_a_write_during_a_build_restores_the_earlier_value(system_class):
    """While the law's tree is built, a range's end gives back the value before it."""

    def write_a_range(system: TaxBenefitSystem) -> None:
        parameters_of(system).flat.update(
            start=instant("2021-01-01"), stop=instant("2021-12-31"), value=30
        )

    class WithSteps(system_class):
        parameter_steps = (ParameterStep("range", write_a_range, after="grow"),)

    system = WithSteps()
    flat = parameters_of(system).flat

    assert [(entry.instant_str, entry.value) for entry in flat.values_list] == [
        ("2022-01-01", 10),
        ("2021-01-01", 30),
        ("2020-01-01", 10),
    ]
    assert flat.stated_values == flat.values_list
    assert flat.reform_values == ()


# ----- Steps that run again after changes ----- #


class RoundsDownToTens:
    """A country step that writes values worked out from what a parameter holds."""

    def __init__(self) -> None:
        self.calls: list[Any] = []

    def __call__(self, system: TaxBenefitSystem, paths: Any) -> None:
        self.calls.append(paths)
        tree = parameters_of(system)
        for path in ["amount", "flat"] if paths is None else paths:
            if path == "price_index":
                continue
            parameter = tree.get_child(path)
            for entry in list(parameter.values_list):
                year = entry.instant_str[:4]
                parameter.update(
                    period=f"year:{year}:1", value=entry.value // 10 * 10 + 1
                )


def system_with_step(system_class: Any, step: Any, *, runs_again: bool) -> Any:
    class WithSteps(system_class):
        parameter_steps = (
            ParameterStep(
                "round_down",
                step,
                after="backdate",
                runs_again_after_changes=runs_again,
            ),
        )

    return WithSteps


def test_step_that_runs_again_after_changes_sees_values_from_before_it(system_class):
    """The step works on the reform's value, not on what it wrote in the build."""
    step = RoundsDownToTens()
    system = system_with_step(system_class, step, runs_again=True)(
        reform={"flat": {"2022-01-01": 47}}
    )
    flat = parameters_of(system).flat

    assert step.calls == [None, ["flat"]]
    assert flat("2020-01-01") == 11
    assert flat("2022-01-01") == 41
    # What the step wrote is calculated; the change and the values it was
    # made from are kept as they are.
    assert {entry.source for entry in flat.values_list} >= {ValueSource.CALCULATED}
    assert flat.reform_values == (ParameterChange("flat", "2022-01-01", value=47),)
    assert [entry.value for entry in flat.values_before_steps] == [47, 10]
    assert [entry.value for entry in flat.stated_values] == [10]


def test_step_that_runs_again_gets_the_paths_that_grew_again(system_class):
    """A change to an index passes the step the index and what grows with it."""
    step = RoundsDownToTens()
    system = system_with_step(system_class, step, runs_again=True)(
        reform={"price_index": {"2021-01-01.2021-12-31": 3}}
    )
    amount = parameters_of(system).amount

    assert step.calls == [None, ["amount", "price_index"]]
    assert amount("2021-01-01") == 301
    assert amount("2022-01-01") == 401
    assert [entry.value for entry in amount.values_before_steps] == [
        1600,
        800,
        400,
        300,
        100,
    ]
    # A parameter the change doesn't reach keeps what the build gave it.
    assert parameters_of(system).flat("2020-01-01") == 11


def test_later_changes_apply_to_the_values_from_before_the_steps(system_class):
    """A second set of changes on one system starts from the kept values too."""
    step = RoundsDownToTens()
    system = system_with_step(system_class, step, runs_again=True)(
        reform={"flat": {"2022-01-01": 47}}
    )
    apply_parameter_changes(system, {"flat": {"2023-01-01": 58}})
    flat = parameters_of(system).flat

    assert [flat(f"{year}-01-01") for year in (2020, 2022, 2023)] == [11, 41, 51]
    assert [entry.value for entry in flat.values_before_steps] == [58, 47, 10]
    assert [change.value for change in flat.reform_values] == [47, 58]


def add_one_with_update(parameter: Any) -> None:
    for entry in list(parameter.values_list):
        parameter.update(
            period=f"year:{entry.instant_str[:4]}:1", value=entry.value + 1
        )


def add_one_in_place(parameter: Any) -> None:
    for entry in parameter.values_list:
        entry.value += 1


def add_one_in_a_new_list(parameter: Any) -> None:
    parameter.values_list = [
        ParameterAtInstant(
            parameter.name, entry.instant_str, {"value": entry.value + 1}
        )
        for entry in parameter.values_list
    ]


@pytest.mark.parametrize(
    "add_one", [add_one_with_update, add_one_in_place, add_one_in_a_new_list]
)
def test_step_that_runs_again_can_write_in_any_way(system_class, add_one):
    """The values from before the step stay what they were, however it writes."""

    def add_one_to_amounts(system: TaxBenefitSystem, paths: Any) -> None:
        for path in ["amount", "flat"] if paths is None else paths:
            if path != "price_index":
                add_one(parameters_of(system).get_child(path))

    with_step = system_with_step(system_class, add_one_to_amounts, runs_again=True)
    law_amount = parameters_of(with_step()).amount
    system = with_step(reform={"price_index": {"2022-01-01.2022-12-31": 10}})
    amount = parameters_of(system).amount

    assert [law_amount(f"{year}-01-01") for year in (2020, 2022)] == [101, 401]
    assert [entry.value for entry in law_amount.values_before_steps] == [
        1600,
        800,
        400,
        200,
        100,
    ]
    assert [amount(f"{year}-01-01") for year in (2020, 2021, 2022)] == [101, 201, 1001]
    # Only the index was changed by the reform.
    assert amount.reform_values == ()
    assert [entry.value for entry in amount.stated_values] == [100]
    assert {entry.source for entry in amount.values_list} == {ValueSource.CALCULATED}

    apply_parameter_changes(
        system,
        {"price_index": {"2022-01-01.2022-12-31": 20, "2023-01-01.2023-12-31": 30}},
    )
    amount = parameters_of(system).amount

    assert [amount(f"{year}-01-01") for year in (2020, 2022, 2023)] == [101, 2001, 3001]


def test_value_set_in_place_reaches_a_step_that_runs_again(system_class):
    """A reform's own edit of what the step wrote is a change like any other."""

    def set_the_value_of_2022(parameters: Any) -> None:
        for entry in parameters.amount.values_list:
            if entry.instant_str == "2022-01-01":
                entry.value = 55

    class EditsInPlace(Reform):
        def apply(self) -> None:
            set_the_value_of_2022(parameters_of(self))

    step = RoundsDownToTens()
    with_step = system_with_step(system_class, step, runs_again=True)
    amount = parameters_of(with_step(reform=EditsInPlace)).amount

    assert [amount(f"{year}-01-01") for year in (2021, 2022, 2023)] == [201, 51, 801]


def test_step_that_does_not_run_again_is_not_called_for_a_reform(system_class):
    calls: list[TaxBenefitSystem] = []
    with_step = system_with_step(system_class, calls.append, runs_again=False)

    system = with_step(reform={"flat": {"2022-01-01": 47}})

    assert calls == [system]
    assert parameters_of(system).flat("2022-01-01") == 47


# ----- What a reform changes ----- #


def test_reform_of_an_index_grows_what_uses_it(system_class):
    """A parameter grows with the index the reform leaves, from its law value."""
    system = system_class(reform={"price_index": {"2022-01-01.2022-12-31": 10}})
    amount = parameters_of(system).amount

    assert yearly_values(system, "amount") == {
        2020: 100,
        2021: 200,
        2022: 1000,
        2023: 800,
        2024: 1600,
        2025: 1600,
    }
    assert [entry.source for entry in amount.values_list] == [
        ValueSource.CALCULATED,
        ValueSource.CALCULATED,
        ValueSource.CALCULATED,
        ValueSource.CALCULATED,
        ValueSource.LAW,
    ]
    assert amount.reform_values == ()


def test_reform_range_on_a_grown_parameter_ends_at_the_laws_growth(system_class):
    """After the range, the parameter goes on with the law's grown values."""
    system = system_class(reform={"amount": {"2021-07-01.2022-06-30": 5}})
    amount = parameters_of(system).amount

    assert [
        amount(date)
        for date in ("2021-01-01", "2021-07-01", "2022-06-30", "2022-07-01")
    ] == [200, 5, 5, 400]
    assert amount("2024-01-01") == 1600
    assert [entry.value for entry in amount.stated_values] == [100]


def test_reform_leaves_the_law_system_as_it_is(system_class):
    """The changes are made to the system's own clone of the built parameters."""
    system = system_class()
    law = parameters_of(system)
    apply_parameter_changes(system, {"flat": {"2020-01-01": 99}})

    assert parameters_of(system) is not law
    assert parameters_of(system).flat("2020-01-01") == 99
    assert law.flat("2020-01-01") == 10


def test_parameter_a_reform_adds_is_grown(system_class):
    """A parameter only the reform defines goes through the same steps."""

    def add_benefit(parameters: ParameterNode) -> ParameterNode:
        benefit = Parameter(
            "benefit",
            {
                "values": {"2021-01-01": 3},
                "metadata": {"uprating": "price_index"},
            },
        )
        parameters.add_child("benefit", benefit)
        return parameters

    class AddsABenefit(Reform):
        def apply(self) -> None:
            self.modify_parameters(add_benefit)

    class Backdated(system_class):
        first_parameter_instant = "2015-01-01"

    benefit = parameters_of(Backdated(reform=AddsABenefit)).benefit

    assert benefit("2024-01-01") == 24
    assert benefit("2015-01-01") == 3


def test_backdating_copies_the_first_law_value_only(system_class):
    """A reform's value isn't copied to the dates before the law's first one."""

    class Backdated(system_class):
        first_parameter_instant = "2015-01-01"

    system = Backdated(reform={"flat": {"2020-01-01": 99}})
    flat = parameters_of(system).flat

    assert flat("2014-12-31") is None
    assert flat("2015-01-01") == 10
    assert flat("2020-01-01") == 99
    assert flat.values_list[-1].source is ValueSource.BACKDATED
    assert parameters_of(system_class()).flat("2019-01-01") is None


def test_variable_a_reform_adds_gets_an_abolition_switch(system_class):
    class AddsIncomeTax(Reform):
        def apply(self) -> None:
            self.add_variable(income_tax)

    def add_government(system: TaxBenefitSystem) -> None:
        parameters_of(system).add_child("gov", ParameterNode("gov", data={}))

    class WithGovernment(system_class):
        parameter_steps = (ParameterStep("gov", add_government, after="load"),)

    law_switches = parameters_of(WithGovernment()).gov.abolitions
    switches = parameters_of(WithGovernment(reform=AddsIncomeTax)).gov.abolitions

    assert "income_tax" not in law_switches.children
    assert switches.income_tax("2024-01-01") is False


# ----- parameters.baseline ----- #


def test_baseline_can_be_assigned(system_class):
    """Code that copies a node sets each child as an attribute, whatever its name."""
    parameters = parameters_of(system_class())
    own_baseline = ParameterNode("baseline", data={"flat": {"2020-01-01": 3}})
    parameters.baseline = own_baseline

    assert parameters.baseline is own_baseline
    assert parameters.clone().baseline.flat("2020-01-01") == 3


def test_a_countrys_own_baseline_child_is_read(system_class, recwarn):
    """A child named ``baseline`` is what ``parameters.baseline`` gives."""

    def add_baseline(system: TaxBenefitSystem) -> None:
        parameters = parameters_of(system)
        parameters.add_child("baseline", parameters.clone())

    class WithBaseline(system_class):
        parameter_steps = (ParameterStep("baseline", add_baseline, after="load"),)

    parameters = parameters_of(WithBaseline(reform={"flat": {"2020-01-01": 99}}))

    assert parameters.baseline is parameters.children["baseline"]
    assert parameters.baseline.flat("2020-01-01") == 10
    assert not recwarn.list


def test_baseline_without_a_child_is_a_copy_of_the_law(system_class):
    """Core makes the copy when it is first read, and says it is deprecated."""
    system = system_class(
        reform={
            "price_index": {"2022-01-01": 10},
            "flat": {"2020-01-01": 99},
        }
    )
    parameters = parameters_of(system)

    assert "baseline" not in parameters.children
    with pytest.warns(CoreDeprecationWarning, match="baseline"):
        baseline = parameters.baseline
    with pytest.warns(CoreDeprecationWarning, match="baseline"):
        assert parameters.baseline is baseline

    assert baseline.flat("2020-01-01") == 10
    assert baseline.amount("2022-01-01") == 400
    assert parameters.flat("2020-01-01") == 99
    # Formulas could read it at a date too.
    at_date = parameters("2022-01-01")
    with pytest.warns(CoreDeprecationWarning, match="baseline") as warnings_given:
        assert at_date.baseline.amount == 400
    assert warnings_given[0].filename == __file__
    # Only the top node of a tree has one.
    parameters.add_child("group", ParameterNode("group", data={}))
    assert not hasattr(parameters.group, "baseline")
    assert not hasattr(parameters("2022-01-01").group, "baseline")
