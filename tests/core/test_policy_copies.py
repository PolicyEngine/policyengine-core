"""What a system with a reform copies of the law, and which build steps it repeats.

The reform applies to a clone of the law's parameter tree. The clone shares the
law's dated values until code reads or changes them, and core leaves out the build
steps whose input the reform didn't change. Neither may show in a result.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from policyengine_core.country_template import COUNTRY_DIR
from policyengine_core.country_template.variables.housing import (
    housing_occupancy_status,
)
from policyengine_core.enums import Enum
from policyengine_core.parameters import (
    Parameter,
    ParameterAtInstant,
    ParameterChange,
    ParameterNode,
    _direct_edits,
)
from policyengine_core.parameters.growth import IndexReading, UpratingRule
from policyengine_core.parameters.operations.uprate_parameters import (
    uprate_parameters,
)
from policyengine_core.reforms import Reform
from policyengine_core.taxbenefitsystems import ParameterStep, TaxBenefitSystem
from policyengine_core.taxbenefitsystems.parameter_build import (
    apply_parameter_changes,
)
from tests.fixtures.small_parameter_system import (
    AMOUNT_FILE,
    FLAT_FILE,
    INTERPOLATED_FILE,
    parameters_of,
    small_system_class,
    yearly_values,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

MORE_FILES = {
    "ramp": INTERPOLATED_FILE,
    "by_status": """
description: An amount for each housing status, which grows with the index.
metadata:
  breakdown: [housing_occupancy_status]
  propagate_metadata_to_children: true
  uprating: price_index
owner:
  2020-01-01: 100
tenant:
  2020-01-01: 200
""",
    "by_number": """
description: An amount for each number of children.
metadata:
  breakdown: ["range(0, 2)"]
0:
  2020-01-01: 1
1:
  2020-01-01: 2
""",
    "by_letter": """
description: An amount for each letter of a list.
metadata:
  breakdown: [[a, b]]
a:
  2020-01-01: 1
b:
  2020-01-01: 2
""",
    "group": """
description: Amounts that get their unit from this node.
metadata:
  propagate_metadata_to_children: true
  unit: currency-USD
member:
  2020-01-01: 1
""",
    "scale": """
description: A scale of two brackets.
brackets:
  - threshold:
      2020-01-01: 0
    rate:
      2020-01-01: 0.1
  - threshold:
      2020-01-01: 1000
    rate:
      2020-01-01: 0.2
""",
    "late_steps": """
description: An amount with two dates.
values:
  2020-01-01: 0
  2024-01-01: 400
""",
    "removed": """
description: An amount whose law ends in 2022, which a function goes on from.
metadata:
  calculated:
    function: policyengine_core.parameters.calculations:grow_at_own_rate
values:
  2020-01-01: 100
  2021-01-01: 110
  2022-01-01: null
""",
}


def add_one(system: TaxBenefitSystem, changed_paths: list[str] | None) -> None:
    """Raise the flat amount by 1, in place, when it changed."""
    if changed_paths is None or "flat" in changed_paths:
        for dated_value in parameters_of(system).flat.values_list:
            dated_value.value += 1


ADD_ONE = ParameterStep(
    "add_one", add_one, after="backdate", runs_again_after_changes=True
)


def law_of(
    folder: Path, *steps: ParameterStep, skipped_steps: tuple[str, ...] = ()
) -> TaxBenefitSystem:
    """Return a built system without a reform."""
    small_system: Any = small_system_class(folder, MORE_FILES)

    class LawSystem(small_system):
        variables_dir = str(COUNTRY_DIR / "variables")
        parameter_steps = steps
        skipped_parameter_steps = skipped_steps

    return LawSystem()


def shares_the_law(law: TaxBenefitSystem) -> TaxBenefitSystem:
    """Return a system of its own that still has the law's parameter tree."""
    system = law.clone()
    system.parameters = law.parameters
    return system


def reform_that(change: Callable[[Any], None]) -> Any:
    """Return a reform that calls ``change`` with the system."""

    class Changes(Reform):
        def apply(self) -> None:
            change(self)

    return Changes


class OtherName(Parameter):
    """A second name for a parameter beside it, whose dated values it shows.

    policyengine-uk has such parameters for its old National Insurance paths.
    """

    def __init__(self, name: str, shown: str) -> None:
        self.name = name
        self.shown = shown
        self.parent = None
        self.metadata = {}

    @property
    def shown_parameter(self) -> Any:
        node: Any = self.parent
        return node.children[self.shown]

    @property
    def values_list(self) -> list[ParameterAtInstant]:
        return self.shown_parameter.values_list

    @values_list.setter
    def values_list(self, values: list[ParameterAtInstant]) -> None:
        self.shown_parameter.values_list = values

    def clone(self) -> OtherName:
        copied = OtherName(self.name, self.shown)
        copied.metadata = dict(self.metadata)
        return copied


def add_another_name(system: TaxBenefitSystem) -> None:
    parameters_of(system).add_child("old_flat", OtherName("old_flat", "flat"))


CHANGES_FLAT = {"flat": {"2022-01-01.2022-12-31": 5}}
CHANGES_THE_AMOUNT = {"amount": {"2022-01-01.2022-12-31": 5}}
CHANGES_THE_INDEX = {"price_index": {"2022-01-01.2022-12-31": 3}}
INDEXES_FLAT = Reform.from_changes(
    [
        ParameterChange(
            "flat",
            "2022-01-01",
            value=5,
            indexing=UpratingRule(IndexReading("price_index"), None),
        )
    ]
)


@pytest.fixture
def copied(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Return a list that gets the parameter's name for each dated value copied."""
    names: list[str] = []
    clone = ParameterAtInstant.clone

    def counted_clone(dated_value: ParameterAtInstant) -> ParameterAtInstant:
        names.append(dated_value.name.removesuffix(f"[{dated_value.instant_str}]"))
        return clone(dated_value)

    monkeypatch.setattr(ParameterAtInstant, "clone", counted_clone)
    return names


@pytest.fixture
def compared(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Return a list that gets the name of each parameter compared with the law's."""
    names: list[str] = []
    record_edits = _direct_edits.record_edits

    def noted(parameter: Parameter, law_parameter: Parameter, **options: Any) -> None:
        names.append(parameter.name)
        record_edits(parameter, law_parameter, **options)

    monkeypatch.setattr(_direct_edits, "record_edits", noted)
    return names


@pytest.mark.parametrize("steps", [(), (ADD_ONE,)], ids=["no step", "repeated step"])
@pytest.mark.parametrize(
    ("reform", "changed"),
    [(CHANGES_FLAT, "flat"), (CHANGES_THE_INDEX, "price_index")],
    ids=["an amount", "an index"],
)
def test_a_policy_copies_only_the_dated_values_it_touches(
    tmp_path, copied, steps, reform, changed
):
    system = shares_the_law(law_of(tmp_path, *steps))
    copied.clear()

    apply_parameter_changes(system, reform)

    assert set(copied) == {changed}

    copied.clear()
    parameters = parameters_of(system)
    assert parameters("2023-01-01").ramp == 30
    assert parameters.by_status.owner("2021-01-01") == 200
    assert copied == []

    # Code outside core can change what it reads, so it gets copies, once.
    dated_values = parameters.ramp.values_list
    assert copied == ["ramp"] * len(dated_values)
    assert parameters.ramp.values_list is dated_values


CALCULATED_BELOW_A_NODE = """
description: Amounts that grow, apart from one that a function calculates.
metadata:
  propagate_metadata_to_children: true
  uprating: price_index
grown:
  2020-01-01: 1
calculated:
  metadata:
    calculated:
      function: policyengine_core.parameters.calculations:grow_at_own_rate
  values:
    2020-01-01: 100
    2021-01-01: 110
"""
ASKS_FOR_INTERPOLATION = """
description: An amount whose interpolation only a step of the country's could read.
metadata:
  interpolation: linear
values:
  2020-01-01: 0
"""
PASSES_A_LIST_AND_NAN_ON = """
description: Amounts that get a list and a value that never equals itself.
metadata:
  propagate_metadata_to_children: true
  reference: [{title: A law, href: https://example.com}]
  weight: .nan
member:
  2020-01-01: 1
"""
LACKS_A_CHILD = """
description: Amounts for two numbers, of which the file has one.
metadata:
  breakdown: ["range(0, 2)"]
0:
  2020-01-01: 1
"""


@pytest.mark.parametrize(
    ("file", "skipped_steps"),
    [
        (FLAT_FILE, ()),
        (CALCULATED_BELOW_A_NODE, ()),
        (LACKS_A_CHILD, ("match_variable_structure",)),
        (MORE_FILES["group"], ("propagate_metadata", "propagate_metadata_again")),
        (ASKS_FOR_INTERPOLATION, ("interpolate",)),
        (PASSES_A_LIST_AND_NAN_ON, ()),
    ],
    ids=[
        "all steps",
        "calculated below a node",
        "no children",
        "no metadata",
        "no interpolation",
        "list and nan passed on",
    ],
)
def test_a_policy_compares_only_the_parameters_it_touches(
    tmp_path, compared, file, skipped_steps
):
    (tmp_path / "one_more.yaml").write_text(file)
    law = law_of(tmp_path, skipped_steps=skipped_steps)
    for member in parameters_of(law).get_descendants():
        # A country's code can copy the law's members one by one.
        member.metadata = copy.deepcopy(member.metadata)

    apply_parameter_changes(shares_the_law(law), CHANGES_FLAT)

    assert compared == ["flat"]


class StatusesWithOneMore(Enum):
    """The housing statuses, and one that the law doesn't have."""

    owner = "Owner"
    tenant = "Tenant"
    free_lodger = "Free lodger"
    homeless = "Homeless"
    lodger = "Lodger"


class StatusWithOneMore(housing_occupancy_status):
    """The variable that a reform puts in place of the law's."""

    possible_values = StatusesWithOneMore
    default_value = StatusesWithOneMore.tenant


StatusWithOneMore.__name__ = "housing_occupancy_status"


def widen_the_range(system: Any) -> None:
    system.parameters.by_number.metadata["breakdown"] = ["range(0, 3)"]


def add_a_letter_in_place(system: Any) -> None:
    system.parameters.by_letter.metadata["breakdown"][0].append("c")


def set_the_possible_values(system: Any) -> None:
    system.variables["housing_occupancy_status"].possible_values = StatusesWithOneMore


def replace_the_variable(system: Any) -> None:
    system.replace_variable(StatusWithOneMore)


def let_the_flat_amount_grow(system: Any) -> None:
    system.parameters.flat.metadata["uprating"] = "price_index"


def interpolate_by_month(system: Any) -> None:
    ramp = system.parameters.ramp
    ramp.metadata["interpolation"]["interval"] = "month"
    ramp.interpolated = False


def names_below(path: str) -> Callable[[TaxBenefitSystem], object]:
    return lambda system: list(parameters_of(system).get_child(path).children)


def add_a_ramp_to_the_law(law: TaxBenefitSystem) -> None:
    ramp = {
        "metadata": {"interpolation": {"interval": "year"}},
        "values": {"2020-01-01": 0, "2024-01-01": 400},
    }
    parameters_of(law).add_child("late_ramp", Parameter("late_ramp", ramp))


def let_the_built_law_interpolate(law: TaxBenefitSystem) -> None:
    """Ask for the interpolation of a parameter that the build has finished."""
    late_steps = parameters_of(law).late_steps
    late_steps.metadata["interpolation"] = {"interval": "year"}


def add_a_breakdown_to_the_law(law: TaxBenefitSystem) -> None:
    """Merge parameters into the built law, as loading an extension does."""
    amounts = {
        "metadata": {
            "breakdown": ["range(0, 2)"],
            "propagate_metadata_to_children": True,
            "unit": "currency-USD",
        },
        "0": {"2020-01-01": 1},
    }
    extension = ParameterNode("", data={"extension": {"late_amounts": amounts}})
    parameters_of(law).merge(extension)


def add_a_member_to_a_node_that_passes_a_unit_on(law: TaxBenefitSystem) -> None:
    late = Parameter("group.late", {"values": {"2020-01-01": 1}})
    parameters_of(law).group.add_child("late", late)


def take_away_a_unit_that_a_node_passed_on(law: TaxBenefitSystem) -> None:
    del parameters_of(law).group.member.metadata["unit"]


def let_a_built_node_pass_on_a_unit(law: TaxBenefitSystem) -> None:
    parameters_of(law).by_status.metadata["unit"] = "currency-USD"


def remove_a_child_of_a_breakdown(law: TaxBenefitSystem) -> None:
    del parameters_of(law).by_letter.children["b"]


def change_nothing(law: TaxBenefitSystem) -> None:
    """Leave the law as it was built."""


def let_the_letters_grow(system: TaxBenefitSystem) -> None:
    parameters_of(system).by_letter.metadata.update(
        propagate_metadata_to_children=True, uprating="price_index"
    )


def replace_a_parameter(system: Any) -> None:
    ramp = {
        "metadata": {"interpolation": {"interval": "year"}},
        "values": {"2020-01-01": 0, "2024-01-01": 800},
    }
    system.parameters._replace_child("ramp", Parameter("ramp", ramp))


def assign_another_tree(system: Any) -> None:
    tree = system.parameters.clone()
    tree.flat.metadata["uprating"] = "price_index"
    system.parameters = tree


def set_a_stated_value_to_interpolate(system: Any) -> None:
    system.parameters.ramp.stated_values[0].value = 800


@pytest.mark.parametrize(
    ("change_the_law", "reform", "result", "expected"),
    [
        pytest.param(
            change_nothing,
            reform_that(widen_the_range),
            names_below("by_number"),
            ["0", "1", "2"],
            id="breakdown metadata",
        ),
        pytest.param(
            change_nothing,
            reform_that(add_a_letter_in_place),
            names_below("by_letter"),
            ["a", "b", "c"],
            id="nested breakdown list in place",
        ),
        pytest.param(
            change_nothing,
            reform_that(set_the_possible_values),
            lambda system: "lodger" in parameters_of(system).by_status.children,
            True,
            id="possible values in place",
        ),
        pytest.param(
            change_nothing,
            reform_that(replace_the_variable),
            lambda system: parameters_of(system).by_status.lodger.metadata["uprating"],
            "price_index",
            id="another variable",
        ),
        pytest.param(
            change_nothing,
            reform_that(let_the_flat_amount_grow),
            lambda system: list(yearly_values(system, "flat").values()),
            [10, 20, 40, 80, 160, 160],
            id="only metadata",
        ),
        pytest.param(
            change_nothing,
            reform_that(interpolate_by_month),
            lambda system: 20 < parameters_of(system).ramp("2022-07-01") < 30,
            True,
            id="parameter to interpolate again, metadata in place",
        ),
        pytest.param(
            add_a_ramp_to_the_law,
            CHANGES_FLAT,
            lambda system: list(yearly_values(system, "late_ramp").values()),
            [0, 100, 200, 300, 400, 400],
            id="parameter with interpolation added to the built law",
        ),
        pytest.param(
            let_the_built_law_interpolate,
            CHANGES_FLAT,
            lambda system: list(yearly_values(system, "late_steps").values()),
            [0, 100, 200, 300, 400, 400],
            id="interpolation metadata added to the built law",
        ),
        pytest.param(
            add_a_breakdown_to_the_law,
            CHANGES_FLAT,
            lambda system: {
                name: child.metadata.get("unit")
                for name, child in (
                    parameters_of(system).extension.late_amounts.children.items()
                )
            },
            {"0": "currency-USD", "1": "currency-USD"},
            id="node with a breakdown added to the built law",
        ),
        pytest.param(
            add_a_letter_in_place,
            CHANGES_FLAT,
            names_below("by_letter"),
            ["a", "b", "c"],
            id="nested breakdown list of the built law in place",
        ),
        pytest.param(
            remove_a_child_of_a_breakdown,
            CHANGES_FLAT,
            names_below("by_letter"),
            ["a", "b"],
            id="child removed from the built law",
        ),
        pytest.param(
            let_a_built_node_pass_on_a_unit,
            CHANGES_FLAT,
            lambda system: parameters_of(system).by_status.owner.metadata.get("unit"),
            "currency-USD",
            id="metadata of a node of the built law",
        ),
        pytest.param(
            add_a_member_to_a_node_that_passes_a_unit_on,
            CHANGES_FLAT,
            lambda system: parameters_of(system).group.late.metadata.get("unit"),
            "currency-USD",
            id="parameter added below a node of the built law",
        ),
        pytest.param(
            take_away_a_unit_that_a_node_passed_on,
            CHANGES_FLAT,
            lambda system: parameters_of(system).group.member.metadata.get("unit"),
            "currency-USD",
            id="metadata of a parameter of the built law",
        ),
        pytest.param(
            set_the_possible_values,
            CHANGES_FLAT,
            lambda system: "lodger" in parameters_of(system).by_status.children,
            True,
            id="variable of the built law",
        ),
        pytest.param(
            change_nothing,
            reform_that(replace_a_parameter),
            lambda system: list(yearly_values(system, "ramp").values()),
            [0, 200, 400, 600, 800, 800],
            id="another parameter in place of the law's",
        ),
        pytest.param(
            change_nothing,
            reform_that(assign_another_tree),
            lambda system: list(yearly_values(system, "flat").values()),
            [10, 20, 40, 80, 160, 160],
            id="another tree",
        ),
        pytest.param(
            change_nothing,
            reform_that(set_a_stated_value_to_interpolate),
            lambda system: list(yearly_values(system, "ramp").values()),
            [0, 200, 400, 600, 800, 800],
            id="a value to interpolate from, in place",
        ),
    ],
)
def test_a_policy_that_changes_what_a_step_reads_runs_the_step(
    tmp_path, change_the_law, reform, result, expected
):
    law = law_of(tmp_path)
    change_the_law(law)
    system = shares_the_law(law)

    apply_parameter_changes(system, reform)

    assert result(system) == expected


@pytest.mark.parametrize(
    ("late_change", "result", "expected"),
    [
        pytest.param(
            let_the_letters_grow,
            lambda system: list(yearly_values(system, "by_letter.a").values()),
            [1, 2, 4, 8, 16, 16],
            id="metadata that a node passes on",
        ),
        pytest.param(
            add_a_breakdown_to_the_law,
            names_below("extension.late_amounts"),
            ["0", "1"],
            id="node with a breakdown",
        ),
    ],
)
def test_a_policy_runs_a_step_for_what_a_later_step_of_the_build_changed(
    tmp_path, late_change, result, expected
):
    late_step = ParameterStep("late", late_change, after="backdate")
    system = shares_the_law(law_of(tmp_path, late_step))

    apply_parameter_changes(system, CHANGES_FLAT)

    assert result(system) == expected


def set_a_dated_value(system: Any) -> None:
    system.parameters.flat.values_list[0].value = 99


def set_a_stated_value(system: Any) -> None:
    system.parameters.flat.stated_values[0].value = 99


def set_a_removed_value(system: Any) -> None:
    system.parameters.removed.stated_values[0].value = 99


def set_a_value_from_before_the_steps(system: Any) -> None:
    system.parameters.flat.values_before_steps[0].value = 99


def replace_the_list(system: Any) -> None:
    amount = system.parameters.amount
    amount.values_list = amount.values_list[1:]
    amount.values_list[0].value = 99


def replace_the_list_unread(system: Any) -> None:
    """Assign a list without reading the law's, then change what the record kept."""
    flat = system.parameters.flat
    flat.values_list = [ParameterAtInstant("flat", "2020-01-01", {"value": 99})]
    for dated_value in flat.stated_values:
        dated_value.value = 98


def remove_a_bracket(system: Any) -> None:
    scale = system.parameters.scale
    scale.brackets = scale.brackets[1:]


def change_a_metadata_key(system: Any) -> None:
    system.parameters.flat.metadata["unit"] = "currency-USD"
    system.parameters.flat.values_list[0].metadata["unit"] = "currency-USD"


def everything_in(system: TaxBenefitSystem) -> dict[str, object]:
    """Return what each member of the system's tree holds, by name."""
    tree = parameters_of(system)
    return {
        member.name: (
            dict(member.metadata),
            list(getattr(member, "children", ())),
            len(getattr(member, "brackets", ())),
            *(
                [(value.instant_str, value.value, value.source) for value in values]
                for values in (
                    (member.values_list, member.stated_values)
                    if isinstance(member, Parameter)
                    else ()
                )
            ),
        )
        for member in tree.get_descendants()
        if isinstance(member, (Parameter, ParameterNode)) or hasattr(member, "brackets")
    }


@pytest.mark.parametrize("steps", [(), (ADD_ONE,)], ids=["no step", "repeated step"])
@pytest.mark.parametrize(
    "change",
    [
        set_a_dated_value,
        set_a_stated_value,
        set_a_removed_value,
        set_a_value_from_before_the_steps,
        replace_the_list,
        replace_the_list_unread,
        remove_a_bracket,
        change_a_metadata_key,
    ],
)
def test_a_policy_leaves_the_law_as_it_was(tmp_path, steps, change):
    law = law_of(tmp_path, *steps)
    before = everything_in(law)
    during = shares_the_law(law)
    afterwards = shares_the_law(law)

    apply_parameter_changes(during, reform_that(change))
    apply_parameter_changes(afterwards, CHANGES_FLAT)
    change(afterwards)

    assert everything_in(law) == before
    assert everything_in(during) != before


@pytest.mark.parametrize(
    ("path", "policies"),
    [
        ("flat", [CHANGES_FLAT]),
        ("flat", [INDEXES_FLAT]),
        ("flat", [INDEXES_FLAT, CHANGES_THE_INDEX]),
        ("amount", [CHANGES_THE_AMOUNT, CHANGES_THE_INDEX]),
    ],
    ids=["plain", "indexed", "indexed again", "grown again"],
)
def test_a_stated_value_set_after_a_policy_shows_in_the_values(
    tmp_path, path, policies
):
    system = law_of(tmp_path)
    for policy in policies:
        system = shares_the_law(system)
        apply_parameter_changes(system, policy)
    parameter = parameters_of(system).get_child(path)

    parameter.stated_values[-1].value = 99

    assert parameter.values_list[-1].value == 99


def test_a_stated_value_set_after_a_later_reform_shows_in_the_values(tmp_path):
    system = shares_the_law(law_of(tmp_path))
    apply_parameter_changes(system, CHANGES_THE_AMOUNT)
    system.apply_reform_set(INDEXES_FLAT)
    flat = parameters_of(system).flat

    flat.stated_values[-1].value = 99

    assert flat.values_list[-1].value == 99


def test_a_note_that_a_reform_makes_after_an_indexed_change_stays(tmp_path):
    def index_and_note(system: TaxBenefitSystem) -> None:
        INDEXES_FLAT.apply(system)
        parameters_of(system).flat.values_list[-1].metadata["note"] = "kept"

    system = shares_the_law(law_of(tmp_path))

    apply_parameter_changes(system, reform_that(index_and_note))

    assert parameters_of(system).flat.values_list[-1].metadata["note"] == "kept"


def test_a_policy_changes_what_another_name_shows(tmp_path, copied):
    law = law_of(tmp_path, ParameterStep("name", add_another_name, after="backdate"))
    system = shares_the_law(law)
    copied.clear()

    apply_parameter_changes(system, CHANGES_FLAT)

    assert set(copied) == {"flat"}
    assert parameters_of(system).old_flat("2022-01-01") == 5
    assert parameters_of(law).old_flat("2022-01-01") == 10
    assert parameters_of(system).old_flat.values_list is (
        parameters_of(system).flat.values_list
    )


def test_another_name_never_waits_for_interpolation(tmp_path, compared):
    def add_a_name_with_metadata(system: TaxBenefitSystem) -> None:
        add_another_name(system)
        old_flat = parameters_of(system).old_flat
        old_flat.metadata["interpolation"] = {"interval": "year"}
        old_flat.interpolated = False

    # After core's step, which would mark it as interpolated.
    name = ParameterStep("name", add_a_name_with_metadata, after="backdate")
    system = shares_the_law(law_of(tmp_path, name))

    apply_parameter_changes(system, CHANGES_FLAT)

    # It shows another's values, so it is always compared.
    assert compared == ["flat", "old_flat"]


def test_what_grows_with_another_name_follows_a_policy(tmp_path):
    (tmp_path / "follower.yaml").write_text(
        AMOUNT_FILE.replace("price_index", "old_flat")
    )
    law = law_of(tmp_path, ParameterStep("name", add_another_name, after="load"))
    system = shares_the_law(law)

    apply_parameter_changes(system, CHANGES_FLAT)

    assert list(yearly_values(law, "follower").values()) == [100] * 6
    assert yearly_values(system, "follower")[2022] == 50


def test_another_name_shows_what_a_repeated_step_calculates(tmp_path):
    add_name = ParameterStep("name", add_another_name, after="backdate")
    system = shares_the_law(law_of(tmp_path, ADD_ONE, add_name))

    apply_parameter_changes(system, CHANGES_FLAT)

    shown = yearly_values(system, "flat")
    assert (shown[2021], shown[2022]) == (11, 6)
    assert yearly_values(system, "old_flat") == shown


def test_growth_reaches_the_parameter_that_another_name_shows(tmp_path):
    law = law_of(tmp_path)
    add_another_name(law)
    parameters = parameters_of(law)
    parameters.old_flat.metadata["uprating"] = "price_index"

    uprate_parameters(parameters)

    assert list(yearly_values(law, "flat").values()) == [10, 20, 40, 80, 160, 160]
    assert list(yearly_values(law, "old_flat").values()) == [10, 20, 40, 80, 160, 160]


class HiddenNames(ParameterNode):
    """Second names that code which lists the tree's members doesn't get.

    policyengine-uk's node for its old National Insurance paths gives such code
    other objects in their place.
    """

    def get_descendants(self) -> Iterator[Any]:
        return iter([child.clone() for child in self.children.values()])

    def clone(self) -> HiddenNames:
        copied = HiddenNames(self.name, data={})
        for name, child in self.children.items():
            assert isinstance(child, Parameter)
            copied.add_child(name, child.clone())
        return copied


class NameElsewhere(OtherName):
    """A second name for a parameter at the top of the tree."""

    @property
    def shown_parameter(self) -> Any:
        node: Any = self.parent
        return node.parent.children[self.shown]

    def clone(self) -> NameElsewhere:
        return NameElsewhere(self.name, self.shown)


def add_a_hidden_name(system: TaxBenefitSystem) -> None:
    names = HiddenNames("old", data={})
    parameters_of(system).add_child("old", names)
    names.add_child("flat", NameElsewhere("old.flat", "flat"))


def test_a_policy_sets_in_place_what_a_hidden_name_shows(tmp_path):
    changed: list[list[str] | None] = []
    system = shares_the_law(
        law_of(
            tmp_path,
            ParameterStep("name", add_a_hidden_name, after="backdate"),
            ParameterStep(
                "note",
                lambda _, changed_paths: changed.append(changed_paths),
                after="name",
                runs_again_after_changes=True,
            ),
        )
    )

    apply_parameter_changes(system, reform_that(set_a_dated_value))

    parameters = parameters_of(system)
    assert parameters.flat("2023-01-01") == 99
    assert parameters.old.flat("2023-01-01") == 99
    assert changed == [None, ["flat"]]


def test_a_node_that_lists_new_objects_each_time_gives_no_work(tmp_path, compared):
    name = ParameterStep("name", add_a_hidden_name, after="backdate")
    system = shares_the_law(law_of(tmp_path, name))

    apply_parameter_changes(system, CHANGES_FLAT)

    assert compared == ["flat"]


class ListsATotal(ParameterNode):
    """A node that lists a parameter which isn't one of its children."""

    def __init__(self, name: str, data: dict[str, Any]) -> None:
        super().__init__(name, data=data)
        self.total = Parameter(f"{name}.total", {"2020-01-01": 3, "2024-01-01": 7})

    def get_descendants(self) -> Iterator[Any]:
        yield from super().get_descendants()
        yield self.total

    def clone(self) -> ParameterNode:
        copied: Any = super().clone()
        copied.total = self.total.clone()
        return copied


def test_a_policy_interpolates_a_parameter_that_a_node_only_lists(tmp_path):
    def add_node(system: TaxBenefitSystem) -> None:
        parameters_of(system).add_child("listed", ListsATotal("listed", data={}))

    def interpolate_the_total(system: TaxBenefitSystem) -> None:
        total = parameters_of(system).listed.total
        total.metadata["interpolation"] = {"interval": "year"}

    law = law_of(tmp_path, ParameterStep("node", add_node, after="load"))
    system = shares_the_law(law)

    apply_parameter_changes(system, reform_that(interpolate_the_total))

    assert parameters_of(system).listed.total("2022-06-01") == 5


def test_a_policy_passes_metadata_on_to_all_that_a_node_lists(tmp_path):
    def add_node(system: TaxBenefitSystem) -> None:
        passes_on = {"propagate_metadata_to_children": True, "unit": "currency"}
        node = ListsATotal("listed", data={"metadata": passes_on})
        parameters_of(system).add_child("listed", node)

    law = law_of(tmp_path, ParameterStep("node", add_node, after="load"))
    del parameters_of(law).listed.total.metadata["unit"]
    system = shares_the_law(law)

    apply_parameter_changes(system, CHANGES_FLAT)

    assert parameters_of(system).listed.total.metadata["unit"] == "currency"


@pytest.fixture
def law_that_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., TaxBenefitSystem]:
    """Return a function that builds a law with a parameter that a function calculates.

    It takes the name of the country's package, which has to be another one for each
    test, the function's text, and the law's steps.
    """
    monkeypatch.syspath_prepend(str(tmp_path))

    def build(package: str, function: str, *steps: ParameterStep) -> TaxBenefitSystem:
        country = tmp_path / package
        country.mkdir()
        (country / "__init__.py").touch()
        (country / "calculations.py").write_text(function)
        (country / "calculated.yaml").write_text(
            f"""
metadata:
  calculated:
    function: {package}.calculations:next_value
    inputs: [flat, price_index]
values:
  2020-01-01: 1
"""
        )
        return law_of(country, *steps)

    return build


def test_a_function_that_writes_to_its_inputs_leaves_the_law_as_it_was(law_that_calls):
    law = law_that_calls(
        "country_that_writes",
        """
def next_value(inputs):
    flat = inputs("flat", "2022-01-01")
    for dated_value in (*inputs.own_values, *inputs.law_values("flat")):
        dated_value.metadata["flat"] = flat
    return {"2021-01-01": flat}
""",
    )
    parameters = parameters_of(law)
    dated_values = (*parameters.calculated.values_list, *parameters.flat.values_list)
    before = [dict(dated_value.metadata) for dated_value in dated_values]
    system = shares_the_law(law)

    apply_parameter_changes(system, CHANGES_FLAT)

    assert parameters_of(system).calculated("2022-01-01") == 5
    assert [dict(dated_value.metadata) for dated_value in dated_values] == before


def test_a_function_that_reads_a_parameter_itself_leaves_the_law_as_it_was(
    law_that_calls,
):
    law = law_that_calls(
        "country_that_reads",
        """
def next_value(inputs):
    dates = [value.instant_str for value in inputs.parameters["flat"].values_list]
    assert dates == ["2020-01-01"]
    return {"2021-01-01": inputs("price_index", "2022-01-01")}
""",
        ADD_ONE,
    )
    before = everything_in(law)
    system = shares_the_law(law)

    apply_parameter_changes(system, CHANGES_THE_INDEX)
    parameters = parameters_of(system)
    assert parameters.calculated("2022-01-01") == 3
    for dated_value in (*parameters.flat.stated_values, *parameters.flat.values_list):
        dated_value.value = 99

    assert everything_in(law) == before


def test_a_shallow_copy_shares_the_dated_values_with_the_policy_only(tmp_path):
    law = law_of(tmp_path)
    system = shares_the_law(law)
    apply_parameter_changes(system, CHANGES_FLAT)
    amount = parameters_of(system).amount

    copied = copy.copy(amount)
    copied.values_list[-1].value = 99

    assert amount("2020-06-01") == copied("2020-06-01") == 99
    assert parameters_of(law).amount("2020-06-01") == 100


class LosesAChild(ParameterNode):
    """A node whose clone lacks one of its children."""

    def clone(self) -> ParameterNode:
        copied = super().clone()
        del copied.children["lost"]
        return copied


class GainsAChild(ParameterNode):
    """A node whose clone has one more child."""

    def clone(self) -> ParameterNode:
        copied = super().clone()
        gained = Parameter(f"{self.name}.gained", {"2020-01-01": 1})
        copied.add_child("gained", gained)
        return copied


def test_a_policy_accepts_a_node_whose_clone_has_one_more_child(tmp_path):
    def add_node(system: TaxBenefitSystem) -> None:
        amounts = {"kept": {"2020-01-01": 1}}
        parameters_of(system).add_child("mixed", GainsAChild("mixed", data=amounts))

    law = law_of(tmp_path, ParameterStep("node", add_node, after="load"))
    system = shares_the_law(law)

    apply_parameter_changes(system, {"mixed.gained": {"2022-01-01.2022-12-31": 5}})

    assert list(parameters_of(system).mixed.children) == ["kept", "gained"]
    assert parameters_of(system).mixed.gained("2022-06-01") == 5


def test_a_policy_accepts_a_node_whose_clone_lacks_a_child(tmp_path):
    def add_node(system: TaxBenefitSystem) -> None:
        amounts = {name: {"2020-01-01": 1} for name in ("lost", "kept")}
        parameters_of(system).add_child("mixed", LosesAChild("mixed", data=amounts))

    law = law_of(tmp_path, ParameterStep("node", add_node, after="load"))
    system = shares_the_law(law)

    apply_parameter_changes(system, {"mixed.kept": {"2022-01-01.2022-12-31": 5}})

    assert list(parameters_of(system).mixed.children) == ["kept"]
    assert parameters_of(system).mixed.kept("2022-06-01") == 5


def test_a_policy_accepts_a_node_that_keeps_its_children_elsewhere(tmp_path):
    children = property(
        lambda node: vars(node).setdefault("members", {}),
        lambda node, children: vars(node).update(members=children),
    )
    node_class = type("MembersNode", (ParameterNode,), {"children": children})

    def add_node(system: TaxBenefitSystem) -> None:
        amounts = {
            "metadata": {"propagate_metadata_to_children": True, "unit": "currency"},
            "kept": {"2020-01-01": 1},
        }
        parameters_of(system).add_child(
            "elsewhere", node_class("elsewhere", data=amounts)
        )

    law = law_of(tmp_path, ParameterStep("node", add_node, after="load"))
    del parameters_of(law).elsewhere.kept.metadata["unit"]
    system = shares_the_law(law)

    apply_parameter_changes(system, {"elsewhere.kept": {"2022-01-01.2022-12-31": 5}})

    kept = parameters_of(system).elsewhere.kept
    assert kept("2022-06-01") == 5
    assert kept.metadata["unit"] == "currency"


def test_a_policy_leaves_an_unknown_member_of_a_bracket_to_the_country(tmp_path):
    # Core's steps reach only the components that a bracket can have.
    (tmp_path / "noted.yaml").write_text("""
description: A scale with a member that core doesn't know.
brackets:
  - threshold:
      2020-01-01: 0
    rate:
      2020-01-01: 0.1
    note_value:
      2020-01-01: 7
""")
    changed: list[list[str] | None] = []

    def assign_a_list(system: Any) -> None:
        note_value = system.parameters.noted.brackets[0].children["note_value"]
        note_value.values_list = [
            ParameterAtInstant(note_value.name, "2021-01-01", {"value": 8})
        ]

    note_paths = ParameterStep(
        "note_paths",
        lambda _, changed_paths: changed.append(changed_paths),
        after="backdate",
        runs_again_after_changes=True,
    )
    with pytest.warns(UserWarning, match="note_value"):
        law = law_of(tmp_path, note_paths)
    system = shares_the_law(law)

    apply_parameter_changes(system, reform_that(assign_a_list))

    note_value = parameters_of(system).noted.brackets[0].children["note_value"]
    assert [value.value for value in note_value.values_list] == [8]
    assert changed == [None]


@pytest.mark.parametrize("changed_member", [None, "group", "member"])
def test_a_policy_accepts_metadata_that_has_no_single_truth_value(
    tmp_path, changed_member
):
    def set_weights(system: TaxBenefitSystem) -> None:
        parameters_of(system).group.metadata["weights"] = np.array([1, 2])

    def change_weights(system: Any) -> None:
        group = system.parameters.group
        members = {"group": group, "member": group.member}
        if changed_member is not None:
            members[changed_member].metadata["weights"] = np.array([3, 4])

    law = law_of(tmp_path, ParameterStep("weights", set_weights, after="load"))
    system = shares_the_law(law)

    apply_parameter_changes(system, reform_that(change_weights))

    # The node passes its own on again.
    expected = [3, 4] if changed_member == "group" else [1, 2]
    assert list(parameters_of(system).group.member.metadata["weights"]) == expected


def test_a_repeated_step_gets_the_new_path_of_a_renamed_parameter(tmp_path):
    changed: list[list[str] | None] = []

    def rename_the_scale(system: Any) -> None:
        # As the last child, the scale stays in its place among the children.
        name, scale = system.parameters.children.popitem()
        assert name == "scale"
        system.parameters.children["renamed"] = scale

    note = ParameterStep(
        "note",
        lambda _, changed_paths: changed.append(changed_paths),
        after="backdate",
        runs_again_after_changes=True,
    )
    system = shares_the_law(law_of(tmp_path, note))

    apply_parameter_changes(system, reform_that(rename_the_scale))

    components = [
        f"renamed[{bracket}].{name}"
        for bracket in (0, 1)
        for name in ("rate", "threshold")
    ]
    assert changed == [None, components]


def test_a_repeated_step_that_writes_to_an_unchanged_parameter_leaves_the_law(tmp_path):
    def follow_flat(system: TaxBenefitSystem, changed_paths: list[str] | None) -> None:
        if changed_paths is not None and "flat" in changed_paths:
            parameters_of(system).late_steps.values_list[0].value += 1

    follows = ParameterStep(
        "follow_flat", follow_flat, after="backdate", runs_again_after_changes=True
    )
    law = law_of(tmp_path, follows)
    before = everything_in(law)
    system = shares_the_law(law)

    apply_parameter_changes(system, CHANGES_FLAT)
    late_steps = parameters_of(system).late_steps
    assert late_steps("2024-01-01") == 401
    for dated_value in (*late_steps.stated_values, *late_steps.values_list):
        dated_value.value = 99

    assert everything_in(law) == before


def test_a_list_that_a_repeated_step_gives_two_parameters_stays_one_list(tmp_path):
    def share_the_list(system: Any, changed_paths: list[str] | None) -> None:
        if changed_paths is None or "flat" in changed_paths:
            system.parameters.late_steps.values_list = (
                system.parameters.flat.values_list
            )

    steps = [
        ParameterStep(name, function, after="backdate", runs_again_after_changes=True)
        for name, function in (("share", share_the_list), ("add_one", add_one))
    ]
    law = law_of(tmp_path, *steps)
    before = everything_in(law)
    system = shares_the_law(law)

    apply_parameter_changes(system, CHANGES_FLAT)

    parameters = parameters_of(system)
    assert parameters.flat("2022-06-01") == 6
    assert parameters.late_steps("2022-06-01") == 6
    assert everything_in(law) == before


def test_a_second_policy_after_a_repeated_step_leaves_the_first_as_it_was(tmp_path):
    first = shares_the_law(law_of(tmp_path, ADD_ONE))
    apply_parameter_changes(first, CHANGES_FLAT)
    before = everything_in(first)
    second = shares_the_law(first)

    apply_parameter_changes(second, CHANGES_THE_INDEX)
    for dated_value in parameters_of(second).flat.stated_values:
        dated_value.value = 99
    for dated_value in parameters_of(second).flat.values_list:
        dated_value.value = 98

    assert everything_in(first) == before
