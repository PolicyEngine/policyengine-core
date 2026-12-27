"""Growth, calculated parameters and indexed values when a reform changes a system.

A reform's changes apply to a built system. What depends on a changed value is then
calculated again: parameters that grow with it, parameters whose function has it as an
input, and a reform's own values that are indexed with it.
"""

import inspect
import itertools
import json
import re
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import pytest

from policyengine_core.country_template.entities import entities as country_entities
from policyengine_core.parameters import (
    CalculationInputs,
    Parameter,
    ParameterAtInstant,
    ParameterChange,
    ParameterNode,
    UpratingRule,
    ValueSource,
)
from policyengine_core.parameters.growth import ParameterDependencies
from policyengine_core.reforms import (
    Reform,
    parameter_changes_from_dict,
    separate_overlapping_changes,
)
from policyengine_core.simulations import Simulation
from policyengine_core.taxbenefitsystems import ParameterStep, TaxBenefitSystem

INDEXING = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "indexing_examples.json").read_text()
)
FUNCTIONS = "tests.core.test_growth_in_reforms"

#: The dates on which ``follow_own_changes`` and ``double`` were called.
CALLS: list[str] = []

#: The years for which ``double_each_year`` returns a value.
YEARS = range(2016, 2026)

#: An index that doubles every year.
DOUBLING = {f"{year}-01-01": 2 ** (year - 2024) for year in range(2024, 2030)}


def tree(parameters: dict[str, dict]) -> ParameterNode:
    """Return a tree of parameters by path, as if this test's package held them."""
    root = ParameterNode(data={})
    for path, data in parameters.items():
        node = root
        *folders, _ = path.split(".")
        for depth, folder in enumerate(folders):
            if folder not in node.children:
                name = ".".join(folders[: depth + 1])
                node.add_child(folder, ParameterNode(name, data={}))
            child = node.children[folder]
            assert isinstance(child, ParameterNode)
            node = child
        node.add_child(
            path.rpartition(".")[2], Parameter(path, data, file_path=file_of(path))
        )
    return root


def file_of(path: str) -> str:
    """Return the file that the parameter at ``path`` would be read from."""
    return str(Path(__file__).with_name(f"{path}.yaml"))


def system_of(parameters: dict[str, dict], **settings: Any) -> type[TaxBenefitSystem]:
    """Return a system class with these parameters and class attributes."""

    class SmallSystem(TaxBenefitSystem):
        parameters_dir = "read by load_parameters"

        def __init__(self, reform: Any = None) -> None:
            super().__init__(country_entities, reform=reform)

        def load_parameters(self, path_to_yaml_dir: str) -> None:
            self.parameters = tree(parameters)

    for name, value in settings.items():
        setattr(SmallSystem, name, value)
    return SmallSystem


def parameter_of(system: TaxBenefitSystem, path: str) -> Parameter:
    assert system.parameters is not None
    parameter = system.parameters.get_child(path)
    assert isinstance(parameter, Parameter)
    return parameter


def yearly(system: TaxBenefitSystem, path: str, years: range) -> list:
    """Return a parameter's values on 1 January of each year."""
    parameter = parameter_of(system, path)
    return [parameter(f"{year}-01-01") for year in years]


def double(inputs: CalculationInputs) -> dict[str, float]:
    """Return twice the declared input, on each of its dates."""
    CALLS.append(inputs.path)
    (path,) = inputs.parameters
    return {entry.date: entry.value * 2 for entry in inputs.input_values(path)}


def follow_own_changes(inputs: CalculationInputs) -> dict[str, float]:
    """Grow with the index each year from the year before, a reform's value included."""
    CALLS.append(inputs.path)
    (index,) = inputs.parameters
    (law,) = inputs.own_values
    changed = {change.start: change.value for change in inputs.own_changes}
    previous_date, previous = law.date, law.value
    values = {}
    for entry in reversed(inputs.input_values(index)):
        if entry.date > law.date:
            grown = previous * entry.value / inputs(index, previous_date)
            values[entry.date] = grown
            previous_date, previous = entry.date, changed.get(entry.date, grown)
    return values


def double_each_year(inputs: CalculationInputs) -> dict[str, Any]:
    """Return twice the value that the declared input has on each 1 January."""
    (path,) = inputs.parameters
    levels = {f"{year}-01-01": inputs(path, f"{year}-01-01") for year in YEARS}
    return {
        date: None if level is None else level * 2 for date, level in levels.items()
    }


def double_until_removal(inputs: CalculationInputs) -> dict[str, float]:
    """Return twice the declared input, and 0 from the parameter's own removal on."""
    (path,) = inputs.parameters
    removal = min(entry.date for entry in inputs.own_values if entry.value is None)
    return {
        entry.date: entry.value * 2 if entry.date < removal else 0
        for entry in inputs.input_values(path)
    }


def law_alone(inputs: CalculationInputs) -> dict[str, Any]:
    """Return the first input's law values, and the last date of all its values."""
    (path,) = inputs.parameters
    values = {entry.date: entry.value for entry in inputs.law_values(path)}
    sources = {entry.source for entry in inputs.input_values(path)}
    return values | {"2090-01-01": len(sources)}


def calculated(function: str, *inputs: str, law: dict | None = None) -> dict:
    """Return the data of a parameter that a function of this module calculates."""
    return {
        "values": law or {"2020-01-01": None},
        "metadata": {
            "calculated": {
                "function": f"{FUNCTIONS}:{function}",
                "inputs": list(inputs),
            }
        },
    }


@pytest.fixture(autouse=True)
def _count_calls_from_zero():
    CALLS.clear()


def test_changed_index_reaches_grown_and_calculated_parameters():
    system_class = system_of(
        {
            # Names in the opposite order of the dependencies.
            "a.grown": {"values": {"2024-01-01": 5}, "metadata": {"uprating": "b"}},
            "b": calculated("double", "c.grown"),
            "c.grown": {
                "values": {"2024-01-01": 10},
                "metadata": {
                    "uprating": {
                        "index": {"parameter": "d"},
                        "rounding": {"type": "nearest", "interval": 1},
                    }
                },
            },
            "d": {"values": {"2024-01-01": 100, "2025-01-01": 110, "2026-01-01": 120}},
            "indexed": {"values": {"2024-01-01": 1}},
            "other": {"values": {"2024-01-01": 1}, "metadata": {"uprating": "e"}},
            "e": {"values": {"2024-01-01": 1, "2025-01-01": 3}},
        }
    )
    reform = {
        "d": {"2026-01-01": 200},
        "indexed": {
            "2025-01-01": {"value": 1000, "indexing": {"index": {"parameter": "b"}}}
        },
    }
    law, reformed = system_class(), system_class(reform=reform)

    years = range(2024, 2028)
    assert yearly(law, "c.grown", years) == [10, 11, 12, 12]
    assert yearly(law, "b", years) == [20, 22, 24, 24]
    assert yearly(law, "a.grown", years) == [5, 5.5, 6, 6]
    assert yearly(reformed, "c.grown", years) == [10, 11, 20, 20]
    assert yearly(reformed, "b", years) == [20, 22, 40, 40]
    assert yearly(reformed, "a.grown", years) == [5, 5.5, 10, 10]
    assert yearly(reformed, "indexed", years) == [1, 1000, 1818, 1818]
    assert yearly(reformed, "other", years) == yearly(law, "other", years)
    # Once for each of the two builds, and once more for the reform.
    assert CALLS == ["b", "b", "b"]


def test_calculated_parameter_follows_its_own_changes():
    system_class = system_of(
        {
            "index": {"values": DOUBLING},
            "threshold": calculated(
                "follow_own_changes", "index", law={"2024-01-01": 100}
            ),
            "other": calculated("double", "index"),
        }
    )
    years = range(2024, 2029)
    assert yearly(system_class(), "threshold", years) == [100, 200, 400, 800, 1600]

    CALLS.clear()
    one_year = system_class(reform={"threshold": {"2026-01-01.2026-12-31": 500}})
    assert yearly(one_year, "threshold", years) == [100, 200, 500, 1000, 2000]
    # The build calls each function, and the change only the changed parameter's.
    assert sorted(CALLS) == ["other", "threshold", "threshold"]

    CALLS.clear()
    index_changed = system_class(reform={"index": {"2026-01-01.2026-12-31": 6}})
    assert yearly(index_changed, "threshold", years) == [100, 200, 600, 800, 1600]
    assert sorted(CALLS) == ["other", "other", "threshold", "threshold"]


def test_function_can_pass_on_the_date_of_a_reforms_all_time_value():
    """``ETERNITY`` gives a value dated year 0, which the calendar doesn't have."""
    system_class = system_of(
        {"index": {"values": DOUBLING}, "doubled": calculated("double", "index")}
    )

    system = system_class(reform=Reform.from_dict({"index": {"ETERNITY": 5}}))

    first_value = parameter_of(system, "doubled").values_list[-1]
    assert (first_value.instant_str, first_value.value) == ("0000-01-01", 10)
    assert yearly(system, "doubled", range(2020, 2030)) == [10] * 10


@pytest.mark.parametrize(
    "example",
    INDEXING["examples"],
    ids=[example["name"] for example in INDEXING["examples"]],
)
def test_indexed_reform_value_gives_the_app_values(example):
    start = f"{example['start_year']}-01-01"
    index_name = example["indexing"]["index"]["parameter"]
    parameters = {"gov.amount": {"values": {"2020-01-01": 0}}}
    if index_name == "current_law":
        parameters["gov.amount"] = {"values": example["index_values"]}
    else:
        parameters[index_name] = {"values": example["index_values"]}
    month, day = INDEXING["index_reading_days"][example["country"]]
    system_class = system_of(parameters, index_reading_day=(month, day))
    value, indexing = example["value"], example["indexing"]
    change = ParameterChange(
        "gov.amount", start, value=value, indexing=UpratingRule.from_dict(indexing)
    )

    for reform in (
        {"gov.amount": {start: {"value": value, "indexing": indexing}}},
        Reform.from_changes([change]),
    ):
        reformed = parameter_of(system_class(reform=reform), "gov.amount")
        assert {
            year: reformed(f"{year}-01-01") for year in example["values"]
        } == example["values"]
        assert reformed.reform_values == (change,)


#: Growth with the index that doubles every year, and nothing else stated.
WITH_INDEX = {"index": {"parameter": "index"}}


def test_indexed_value_ends_and_gives_way_to_a_later_one():
    system_class = system_of(
        {
            "index": {"values": DOUBLING},
            "amount": {"values": {"2024-01-01": 1}, "metadata": {"uprating": "index"}},
        }
    )

    ended = system_class(
        reform={
            "amount": {"2025-01-01.2027-12-31": {"value": 100, "indexing": WITH_INDEX}}
        }
    )
    replaced = system_class(
        reform={
            "amount": {
                "2025-01-01": {"value": 100, "indexing": WITH_INDEX},
                "2027-01-01.2027-12-31": 7,
            }
        }
    )

    years = range(2024, 2030)
    assert yearly(ended, "amount", years) == [1, 100, 200, 400, 16, 32]
    assert yearly(replaced, "amount", years) == [1, 100, 200, 7, 800, 1600]


#: A reform's values of "amount" by date key, with one or more inside an indexed one.
INTERRUPTED = {
    "the default years": {
        "2025-01-01": {"value": 100, "indexing": WITH_INDEX},
        "2027-01-01.2027-12-31": 7,
    },
    "twice, with an end date": {
        "2025-01-01.2030-06-30": {"value": 100, "indexing": WITH_INDEX},
        "2026-01-01.2026-12-31": 7,
        "2028-01-01.2028-12-31": 8,
    },
    "in the middle of a year": {
        "2025-03-01": {"value": 100, "indexing": WITH_INDEX},
        "2026-10-01.2027-03-31": 7,
    },
    "in the first year": {
        "2025-01-01": {"value": 100, "indexing": WITH_INDEX},
        "2025-04-01.2025-06-30": 7,
    },
    "current law's growth": {
        "2025-01-01": {"value": 1000, "indexing": {}},
        "2027-01-01.2027-12-31": 7,
    },
    "a base from an earlier year": {
        "2025-01-01": {
            "value": 1000,
            "indexing": {
                "index": {"parameter": "uneven"},
                "grow_from": {"base": {"period": 2024, "first_year": 2027}},
                "rounding": {"type": "downwards", "interval": 50},
            },
        },
        "2028-01-01.2028-12-31": 7,
    },
    "a first year after the interruption": {
        "2025-01-01": {
            "value": 100,
            "indexing": {**WITH_INDEX, "grow_from": {"base": {"first_year": 2028}}},
        },
        "2026-01-01.2026-12-31": 7,
    },
    "no value below the one before": {
        "2025-01-01": {
            "value": 1000,
            "indexing": {
                "index": {"parameter": "uneven"},
                "limits": {"minimum": "previous_value"},
            },
        },
        "2027-01-01.2027-12-31": 7,
    },
    "years that start in April, from before the first one": {
        "2025-02-01": {
            "value": 1000,
            "indexing": {
                "index": {
                    "parameter": "uneven",
                    "read": {"years_before": 1},
                    "values_start": {"month": 4, "day": 6},
                },
                "grow_from": "previous_value",
            },
        },
        "2026-01-01.2027-04-05": 7,
    },
    "years that start in April, from after the first one": {
        "2025-06-01": {
            "value": 1000,
            "indexing": {
                "index": {
                    "parameter": "uneven",
                    "read": {"month": 1},
                    "values_start": {"month": 4, "day": 6},
                },
                "grow_from": "previous_value",
            },
        },
        "2026-01-01.2026-03-31": 7,
        "2027-04-06.2028-04-05": 8,
    },
}

UNEVEN = [100, 104, 111, 109, 120, 131, 137, 150]


@pytest.mark.parametrize("values", INTERRUPTED.values(), ids=INTERRUPTED.keys())
def test_separated_indexed_value_goes_on_growing(values):
    """After an interruption it has the values that it would have had anyway."""
    system = system_of(
        {
            "index": {"values": DOUBLING},
            "uneven": {
                "values": {
                    f"{year}-01-01": level for year, level in enumerate(UNEVEN, 2023)
                }
            },
            "amount": {"values": {"2024-01-01": 1}, "metadata": {"uprating": "uneven"}},
        }
    )()
    changes = parameter_changes_from_dict({"amount": values})
    separated = separate_overlapping_changes(changes)

    reforms: list[Any] = [Reform.from_changes(changes), Reform.from_changes(separated)]
    given, again = (reform(system).parameters.amount for reform in reforms)
    days = [
        f"{year}-{day}"
        for year in range(2024, 2032)
        for day in ("01-01", "04-01", "04-06", "07-01", "12-31")
    ]
    assert [again(day) for day in days] == [given(day) for day in days]
    assert len({given(day) for day in days}) > len(values) + 2
    for earlier, later in itertools.pairwise(separated):
        assert earlier.end is not None
        assert earlier.end < later.start


def test_resumed_indexed_value_states_what_it_grows_from():
    """Its rule reads the same in a dictionary, where no change came before it."""
    changes = parameter_changes_from_dict({"amount": INTERRUPTED["the default years"]})

    resumed = separate_overlapping_changes(changes)[2]

    assert (resumed.start, resumed.end, resumed.value) == ("2028-01-01", None, 100)
    rule = cast("UpratingRule", resumed.indexing).to_dict()
    base = {"period": 2025, "value": 100, "first_year": 2026}
    assert rule == {**WITH_INDEX, "grow_from": {"base": base}}
    written = {"amount": {"2028-01-01": {"value": 100, "indexing": rule}}}
    assert parameter_changes_from_dict(written) == [resumed]


def test_separated_changes_give_a_new_parameter_the_same_first_value():
    """Core copies its first value back, and two of its changes start together."""

    class AddsAmount(Reform):
        def apply(self) -> None:
            cast("Any", self.parameters).add_child("amount", Parameter("amount", {}))

    system_class = system_of(
        {"index": {"values": DOUBLING}}, first_parameter_instant="2015-01-01"
    )
    changes = parameter_changes_from_dict(
        {"amount": {"2026-01-01.2027-12-31": 100, "2026-01-01.2026-12-31": 200}}
    )

    for applied in (changes, separate_overlapping_changes(changes)):
        reform: Any = (AddsAmount, Reform.from_changes(applied))
        reformed = system_class(reform=reform)
        assert yearly(reformed, "amount", range(2024, 2029)) == [200] * 3 + [100, None]


def test_value_that_grows_from_its_rounded_self_cannot_resume():
    """Its next value depends on every rounding before it."""
    indexing = {**WITH_INDEX, "grow_from": "previous_rounded_value"}
    indexed = {"2025-01-01": {"value": 100, "indexing": indexing}}
    ended, resumed = (
        parameter_changes_from_dict({"amount": {**indexed, key: 7}})
        for key in ("2027-01-01", "2027-01-01.2027-12-31")
    )

    assert [change.end for change in separate_overlapping_changes(ended)] == [
        "2026-12-31",
        None,
    ]
    with pytest.raises(ValueError, match=r"amount.*previous_rounded_value.*2028-01-01"):
        separate_overlapping_changes(resumed)


@pytest.mark.parametrize(
    ("later", "expected"),
    [
        (
            {"2027-01-01.2027-12-31": 7, "2028-01-01": 8},
            [1, 100, 200, 7, 8, 8],
        ),
        (
            {"2027-01-01.2027-12-31": 7, "2027-01-01.2028-12-31": 8, "2029-01-01": 9},
            [1, 100, 200, 8, 8, 9],
        ),
    ],
)
def test_value_that_grows_from_its_rounded_self_can_be_replaced_in_steps(
    later, expected
):
    """It would resume after the first later value, but the next ones cover that."""
    indexing = {**WITH_INDEX, "grow_from": "previous_rounded_value"}
    given = {"2025-01-01": {"value": 100, "indexing": indexing}, **later}
    changes = parameter_changes_from_dict({"amount": given})
    system_class = system_of(
        {"index": {"values": DOUBLING}, "amount": {"values": {"2024-01-01": 1}}}
    )

    for applied in (changes, separate_overlapping_changes(changes)):
        reformed = system_class(reform=Reform.from_changes(applied))
        assert yearly(reformed, "amount", range(2024, 2030)) == expected


def test_current_law_index_stays_the_law_when_the_file_index_changes():
    system_class = system_of(
        {
            "index": {"values": DOUBLING},
            "amount": {"values": {"2024-01-01": 1}, "metadata": {"uprating": "index"}},
        }
    )
    reform = {
        "index": {"2026-01-01": 400},
        "amount": {"2025-01-01.2027-12-31": {"value": 10, "indexing": {}}},
    }

    reformed = system_class(reform=reform)

    # Current law doubles each year; from 2028 the parameter grows with the new index.
    assert yearly(reformed, "amount", range(2024, 2029)) == [1, 10, 20, 40, 400]


@pytest.mark.parametrize("apply", ["a reform of a system", "a simulation"])
def test_indexed_value_applies_to_a_system_already_built(apply):
    system = system_of(
        {"index": {"values": DOUBLING}, "amount": {"values": {"2024-01-01": 1}}}
    )()
    reform = Reform.from_dict(
        {
            "amount": {"2025-01-01": {"value": 3, "indexing": WITH_INDEX}},
            # Later in the reform than the value that is indexed with it.
            "index": {"2026-01-01": 10},
        }
    )

    if apply == "a simulation":
        simulation = Simulation(tax_benefit_system=system, situation=ONE_PERSON)
        simulation.apply_reform(reform)
        reformed = simulation.tax_benefit_system
    else:
        # from_dict's annotation says it returns a reform, and it returns the class.
        reformed = cast("Any", reform)(system)

    assert yearly(reformed, "amount", range(2024, 2028)) == [1, 3, 15, 15]


ONE_PERSON = {
    "persons": {"person": {}},
    "households": {"household": {"parents": ["person"]}},
}


def test_function_reads_the_law_under_a_reform_and_the_values_in_effect():
    system_class = system_of(
        {
            "source": {"values": {"2024-01-01": 1, "2025-01-01": 2, "2026-01-01": 3}},
            "copy": calculated("law_alone", "source"),
        }
    )

    reformed = system_class(reform={"source": {"2025-01-01": 50}})

    assert yearly(reformed, "source", range(2024, 2027)) == [1, 50, 50]
    assert yearly(reformed, "copy", range(2024, 2027)) == [1, 2, 3]
    assert parameter_of(reformed, "copy")("2090-01-01") == 2  # law and reform


def test_values_between_and_before_the_law_values_stay_right_after_a_reform():
    system_class = system_of(
        {
            "index": {"values": DOUBLING},
            "interpolated": {
                "values": {"2024-01-01": 0, "2026-01-01": 200},
                "metadata": {
                    "interpolation": {"interval": "year"},
                    "uprating": "index",
                },
            },
            "doubled": calculated("double", "index"),
        },
        first_parameter_instant="2015-01-01",
    )

    reformed = system_class(reform={"index": {"2024-01-01": 0.5, "2027-01-01": 16}})

    years = range(2024, 2028)
    assert yearly(reformed, "index", years) == [0.5, 0.5, 0.5, 16]
    assert yearly(reformed, "interpolated", years) == [0, 100, 200, 6400]
    assert yearly(reformed, "doubled", years) == [1, 1, 1, 32]
    doubled = parameter_of(reformed, "doubled")
    first = doubled.values_list[-1]
    assert (first.instant_str, first.source) == ("2015-01-01", ValueSource.BACKDATED)
    assert first.value is None


def test_function_reads_no_value_after_a_reform_that_ends_before_the_law_starts():
    system_class = system_of(
        {
            "source": {"values": {"2024-01-01": 10, "2025-01-01": 20}},
            "doubled": calculated("double_each_year", "source"),
        },
        # Core copies the source's first value back to this date.
        first_parameter_instant="2015-01-01",
    )

    reformed = system_class(reform={"source": {"2017-01-01.2017-12-31": 99}})

    assert yearly(reformed, "source", YEARS) == [10, 99, *[10] * 7, 20]
    assert yearly(reformed, "doubled", YEARS) == [None, 198, *[None] * 6, 20, 40]


def test_calculated_value_goes_on_over_a_removal_after_a_reform():
    law = {"2020-01-01": 1, "2027-01-01": None}
    system_class = system_of(
        {
            "index": {"values": DOUBLING},
            "doubled": calculated("double", "index", law=law),
        }
    )
    years = range(2024, 2030)

    reformed = system_class(reform={"index": {"2026-01-01": 35}})

    assert yearly(system_class(), "doubled", years) == [2, 4, 8, 16, 32, 64]
    assert yearly(reformed, "doubled", years) == [2, 4, 70, 70, 70, 70]


#: An index of 100 in 2023, with 10 more from each 1 January to 2035.
RISING = {f"{year}-01-01": 100 + 10 * (year - 2023) for year in range(2020, 2036)}

#: Blocks that read the index on one day of each year, and the level of the index that
#: each value from 2024 to 2030 goes with when a reform sets it to 320 on 2027-02-01.
READ_YEARLY = {
    "a day of the year before": (
        {
            "index": {
                "parameter": "index",
                "read": {"month": 9, "day": 1, "years_before": 1},
            }
        },
        [100, 110, 120, 130, 320, 320, 320],
    ),
    "a day of the same year": (
        {"index": {"parameter": "index", "read": {"month": 1, "day": 1}}},
        [110, 120, 130, 140, 320, 320, 320],
    ),
    "the older form": (
        {
            "parameter": "index",
            "at_defined_interval": {
                "start": "0001-09-01",
                "end": "0002-09-01",
                "enactment": "0003-01-01",
            },
        },
        [100, 110, 120, 130, 320, 320, 320],
    ),
}


@pytest.mark.parametrize("name", ["index", "grown_index", "doubled_index"])
@pytest.mark.parametrize(
    ("block", "levels"), READ_YEARLY.values(), ids=READ_YEARLY.keys()
)
def test_yearly_reading_reaches_an_index_changed_with_no_end_date(block, levels, name):
    """The change removes the index's later dates, and the years to read it go on.

    So it is for an index that itself grows or is calculated from the changed one.
    """
    block = (
        {"index": {**block["index"], "parameter": name}}
        if "index" in block
        else {**block, "parameter": name}
    )
    values = {"2024-01-01": 1000}
    system_class = system_of(
        {
            "index": {"values": RISING},
            "grown_index": {
                "values": {"2023-01-01": 1},
                "metadata": {"uprating": "index"},
            },
            "doubled_index": calculated("double", "index"),
            "grown": {"values": values, "metadata": {"uprating": block}},
            "indexed": {"values": values},
        }
    )
    reform: dict[str, dict] = {"index": {"2027-02-01": 320}}
    if "index" in block:
        reform["indexed"] = {"2024-01-01": {"value": 1000, "indexing": block}}

    reformed = system_class(reform=reform)

    expected = pytest.approx([1000 * level / levels[0] for level in levels], abs=1)
    assert yearly(reformed, "grown", range(2024, 2031)) == expected
    if "index" in block:
        assert yearly(reformed, "indexed", range(2024, 2031)) == expected


#: Blocks that grow from the value in 2025, and a reform that sets the index to 320
#: from a date after which the parameter has no later law value, or no year to grow in.
FROM_A_BASE = {
    "the four parts": (
        {"index": {"parameter": "index"}, "grow_from": {"base": {"period": 2025}}},
        "2026-01-01",
        [1000, 1050, 2667, 2667, 2667],
    ),
    "the older form": (
        {"parameter": "index", "base": {"period": 2025}},
        "2026-01-01",
        [1000, 1050, 2667, 2667, 2667],
    ),
    "from a first year": (
        {
            "index": {"parameter": "index"},
            "grow_from": {"base": {"period": 2025, "first_year": 2028}},
        },
        "2027-01-01",
        [1000, 1050, 1050, 2667, 2667],
    ),
}


@pytest.mark.parametrize("end", ["onward", "2099-12-31"])
@pytest.mark.parametrize(
    ("block", "start", "expected"), FROM_A_BASE.values(), ids=FROM_A_BASE.keys()
)
def test_growth_from_a_base_reaches_an_index_changed_before_it(
    block, start, expected, end
):
    """The law's dates of the index that the change removes still get a value."""
    law = {"2025-01-01": 1000, "2026-01-01": 1050}
    system_class = system_of(
        {
            "index": {"values": RISING},
            "amount": {"values": law, "metadata": {"uprating": block}},
        }
    )

    reformed = system_class(reform={"index": {f"{start}.{end}": 320}})

    values = yearly(reformed, "amount", range(2025, 2030))
    assert values == pytest.approx(expected, abs=1)


@pytest.mark.parametrize("last_year", [2025, 2028], ids=["same dates", "later dates"])
def test_index_that_a_step_of_the_country_changes_is_read_before_it(last_year):
    """The values are the same for a system being built and for one already built."""

    def rising_to(year: int, added: int = 0) -> dict[str, int]:
        """Return an index of 100 on 1 July 2023, with 10 more each year."""
        years = range(2020, year + 1)
        return {f"{each}-07-01": 100 + added + 10 * (each - 2023) for each in years}

    def change_the_index(system, changed_paths=None):
        if changed_paths is not None and "index" not in changed_paths:
            return
        index = parameter_of(system, "index")
        index.values_list = [
            ParameterAtInstant(index.name, date, {"value": level})
            for date, level in reversed(rising_to(last_year, added=100).items())
        ]

    system_class = system_of(
        {
            "index": {"values": rising_to(2025)},
            "amount": {"values": {"2024-01-01": 1000}},
        },
        parameter_steps=(
            ParameterStep(
                "change the index",
                change_the_index,
                after="backdate",
                runs_again_after_changes=True,
            ),
        ),
    )
    reform = {"amount": {"2024-01-01": {"value": 1000, "indexing": WITH_INDEX}}}

    built_with_it = system_class(reform=reform)
    # from_dict's annotation says it returns a reform, and it returns the class.
    applied_later = cast("Any", Reform.from_dict(reform))(system_class())

    for system in (built_with_it, applied_later):
        assert yearly(system, "index", range(2024, 2027)) == [200, 210, 220]
        assert yearly(system, "amount", range(2024, 2028)) == [1000, 1100, 1100, 1100]


def test_function_run_again_still_reads_the_laws_removal():
    law = {"2024-01-01": 5, "2027-01-01": None}
    system_class = system_of(
        {
            "index": {"values": DOUBLING},
            "ending": calculated("double_until_removal", "index", law=law),
        }
    )

    reformed = system_class(reform={"index": {"2029-01-01": 100}})

    assert yearly(reformed, "ending", range(2024, 2030)) == [5, 4, 8, 0, 0, 0]
    stated = parameter_of(reformed, "ending").stated_values
    assert [(entry.instant_str, entry.value) for entry in stated] == [
        ("2027-01-01", None),
        ("2024-01-01", 5),
    ]


def reform_that(change: Callable[[ParameterNode], object]) -> type[Reform]:
    """Return a reform that edits the parameters without ``Parameter.update``."""

    def modifier(parameters: ParameterNode) -> ParameterNode:
        change(parameters)
        return parameters

    class EditsParameters(Reform):
        def apply(self) -> None:
            self.modify_parameters(modifier)

    return EditsParameters


GROWN = {"values": {"2024-01-01": 1}, "metadata": {"uprating": "index"}}


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (calculated("double", "index"), calculated("double", "other")),
        (calculated("double", "index"), GROWN | {"values": {"2020-01-01": None}}),
        (GROWN, calculated("double", "other", law=GROWN["values"])),
        (GROWN, {"values": GROWN["values"], "metadata": {}}),
    ],
    ids=["another input", "growth instead", "a function instead", "neither"],
)
def test_reform_that_edits_growth_metadata_gives_a_new_builds_values(before, after):
    indexes = {"index": {"values": DOUBLING}, "other": {"values": RISING}}

    def edit(parameters: ParameterNode) -> None:
        metadata = parameters.children["amount"].metadata
        for key in ("calculated", "uprating"):
            metadata.pop(key, None)
        metadata.update(after["metadata"])

    reformed = system_of({**indexes, "amount": before})(reform=reform_that(edit))

    built = system_of({**indexes, "amount": after})()
    years = range(2020, 2036)
    assert yearly(reformed, "amount", years) == yearly(built, "amount", years)


def test_folder_that_stops_passing_a_function_on_gives_back_the_growth():
    """The outer folder's growth reaches the parameter again."""
    parameters = {
        "index": {"values": DOUBLING},
        "outer.inner.amount": {"values": {"2024-01-01": 1}},
    }

    class PassingSystem(system_of(parameters)):
        def load_parameters(self, path_to_yaml_dir: str) -> None:
            super().load_parameters(path_to_yaml_dir)
            assert self.parameters is not None
            outer = self.parameters.children["outer"]
            assert isinstance(outer, ParameterNode)
            passes_on = {"propagate_metadata_to_children": True}
            outer.metadata.update(passes_on, uprating="index")
            function = calculated("double", "index")["metadata"]
            outer.children["inner"].metadata.update(passes_on, **function)

    def edit(tree: ParameterNode) -> None:
        del tree.get_child("outer.inner").metadata["calculated"]

    system, reformed = PassingSystem(), PassingSystem(reform=reform_that(edit))

    # The function's values are twice the index, and the law's first value stays.
    assert yearly(system, "outer.inner.amount", range(2024, 2027)) == [1, 4, 8]
    assert yearly(reformed, "outer.inner.amount", range(2024, 2027)) == [1, 2, 4]


def test_laws_removal_stays_after_a_reform_edits_a_law_value_in_place():
    law = {"2024-01-01": 5, "2027-01-01": None}
    system_class = system_of(
        {
            "index": {"values": DOUBLING},
            "ending": calculated("double_until_removal", "index", law=law),
        }
    )

    def edit(parameters: ParameterNode) -> None:
        ending = parameters.children["ending"]
        assert isinstance(ending, Parameter)
        ending.values_list[-1].value = 7

    reformed = system_class(reform=reform_that(edit))

    assert yearly(reformed, "ending", range(2024, 2030)) == [7, 4, 8, 0, 0, 0]
    stated = parameter_of(reformed, "ending").stated_values
    assert [entry.value for entry in stated] == [None, 7]


def test_values_copied_to_the_first_date_give_no_growth():
    """A new build grows before it copies first values, and so does a reform."""
    system_class = system_of(
        {
            "index": {"values": DOUBLING},
            "doubled": calculated("double_each_year", "index"),
            "amount": {"values": {"2016-01-01": 1}},
        },
        first_parameter_instant="2015-01-01",
    )
    # The index's first value is from 2024, so nothing grows from 2020.
    reform = {
        "index": {"2025-01-01": 100},
        "amount": {"2020-01-01": {"value": 50, "indexing": WITH_INDEX}},
    }

    built_with_it = system_class(reform=reform)
    # from_dict's annotation says it returns a reform, and it returns the class.
    applied_later = cast("Any", Reform.from_dict(reform))(system_class())

    for system in (built_with_it, applied_later):
        assert yearly(system, "index", range(2023, 2026)) == [1, 1, 100]
        assert yearly(system, "amount", range(2019, 2028)) == [1] + [50] * 8
    doubled = yearly(built_with_it, "doubled", range(2023, 2026))
    assert doubled == [None, 2, 200]


@pytest.mark.parametrize(
    "law",
    [{"2020-01-01": 0, "2028-01-01": 50}, {"2028-01-01": 50}],
    ids=["0 at the start", "no value at the start"],
)
def test_value_stays_fixed_where_current_law_has_none_to_grow_from(law):
    system_class = system_of({"credit": {"values": law}})

    reformed = system_class(
        reform={"credit": {"2026-01-01": {"value": 100, "indexing": {}}}}
    )

    assert yearly(reformed, "credit", range(2026, 2031)) == [100] * 5


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        ("baseline.gov.base", [1, 100, 200, 50_000, 50_000]),
        ("gov.base", [1, 100, 200, 400, 800]),
    ],
)
def test_change_in_a_copied_subtree_is_indexed_with_the_copys_index(changed, expected):
    """policyengine-uk's tree holds a copy of ``gov`` under ``baseline``."""
    gov = {
        "gov.base": {"values": DOUBLING},
        "gov.index": {
            "values": {"2024-01-01": 10},
            "metadata": {"uprating": "gov.base"},
        },
        "gov.amount": {"values": {"2024-01-01": 1}},
    }

    class CopyingSystem(system_of(gov)):
        def load_parameters(self, path_to_yaml_dir: str) -> None:
            super().load_parameters(path_to_yaml_dir)
            copy = ParameterNode("baseline", data={})
            copied = tree(gov).children["gov"]
            assert isinstance(copied, ParameterNode)
            copy.add_child("gov", copied)
            assert self.parameters is not None
            self.parameters.add_child("baseline", copy)

    indexing = {"index": {"parameter": "gov.index"}}
    reformed = CopyingSystem(
        reform={
            "baseline.gov.amount": {"2025-01-01": {"value": 100, "indexing": indexing}},
            changed: {"2027-01-01": 1000},
        }
    )

    assert yearly(reformed, "baseline.gov.amount", range(2024, 2029)) == expected


def test_reform_of_a_built_system_sets_only_its_own_values():
    """Only a reform given when a system is built is followed to what depends on it."""
    system_class = system_of(
        {
            "index": {"values": DOUBLING},
            "grown": {"values": {"2024-01-01": 1}, "metadata": {"uprating": "index"}},
            "doubled": calculated("double", "index"),
        }
    )
    simulation = Simulation(
        tax_benefit_system=system_class(),
        situation=ONE_PERSON,
        reform=Reform.from_dict({"index": {"2025-01-01": 100}}),
    )

    system = simulation.tax_benefit_system

    assert yearly(system, "index", range(2024, 2027)) == [1, 100, 100]
    assert yearly(system, "grown", range(2024, 2027)) == [1, 2, 4]
    assert yearly(system, "doubled", range(2024, 2027)) == [2, 4, 8]


def test_dependents_include_a_value_that_a_reform_indexes():
    system_class = system_of(
        {"index": {"values": DOUBLING}, "amount": {"values": {"2024-01-01": 1}}}
    )
    reformed = system_class(
        reform={"amount": {"2025-01-01": {"value": 3, "indexing": WITH_INDEX}}}
    )
    assert reformed.parameters is not None

    dependencies = ParameterDependencies(reformed.parameters)

    assert dependencies.dependents(["amount"]) == ["amount"]
    assert dependencies.dependents(["index"]) == ["amount"]


def test_country_packages_read_an_indexed_dictionary_reform_as_given():
    """policyengine-uk reads the class's name and what ``apply`` holds."""
    parameter_values = {"amount": {"2025-01-01": {"value": 3, "indexing": WITH_INDEX}}}
    given = deepcopy(parameter_values)
    reform: Any = Reform.from_dict(parameter_values)
    system_class = system_of(
        {"index": {"values": DOUBLING}, "amount": {"values": {"2024-01-01": 1}}}
    )

    reformed = system_class(reform=reform)

    assert yearly(reformed, "amount", range(2024, 2028)) == [1, 3, 6, 12]
    assert reform.__qualname__ == "Reform.from_dict.<locals>.reform"
    assert reform.apply.__module__ == Reform.__module__
    held = inspect.getclosurevars(reform.apply).nonlocals
    assert held["parameter_values"] is reform.parameter_values is parameter_values
    assert parameter_values == given


#: Reforms that core refuses, and what the error says about each.
REFUSED = {
    "an index that doesn't exist": (
        {"value": 5, "indexing": {"index": {"parameter": "missing"}}},
        "Could not find the parameter missing",
    ),
    "an index that is a folder": (
        {"value": 5, "indexing": {"index": {"parameter": "folder"}}},
        "amount is indexed with 'folder', which is not a parameter",
    ),
    "its own path": (
        {"value": 5, "indexing": {"index": {"parameter": "amount"}}},
        "A reform's values are indexed with each other: amount -> amount",
    ),
    "a value that isn't a number": (
        {"value": True, "indexing": WITH_INDEX},
        "Only a number can be indexed, and amount is set to True",
    ),
    "an unknown key": (
        {"value": 5, "index": "index"},
        "A value of 'amount' takes only `value` and `indexing`, not `index`",
    ),
    "a rule that isn't valid": (
        {"value": 5, "indexing": {"parameter": "index"}},
        "Failed to read the `indexing` of a value of 'amount'",
    ),
    "growth in the first year from an amount it doesn't state": (
        {"value": 5, "indexing": {"grow_from": {"base": {"first_year": 2025}}}},
        "`first_year` 2025 isn't after the change's year, 2025, and no `value`",
    ),
    "growth in the first year from that year's own amount": (
        {
            "value": 5,
            "indexing": {"grow_from": {"base": {"value": 5, "first_year": 2025}}},
        },
        "`period` 2025 isn't before the first year grown, 2025",
    ),
    "another amount than its base": (
        {
            "value": 5,
            "indexing": {"grow_from": {"base": {"value": 6, "first_year": 2026}}},
        },
        "`value` 6 isn't the value the reform sets, 5; leave it out",
    ),
    "another amount than the base it had grown from": (
        {
            "value": 5,
            "indexing": {
                "grow_from": {"base": {"period": 2024, "value": 6, "first_year": 2025}}
            },
        },
        "`value` 6 isn't the value the reform sets, 5; give the same amount for both",
    ),
}


@pytest.mark.parametrize(("value", "message"), REFUSED.values(), ids=REFUSED.keys())
def test_indexed_value_is_refused_and_nothing_applies(value, message):
    system = system_of(
        {
            "index": {"values": DOUBLING},
            "amount": {"values": {"2024-01-01": 1}},
            "folder.child": {"values": {"2024-01-01": 1}},
            "first": {"values": {"2024-01-01": 1}},
        }
    )()
    reform = Reform.from_dict(
        {"first": {"2025-01-01": 2}, "amount": {"2025-01-01": value}}
    )
    simulation = Simulation(tax_benefit_system=system, situation=ONE_PERSON)

    with pytest.raises(ValueError, match=re.escape(message)):
        simulation.apply_reform(reform)

    unchanged = simulation.tax_benefit_system
    assert yearly(unchanged, "first", range(2024, 2026)) == [1, 1]
    assert yearly(unchanged, "amount", range(2024, 2026)) == [1, 1]


def test_change_takes_a_rule_and_a_start_date():
    rule = UpratingRule.from_dict(WITH_INDEX)

    with pytest.raises(TypeError, match=r"UpratingRule\.from_dict reads one"):
        ParameterChange(
            "amount", "2025-01-01", value=5, indexing=cast("Any", WITH_INDEX)
        )
    with pytest.raises(ValueError, match="no first year to index from"):
        ParameterChange("amount", "0000-01-01", value=5, indexing=rule)
