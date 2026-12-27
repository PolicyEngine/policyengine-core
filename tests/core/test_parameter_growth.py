"""Growth with an index in the four-part structure, and calculated parameters."""

import importlib
import json
import logging
import re
from pathlib import Path

import pytest

from policyengine_core import CoreDeprecationWarning
from policyengine_core.country_template.entities import entities as country_entities
from policyengine_core.parameters import (
    CalculationInputs,
    Parameter,
    ParameterNode,
    ParameterParsingError,
    ParameterScale,
    interpolate_parameters,
    propagate_parameter_metadata,
    uprate_parameters,
)
from policyengine_core.periods import instant
from policyengine_core.reforms import Reform
from policyengine_core.taxbenefitsystems import TaxBenefitSystem

INDEXING = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "indexing_examples.json").read_text()
)
FUNCTIONS = "tests.core.test_parameter_growth"


def tree(**parameters) -> ParameterNode:
    """Return a tree of parameters whose files are in the package of this test."""
    root = ParameterNode(data={})
    for name, data in parameters.items():
        root.add_child(name, Parameter(name, data, file_path=__file__))
    return root


def values_of(root: ParameterNode, name: str) -> dict:
    parameter = root.children[name]
    assert isinstance(parameter, Parameter)
    return {entry.instant_str: entry.value for entry in reversed(parameter.values_list)}


def double(inputs):
    """Return twice the first declared input, on each of its dates."""
    path = inputs.arguments["of"]
    return {entry.date: entry.value * 2 for entry in inputs.input_values(path)}


def double_until_removal(inputs):
    """Return twice the ``source`` input, and 0 from the parameter's own removal on."""
    removal = next((own.date for own in inputs.own_values if own.value is None), "9999")
    return {
        entry.date: 0 if entry.date >= removal else entry.value * 2
        for entry in inputs.input_values("source")
    }


def one_day_twice(inputs):
    """Return two values for one day, written in two ways."""
    return {2025: inputs.arguments["first"], "2025-01-01": 2}


def no_date(inputs):
    """Return a value without a date."""
    return {None: len(inputs.own_values)}


@pytest.mark.parametrize(
    "example",
    INDEXING["examples"],
    ids=[example["name"] for example in INDEXING["examples"]],
)
def test_indexing_matches_app_examples(example):
    growth = importlib.import_module("policyengine_core.parameters.growth")
    index_name = example["indexing"]["index"]["parameter"]
    is_current_law = index_name == "current_law"
    parameter = Parameter(
        "amount",
        {
            "values": example["index_values"]
            if is_current_law
            else {f"{example['start_year']}-01-01": 0}
        },
    )
    index = (
        parameter if is_current_law else Parameter(index_name, example["index_values"])
    )

    calculated = importlib.import_module("policyengine_core.parameters.calculated")
    start = f"{example['start_year']}-01-01"
    month, day = INDEXING["index_reading_days"][example["country"]]

    grown = growth.grow_reform_value(
        growth.UpratingRule.from_dict(example["indexing"]),
        parameter,
        index,
        calculated.DatedValue(start, example["value"]),
        reading_day=(month, day),
    )

    reformed = Parameter("reformed", {start: example["value"], **grown})
    assert {year: reformed(f"{year}-01-01") for year in example["values"]} == example[
        "values"
    ]
    assert set(grown) <= {f"{year}-01-01" for year in example["values"]}


@pytest.mark.parametrize(
    "current_law",
    [{"2020-01-01": 0, "2028-01-01": 50}, {"2028-01-01": 50}],
    ids=["0 at the start", "no value at the start"],
)
def test_value_stays_fixed_without_an_index_level_to_grow_from(current_law):
    """App v3's ``grownIntervals`` returns the fixed value in both cases."""
    growth = importlib.import_module("policyengine_core.parameters.growth")
    calculated = importlib.import_module("policyengine_core.parameters.calculated")
    parameter = Parameter("amount", {"values": current_law})

    grown = growth.grow_reform_value(
        growth.UpratingRule.from_dict({}),
        parameter,
        parameter,
        calculated.DatedValue("2026-01-01", 100),
    )

    assert grown == {}


#: Metadata that rounds down to a multiple of 50, each in another form.
DOWN_TO_FIFTIES = {"type": "downwards", "interval": 50}
DECLARED_ROUNDINGS = {
    "the structure": {
        "uprating": {"index": {"parameter": "index"}, "rounding": DOWN_TO_FIFTIES}
    },
    "a start between law values": {
        "uprating": {
            "parameter": "index",
            "start_instant": "2023-06-01",
            "rounding": DOWN_TO_FIFTIES,
        }
    },
    "a cadence with a first date": {
        "uprating": {
            "parameter": "index",
            "at_defined_interval": {
                "start": "0001-01-01",
                "end": "0002-01-01",
                "enactment": "0002-04-01",
                "effective": "2023-04-01",
            },
            "rounding": DOWN_TO_FIFTIES,
        }
    },
    "its own rate": {"uprating": {"parameter": "self", "rounding": DOWN_TO_FIFTIES}},
    "its own rate, calculated": {
        "calculated": {
            "function": "policyengine_core.parameters.calculations:grow_at_own_rate",
            "arguments": {"rounding": DOWN_TO_FIFTIES},
        }
    },
}


@pytest.mark.parametrize(
    "metadata", DECLARED_ROUNDINGS.values(), ids=DECLARED_ROUNDINGS.keys()
)
def test_indexed_value_takes_the_rounding_of_the_file(metadata):
    growth = importlib.import_module("policyengine_core.parameters.growth")
    calculated = importlib.import_module("policyengine_core.parameters.calculated")
    values = {"2023-01-01": 1000, "2024-01-01": 1000}

    grown = growth.grow_reform_value(
        growth.UpratingRule.from_dict({"index": {"parameter": "index"}}),
        Parameter("amount", {"values": values, "metadata": metadata}),
        Parameter("index", {"2026-01-01": 1, "2027-01-01": 2}),
        calculated.DatedValue("2026-01-01", 1040),
    )

    assert grown == {"2027-01-01": 2050.0}


def test_calculated_parameter_order():
    root = tree(
        # Names in the opposite order of the dependencies, as the order without them
        # follows the names.
        a_grown={
            "values": {"2025-01-01": 10},
            "metadata": {"uprating": "b_calculated"},
        },
        b_calculated={
            "values": {"2020-01-01": None},
            "metadata": {
                "calculated": {
                    "function": f"{FUNCTIONS}:double",
                    "inputs": ["c_grown"],
                    "arguments": {"of": "c_grown"},
                }
            },
        },
        c_grown={
            "values": {"2025-01-01": 100},
            "metadata": {"uprating": "d_index"},
        },
        d_index={"values": {"2025-01-01": 1, "2026-01-01": 1.5}},
    )

    uprate_parameters(root)

    assert values_of(root, "c_grown") == {"2025-01-01": 100, "2026-01-01": 150}
    assert values_of(root, "b_calculated") == {
        "2020-01-01": None,
        "2025-01-01": 200,
        "2026-01-01": 300,
    }
    assert values_of(root, "a_grown") == {"2025-01-01": 10, "2026-01-01": 15}


def test_calculated_parameter_cycle_is_refused():
    def calculated_from(name):
        return {
            "values": {"2025-01-01": 1},
            "metadata": {
                "calculated": {
                    "function": f"{FUNCTIONS}:double",
                    "inputs": [name],
                    "arguments": {"of": name},
                }
            },
        }

    root = tree(
        first=calculated_from("second"),
        second={"values": {"2025-01-01": 1}, "metadata": {"uprating": "third"}},
        third=calculated_from("first"),
        outside=calculated_from("first"),
    )

    with pytest.raises(ValueError, match=r"first -> second -> third -> first$"):
        uprate_parameters(root)


def test_calculated_values_fill_the_dates_without_a_law_value():
    root = tree(
        source={
            "values": {
                "2024-01-01": 1,
                "2025-01-01": 2,
                "2026-01-01": 3,
                "2027-01-01": 4,
            }
        },
        doubled={
            "values": {"2024-01-01": 100, "2026-01-01": 300, "2027-01-01": None},
            "metadata": {
                "calculated": {
                    "function": f"{FUNCTIONS}:double",
                    "inputs": ["source"],
                    "arguments": {"of": "source"},
                }
            },
        },
    )

    uprate_parameters(root)

    assert values_of(root, "doubled") == {
        "2024-01-01": 100,
        "2025-01-01": 4,
        "2026-01-01": 300,
        "2027-01-01": 8,
    }


def test_function_can_pass_on_the_date_of_a_files_all_time_value():
    """A file can date a value year 0, which the calendar doesn't have."""
    root = tree(
        source={"values": {"0000-01-01": 1, "2026-01-01": 2}},
        doubled={
            "values": {"2026-01-01": None},
            "metadata": {
                "calculated": {
                    "function": f"{FUNCTIONS}:double",
                    "inputs": ["source"],
                    "arguments": {"of": "source"},
                }
            },
        },
    )

    uprate_parameters(root)

    assert values_of(root, "doubled") == {"0000-01-01": 2, "2026-01-01": 4}


def test_function_can_read_an_input_on_the_date_of_an_all_time_value():
    """The guide's own example reads each input on every date that one of them has."""
    source = Parameter("source", {"0000-01-01": 1, "2026-01-01": 2})
    inputs = CalculationInputs(path="calculated", parameters={"source": source})

    read = {
        entry.date: inputs("source", entry.date)
        for entry in inputs.input_values("source")
    }

    assert read == {"0000-01-01": 1, "2026-01-01": 2}


def test_calculation_run_again_still_reads_its_own_removal():
    root = tree(
        source={"values": {"2024-01-01": 1, "2026-01-01": 2, "2027-01-01": 3}},
        doubled={
            "values": {"2024-01-01": 5, "2026-01-01": None},
            "metadata": {
                "calculated": {
                    "function": f"{FUNCTIONS}:double_until_removal",
                    "inputs": ["source"],
                }
            },
        },
    )
    expected = {"2024-01-01": 5, "2026-01-01": 0, "2027-01-01": 0}

    uprate_parameters(root)
    assert values_of(root, "doubled") == expected

    copied = root.clone()
    uprate_parameters(copied)
    assert values_of(copied, "doubled") == expected


def test_law_none_counts_as_no_value_where_the_function_has_none_either():
    root = tree(
        source={"values": {"2024-01-01": 1, "2026-01-01": 3}},
        doubled={
            # The first date is before any value; the function gives none in 2027.
            "values": {"2020-01-01": None, "2025-01-01": 7, "2027-01-01": None},
            "metadata": {
                "calculated": {
                    "function": f"{FUNCTIONS}:double",
                    "inputs": ["source"],
                    "arguments": {"of": "source"},
                }
            },
        },
    )

    uprate_parameters(root)

    doubled = root.children["doubled"]
    assert isinstance(doubled, Parameter)
    values = [doubled(f"{year}-01-01") for year in (2020, 2024, 2025, 2026, 2027, 2030)]
    assert values == [None, 2, 7, 6, 6, 6]


#: Arguments of ``grow_at_own_rate`` for a parameter with a value in 2024 and in 2025,
#: and what the error says about each.
RATE_REFUSED = {
    "no value a year before": (
        {"from": "2019-01-01"},
        "has no value on 2019-01-01, from which its own rate is measured",
    ),
    "a rounding without an interval": (
        {"rounding": {"type": "nearest"}},
        "its rounding interval None isn't a positive number",
    ),
    "a rounding setting that it lacks": (
        {"rounding": {"type": "nearest", "interval": 1, "halves": "up"}},
        "it doesn't take `halves`",
    ),
    "no value at the end of the rate's years": (
        {"from": "2024-01-01", "to": "2020-01-01"},
        "has no value on 2020-01-01, to which its own rate is measured",
    ),
    "years to measure the rate over": (
        {"from": "2025-01-01", "to": "2025-07-01"},
        "`from` 2025-01-01 and `to` 2025-07-01 are in one year",
    ),
    "a number as text": ({"number": "5"}, "`number` '5' isn't a whole number"),
}


@pytest.mark.parametrize(
    ("arguments", "message"), RATE_REFUSED.values(), ids=RATE_REFUSED.keys()
)
def test_growth_at_its_own_rate_is_refused(arguments, message):
    root = tree(
        amount={
            "values": {"2024-01-01": 100, "2025-01-01": 110},
            "metadata": {
                "calculated": {
                    "function": (
                        "policyengine_core.parameters.calculations:grow_at_own_rate"
                    ),
                    "arguments": arguments,
                }
            },
        }
    )

    with pytest.raises(ValueError, match=re.escape(message)) as refusal:
        uprate_parameters(root)

    assert "Failed to calculate amount" in str(refusal.value)


def test_last_value_of_0_grows_with_no_earlier_value_for_its_rate():
    function = "policyengine_core.parameters.calculations:grow_at_own_rate"
    calculated = {"function": function, "arguments": {"number": 2}}
    root = tree(
        amount={"values": {"2025-01-01": 0}, "metadata": {"calculated": calculated}}
    )

    uprate_parameters(root)

    assert values_of(root, "amount") == dict.fromkeys(
        ("2025-01-01", "2026-01-01", "2027-01-01"), 0
    )


def test_component_with_its_own_function_takes_no_growth_from_its_scale():
    """The scale's rule is a default, which a component's own metadata replaces."""
    levels = {"2020-01-01": 1, "2021-01-01": 2, "2022-01-01": 3}
    scale = {
        "brackets": [
            {
                "threshold": {"2020-01-01": 10},
                "amount": {
                    "values": {"2020-01-01": 100, "2021-01-01": 110},
                    "metadata": {
                        "calculated": {
                            "function": (
                                "policyengine_core.parameters.calculations:"
                                "grow_at_own_rate"
                            ),
                            "arguments": {"number": 1},
                        }
                    },
                },
            }
        ],
        "metadata": {"uprating": "index", "uprate_thresholds": True},
    }
    root = ParameterNode(data={"index": {"values": levels}, "scale": scale})

    uprate_parameters(root)

    parameters = {
        parameter.name: parameter
        for parameter in root.get_descendants()
        if isinstance(parameter, Parameter)
    }
    threshold = parameters["scale[0].threshold"]
    assert [threshold(date) for date in levels] == [10, 20, 30]
    assert parameters["scale[0].amount"]("2022-01-01") == pytest.approx(121)


def test_parameter_with_its_own_function_takes_no_growth_from_its_folder():
    """A function takes the place of the growth that a folder gives its parameters."""
    grow_at_own_rate = "policyengine_core.parameters.calculations:grow_at_own_rate"
    calculated = {"function": grow_at_own_rate, "arguments": {"number": 1}}
    values = {"2020-01-01": 100, "2021-01-01": 110}
    folder = {
        "metadata": {
            "propagate_metadata_to_children": True,
            "interpolation": {"interval": "year"},
            "uprating": "index",
            "unit": "year",
        },
        "calculated": {"values": values, "metadata": {"calculated": calculated}},
        "grown": {"values": values},
        # The folder inside gives its parameters a function.
        "inside": {
            "metadata": {
                "propagate_metadata_to_children": True,
                "calculated": calculated,
            },
            "calculated": {"values": values},
        },
    }
    index = {"values": {"2021-01-01": 1, "2022-01-01": 2}}
    root = ParameterNode(data={"index": index, "folder": folder})

    uprate_parameters(interpolate_parameters(propagate_parameter_metadata(root)))

    parameters = {
        parameter.name: parameter
        for parameter in root.get_descendants()
        if isinstance(parameter, Parameter)
    }
    for path in ("folder.calculated", "folder.inside.calculated"):
        assert parameters[path]("2022-01-01") == pytest.approx(121)
        assert parameters[path].metadata["unit"] == "year"
    assert parameters["folder.grown"]("2022-01-01") == 220


@pytest.mark.parametrize(
    "holder", ["the scale", "a bracket", "an amount's override", "a base's override"]
)
def test_calculated_block_on_a_scale_is_refused(holder):
    calculated = {"calculated": {"function": f"{FUNCTIONS}:double"}}
    bracket_metadata = {
        "the scale": {},
        "a bracket": calculated,
        "an amount's override": {"amount": calculated},
        "a base's override": {"base": calculated},
    }
    data = {
        "brackets": [
            {
                "threshold": {"2025-01-01": 0},
                "amount": {"2025-01-01": 5},
                "metadata": bracket_metadata[holder],
            }
        ],
        "metadata": calculated if holder == "the scale" else {},
    }

    with pytest.raises(ParameterParsingError, match="`calculated`") as refusal:
        ParameterScale("credit", data, __file__)

    assert __file__ in str(refusal.value)


#: Blocks that core refuses, and what the error says about each.
REFUSED = {
    "a module that doesn't exist": (
        {"function": "tests.core.missing_module:double"},
        "tests.core.missing_module",
    ),
    "a value without a date": (
        {"function": f"{FUNCTIONS}:no_date"},
        f"{FUNCTIONS}:no_date returned a value for None, which isn't a date",
    ),
    "two values for one day": (
        {"function": f"{FUNCTIONS}:one_day_twice", "arguments": {"first": 1}},
        f"{FUNCTIONS}:one_day_twice returned two values for 2025-01-01",
    ),
    "an interval that doesn't exist": (
        {
            "function": "policyengine_core.parameters.calculations:grow_at_own_rate",
            "arguments": {"interval": "week"},
        },
        "`interval` 'week' isn't one of `year`, `month` and `day`",
    ),
    "a function in another package": (
        {"function": "json:loads"},
        "json:loads is neither in the package that owns the parameter's file",
    ),
    "a function that doesn't exist": (
        {"function": f"{FUNCTIONS}:triple"},
        f"{FUNCTIONS} has no function `triple`",
    ),
    "no module": ({"function": "double"}, "isn't written `module:name`"),
    "an unknown key": (
        {"function": f"{FUNCTIONS}:double", "input": ["source"]},
        "takes only `function`, `inputs` and `arguments`, not `input`",
    ),
    "an input that doesn't exist": (
        {"function": f"{FUNCTIONS}:double", "inputs": ["missing"]},
        "missing",
    ),
}


@pytest.mark.parametrize(
    ("calculated", "message"), REFUSED.values(), ids=REFUSED.keys()
)
def test_calculated_block_is_refused(calculated, message):
    root = tree(
        doubled={
            "values": {"2024-01-01": 1, "2025-01-01": None},
            "metadata": {"calculated": calculated},
        },
        source={"values": {"2025-01-01": 1}},
    )

    with pytest.raises(ValueError, match=re.escape(message)) as refusal:
        uprate_parameters(root)

    assert "doubled" in str(refusal.value)


def test_calculated_and_uprating_metadata_together_are_refused():
    root = tree(
        doubled={
            "values": {"2025-01-01": 1},
            "metadata": {
                "calculated": {"function": f"{FUNCTIONS}:double"},
                "uprating": "source",
            },
        },
        source={"values": {"2025-01-01": 1}},
    )

    with pytest.raises(ValueError, match="both `calculated` and `uprating`"):
        uprate_parameters(root)


def test_dependents_come_in_dependency_order():
    growth = importlib.import_module("policyengine_core.parameters.growth")
    calculated = {
        "calculated": {"function": f"{FUNCTIONS}:double", "inputs": ["z_index"]}
    }
    dependencies = growth.ParameterDependencies(
        tree(
            a_grown={
                "values": {"2025-01-01": None},
                "metadata": {"uprating": "b_calculated"},
            },
            b_calculated={"values": {"2025-01-01": None}, "metadata": calculated},
            c_grown={
                "values": {"2025-01-01": None},
                "metadata": {"uprating": "z_index"},
            },
            other={"values": {"2025-01-01": None}},
            z_index={"values": {"2025-01-01": None}},
        )
    )

    assert dependencies.dependents(["z_index"]) == [
        "b_calculated",
        "a_grown",
        "c_grown",
    ]
    # A changed function's own changes may be what it follows, so it runs again. A
    # parameter that grows with an index doesn't grow again from its own change.
    assert dependencies.dependents(["b_calculated"]) == ["b_calculated", "a_grown"]
    assert dependencies.dependents(["c_grown", "other"]) == []
    with pytest.raises(ValueError, match="No parameter has the path missing"):
        dependencies.dependents(["missing"])


def test_system_gives_the_reading_day_that_a_file_leaves_out(tmp_path):
    (tmp_path / "prices.yaml").write_text(
        "{2024-01-01: 100, 2024-03-01: 200, 2025-01-01: 300, 2025-03-01: 500}"
    )
    (tmp_path / "amount.yaml").write_text(
        "values: {2024-01-01: 10}\n"
        "metadata: {uprating: {index: {parameter: prices, read: {}}}}\n"
    )

    class JanuarySystem(TaxBenefitSystem):
        entities = country_entities
        parameters_dir = tmp_path

    class AprilSystem(JanuarySystem):
        index_reading_day = (4, 30)

    class ReadingReform(Reform):
        def apply(self):
            """Change nothing."""

    january, april = JanuarySystem(), AprilSystem()
    january_2025 = instant("2025-01-01")
    assert january_2025 is not None
    assert january.get_parameters_at_instant(january_2025)["amount"] == 30
    assert april.get_parameters_at_instant(january_2025)["amount"] == 25
    assert ReadingReform(april).index_reading_day == (4, 30)


def system_with(folder: Path, **metadata) -> type[TaxBenefitSystem]:
    """Return a system class with an index, and an amount for each metadata."""
    (folder / "prices.yaml").write_text("{2024-01-01: 100, 2025-01-01: 110}")
    for name, uprating in metadata.items():
        content = {"values": {"2024-01-01": 10}, "metadata": {"uprating": uprating}}
        (folder / f"{name}.yaml").write_text(json.dumps(content))

    class SmallSystem(TaxBenefitSystem):
        entities = country_entities
        parameters_dir = str(folder)

    return SmallSystem


def test_todays_uprating_forms_warn(tmp_path, caplog):
    amounts = {f"amount_{number}": {"parameter": "prices"} for number in range(7)}
    build = system_with(tmp_path, **amounts)
    caplog.set_level(logging.INFO, logger="policyengine_core")

    with pytest.warns(CoreDeprecationWarning) as warned:
        build()

    (warning,) = warned
    assert "An older form of `uprating` metadata" in str(warning.message)
    # The code that builds the system, not core's, has the files.
    assert warning.filename == __file__
    (message,) = caplog.messages
    first_files = ", ".join(
        str(tmp_path / f"amount_{number}.yaml") for number in range(5)
    )
    assert message.endswith(f"metadata: 7. First: {first_files}")


def test_the_four_parts_and_a_plain_path_give_no_warning(tmp_path, recwarn):
    system_with(tmp_path, plain="prices", parts={"index": {"parameter": "prices"}})()

    assert not [w for w in recwarn if issubclass(w.category, CoreDeprecationWarning)]
