from datetime import date

import numpy as np
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.enums import Enum, EnumArray
from policyengine_core.errors import SituationParsingError
from policyengine_core.errors.read_only_simulation_error import ReadOnlySimulationError
from policyengine_core.holders import (
    Holder,
    set_input_dispatch_by_period,
    set_input_divide_by_period,
)
from policyengine_core.holders.helpers import get_stored_input
from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import MONTH, YEAR, period
from policyengine_core.populations import Population
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import Variable
from policyengine_core.variables.helpers import get_neutralized_variable

# The country-package smoke job installs no dev dependencies.
hypothesis = pytest.importorskip("hypothesis")
st = hypothesis.strategies


class Choice(Enum):
    empty = "Empty"
    yes = "Yes"


def double(holder, period, array):
    set_input_dispatch_by_period(holder, period, array * 2)


def formula(person, period, parameters):
    return person.filled_array(7)


def a_year_older(person, period, parameters):
    return person("age", period) + 1


system = CountryTaxBenefitSystem()


def register(
    name,
    value_type,
    helper=set_input_dispatch_by_period,
    entity=entities.Person,
    definition_period=MONTH,
    **attrs,
):
    system.add_variable(
        type(
            name,
            (Variable,),
            dict(
                value_type=value_type,
                entity=entity,
                definition_period=definition_period,
                label=name,
                set_input=helper,
                **attrs,
            ),
        )
    )


register("flag", bool)
register("amount", float, set_input_divide_by_period)
register("bill", float, set_input_divide_by_period, entities.Household)
register("choice", Enum, possible_values=Choice, default_value=Choice.empty)
register("day", date, default_value=date(1980, 1, 1))
register("word", str)
register("custom", int, double, formula=formula)
register("formulaic", int, formula=formula)
register("older", int, None, formula=a_year_older)
register("ended", float, set_input_divide_by_period, end="2026-12-31")
register("yearly", float, set_input_divide_by_period, definition_period=YEAR)
register(
    "undivided",
    float,
    lambda holder, when, array: holder._set(when, array * 2),
    definition_period=YEAR,
)


def build(name, rows, builder=None, simulation=None, **extra):
    onto = {} if simulation is None else {"simulation": simulation}
    return (builder or SimulationBuilder()).build_from_dict(
        system,
        {
            "persons": {
                person: {name: values} if values else {}
                for person, values in rows.items()
            },
            "households": {
                "home": {"parents": list(rows)[:2], "children": list(rows)[2:]}
            },
            **extra,
        },
        **onto,
    )


months = [f"2026-{i:02}" for i in range(1, 13)]


@pytest.fixture
def carrying(monkeypatch):
    """Let a month with no input take the latest earlier one."""
    monkeypatch.setattr(system, "auto_carry_over_input_variables", True)


def at(text):
    found = period(text)
    assert found is not None
    return found


def read(sim, name, when):
    return np.asarray(sim.calculate(name, at(when))).tolist()


def stored(sim, name, when):
    return np.asarray(sim.get_array(name, at(when))).tolist()


def monthly(sim, name="amount"):
    return [read(sim, name, month) for month in months]


@pytest.mark.parametrize(
    ("name", "year", "month", "single", "share"),
    [
        ("flag", True, "2026-01", True, True),
        ("flag", True, "2026-06", True, True),
        ("amount", 1200, "2026-01", 50, 100),
    ],
)
def test_issue(name, year, month, single, share):
    sim = build(name, {"Ann": {"2026": year}, "Bob": {month: single}})
    # Ann repeats true or gets 1200 / 12. Bob gets the default outside his month.
    assert monthly(sim, name) == [
        [share, single if m == month else system.get_variable(name).default_value]
        for m in months
    ]


def test_three_schedules_in_reverse_order():
    sim = build(
        "amount",
        {
            "Bob": {"2026-01": 50},
            "Ann": {"2026": 1200},
            "Cal": {"2026": 1300, "2026-01": 200},
        },
    )
    # Ann gets 1200 / 12. Cal keeps January and gets (1300 - 200) / 11 after it.
    assert monthly(sim) == [[50, 100, 200]] + [[0, 100, 100]] * 11


def test_households():
    sim = build(
        "bill",
        {"Ann": {}, "Bob": {}},
        households={
            "a": {"parents": ["Ann"], "bill": {"2026": 120}},
            "b": {"parents": ["Bob"], "bill": {"2026-06": 8}},
        },
    )
    # 120 / 12 for a, only June's 8 for b.
    assert monthly(sim, "bill") == [[10, 8 if m == "2026-06" else 0] for m in months]


def test_span():
    span = "month:2026-01:3"
    sim = build("amount", {"Ann": {"2026": 1200}, "Bob": {span: 60}})
    # A month-unit span stays one stored input. Only 1200 / 12 fills single months.
    assert stored(sim, "amount", span) == [0, 60]
    assert monthly(sim) == [[100, 0]] * 12


@pytest.mark.parametrize(
    ("name", "value", "default"),
    [
        ("word", "hello", ""),
        ("day", "2001-01-01", date(1980, 1, 1)),
        ("choice", "yes", "empty"),
    ],
)
def test_dispatch(name, value, default):
    sim = build(name, {"Ann": {"2026": value}, "Bob": {"2026-01": value}})

    def values(month):
        result = sim.calculate(name, at(month))
        if isinstance(result, EnumArray):
            result = result.decode_to_str()
        return np.asarray(result).tolist()

    expected = date.fromisoformat(value) if name == "day" else value
    # Both supply January. Only Ann repeats the value after January.
    assert [values(m) for m in months] == [[expected, expected]] + [
        [expected, default]
    ] * 11


def test_uniform_contributors_keep_one_call(monkeypatch):
    calls = []

    def record(holder, period, array):
        calls.append((holder, array.tolist()))
        double(holder, period, array)

    monkeypatch.setattr(system.get_variable("custom"), "set_input", record)
    # Both people give the year and January. The missing row stays in the call.
    rows = {
        "Ann": {"2026": 3, "2026-01": 1},
        "Bob": {"2026": 4, "2026-01": 2},
        "Cal": {},
    }
    sim = build("custom", rows)
    assert calls == [(sim.get_holder("custom"), [3, 4, 0])]


def test_custom_and_unfilled_month():
    sim = build("custom", {"Ann": {"2026": 3}, "Bob": {"2026-01": 4, "2026-02": None}})
    # The custom handler doubles 3. Bob's null leaves the integer default.
    assert monthly(sim, "custom") == [[6, 4]] + [[6, 0]] * 11
    # Outside the year neither gives an input, so both get the formula constant.
    assert read(sim, "custom", "2027-01") == [7, 7]


def test_single_person_axis_keeps_month():
    axis = {"name": "amount", "period": "2026", "count": 2, "min": 1200, "max": 2300}
    sim = build("amount", {"Ann": {"2026-01": 100}}, axes=[[axis]])
    # Keep January, then divide (1200 or 2300) minus 100 by 11.
    assert monthly(sim) == [[100, 100]] + [[100, 200]] * 11


@pytest.mark.parametrize("grid", [False, True])
def test_axis(grid):
    axis = {
        "name": "amount",
        "period": "2026",
        "index": 0,
        "count": 2,
        "min": 1200,
        "max": 2400,
    }
    axes = [[axis]]
    if grid:
        axes.append(
            [{"name": "bill", "period": "2026", "count": 2, "min": 0, "max": 120}]
        )
    sim = build("amount", {"Ann": {}, "Bob": {"2026-01": 50}}, axes=axes)
    # Ann gets 1200 / 12 then 2400 / 12. Bob keeps 50 in both Januaries.
    expected = [[100, 50, 200, 50]] + [[100, 0, 200, 0]] * 11
    assert monthly(sim) == [row * (2 if grid else 1) for row in expected]


@pytest.mark.parametrize("index", [-1, 2, 4])
def test_axis_index_that_is_no_row(index):
    # Such an axis changes the last cell or none. Nobody gave its month, so it
    # is known for every row, as when nothing says who gave a value.
    odd = {"name": "amount", "period": "2026-01", "index": index, "count": 1}
    other = {"name": "bill", "period": "2026", "count": 2, "min": 0, "max": 120}
    sim = build(
        "amount",
        {"Ann": {"2026": 1100}, "Bob": {"2026": 2200}},
        axes=[[{**odd, "min": 0, "max": 0}], [other]],
    )
    assert monthly(sim) == [[0] * 4] + [[100, 200] * 2] * 11


def test_axis_index_of_none_is_the_first_record():
    axis = {"name": "amount", "period": "2026", "index": None, "count": 2}
    sim = build(
        "amount",
        {"Ann": {}, "Bob": {"2026-01": 50}},
        axes=[[{**axis, "min": 1200, "max": 2400}]],
    )
    assert monthly(sim) == [[100, 50, 200, 50]] + [[100, 0, 200, 0]] * 11


@pytest.mark.parametrize(
    ("month", "filled"), [("2026-01", [0, 50, 0, 50]), ("2026-02", [5, 6, 7, 8])]
)
def test_arrays_a_country_hook_stores_are_kept(monkeypatch, month, filled):
    expand = SimulationBuilder.expand_axes

    def fill_month(builder):
        # policyengine-us does this for one variable, after the axes expand.
        expand(builder)
        array = np.array(filled, dtype=np.float32)
        builder.input_buffer["amount"][month] = array

    monkeypatch.setattr(SimulationBuilder, "expand_axes", fill_month)
    axis = {
        "name": "amount",
        "period": "2026",
        "index": 0,
        "count": 2,
        "min": 1100,
        "max": 2200,
    }
    sim = build("amount", {"Ann": {}, "Bob": {"2026-01": 50}}, axes=[[axis]])
    # Nothing says who gave the hook's month. Even a zero there may be an answer.
    assert read(sim, "amount", month) == filled


def test_one_time_value_given_for_different_periods():
    people = {"Ann": {"ETERNITY": "2001-01-01"}, "Bob": {"2026": "1990-01-01"}}
    sim = build("birth", people)
    # Both dates are stored once, for all time. Neither replaces the other.
    assert read(sim, "birth", "2026-01") == [
        date(2001, 1, 1),
        date(1990, 1, 1),
    ]


def test_failed_build_keeps_who_gave_what():
    builder = SimulationBuilder()
    build("amount", {"Ann": {"2026": 1200}, "Bob": {"2026-01": 50}}, builder)
    with pytest.raises(SituationParsingError):
        build("flag", {"Ann": {"2026": "bad"}, "Bob": {}}, builder)
    # The builder still holds the first inputs, and still knows whose they are.
    sim = build("flag", {"Ann": {"2026": True}, "Bob": {}}, builder)
    assert monthly(sim) == [[100, 50]] + [[100, 0]] * 11


def test_failed_build_forgets_periods():
    builder = SimulationBuilder()
    with pytest.raises(SituationParsingError):
        build("amount", {"Ann": {"2026": 1200}, "Bob": {"2026-01": "bad"}}, builder)
    # Bob's year divides by 12. Ann's failed year must not absorb her January.
    sim = build("amount", {"Ann": {"2026-01": 50}, "Bob": {"2026": 1200}}, builder)
    assert monthly(sim) == [[50, 100]] + [[0, 100]] * 11


def test_emptied_buffer_forgets_who_gave_what():
    builder = SimulationBuilder()
    build("amount", {"Ann": {"2026": 1200}, "Bob": {"2026-01": 50}}, builder)
    builder.input_buffer = {}
    sim = build("amount", {"Ann": {"2026-01": 50}, "Bob": {"2026": 1200}}, builder)
    # Now Bob gives the year: 1200 / 12.
    assert monthly(sim) == [[50, 100]] + [[0, 100]] * 11


def test_amount_buffered_before_the_build_is_kept():
    builder = SimulationBuilder()
    builder.input_buffer["amount"] = {"2026-01": np.zeros(2)}
    sim = build("amount", {"Ann": {"2026": 1100}, "Bob": {"2026-01": 50}}, builder)
    # January's zeros came with no name, so Ann's may be an answer: 1100 / 11 after it.
    assert [row[0] for row in monthly(sim)] == [0] + [100] * 11


def test_amount_changed_in_the_buffer_is_kept():
    class Builder(SimulationBuilder):
        def finalize_variables_init(self, population):
            self.input_buffer["amount"]["2026"][1] = 600
            super().finalize_variables_init(population)

    sim = build("amount", {"Ann": {"2026": 1200}, "Bob": {"2026-01": 50}}, Builder())
    # As above: (600 - 50) / 11.
    assert [row[1] for row in monthly(sim)] == [50] * 12


def test_update_keeps_stored_months():
    sim = build("amount", {"Ann": {"2026-01": 50}, "Bob": {"2026-01": 60}})
    read(sim, "custom", "2026-01")
    build("amount", {"Ann": {"2026": 1150}, "Bob": {"2026-01": 5}}, simulation=sim)
    # Ann keeps January and gets (1150 - 50) / 11 after it. Bob replaces January.
    assert monthly(sim) == [[50, 5]] + [[100, 0]] * 11
    # A result the simulation had calculated is still a result, not an input.
    assert not sim.get_holder("custom")._is_input(at("2026-01"))


def test_country_notes_which_months_came_from_a_year(monkeypatch):
    set_input = Holder.set_input

    def note(holder, when, array, branch_name="default"):
        # policyengine-us notes the months of a yearly payment, which have no date.
        when = at(when)
        if (
            holder.variable.name != "amount"
            or holder.simulation is None
            or when.unit != YEAR
        ):
            return set_input(holder, when, array, branch_name)
        filled = [
            month
            for month in when.get_subperiods(MONTH)
            if get_stored_input(holder, month, branch_name) is None
        ]
        set_input(holder, when, array, branch_name)
        notes = holder.population.get_holder("flag")
        for month in filled:
            share = np.asarray(get_stored_input(holder, month, branch_name))
            set_input(notes, month, share > 0, branch_name)
        return None

    monkeypatch.setattr(Holder, "set_input", note)
    sim = build(
        "amount", {"Ann": {"2026": 1200}, "Bob": {"2026": 1200, "2026-07": 100}}
    )
    assert monthly(sim) == [[100, 100]] * 12
    # Only Bob gave a date, and only for July.
    assert monthly(sim, "flag") == [[True, m != "2026-07"] for m in months]


@pytest.mark.parametrize("name", ["amount", "bill", "flag"])
def test_inputs_are_not_replacements(name):
    # policyengine-us reads an input stored later than its month's first store
    # as one that replaced an earlier value.
    rows = {"Ann": {"2026": 1200}, "Bob": {"2026-01": 50, "2026-07": 0}}
    if name == "bill":
        sim = SimulationBuilder().build_from_dict(
            system,
            {
                "persons": {"Ann": {}, "Bob": {}},
                "households": {
                    "one": {"parents": ["Ann"], name: rows["Ann"]},
                    "two": {"parents": ["Bob"], name: rows["Bob"]},
                },
            },
        )
    else:
        sim = build(name, rows)
    first = sim._get_store_history()._first_stored[name]
    holder = sim.get_holder(name)
    assert set(first) == {at(month) for month in months}
    assert first == {when: holder._stored_sequence_number(when) for when in first}


def test_earlier_store_is_remembered():
    sim = build("amount", {"Ann": {"2026-01": 1}, "Bob": {"2026-01": 2}})
    first = sim._get_store_history()._first_stored["amount"][at("2026-01")]
    rows = {"Ann": {"2026": 1200}, "Bob": {"2026-01": 50}}
    assert build("amount", rows, simulation=sim) is sim
    # This time the inputs are replacements.
    assert sim._get_store_history()._first_stored["amount"][at("2026-01")] == first
    number = sim.get_holder("amount")._stored_sequence_number(at("2026-01"))
    assert number is not None
    assert number > first


def test_branch_input_drops_what_used_the_mixed_input():
    sim = build("amount", {"Ann": {"2026": 1200}, "Bob": {"2026-01": 50}})
    assert read(sim, "amount", "2026") == [1200, 50]
    branch = sim.get_branch("changed")
    branch.set_input("amount", at("2026-02"), [0, 25])
    assert read(branch, "amount", "2026") == [1100, 75]
    assert read(sim, "amount", "2026") == [1200, 50]


def test_handler_that_calculates(monkeypatch):
    def add_age(holder, when, array):
        age = holder.simulation.calculate("age", "2026-01")
        set_input_dispatch_by_period(holder, when, array + age)

    monkeypatch.setattr(system.get_variable("custom"), "set_input", add_age)
    sim = build("custom", {"Ann": {"2026": 3}, "Bob": {"2026-01": 4}})
    # Born in 1970 by default, both are 56. Bob's month needs no handler.
    assert monthly(sim, "custom") == [[59, 4]] + [[59, 0]] * 11
    # The simulation holds the ages it calculated, so replacing them on a branch
    # drops what used them.
    assert read(sim, "older", "2026-01") == [57, 57]
    branch = sim.get_branch("changed")
    branch.set_input("age", at("2026-01"), [10, 10])
    assert read(branch, "older", "2026-01") == [11, 11]


@pytest.mark.usefixtures("carrying")
def test_neutralized_variable_ignores_any_period(monkeypatch):
    ignored = get_neutralized_variable(system.get_variable("flag"))
    monkeypatch.setitem(system.variables, "flag", ignored)
    rows = {"Ann": {"2026-01-15": True}, "Bob": {"2026": True}}
    with pytest.warns(Warning, match="neutralized"):
        sim = build("flag", rows)
    assert monthly(sim, "flag") == [[False, False]] * 12


def test_yearly_variables():
    sim = build("yearly", {"Ann": {"2026": 1200}, "Bob": {"2026-01": 50}})
    # A month selects the year that starts there.
    assert read(sim, "yearly", "2026") == [1200, 50]
    sim = build("undivided", {"Ann": {"2026": 100}, "Bob": {"2026-03": 5}})
    # This handler doubles what it is given, once, and stores it as a month.
    assert stored(sim, "undivided", "2026-03") == [0, 10]
    assert stored(sim, "undivided", "2026") == [100, 0]


def test_end_date():
    rows = {"Ann": {"2026": 1200}, "Bob": {"2026-01": 50, "2027-01": 5}}
    sim = build("ended", rows)
    assert monthly(sim, "ended") == [[100, 50]] + [[100, 0]] * 11
    assert read(sim, "ended", "2027-01") == [0, 0]


def test_axis_with_a_person_in_no_household():
    sim = build(
        "amount",
        {"Ann": {}, "Bob": {}, "Cal": {}},
        households={
            "a": {"parents": ["Ann"], "bill": {"2026": 120}},
            "b": {"parents": ["Bob"], "bill": {"2026-06": 8}},
        },
        axes=[[{"name": "amount", "period": "2026", "count": 2, "min": 0, "max": 12}]],
    )
    # Cal gets a third household. Each copy has a's 120 / 12 and b's 8 in June.
    assert monthly(sim, "bill") == [
        [10, 8 if m == "2026-06" else 0, 0] * 2 for m in months
    ]


@pytest.mark.parametrize("copies", [1, 2])
def test_conflict_names_original_row(copies):
    axes = [[{"name": "bill", "period": "2026", "count": copies, "min": 0, "max": 12}]]
    # Twelve tens total 120, inconsistent with Bob's 121.
    with pytest.raises(SituationParsingError) as exc:
        build(
            "amount",
            {"Ann": {"2026": 120}, "Bob": {"2026": 121, **dict.fromkeys(months, 10)}},
            **({"axes": axes} if copies > 1 else {}),
        )
    assert "Inconsistent input" in exc.value.error["persons"]["Bob"]["amount"]["2026"]


def test_only_joined_inputs_remain():
    sim = build("amount", {"Ann": {"2026": 1200}, "Bob": {"2026-01": 50}})
    holder = sim.get_holder("amount")
    # One two-person array per month on the default branch.
    assert sorted((b, str(p)) for b, p in holder.get_known_branch_periods()) == [
        ("default", m) for m in months
    ]
    usage = holder.get_memory_usage()
    assert usage["nb_arrays"] == len(months)
    assert usage["total_nb_bytes"] == len(months) * 2 * usage["cell_size"]
    sim.make_read_only()
    with pytest.raises(ReadOnlySimulationError):
        holder.set_input(at("2026-01"), np.array([1, 2]))


@hypothesis.settings(max_examples=40, deadline=None)
@hypothesis.given(
    st.lists(
        st.dictionaries(
            st.sampled_from(["2026", *months]), st.integers(-500, 500), max_size=6
        ),
        min_size=2,
        max_size=3,
    )
)
def test_each_matches_alone(inputs):
    rows = dict(zip("ABC", inputs, strict=False))
    together = monthly(build("amount", rows))
    for i, (person, values) in enumerate(rows.items()):
        # A lone missing month and a missing row in a filled month both default to zero.
        alone = monthly(build("amount", {person: values}))
        assert [row[i] for row in together] == [row[0] for row in alone]


def test_update_compares_each_with_their_own_stored_months():
    sim = build("amount", {"Ann": {"2026": 1200}, "Bob": {}})
    # Bob has no year to match, though his stored months are zero.
    build("amount", {"Ann": {"2026": 1200}, "Bob": {"2027-01": 5}}, simulation=sim)
    assert monthly(sim) == [[100, 0]] * 12
    assert read(sim, "amount", "2027-01") == [0, 5]
    with pytest.raises(SituationParsingError, match="Ann"):
        build("amount", {"Ann": {"2026": 1300}, "Bob": {"2027-02": 5}}, simulation=sim)
    assert monthly(sim) == [[100, 0]] * 12


@pytest.mark.usefixtures("carrying")
@pytest.mark.parametrize(
    ("name", "year", "single", "share"),
    [
        ("flag", True, True, True),
        ("amount", 1200, 50, 100),
        # Alone, Bob's later months would come from the formula, which no array
        # can say. They keep his input, as they did before.
        ("formulaic", 5, 3, 5),
    ],
)
@pytest.mark.parametrize("first", ["2026-01", "2026-01-01", "2026-06", "2026-06-01"])
def test_later_months_carry_over(name, year, single, share, first):
    default = system.get_variable(name).default_value
    sim = build(name, {"Ann": {"2026": year}, "Bob": {first: single}})
    unset = months.index(first[:7])
    bob = [default] * unset + [single] * (12 - unset)
    assert monthly(sim, name) == [[share, value] for value in bob]


@pytest.mark.usefixtures("carrying")
def test_custom_handler_decides_the_later_months():
    sim = build("custom", {"Ann": {"2026": 5}, "Bob": {"2026-01": 3}})
    # The handler doubles a year, not a month. Bob's later months are unset.
    assert monthly(sim, "custom") == [[10, 3]] + [[10, 0]] * 11


@pytest.mark.usefixtures("carrying")
def test_span_carries_into_the_year():
    bob = {"month:2026-02:3": 90}
    sim = build("amount", {"Ann": {"2026": 1200}, "Bob": bob})
    # A span of months is one stored input, and carries over undivided.
    assert monthly(build("amount", {"Bob": bob})) == [[0]] + [[90]] * 11
    assert monthly(sim) == [[100, 0]] + [[100, 90]] * 11


@pytest.mark.usefixtures("carrying")
def test_a_month_someone_gave_alone_still_resets_the_others():
    months_only = {"Ann": {}, "Bob": {"2026-01": 50}, "Cal": {"2026-03": 7}}
    without = monthly(build("amount", months_only))
    rows = {**months_only, "Ann": {"2026": 1200}}
    # Bob and Cal have what they have when Ann gives nothing.
    assert monthly(build("amount", rows)) == [[100, *others] for _, *others in without]
    assert [row[1] for row in without] == [50, 50] + [0] * 10


@pytest.mark.usefixtures("carrying")
def test_carrying_starts_and_ends_with_the_longer_input():
    rows = {"Ann": {"2026": 1200}, "Bob": {"2025-12": 50}}
    sim = build("amount", rows)
    # As before: December's value doesn't enter a year that Ann filled.
    assert read(sim, "amount", "2025-12") == [0, 50]
    assert monthly(sim) == [[100, 0]] * 12


@pytest.mark.usefixtures("carrying")
def test_update_keeps_and_carries_stored_months():
    sim = build("flag", {"Ann": {"2026-02": False}, "Bob": {"2026-02": True}})
    build("flag", {"Ann": {"2026": True}, "Bob": {"2026-06": False}}, simulation=sim)
    # Each person's February lasts until the next month that person has.
    assert monthly(sim, "flag") == (
        [[True, False]] + [[False, True]] * 4 + [[False, False]] * 7
    )


@pytest.mark.usefixtures("carrying")
def test_update_keeps_a_stored_month_between_two_others():
    sim = build("amount", {"Ann": {"2026-02": 60}, "Bob": {}})
    rows = {"Ann": {"2026-01": 9}, "Bob": {"2026": 1200}}
    build("amount", rows, simulation=sim)
    # Ann's January doesn't replace the February she already had. For Bob,
    # that February was stored as zero, and his year fills what is left.
    assert [row[0] for row in monthly(sim)] == [9] + [60] * 11


def test_later_months_are_uprated():
    parameters = system.parameters
    assert parameters is not None
    parameters.add_child(
        "mixed_index",
        ParameterNode(
            "mixed_index",
            data={"rate": {"values": {"2020-01-01": 2, "2026-07-01": 3}}},
        ),
    )
    register("indexed", float, set_input_divide_by_period, uprating="mixed_index.rate")
    sim = build("indexed", {"Ann": {"2026": 1200}, "Bob": {"2026-01": 50}})
    alone = monthly(build("indexed", {"Bob": {"2026-01": 50}}), "indexed")
    assert [row[1] for row in monthly(sim, "indexed")] == [value for (value,) in alone]
    assert alone == [[50]] * 6 + [[75]] * 6


def test_failed_update_leaves_no_first_store():
    sim = build("amount", {"Ann": {}, "Bob": {}})
    rows = {"Ann": {"2026": 120}, "Bob": {"2026": 121, **dict.fromkeys(months, 10)}}
    with pytest.raises(SituationParsingError):
        build("amount", rows, simulation=sim)
    history = sim._store_history
    assert history is not None
    assert not history._first_stored.get("amount")


@pytest.mark.parametrize(
    ("name", "rows"),
    [
        ("yearly", {"Ann": {"2025": 1, "2026": 2}, "Bob": {"2026": 3}}),
        ("amount", {"Ann": {"2026-01": 5}, "Bob": {"2026-02": 7}}),
    ],
)
def test_inputs_of_the_variable_s_own_length_need_no_copy(monkeypatch, name, rows):
    monkeypatch.setattr(Population, "clone", lambda *_, **__: pytest.fail("copied"))
    sim = build(name, rows)
    assert sorted(map(str, sim.get_holder(name).get_known_periods())) == sorted(
        {when for values in rows.values() for when in values}
    )


def test_parallel_axes():
    cells = {"period": "2026", "count": 3, "min": 0}
    axes = [
        [
            {"name": "amount", "index": 0, "max": 2400, **cells},
            {"name": "amount", "index": 1, "max": 24, **cells},
        ]
    ]
    rows = {"Ann": {}, "Bob": {"2026-01": 50}, "Cal": {"2026-02": 6}}
    sim = build("amount", rows, axes=axes)
    # In each cell Bob's January is his own and his year fills the other months.
    january, february = monthly(sim)[:2]
    assert january == [0, 50, 0, 100, 50, 0, 200, 50, 0]
    assert february[::3] == [0, 100, 200]
    assert february[2::3] == [6, 6, 6]


@hypothesis.settings(max_examples=60, deadline=None)
@hypothesis.given(
    st.integers(-500, 500),
    st.dictionaries(
        st.sampled_from(["2026", *months]), st.integers(-500, 500), max_size=6
    ),
)
def test_beside_a_year_each_matches_alone_when_inputs_carry(year, inputs):
    system.auto_carry_over_input_variables = True
    try:
        rows = {"A": {"2026": year}, "B": inputs}
        together = monthly(build("amount", rows))
        for i, (person, values) in enumerate(rows.items()):
            alone = monthly(build("amount", {person: values}))
            assert [row[i] for row in together] == [row[0] for row in alone]
    finally:
        del system.auto_carry_over_input_variables
