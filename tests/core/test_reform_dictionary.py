"""The public conversion of a reform dictionary into ``ParameterChange`` records."""

from __future__ import annotations

from typing import Any, cast

import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.parameters import ParameterChange, UpratingRule
from policyengine_core.reforms import (
    Reform,
    ReformDictionaryError,
    parameter_changes_from_dict,
    read_period_key,
    separate_overlapping_changes,
    set_parameter,
)

RATE = "taxes.income_tax_rate"
INCOME = "benefits.basic_income"
FIRST_RATE = "taxes.social_security_contribution[0].rate"

ACCEPTED_FORMS = ("YYYY-MM-DD.YYYY-MM-DD", "YYYY-MM-DD.onward")


@pytest.fixture(scope="module")
def baseline() -> Any:
    return CountryTaxBenefitSystem()


# ---- the conversion ---------------------------------------------------------


def test_from_dict_uses_the_public_conversion(baseline, monkeypatch):
    """What the public function returns is what the reform applies."""
    parameter_values = {RATE: {"2026-01-01": 0.4}}
    converted = []

    def convert(reform):
        converted.append(reform)
        return [ParameterChange(RATE, "2026-01-01", value=0.25)]

    monkeypatch.setattr(
        "policyengine_core.reforms.reform.parameter_changes_from_dict", convert
    )
    reform: Any = Reform.from_dict(parameter_values)
    rate = reform(baseline).parameters.taxes.income_tax_rate

    assert rate("2026-01-01") == 0.25
    assert converted == [parameter_values]
    assert converted[0] is parameter_values


def test_changes_come_in_the_order_they_apply():
    """By start date within a parameter, and as given where two start together."""
    reform = {
        RATE: {
            "2028-01-01": 0.5,
            2026: 0.4,
            "2026-01-01.2026-12-31": 0.45,
            "ETERNITY": 0.1,
        },
        FIRST_RATE: 0.05,
        INCOME: {"2020-01-01.onward": None},
    }

    eternity = ParameterChange(RATE, "0000-01-01", value=0.1)
    from_2026 = ParameterChange(RATE, "2026-01-01", value=0.4)
    in_2026 = ParameterChange(RATE, "2026-01-01", "2026-12-31", value=0.45)
    from_2028 = ParameterChange(RATE, "2028-01-01", value=0.5)
    others = [
        ParameterChange(FIRST_RATE, "2000-01-01", "2099-12-31", value=0.05),
        ParameterChange(INCOME, "2020-01-01", value=None),
    ]
    assert parameter_changes_from_dict(reform) == [
        eternity,
        from_2026,
        in_2026,
        from_2028,
        *others,
    ]
    assert parameter_changes_from_dict(reform, by_start=False) == [
        from_2028,
        from_2026,
        in_2026,
        eternity,
        *others,
    ]


def test_all_time_and_the_first_day_start_together():
    """So the one given last applies, as for any two keys that start together."""
    all_time = ParameterChange(RATE, "0000-01-01", value=0.1)
    from_the_first_day = ParameterChange(RATE, "0001-01-01", value=0.2)

    for expected in ([all_time, from_the_first_day], [from_the_first_day, all_time]):
        keys = {all_time: "ETERNITY", from_the_first_day: "0001-01-01"}
        reform = {RATE: {keys[change]: change.value for change in expected}}
        assert parameter_changes_from_dict(reform) == expected


def test_unknown_path_is_reported_before_a_key_that_cannot_be_read(baseline):
    reform: Any = Reform.from_dict({RATE: {"not-a-period": 1}, "taxes.missing": 1})

    with pytest.raises(ValueError, match=r"taxes\.missing"):
        reform(baseline)


def test_caller_can_read_some_keys_its_own_way():
    """A country reads a bare year as its fiscal year, and .py dates a plain value."""
    keys_read = []

    def read_own_key(key, path):
        keys_read.append((key, path))
        if key is None:
            return "2026-01-01", None
        if key == "2027":
            return "2027-04-06", "2028-04-05"
        return read_period_key(key, path)

    changes = parameter_changes_from_dict(
        {RATE: {2027: 0.4, "2030-01-01.onward": 0.5}, INCOME: 700},
        read_period_key=read_own_key,
    )

    assert changes == [
        ParameterChange(RATE, "2027-04-06", "2028-04-05", value=0.4),
        ParameterChange(RATE, "2030-01-01", value=0.5),
        ParameterChange(INCOME, "2026-01-01", value=700),
    ]
    assert keys_read == [("2027", RATE), ("2030-01-01.onward", RATE), (None, INCOME)]


def test_value_can_state_how_it_is_indexed():
    indexing = {"index": {"parameter": INCOME}}
    reform = {
        RATE: {
            "2026-01-01": {"value": 0.4, "indexing": indexing},
            "2028-01-01": {"value": 0.5},
        }
    }

    rule = UpratingRule.from_dict(indexing)
    assert parameter_changes_from_dict(reform) == [
        ParameterChange(RATE, "2026-01-01", value=0.4, indexing=rule),
        ParameterChange(RATE, "2028-01-01", value=0.5),
    ]


# ---- what is refused --------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("2026-01-01", {"value": 0.4, "index": INCOME}),
        ("2026-01-01", {"value": 0.4, "indexing": {"parameter": INCOME}}),
        ("ETERNITY", {"value": 0.4, "indexing": {"index": {"parameter": INCOME}}}),
    ],
)
def test_refused_indexing_names_the_parameter(key, value):
    with pytest.raises(ReformDictionaryError, match=RATE):
        parameter_changes_from_dict({RATE: {key: value}})


@pytest.mark.parametrize(
    "key",
    [
        "onward",
        "2026-1-1",
        "2026-1-1.2026-12-31",
        "2026-01-01.2026-1-31",
        "2026-01-01.onwards",
        "2026-02-30",
        "2026-13-01",
        "0000-01-01",
        "2026-01-01.2026-06-30.2027-01-01",
        "2027-01-01.2026-12-31",
        "year:2026:0",
        "year:2026:-1",
        "year:2026:one",
        "week:2026-01-01:2",
        # Its last day is after the calendar's.
        "day:9999-12-31:2",
        None,
    ],
)
def test_refused_keys_name_the_accepted_form(key):
    for refuse in (
        lambda: read_period_key(str(key), RATE),
        lambda: parameter_changes_from_dict({RATE: {key: 0.4}}),
    ):
        with pytest.raises(ReformDictionaryError) as refusal:
            refuse()

        for named in (f"'{key}'", RATE, *ACCEPTED_FORMS):
            assert named in str(refusal.value)
    assert issubclass(ReformDictionaryError, ValueError)


@pytest.mark.parametrize("not_a_dictionary", [None, [], "taxes", 0.4])
def test_reform_must_be_a_dictionary(not_a_dictionary):
    """``None`` isn't read as a reform with no changes."""
    for refuse in (parameter_changes_from_dict, Reform.from_dict):
        with pytest.raises(ReformDictionaryError, match="must be a dictionary"):
            refuse(not_a_dictionary)


def test_empty_dictionary_changes_nothing(baseline):
    reform: Any = Reform.from_dict({})

    assert parameter_changes_from_dict({}) == []
    assert reform.parameter_changes == ()
    assert repr(reform(baseline).parameters) == repr(baseline.parameters)


@pytest.mark.parametrize("path", ["", 7])
def test_path_must_name_a_parameter(path):
    with pytest.raises(ReformDictionaryError, match="needs a parameter's path"):
        parameter_changes_from_dict({path: 1})


#: The values given for a parameter's old path and then for its current one, and the
#: rates they give in 2020, 2022 and 2025.
BY_TWO_PATHS = {
    "from the same day": ({"2020-01-01": 0.2}, {"2020-01-01": 0.3}, [0.3, 0.3, 0.3]),
    "the later start first": (
        {"2022-01-01": 0.2},
        {"2020-01-01": 0.3},
        [0.3, 0.2, 0.2],
    ),
    "a value with no key last": ({"2022-01-01": 0.2}, 0.3, [0.3, 0.3, 0.3]),
    "a value with no key first": (0.3, {"2022-01-01": 0.2}, [0.3, 0.2, 0.2]),
    "a range inside the other value": (
        {"2022-01-01.2022-12-31": 0.2},
        {"2020-01-01.onward": 0.3},
        [0.3, 0.2, 0.3],
    ),
}


@pytest.mark.parametrize(
    ("by_old_path", "by_current_path", "rates"),
    BY_TWO_PATHS.values(),
    ids=BY_TWO_PATHS,
)
def test_old_and_current_path_give_one_parameters_changes(
    by_old_path, by_current_path, rates
):
    """The conversion keeps the paths given. The reform puts their changes in order."""

    class RenamesRate(CountryTaxBenefitSystem):
        parameter_aliases = {"taxes.old_rate": RATE}

    given = {"taxes.old_rate": by_old_path, RATE: by_current_path}
    reform: Any = Reform.from_dict(given)

    reformed = reform(RenamesRate()).parameters.taxes.income_tax_rate

    assert [change.path for change in reform.parameter_changes] == list(given)
    assert {change.path for change in reformed.reform_values} == {RATE}
    assert [reformed(f"{year}-01-01") for year in (2020, 2022, 2025)] == rates


# ---- the changes a reform class holds ---------------------------------------


def test_reform_classes_give_the_changes_they_apply(baseline):
    changes = (
        ParameterChange(RATE, "2028-01-01", value=0.5),
        ParameterChange(RATE, "2026-01-01", value=0.4),
    )
    from_changes: Any = Reform.from_changes(iter(changes))
    dictionary: dict = {RATE: {"2028-01-01": 0.5, "2026-01-01": 0.4}}
    from_dict: Any = Reform.from_dict(dictionary)

    assert from_changes.parameter_changes == changes
    assert from_dict.parameter_changes == changes[::-1]
    reformed_rate = from_dict(baseline).parameters.taxes.income_tax_rate
    assert reformed_rate.reform_values == from_dict.parameter_changes

    dictionary[INCOME] = 700
    assert from_dict.parameter_changes[2:] == (
        ParameterChange(INCOME, "2000-01-01", "2099-12-31", value=700),
    )


def test_other_reform_classes_give_no_changes(baseline):
    """A package can tell them from a class made from a dictionary or changes."""

    class OwnApply(Reform):
        def apply(self) -> None:
            """Change nothing."""

    reforms_with_own_apply: list[Any] = [
        Reform,
        OwnApply,
        OwnApply(baseline),
        set_parameter(RATE, 0.4, "2026"),
    ]
    from_no_changes: Any = Reform.from_changes([])
    built = from_no_changes(baseline)

    for reform in reforms_with_own_apply:
        assert reform.parameter_changes is None
    assert built.parameter_changes == ()


@pytest.mark.parametrize("made_from", ["a dictionary", "changes"])
def test_subclass_gives_the_changes_only_while_it_applies_them(made_from):
    """A subclass with an ``apply`` of its own can change something else."""
    change = ParameterChange(RATE, "2026-01-01", value=0.4)
    made: Any = {
        "a dictionary": Reform.from_dict({RATE: {"2026-01-01": 0.4}}),
        "changes": Reform.from_changes([change]),
    }[made_from]

    class Renamed(made):
        name = "The same changes"

    class OwnApply(made):
        def apply(self) -> None:
            """Change nothing."""

    class AppliesNothing:
        def apply(self) -> None:
            """Change nothing."""

    class ApplyFromAnotherClass(AppliesNothing, made):
        """Inherits its ``apply`` from a class that isn't a reform."""

    class CountryReform(Reform):
        """A country package's own base class, with no ``apply``."""

    class Combined(CountryReform, made):
        """Inherits its ``apply`` from the second class."""

    class ApplyReplacedLater(made):
        """Gets another ``apply`` once it exists."""

    ApplyReplacedLater.apply = OwnApply.apply

    for reform in (made, Renamed, Combined):
        assert reform.parameter_changes == (change,)
    for reform in (OwnApply, ApplyFromAnotherClass, ApplyReplacedLater):
        assert reform.parameter_changes is None


def test_reform_class_can_state_its_own_changes(baseline):
    """Its ``apply`` can come from another class, which reads the attribute."""

    class AppliesStatedChanges(Reform):
        def apply(self) -> None:
            for change in self.parameter_changes or ():
                rate = cast("Any", self.parameters).get_child(change.path)
                rate.update(start=change.start, value=change.value)

    class StatesItsChanges(AppliesStatedChanges):
        parameter_changes = (ParameterChange(RATE, "2026-01-01", value=0.4),)

    reformed: Any = StatesItsChanges(baseline)

    assert reformed.parameters.taxes.income_tax_rate("2026-01-01") == 0.4


def test_from_changes_refuses_what_is_no_change_at_once():
    records: Any = [{RATE: 0.4}]

    with pytest.raises(AttributeError, match="path"):
        Reform.from_changes(records)


# ---- ranges that don't overlap ----------------------------------------------


def change(start: str, end: str | None, value: object) -> ParameterChange:
    return ParameterChange(INCOME, start, end, value=value)


#: One parameter's changes, in the order they apply or by the keys of a reform
#: dictionary, and the same values in ranges that don't overlap.
SEPARATED = {
    "a year inside a value with no end": (
        {"2026-01-01.2100-12-31": 100, "2028-01-01.2028-12-31": 200},
        [
            change("2026-01-01", "2027-12-31", 100),
            change("2028-01-01", "2028-12-31", 200),
            change("2029-01-01", None, 100),
        ],
    ),
    "a far end that is still a date": (
        [
            change("2026-01-01", "2100-12-31", 100),
            change("2028-01-01", "2028-12-31", 200),
        ],
        [
            change("2026-01-01", "2027-12-31", 100),
            change("2028-01-01", "2028-12-31", 200),
            change("2029-01-01", "2100-12-31", 100),
        ],
    ),
    "a later value with no end": (
        {"2026-01-01": 100, "2028-01-01": 200},
        [change("2026-01-01", "2027-12-31", 100), change("2028-01-01", None, 200)],
    ),
    "a value given later that starts earlier": (
        [
            change("2028-01-01", None, 200),
            change("2026-01-01", "2029-12-31", 100),
        ],
        [change("2026-01-01", "2029-12-31", 100), change("2030-01-01", None, 200)],
    ),
    "a value that covers all of an earlier one": (
        [
            change("2027-01-01", "2027-12-31", 100),
            change("2026-01-01", "2028-12-31", 200),
        ],
        [change("2026-01-01", "2028-12-31", 200)],
    ),
    "two values that start together": (
        {"2026-01-01.2027-12-31": 100, "2026-01-01.2026-12-31": 200},
        [
            change("2026-01-01", "2026-12-31", 200),
            change("2027-01-01", "2027-12-31", 100),
        ],
    ),
    "the same range twice": (
        [
            change("2026-01-01", "2026-12-31", 100),
            change("2026-01-01", "2026-12-31", 200),
        ],
        [change("2026-01-01", "2026-12-31", 200)],
    ),
    "one day in a value for all time": (
        {"ETERNITY": 100, "day:2028-02-29": 200},
        [
            change("0000-01-01", "2028-02-28", 100),
            change("2028-02-29", "2028-02-29", 200),
            change("2028-03-01", None, 100),
        ],
    ),
    "two ranges that share their last and first day": (
        {"2026-01-01.2026-06-30": 100, "2026-06-30.2026-12-31": 200},
        [
            change("2026-01-01", "2026-06-29", 100),
            change("2026-06-30", "2026-12-31", 200),
        ],
    ),
    "two ranges inside a third": (
        {
            "2026-01-01.onward": 100,
            "2027-01-01.2027-12-31": 200,
            "2029-01-01.2029-12-31": None,
        },
        [
            change("2026-01-01", "2026-12-31", 100),
            change("2027-01-01", "2027-12-31", 200),
            change("2028-01-01", "2028-12-31", 100),
            change("2029-01-01", "2029-12-31", None),
            change("2030-01-01", None, 100),
        ],
    ),
    "the first and the last day of the calendar": (
        [
            change("0000-01-01", None, 100),
            change("0001-01-01", "9999-12-31", 200),
        ],
        [change("0001-01-01", "9999-12-31", 200)],
    ),
    "ranges that don't overlap": (
        [
            change("2028-01-01", None, 200),
            change("2026-01-01", "2026-12-31", 100),
        ],
        [change("2026-01-01", "2026-12-31", 100), change("2028-01-01", None, 200)],
    ),
    "no changes": ([], []),
}


@pytest.mark.parametrize(
    ("given", "separated"), SEPARATED.values(), ids=SEPARATED.keys()
)
def test_separated_changes_give_the_same_values(baseline, given, separated):
    changes = (
        parameter_changes_from_dict({INCOME: given})
        if isinstance(given, dict)
        else given
    )
    result = separate_overlapping_changes(iter(changes))

    assert result == separated
    both: list[Any] = [Reform.from_changes(changes), Reform.from_changes(result)]
    income, separated_income = (
        reform(baseline).parameters.benefits.basic_income for reform in both
    )
    days = [
        f"{year}-{day}"
        for year in (1950, *range(2024, 2032), 2100, 2101, 9999)
        for day in ("01-01", "02-28", "03-01", "12-31")
    ]
    assert [separated_income(day) for day in days] == [income(day) for day in days]


def test_only_one_parameters_changes_can_be_separated():
    with pytest.raises(ValueError, match=f"one parameter's changes.*{RATE}"):
        separate_overlapping_changes(
            [
                change("2026-01-01", None, 1),
                ParameterChange(RATE, "2026-01-01", value=1),
            ]
        )
