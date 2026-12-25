"""Results of ``DependencyRecord.to_json`` (``simulations.dependency_record``).

These tests fix the JSON-ready data ``to_json`` gives for a record that uses
every field of ``KeyRecord`` and ``SystemChange``, keys that differ only in
their period, and branch paths that only a read, a system change or a
branch creation names, so that splitting ``to_json`` keeps every result.
"""

from policyengine_core.simulations.current_law_values import PeriodKey
from policyengine_core.simulations.dependency_record import (
    DERIVED,
    NO_VALUE,
    STORE_RECORD,
    CurrentLawCallRecord,
    DependencyKey,
    DependencyRecord,
    KeyRecord,
    KnownPeriodsRead,
    StoreMark,
    SystemChange,
)

ROOT = ("default",)
BRANCH = (*ROOT, "branch")
CREATED = (*ROOT, "created")
LISTED = (*ROOT, "listed")
ORDER_ONLY = (*ROOT, "order_only")
SYSTEM_ONLY = (*ROOT, "system_only")


def key(variable, branch_path=ROOT, period="2022"):
    return DependencyKey.of(branch_path, variable, period)


TAX = key("tax")
EMPTY = key("empty")
FLAGS = key("flags", period="eternity")
SALARY_2021 = key("salary", period="2021")
SALARY_2022 = key("salary")
SALARY_JANUARY = key("salary", period="2022-01")
SALARY_TWO_MONTHS = key("salary", period="month:2022-01:2")
RENT = key("rent", BRANCH, "2022-01")
PENSION = key("pension", BRANCH)
AGE = key("age")
CHANGER = key("changer_only")
SYSTEM_READ = key("system_read_only")

EVERY_FIELD = KeyRecord(
    reads=(SALARY_2022, RENT, SALARY_JANUARY),
    parameter_paths=("taxes.rate", "benefits.amount"),
    known_periods_reads=(KnownPeriodsRead(LISTED, "salary"),),
    branch_inputs=(PENSION,),
    current_law_calls=(
        CurrentLawCallRecord("current_law", "salary", PeriodKey.from_period("2022")),
        CurrentLawCallRecord("baseline"),
    ),
    store_marks=(StoreMark(DERIVED, "salary"), StoreMark(STORE_RECORD, key=RENT)),
    is_input=True,
    stored_twice=True,
    created_simulation=True,
    order_only_reads=(AGE, SALARY_TWO_MONTHS),
    order_only_known_periods=(KnownPeriodsRead(ORDER_ONLY, "age"),),
    current_law_parameter_paths=("zones.amount", "taxes.rate"),
)

RECORD = DependencyRecord(
    keys={
        TAX: EVERY_FIELD,
        EMPTY: KeyRecord(),
        FLAGS: KeyRecord(is_input=True),
        SALARY_2021: KeyRecord(created_simulation=True),
        RENT: KeyRecord(store_marks=(StoreMark(NO_VALUE),)),
    },
    branch_creations={BRANCH: 2, CREATED: 1},
    system_changes={
        BRANCH: SystemChange(
            changed_by=(CHANGER,),
            reads=(SYSTEM_READ, SALARY_2022),
            parameter_paths=("system.switch",),
            current_law_parameter_paths=("zones.amount",),
            current_law_calls=(CurrentLawCallRecord("baseline"),),
        ),
        SYSTEM_ONLY: SystemChange(),
    },
)

YEAR_2022 = {"unit": "year", "start": "2022-01-01", "size": 1}
YEAR_2021 = {"unit": "year", "start": "2021-01-01", "size": 1}
JANUARY = {"unit": "month", "start": "2022-01-01", "size": 1}
TWO_MONTHS = {"unit": "month", "start": "2022-01-01", "size": 2}
ETERNITY = {"unit": "eternity", "start": "0001-01-01", "size": None}

EVERY_FIELD_JSON = {
    "key": 9,
    "reads": [7, 11, 4],
    "parameter_paths": [2, 0],
    "current_law_parameter_paths": [3, 2],
    "known_periods_reads": [[3, "salary"]],
    "branch_inputs": [10],
    "current_law_calls": [
        {"call": "current_law", "variable": "salary", "period": YEAR_2022},
        {"call": "baseline", "variable": None, "period": None},
    ],
    "store_marks": [
        {"kind": "derived", "variable": "salary"},
        {
            "kind": "store_record",
            "variable": None,
            "key": {
                "branch_path": ["default", "branch"],
                "variable": "rent",
                "period": JANUARY,
            },
        },
    ],
    "is_input": True,
    "stored_twice": True,
    "created_simulation": True,
    "order_only_reads": [0, 5],
    "order_only_known_periods": [[4, "age"]],
}

EXPECTED_JSON = {
    "format_version": 1,
    "branch_paths": [
        ["default"],
        ["default", "branch"],
        ["default", "created"],
        ["default", "listed"],
        ["default", "order_only"],
        ["default", "system_only"],
    ],
    "parameter_paths": [
        "benefits.amount",
        "system.switch",
        "taxes.rate",
        "zones.amount",
    ],
    "keys": [
        [0, "age", YEAR_2022],
        [0, "changer_only", YEAR_2022],
        [0, "empty", YEAR_2022],
        [0, "flags", ETERNITY],
        [0, "salary", JANUARY],
        [0, "salary", TWO_MONTHS],
        [0, "salary", YEAR_2021],
        [0, "salary", YEAR_2022],
        [0, "system_read_only", YEAR_2022],
        [0, "tax", YEAR_2022],
        [1, "pension", YEAR_2022],
        [1, "rent", JANUARY],
    ],
    "records": [
        {"key": 2},
        {"key": 3, "is_input": True},
        {"key": 6, "created_simulation": True},
        EVERY_FIELD_JSON,
        {"key": 11, "store_marks": [{"kind": "no_value", "variable": None}]},
    ],
    "branch_creations": [[1, 2], [2, 1]],
    "system_changes": [
        {
            "branch_path": 1,
            "changed_by": [1],
            "reads": [8, 7],
            "parameter_paths": [1],
            "current_law_parameter_paths": [3],
            "current_law_calls": [
                {"call": "baseline", "variable": None, "period": None}
            ],
        },
        {"branch_path": 5, "changed_by": [], "reads": [], "parameter_paths": []},
    ],
}


def test_record_json_lists_every_field():
    assert RECORD.to_json() == EXPECTED_JSON


def test_record_json_keeps_its_field_order():
    data = RECORD.to_json()
    assert list(data) == list(EXPECTED_JSON)
    assert [list(item) for item in data["records"]] == [
        list(item) for item in EXPECTED_JSON["records"]
    ]


def test_record_json_reads_back_as_the_same_record():
    assert DependencyRecord.from_json(RECORD.to_json()) == RECORD


def test_empty_record_json():
    assert DependencyRecord(keys={}).to_json() == {
        "format_version": 1,
        "branch_paths": [],
        "parameter_paths": [],
        "keys": [],
        "records": [],
        "branch_creations": [],
        "system_changes": [],
    }
