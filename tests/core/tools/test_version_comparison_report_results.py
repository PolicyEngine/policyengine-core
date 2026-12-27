"""Results of the version comparison's report, comparisons and stages.

Recorded before ``report._markdown`` was split, before the arguments of
``compare._add_error_comparison`` and ``compare._compare_reformed_systems``
were grouped, and before those of ``command._run_stage`` and
``command._run_tests_part`` were. The side processes
``command.run_side_processes`` starts are checked too.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import pytest

from policyengine_core import country_template
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.tools._version_comparison import (
    _recorder_test_cases,
    command,
    compare,
    recorder,
)
from policyengine_core.tools._version_comparison.report import write_report

TEMPLATE = "policyengine_core.country_template"
TEMPLATE_HOUSEHOLDS = (
    Path(__file__).parents[2]
    / "fixtures"
    / "version_comparison"
    / "country_template_households.yaml"
)

# The report


def difference(category, number, **details):
    return compare.Difference(
        category,
        details.get("part", f"households: home{number}, current law"),
        details.get("key", f"income_tax|{number}"),
        details.get("reason", "values"),
        details.get("baseline"),
        details.get("candidate"),
        details.get("variable"),
    )


def sides():
    return {
        "baseline": {
            "python": "/usr/bin/python3",
            "install": None,
            "interpreter": "/usr/bin/python3",
        },
        "candidate": {
            "python": None,
            "install": ["policyengine-core==3.43.0"],
            "interpreter": "/environments/candidate/bin/python",
        },
    }


def context_with(**values):
    context = {
        "country_package": TEMPLATE,
        "parts": ["systems"],
        "years": [2025],
        "households_file": None,
        "households": [],
        "reforms": [],
        "switch_on": [],
        "population": {"dataset": None, "size": 10, "seed": "seed"},
        "sides": sides(),
        "timings": {},
        "test_cases": None,
    }
    context.update(values)
    return context


def write_meta(output, side, stage, contents):
    folder = output / side / stage
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta-0.json").write_text(json.dumps(contents))


def markdown_of(comparison, context, output):
    report = write_report(comparison, context, output)
    assert json.loads((output / "report.json").read_text()) == json.loads(
        json.dumps(report, default=str)
    )
    return (output / "report.md").read_text()


def test_a_report_with_every_section(tmp_path):
    write_meta(
        tmp_path,
        "baseline",
        "record",
        {
            "versions": {
                "python": "3.13.1",
                "platform": "Linux",
                "policyengine-core": "3.43.0",
                "numpy": "2.2.0",
            },
            "seconds": {"systems": 3.5},
        },
    )
    write_meta(
        tmp_path,
        "candidate",
        "record",
        {
            "versions": {
                "python": "3.13.1",
                "policyengine-core": "3.44.0",
                "pandas": "2.3.0",
            },
            "seconds": {"systems": 4.0},
        },
    )
    comparison = compare.Comparison(notes=["one note", "another note"])
    comparison.differences += [
        difference("stored arrays", number, variable="income_tax")
        for number in range(22)
    ]
    comparison.add(
        difference(
            "parameter values",
            0,
            part="systems: baseline",
            key="taxes.income_tax_rate",
            baseline=[["2015-01-01", 0.15]] * 40,
            candidate=[["2015-01-01", 0.2]],
        )
    )
    comparison.add(
        difference("calculation errors", 1, reason="raised on the candidate only")
    )
    comparison.add(
        difference(
            compare.FAILED_ON_BOTH_SIDES,
            2,
            reason="same error",
            baseline={"type": "LookupError", "message": "no rent"},
            candidate={"type": "LookupError", "message": "no rent"},
        )
    )
    comparison.add(
        difference(
            "formula source",
            3,
            part="systems: baseline",
            key="income_tax",
            reason="formula",
            baseline={"formula": "a"},
            candidate={"formula": "b"},
        )
    )
    comparison.skipped.append({"part": "households: x", "reason": "no households"})
    comparison.sort()
    cases = [
        {
            "id": f"income_tax.yaml#{index}",
            "name": None if index % 7 == 0 else f"case {index}",
            "changed": index % 3 == 0,
        }
        for index in range(102)
    ]
    context = context_with(
        parts=["systems", "households", "population", "tests"],
        years=[2025, 2026],
        households_file="households.yaml",
        households=["home", "away"],
        reforms=["higher rate", "lower rate"],
        switch_on=["gov.switches", "gov.other"],
        population={"dataset": "hf://owner/repo/data.h5", "size": 100, "seed": "s"},
        timings={
            "baseline": {"environment": 1.5, "record": 2.0},
            "candidate": {"record": 2.5, "test-cases": 0.5},
        },
        test_cases={
            "variables": ["income_tax"],
            "tests_root": "/tests",
            "listed": 130,
            "run": 102,
            "cases": cases,
        },
    )
    assert markdown_of(comparison, context, tmp_path) == FULL_REPORT


def test_a_report_with_no_differences(tmp_path):
    comparison = compare.Comparison()
    context = context_with(timings={"baseline": {"record": 1.0}})
    assert markdown_of(comparison, context, tmp_path) == NO_DIFFERENCES_REPORT


def test_a_report_with_only_failures_and_a_skipped_population(tmp_path):
    comparison = compare.Comparison()
    comparison.add(
        difference(
            compare.FAILED_ON_BOTH_SIDES,
            0,
            reason="different message",
            baseline={"type": "ValueError", "message": "a"},
            candidate={"type": "ValueError", "message": "b"},
        )
    )
    comparison.skipped.append(
        {"part": "population: current law", "reason": "no Microsimulation"}
    )
    context = context_with(
        parts=["households", "population"],
        households=["home"],
        test_cases={"variables": [], "tests_root": None, "listed": 0, "run": 0},
    )
    assert markdown_of(comparison, context, tmp_path) == FAILED_ONLY_REPORT


def test_a_report_of_a_population_sample_from_the_default_dataset(tmp_path):
    comparison = compare.Comparison()
    comparison.add(difference("weights and totals", 0, part="population: current law"))
    context = context_with(
        parts=["population", "tests"],
        population={"dataset": None, "size": 5, "seed": "s"},
        test_cases={"variables": ["x"], "tests_root": "/t", "listed": 3, "run": 0},
    )
    assert markdown_of(comparison, context, tmp_path) == SAMPLED_POPULATION_REPORT


# Comparing records


def parameter(values, metadata=None):
    return {"values": values, "uprating": None, "metadata": metadata or {}}


def variable(label):
    return {
        "definition": {"entity": "person", "value_type": "float"},
        "description": {"label": label},
        "formula_source": {"formula": "return 1"},
    }


def reformed(parameters=None, variables=None, removed_parameters=(), removed=()):
    return {
        "error": None,
        "parameters": {
            "changed": parameters or {},
            "removed": list(removed_parameters),
        },
        "variables": {"changed": variables or {}, "removed": list(removed)},
    }


def error(error_type, message):
    return {"type": error_type, "message": message}


def systems_record(side):
    candidate = side == "candidate"
    unreadable = error("ValueError", "cannot read")
    return {
        "kind": "systems",
        "baseline": {
            "parameters": {
                "rate": parameter([["2020-01-01", 0.1]]),
                "limit": parameter([["2020-01-01", 5]]),
                "broken": parameter(
                    None, {"unreadable": unreadable} if candidate else None
                ),
                "broken_on_both": parameter(None, {"unreadable": unreadable}),
            },
            "variables": {"tax": variable("Tax"), "benefit": variable("Benefit")},
        },
        "reforms": {
            "changes rate": reformed(
                {"rate": parameter([["2020-01-01", 0.3 if candidate else 0.2]])},
                removed=["benefit"],
            ),
            "fails": {"error": error("ValueError", f"no parameter on the {side}")},
            "fails differently": {
                "error": error("KeyError" if candidate else "ValueError", "x")
            },
            "fails on one side": (
                {"error": error("ValueError", "y")} if candidate else reformed()
            ),
            f"only on the {side}": reformed(),
        },
        "switches": {
            "gov.switch": reformed(
                variables={"tax": variable("Switched tax" if candidate else "Tax")},
                removed_parameters=["limit"] if candidate else [],
            ),
        },
    }


def households_record(side):
    candidate = side == "candidate"
    runs = {
        "home": {
            "error": error("SituationParsingError", "bad") if candidate else None,
            "errors": {
                "rent|2022": error("LookupError", f"no rent on the {side}"),
                "salary|2022": error("KeyError" if candidate else "TypeError", "z"),
                f"only_{side}|2022": error("ValueError", "w"),
            },
            "arrays": {},
        }
    }
    if not candidate:
        runs["away"] = {"error": None, "errors": {}, "arrays": {}}
    return {
        "kind": "households",
        "reform": "changes rate",
        "error": error("ValueError", "cannot build the reform"),
        "runs": runs,
    }


def population_record(side):
    candidate = side == "candidate"
    return {
        "kind": "population",
        "reform": None,
        "error": error("OSError", "no dataset") if candidate else None,
        "skipped": None,
        "households_selected": [1, 2],
        "export": {},
        "inputs": {},
        "arrays": {},
        "totals": {},
        "errors": {"income_tax|2022": error("LookupError", "no variable")},
    }


def recorded_test_cases(side):
    candidate = side == "candidate"
    results = {
        "a.yaml#0": {
            "name": "both fail",
            "error": error("ValueError", "same"),
            "outputs": {},
        },
        "a.yaml#1": {
            "name": "one output fails",
            "error": None,
            "outputs": {
                "income_tax|2022-01": (
                    {"error": error("LookupError", "gone")}
                    if candidate
                    else recorder.describe_array([1.0], keep_values=True)
                ),
                "salary|2022-01": {"error": error("ValueError", "v")},
            },
        },
    }
    if candidate:
        results["a.yaml#2"] = {"name": "new", "error": None, "outputs": {}}
    return {"kind": "test_cases", "results": results}


def test_records_are_compared_by_their_errors_and_reformed_systems(tmp_path):
    for side in ("baseline", "candidate"):
        for name, record in (
            ("systems", systems_record(side)),
            ("households-1", households_record(side)),
            ("population-0", population_record(side)),
            ("test-cases-0", recorded_test_cases(side)),
        ):
            recorder.write_record(tmp_path / side, name, record)
    comparison = compare.compare_records(tmp_path / "baseline", tmp_path / "candidate")
    assert [
        (
            found.category,
            found.part,
            found.key,
            found.reason,
            found.baseline,
            found.candidate,
            found.variable,
        )
        for found in comparison.differences
    ] == COMPARED_DIFFERENCES


# Running the stages


@pytest.fixture
def side_calls(monkeypatch):
    """Run each side's jobs in this process and list what each run was given.

    The candidate runs with a higher income tax rate.
    """
    calls = []
    original_init = CountryTaxBenefitSystem.__init__

    def init_with_a_higher_rate(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.parameters.taxes.income_tax_rate.update(period="year:2015:20", value=0.2)

    def run_side(side_run):
        side, python, plan_path = side_run.side, side_run.python, side_run.plan_path
        record_directory, workers = side_run.record_directory, side_run.workers
        log_directory = side_run.log_directory
        output = Path(plan_path).parent
        calls.append(
            (
                side,
                python,
                Path(plan_path).name,
                Path(record_directory).relative_to(output).as_posix(),
                workers,
                Path(log_directory).relative_to(output).as_posix(),
            )
        )
        plan = json.loads(Path(plan_path).read_text())
        with monkeypatch.context() as patch:
            # Each side builds its own systems for test cases.
            patch.setattr(_recorder_test_cases, "_test_case_systems", {})
            if side == "candidate":
                patch.setattr(
                    CountryTaxBenefitSystem, "__init__", init_with_a_higher_rate
                )
                patch.setattr(
                    country_template.Simulation,
                    "default_tax_benefit_system_instance",
                    CountryTaxBenefitSystem(),
                )
            recorder.run_jobs(
                plan, [job["id"] for job in plan["jobs"]], record_directory
            )

    return calls, run_side


def comparison_arguments(tmp_path, *extra):
    parser = command.add_arguments(argparse.ArgumentParser())
    return parser.parse_args(
        [
            "--country-package",
            TEMPLATE,
            "--baseline-python",
            sys.executable,
            "--candidate-python",
            sys.executable,
            "--households",
            str(TEMPLATE_HOUSEHOLDS),
            "--years",
            "2022",
            "--output",
            str(tmp_path / "comparison"),
            *extra,
        ]
    )


def test_each_stage_runs_on_its_sides_and_the_changed_cases_are_run(
    tmp_path, side_calls
):
    calls, run_side = side_calls
    arguments = comparison_arguments(
        tmp_path, "--parts", "households", "tests", "--max-test-cases", "2"
    )
    assert command.run_comparison(arguments, run_side=run_side) == 1
    python = sys.executable
    assert calls == [
        ("baseline", python, "plan-record.json", "baseline/record", 1,
         "baseline/logs/record"),
        ("candidate", python, "plan-record.json", "candidate/record", 1,
         "candidate/logs/record"),
        ("baseline", python, "plan-list-tests.json", "baseline/list-tests", 1,
         "baseline/logs/list-tests"),
        ("baseline", python, "plan-test-cases.json", "baseline/test-cases", 1,
         "baseline/logs/test-cases"),
        ("candidate", python, "plan-test-cases.json", "candidate/test-cases", 1,
         "candidate/logs/test-cases"),
    ]  # fmt: skip
    output = tmp_path / "comparison"
    report = json.loads((output / "report.json").read_text())
    assert report["test_cases"] == EXPECTED_TEST_CASES
    assert {
        side: sorted(stages) for side, stages in report["timings"]["stages"].items()
    } == {
        "baseline": ["list-tests", "record", "test-cases"],
        "candidate": ["record", "test-cases"],
    }
    assert report["notes"] == EXPECTED_NOTES
    list_plan = json.loads((output / "plan-list-tests.json").read_text())
    assert list_plan["jobs"] == [
        {
            "id": "list-tests",
            "kind": "list_tests",
            "variables": EXPECTED_TEST_CASES["variables"],
        }
    ]
    cases_plan = json.loads((output / "plan-test-cases.json").read_text())
    assert [job["id"] for job in cases_plan["jobs"]] == ["test-cases-0"]
    assert [
        f"{case['file']}#{case['index']}" for case in cases_plan["jobs"][0]["cases"]
    ] == [case["id"] for case in EXPECTED_TEST_CASES["cases"]]
    assert {
        (difference["category"], difference["part"])
        for difference in report["differences"]
        if difference["category"] == "test cases"
    } == EXPECTED_TEST_CASE_DIFFERENCES


def test_the_workers_setting_reaches_every_side_run(tmp_path, side_calls):
    calls, run_side = side_calls
    arguments = comparison_arguments(
        tmp_path, "--parts", "households", "tests", "--max-test-cases", "0",
        "--workers", "3",
    )  # fmt: skip
    assert command.run_comparison(arguments, run_side=run_side) == 1
    assert [(call[0], call[2], call[4]) for call in calls] == [
        ("baseline", "plan-record.json", 3),
        ("candidate", "plan-record.json", 3),
        ("baseline", "plan-list-tests.json", 3),
    ]
    report = json.loads((tmp_path / "comparison" / "report.json").read_text())
    assert report["test_cases"]["run"] == 0
    assert report["test_cases"]["cases"] == []
    listed = report["test_cases"]["listed"]
    assert report["notes"] == [
        f"tests: {listed} cases were listed and 0 run (--max-test-cases)"
    ]


def test_no_test_case_is_listed_when_no_values_differ(tmp_path):
    calls = []

    def run_side(side_run):
        side, plan_path = side_run.side, side_run.plan_path
        record_directory = side_run.record_directory
        calls.append((side, Path(plan_path).name))
        plan = json.loads(Path(plan_path).read_text())
        recorder.run_jobs(plan, [job["id"] for job in plan["jobs"]], record_directory)

    arguments = comparison_arguments(tmp_path, "--parts", "households", "tests")
    assert command.run_comparison(arguments, run_side=run_side) == 0
    assert calls == [
        ("baseline", "plan-record.json"),
        ("candidate", "plan-record.json"),
    ]
    report = json.loads((tmp_path / "comparison" / "report.json").read_text())
    assert report["test_cases"] == {
        "variables": [],
        "tests_root": None,
        "listed": 0,
        "run": 0,
        "cases": [],
    }
    assert report["notes"] == [
        "tests: no variable's values differ, so no test case was listed"
    ]


def test_a_side_process_that_fails_names_its_log(tmp_path):
    plan = tmp_path / "plan-record.json"
    plan.write_text(
        json.dumps(
            {
                "format": 1,
                "country_package": "no_such_country_package",
                "jobs": [{"id": "systems", "kind": "systems"}],
            }
        )
    )
    with pytest.raises(command.environments.SideError) as raised:
        command.run_side_processes(
            command.SideRun(
                "candidate",
                sys.executable,
                plan,
                tmp_path / "candidate" / "record",
                1,
                tmp_path / "candidate" / "logs" / "record",
            )
        )
    message = str(raised.value)
    log = tmp_path / "candidate" / "logs" / "record" / "worker-0.log"
    assert message.startswith(f"candidate: exited with 1; see {log}:\n")
    assert "ModuleNotFoundError: No module named 'no_such_country_package'" in message


def test_a_side_python_that_cannot_run_is_a_side_error(tmp_path):
    plan = tmp_path / "plan-record.json"
    plan.write_text(
        json.dumps({"format": 1, "jobs": [{"id": "systems", "kind": "systems"}]})
    )
    missing = tmp_path / "no-python"
    with pytest.raises(
        command.environments.SideError,
        match=f"^baseline: {re.escape(str(missing))} could not be run: ",
    ):
        command.run_side_processes(
            command.SideRun(
                "baseline",
                str(missing),
                plan,
                tmp_path / "baseline" / "record",
                2,
                tmp_path / "baseline" / "logs" / "record",
            )
        )


# Expected results, recorded on master before the change

FULL_REPORT = """\
# Version comparison: policyengine_core.country_template

| | Baseline | Candidate |
| --- | --- | --- |
| python | 3.13.1 | 3.13.1 |
| policyengine-core | 3.43.0 | 3.44.0 |
| numpy | 2.2.0 |  |
| pandas |  | 2.3.0 |

Parts compared: systems, households, population, tests. Years: 2025, 2026.
Households: 2 from households.yaml.
Population sample: 100 households from hf://owner/repo/data.h5.
Reforms: higher rate, lower rate.
Switched on under: gov.switches, gov.other.

**24 differences** in the compared values.

| Category | Differences |
| --- | --- |
| parameter values | 1 |
| stored arrays | 22 |
| calculation errors | 1 |

## Differences

### Parameter values (1)

- systems: baseline: `taxes.income_tax_rate` (values)
  - baseline: `[["2015-01-01", 0.15], ["2015-01-01", 0.15], ["2015-01-01", \
0.15], ["2015-01-01", 0.15], ["2015-01-01", 0.15], ["2015-01-01", 0.15], \
["2015-01-01", 0.15], ["2015-01-01", 0.15], ["2015-01-01", 0.15], \
["2015-01-01", 0.15], ["2015-01-01", 0.15], ["2015-01-01", 0.15], \
["2015-01-01", 0.15], ["2015-01-01"…`
  - candidate: `[["2015-01-01", 0.2]]`

### Stored arrays (22)

- households: home0, current law: `income_tax|0` (values)
- households: home1, current law: `income_tax|1` (values)
- households: home10, current law: `income_tax|10` (values)
- households: home11, current law: `income_tax|11` (values)
- households: home12, current law: `income_tax|12` (values)
- households: home13, current law: `income_tax|13` (values)
- households: home14, current law: `income_tax|14` (values)
- households: home15, current law: `income_tax|15` (values)
- households: home16, current law: `income_tax|16` (values)
- households: home17, current law: `income_tax|17` (values)
- households: home18, current law: `income_tax|18` (values)
- households: home19, current law: `income_tax|19` (values)
- households: home2, current law: `income_tax|2` (values)
- households: home20, current law: `income_tax|20` (values)
- households: home21, current law: `income_tax|21` (values)
- households: home3, current law: `income_tax|3` (values)
- households: home4, current law: `income_tax|4` (values)
- households: home5, current law: `income_tax|5` (values)
- households: home6, current law: `income_tax|6` (values)
- households: home7, current law: `income_tax|7` (values)
- … and 2 more in report.json

### Calculation errors (1)

- households: home1, current law: `income_tax|1` (raised on the candidate \
only)

**Skipped on both sides**, so not compared:

- households: x: no households

**1 failed on both sides** and could not be compared.

## Failed on both sides

Each raised an error of the same type under both versions, so its values were \
not compared. An error in a households or reform file shows up here.

### Failed on both sides (1)

- households: home2, current law: `income_tax|2` (same error)
  - baseline: `{"message": "no rent", "type": "LookupError"}`
  - candidate: `{"message": "no rent", "type": "LookupError"}`

## YAML test cases

130 of the baseline's test cases check a variable whose values differ; 102 \
were run on both sides with the baseline's test files, and 34 calculated a \
different value.

- `income_tax.yaml#0` (changed)
- `income_tax.yaml#1` case 1
- `income_tax.yaml#2` case 2
- `income_tax.yaml#3` case 3 (changed)
- `income_tax.yaml#4` case 4
- `income_tax.yaml#5` case 5
- `income_tax.yaml#6` case 6 (changed)
- `income_tax.yaml#7`
- `income_tax.yaml#8` case 8
- `income_tax.yaml#9` case 9 (changed)
- `income_tax.yaml#10` case 10
- `income_tax.yaml#11` case 11
- `income_tax.yaml#12` case 12 (changed)
- `income_tax.yaml#13` case 13
- `income_tax.yaml#14`
- `income_tax.yaml#15` case 15 (changed)
- `income_tax.yaml#16` case 16
- `income_tax.yaml#17` case 17
- `income_tax.yaml#18` case 18 (changed)
- `income_tax.yaml#19` case 19
- `income_tax.yaml#20` case 20
- `income_tax.yaml#21` (changed)
- `income_tax.yaml#22` case 22
- `income_tax.yaml#23` case 23
- `income_tax.yaml#24` case 24 (changed)
- `income_tax.yaml#25` case 25
- `income_tax.yaml#26` case 26
- `income_tax.yaml#27` case 27 (changed)
- `income_tax.yaml#28`
- `income_tax.yaml#29` case 29
- `income_tax.yaml#30` case 30 (changed)
- `income_tax.yaml#31` case 31
- `income_tax.yaml#32` case 32
- `income_tax.yaml#33` case 33 (changed)
- `income_tax.yaml#34` case 34
- `income_tax.yaml#35`
- `income_tax.yaml#36` case 36 (changed)
- `income_tax.yaml#37` case 37
- `income_tax.yaml#38` case 38
- `income_tax.yaml#39` case 39 (changed)
- `income_tax.yaml#40` case 40
- `income_tax.yaml#41` case 41
- `income_tax.yaml#42` (changed)
- `income_tax.yaml#43` case 43
- `income_tax.yaml#44` case 44
- `income_tax.yaml#45` case 45 (changed)
- `income_tax.yaml#46` case 46
- `income_tax.yaml#47` case 47
- `income_tax.yaml#48` case 48 (changed)
- `income_tax.yaml#49`
- `income_tax.yaml#50` case 50
- `income_tax.yaml#51` case 51 (changed)
- `income_tax.yaml#52` case 52
- `income_tax.yaml#53` case 53
- `income_tax.yaml#54` case 54 (changed)
- `income_tax.yaml#55` case 55
- `income_tax.yaml#56`
- `income_tax.yaml#57` case 57 (changed)
- `income_tax.yaml#58` case 58
- `income_tax.yaml#59` case 59
- `income_tax.yaml#60` case 60 (changed)
- `income_tax.yaml#61` case 61
- `income_tax.yaml#62` case 62
- `income_tax.yaml#63` (changed)
- `income_tax.yaml#64` case 64
- `income_tax.yaml#65` case 65
- `income_tax.yaml#66` case 66 (changed)
- `income_tax.yaml#67` case 67
- `income_tax.yaml#68` case 68
- `income_tax.yaml#69` case 69 (changed)
- `income_tax.yaml#70`
- `income_tax.yaml#71` case 71
- `income_tax.yaml#72` case 72 (changed)
- `income_tax.yaml#73` case 73
- `income_tax.yaml#74` case 74
- `income_tax.yaml#75` case 75 (changed)
- `income_tax.yaml#76` case 76
- `income_tax.yaml#77`
- `income_tax.yaml#78` case 78 (changed)
- `income_tax.yaml#79` case 79
- `income_tax.yaml#80` case 80
- `income_tax.yaml#81` case 81 (changed)
- `income_tax.yaml#82` case 82
- `income_tax.yaml#83` case 83
- `income_tax.yaml#84` (changed)
- `income_tax.yaml#85` case 85
- `income_tax.yaml#86` case 86
- `income_tax.yaml#87` case 87 (changed)
- `income_tax.yaml#88` case 88
- `income_tax.yaml#89` case 89
- `income_tax.yaml#90` case 90 (changed)
- `income_tax.yaml#91`
- `income_tax.yaml#92` case 92
- `income_tax.yaml#93` case 93 (changed)
- `income_tax.yaml#94` case 94
- `income_tax.yaml#95` case 95
- `income_tax.yaml#96` case 96 (changed)
- `income_tax.yaml#97` case 97
- `income_tax.yaml#98`
- `income_tax.yaml#99` case 99 (changed)
- … and 2 more in report.json

## Listed but not counted

Descriptions, metadata and formula source code.

### Formula source (1)

- systems: baseline: `income_tax` (formula)
  - baseline: `{"formula": "a"}`
  - candidate: `{"formula": "b"}`

## Notes

- one note
- another note

## Run times (seconds)

| Side | Stage | Seconds |
| --- | --- | --- |
| baseline | environment | 1.5 |
| baseline | record | 2.0 |
| candidate | record | 2.5 |
| candidate | test-cases | 0.5 |
"""
NO_DIFFERENCES_REPORT = """\
# Version comparison: policyengine_core.country_template

| | Baseline | Candidate |
| --- | --- | --- |

Parts compared: systems. Years: 2025.

**No differences** in the compared values.

## Run times (seconds)

| Side | Stage | Seconds |
| --- | --- | --- |
| baseline | record | 1.0 |
"""
FAILED_ONLY_REPORT = """\
# Version comparison: policyengine_core.country_template

| | Baseline | Candidate |
| --- | --- | --- |

Parts compared: households, population. Years: 2025.
Households: 1.
Population sample: skipped on both sides (see below).

No counted differences in the compared values.

**Skipped on both sides**, so not compared:

- population: current law: no Microsimulation

**1 failed on both sides** and could not be compared.

## Failed on both sides

Each raised an error of the same type under both versions, so its values were \
not compared. An error in a households or reform file shows up here.

### Failed on both sides (1)

- households: home0, current law: `income_tax|0` (different message)
  - baseline: `{"message": "a", "type": "ValueError"}`
  - candidate: `{"message": "b", "type": "ValueError"}`

## Run times (seconds)

| Side | Stage | Seconds |
| --- | --- | --- |
"""
SAMPLED_POPULATION_REPORT = """\
# Version comparison: policyengine_core.country_template

| | Baseline | Candidate |
| --- | --- | --- |

Parts compared: population, tests. Years: 2025.
Population sample: 5 households from the default dataset.

**1 differences** in the compared values.

| Category | Differences |
| --- | --- |
| weights and totals | 1 |

## Differences

### Weights and totals (1)

- population: current law: `income_tax|0` (values)

## Run times (seconds)

| Side | Stage | Seconds |
| --- | --- | --- |
"""
COMPARED_DIFFERENCES = [
    (
        "missing records",
        "households: away, changes rate",
        "away",
        "run on one side only",
        None,
        None,
        None,
    ),
    (
        "missing records",
        "systems: reform only on the baseline",
        "only on the baseline",
        "recorded on one side only",
        None,
        None,
        None,
    ),
    (
        "missing records",
        "systems: reform only on the candidate",
        "only on the candidate",
        "recorded on one side only",
        None,
        None,
        None,
    ),
    (
        "missing records",
        "test case: a.yaml#2",
        "a.yaml#2",
        "run on one side only",
        None,
        None,
        None,
    ),
    (
        "parameter values",
        "systems: baseline",
        "broken",
        "raised on the candidate only",
        None,
        {"type": "ValueError", "message": "cannot read"},
        None,
    ),
    (
        "parameter values",
        "systems: reform changes rate",
        "rate",
        "values",
        [["2020-01-01", 0.2]],
        [["2020-01-01", 0.3]],
        None,
    ),
    (
        "parameter values",
        "systems: switched on gov.switch",
        "limit",
        "only on one side",
        [["2020-01-01", 5]],
        None,
        None,
    ),
    (
        "calculation errors",
        "households: home, changes rate",
        "household",
        "raised on the candidate only",
        None,
        {"type": "SituationParsingError", "message": "bad"},
        None,
    ),
    (
        "calculation errors",
        "households: home, changes rate",
        "only_baseline|2022",
        "raised on the baseline only",
        {"type": "ValueError", "message": "w"},
        None,
        "only_baseline",
    ),
    (
        "calculation errors",
        "households: home, changes rate",
        "only_candidate|2022",
        "raised on the candidate only",
        None,
        {"type": "ValueError", "message": "w"},
        "only_candidate",
    ),
    (
        "calculation errors",
        "households: home, changes rate",
        "salary|2022",
        "different error",
        {"type": "TypeError", "message": "z"},
        {"type": "KeyError", "message": "z"},
        "salary",
    ),
    (
        "calculation errors",
        "population: current law",
        "population",
        "raised on the candidate only",
        None,
        {"type": "OSError", "message": "no dataset"},
        None,
    ),
    (
        "calculation errors",
        "systems: reform fails differently",
        "fails differently",
        "different error",
        {"type": "ValueError", "message": "x"},
        {"type": "KeyError", "message": "x"},
        None,
    ),
    (
        "calculation errors",
        "systems: reform fails on one side",
        "fails on one side",
        "raised on the candidate only",
        None,
        {"type": "ValueError", "message": "y"},
        None,
    ),
    (
        "test cases",
        "test case: a.yaml#1",
        "income_tax|2022-01",
        "raised on the candidate only",
        None,
        {"type": "LookupError", "message": "gone"},
        "income_tax",
    ),
    (
        "failed on both sides",
        "households: changes rate",
        "reform",
        "same error",
        {"type": "ValueError", "message": "cannot build the reform"},
        {"type": "ValueError", "message": "cannot build the reform"},
        None,
    ),
    (
        "failed on both sides",
        "households: home, changes rate",
        "rent|2022",
        "different message",
        {"type": "LookupError", "message": "no rent on the baseline"},
        {"type": "LookupError", "message": "no rent on the candidate"},
        "rent",
    ),
    (
        "failed on both sides",
        "population: current law",
        "income_tax|2022",
        "same error",
        {"type": "LookupError", "message": "no variable"},
        {"type": "LookupError", "message": "no variable"},
        "income_tax",
    ),
    (
        "failed on both sides",
        "systems: baseline",
        "broken_on_both",
        "same error",
        {"type": "ValueError", "message": "cannot read"},
        {"type": "ValueError", "message": "cannot read"},
        None,
    ),
    (
        "failed on both sides",
        "systems: reform fails",
        "fails",
        "different message",
        {"type": "ValueError", "message": "no parameter on the baseline"},
        {"type": "ValueError", "message": "no parameter on the candidate"},
        None,
    ),
    (
        "failed on both sides",
        "test case: a.yaml#0",
        "case",
        "same error",
        {"type": "ValueError", "message": "same"},
        {"type": "ValueError", "message": "same"},
        None,
    ),
    (
        "failed on both sides",
        "test case: a.yaml#1",
        "salary|2022-01",
        "same error",
        {"type": "ValueError", "message": "v"},
        {"type": "ValueError", "message": "v"},
        "salary",
    ),
    (
        "variable descriptions",
        "systems: switched on gov.switch",
        "tax",
        "label",
        {"label": "Tax"},
        {"label": "Switched tax"},
        None,
    ),
]
EXPECTED_TEST_CASES = {
    "variables": ["disposable_income", "income_tax", "total_taxes"],
    "tests_root": str(Path(country_template.__file__).resolve().parent / "tests"),
    "listed": 13,
    "run": 2,
    "cases": [
        {
            "id": "disposable_income.yaml#0",
            "name": "Person earning no salary in Jan 2015",
            "changed": False,
        },
        {
            "id": "disposable_income.yaml#4",
            "name": "Person earning 2500 in Jan 2016",
            "changed": True,
        },
    ],
}
EXPECTED_NOTES = ["tests: 13 cases were listed and 2 run (--max-test-cases)"]
EXPECTED_TEST_CASE_DIFFERENCES = {("test cases", "test case: disposable_income.yaml#4")}
