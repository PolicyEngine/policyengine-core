"""What the benchmark's ``run`` and ``main`` do, step by step.

``scripts/benchmark_country_packages.py`` runs each side's subcommands in a
new process with ``_run_in_side``. These tests put a stand-in in its place
that writes the record each subcommand would write, so they can record, for
each path through ``run`` and ``main``, the processes started and their
order, the files written, the messages printed and the exit code, without
starting a process.
"""

import importlib.util
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from typing import NamedTuple

import pytest

SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "benchmark_country_packages.py"
)
TEMPLATE = "policyengine_core.country_template"
SITUATION = {"persons": {"earner": {"salary": {"2022-01": 4_000}}}}
REFORM = {"taxes.income_tax_rate": 0.25}
MACHINE = {"cpu": "test CPU", "cpu_count": 2, "load_average_start": [1.0, 0.5, 0.25]}
LOAD_AVERAGE_END = [2.0, 1.0, 0.5]


def load_benchmark_script():
    spec = importlib.util.spec_from_file_location(
        "benchmark_country_packages_run_results", SCRIPT_PATH
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def benchmark():
    return load_benchmark_script()


@pytest.fixture
def machine_stand_ins(benchmark, monkeypatch):
    monkeypatch.setattr(benchmark, "_machine_description", lambda: dict(MACHINE))
    monkeypatch.setattr(benchmark, "_load_average", lambda: list(LOAD_AVERAGE_END))


def measured(stage, wall_seconds):
    return {
        "stage": stage,
        "counted": False,
        "error": None,
        "parts": {"total": {"wall_seconds": wall_seconds, "cpu_seconds": 0.25}},
        "wall_seconds": wall_seconds,
        "cpu_seconds": 0.25,
        "peak_rss_bytes": 1_000_000,
        "rss_growth_bytes": 2_000,
        "result_sum": 10.0,
        "result_nan_count": 0,
    }


class SideStandIn:
    """A stand-in for ``_run_in_side`` that writes each subcommand's record.

    It records each call, and fails the calls it is told to fail.
    """

    def __init__(self, *, describe=None, samples=None, failing_measurements=()):
        self.calls = []
        self.describe = describe or {}
        self.samples = samples or {}
        self.failing_measurements = set(failing_measurements)

    def __call__(self, python, arguments, workdir):
        self.calls.append((python, list(arguments), Path(workdir)))
        side = Path(workdir).name
        command = arguments[0]
        record_path = Path(arguments[arguments.index("--record") + 1])
        if command == "describe":
            outcome = self.describe.get(side, {"python": "3.13.0", "versions": {}})
            if outcome == "fail":
                return subprocess.CompletedProcess(
                    arguments, 1, "", "first\nsecond\nno such file\n"
                )
            record = outcome
        elif command == "sample":
            record = self.samples.get(
                side,
                {"households": 5, "people": 12, "household_ids_sha256": "same"},
            )
        else:
            stage = arguments[arguments.index("--stage") + 1]
            name = record_path.stem.removeprefix(f"{stage}-")
            if (stage, side, name) in self.failing_measurements:
                return subprocess.CompletedProcess(arguments, 1, "", "boom\n")
            record = measured(stage, 0.5 if side == "baseline" else 0.75)
            record["counted"] = "--counted" in arguments
        record_path.write_text(json.dumps(record), encoding="utf-8")
        return subprocess.CompletedProcess(arguments, 0, "", "")


def run_arguments(benchmark, tmp_path, *extra):
    situation = tmp_path / "situation.json"
    situation.write_text(json.dumps(SITUATION), encoding="utf-8")
    reform = tmp_path / "reform.yaml"
    reform.write_text("taxes.income_tax_rate: 0.25\n", encoding="utf-8")
    return benchmark._parser().parse_args(
        [
            "run",
            "--country-package",
            TEMPLATE,
            "--baseline-python",
            sys.executable,
            "--candidate-python",
            sys.executable,
            "--variable",
            "disposable_income",
            "--period",
            "2022-01",
            "--situation",
            str(situation),
            "--reform",
            str(reform),
            "--dataset",
            "no-such-data.h5",
            "--population-size",
            "5",
            "--population-seed",
            "7",
            "--output",
            str(tmp_path / "out"),
            *extra,
        ]
    )


EXPECTED_PLAN = {
    "country_package": TEMPLATE,
    "variable": "disposable_income",
    "period": "2022-01",
    "situation": SITUATION,
    "reform": REFORM,
    "dataset": "no-such-data.h5",
    "population_size": 5,
    "population_seed": "7",
}


def measure_call(python, output, side, stage, name):
    arguments = [
        "measure",
        "--plan",
        str(output / "plan.json"),
        "--stage",
        stage,
        "--record",
        str(output / side / f"{stage}-{name}.json"),
    ]
    if stage == "population":
        arguments += ["--sample", str(output / side / "population.pkl")]
    if name == "counted":
        arguments.append("--counted")
    return (python, arguments, output / side)


@pytest.mark.usefixtures("machine_stand_ins")
def test_run_starts_each_process_in_order_and_writes_the_plan_and_both_reports(
    benchmark, monkeypatch, tmp_path, capsys
):
    sides = SideStandIn(
        describe={
            "baseline": {"python": "3.13.0", "versions": {"policyengine-core": "1"}},
            "candidate": {"python": "3.13.1", "versions": {"policyengine-core": "2"}},
        }
    )
    monkeypatch.setattr(benchmark, "_run_in_side", sides)
    arguments = run_arguments(
        benchmark,
        tmp_path,
        "--stages",
        "population",
        "import",
        "population",
        "--repeats",
        "2",
    )

    assert benchmark.run(arguments) == 0

    output = (tmp_path / "out").resolve()
    python = benchmark._resolve_side_python(
        "baseline", sys.executable, None, output, ""
    )
    assert (output / "plan.json").read_text(encoding="utf-8") == json.dumps(
        EXPECTED_PLAN, indent=2
    )
    assert (output / ".benchmark-country-packages").is_file()
    assert sides.calls == [
        (
            python,
            [
                "describe",
                "--country-package",
                TEMPLATE,
                "--record",
                str(output / side / "environment.json"),
            ],
            output / side,
        )
        for side in ("baseline", "candidate")
    ] + [
        (
            python,
            [
                "sample",
                "--plan",
                str(output / "plan.json"),
                "--output",
                str(output / side / "population.pkl"),
                "--record",
                str(output / side / "population.json"),
            ],
            output / side,
        )
        for side in ("baseline", "candidate")
    ] + [
        measure_call(python, output, "baseline", "population", "repeat-1"),
        measure_call(python, output, "candidate", "population", "repeat-1"),
        measure_call(python, output, "baseline", "import", "repeat-1"),
        measure_call(python, output, "candidate", "import", "repeat-1"),
        measure_call(python, output, "candidate", "population", "repeat-2"),
        measure_call(python, output, "baseline", "population", "repeat-2"),
        measure_call(python, output, "candidate", "import", "repeat-2"),
        measure_call(python, output, "baseline", "import", "repeat-2"),
        measure_call(python, output, "baseline", "population", "counted"),
        measure_call(python, output, "candidate", "population", "counted"),
        measure_call(python, output, "baseline", "import", "counted"),
        measure_call(python, output, "candidate", "import", "counted"),
    ]

    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert list(report) == [
        "country_package",
        "stages",
        "repeats",
        "plan",
        "machine",
        "sides",
        "samples",
        "summary",
        "measurements",
        "counted",
    ]
    assert report["country_package"] == TEMPLATE
    assert report["stages"] == ["population", "import"]
    assert report["repeats"] == 2
    assert report["plan"] == EXPECTED_PLAN
    assert report["machine"] == {**MACHINE, "load_average_end": LOAD_AVERAGE_END}
    assert report["sides"] == {
        "baseline": {
            "python": "3.13.0",
            "versions": {"policyengine-core": "1"},
            "python_path": python,
        },
        "candidate": {
            "python": "3.13.1",
            "versions": {"policyengine-core": "2"},
            "python_path": python,
        },
    }
    assert report["samples"] == {
        side: {"households": 5, "people": 12, "household_ids_sha256": "same"}
        for side in ("baseline", "candidate")
    }
    expected_order = [
        ("population", "baseline", 1),
        ("population", "candidate", 1),
        ("import", "baseline", 1),
        ("import", "candidate", 1),
        ("population", "candidate", 2),
        ("population", "baseline", 2),
        ("import", "candidate", 2),
        ("import", "baseline", 2),
    ]
    assert report["measurements"] == [
        {
            **measured(stage, 0.5 if side == "baseline" else 0.75),
            "stage": stage,
            "side": side,
            "repeat": repeat,
            "counted": False,
        }
        for stage, side, repeat in expected_order
    ]
    assert report["counted"] == [
        {
            **measured(stage, 0.5 if side == "baseline" else 0.75),
            "stage": stage,
            "side": side,
            "repeat": None,
            "counted": True,
        }
        for stage in ("population", "import")
        for side in ("baseline", "candidate")
    ]
    assert report["summary"] == json.loads(
        json.dumps(benchmark.summarise(report["measurements"]))
    )
    assert (output / "report.md").read_text(
        encoding="utf-8"
    ) == benchmark.render_report(report)

    messages = capsys.readouterr()
    assert messages.out == ""
    assert messages.err.splitlines() == [
        "Choosing the population sample: baseline",
        "Choosing the population sample: candidate",
        "[1/12] population, baseline, repeat-1: 500.0 ms",
        "[2/12] population, candidate, repeat-1: 750.0 ms",
        "[3/12] import, baseline, repeat-1: 500.0 ms",
        "[4/12] import, candidate, repeat-1: 750.0 ms",
        "[5/12] population, candidate, repeat-2: 750.0 ms",
        "[6/12] population, baseline, repeat-2: 500.0 ms",
        "[7/12] import, candidate, repeat-2: 750.0 ms",
        "[8/12] import, baseline, repeat-2: 500.0 ms",
        "[9/12] population, baseline, counted: 500.0 ms",
        "[10/12] population, candidate, counted: 750.0 ms",
        "[11/12] import, baseline, counted: 500.0 ms",
        "[12/12] import, candidate, counted: 750.0 ms",
        f"Wrote {output / 'report.md'} and {output / 'report.json'}",
    ]


@pytest.mark.usefixtures("machine_stand_ins")
def test_run_records_a_side_without_its_sample_and_a_failed_process_and_exits_3(
    benchmark, monkeypatch, tmp_path, capsys
):
    sample_error = {"type": "KeyError", "message": "no household_id column"}
    sides = SideStandIn(
        samples={"candidate": {"error": sample_error}},
        failing_measurements={("household", "baseline", "repeat-1")},
    )
    monkeypatch.setattr(benchmark, "_run_in_side", sides)
    arguments = run_arguments(
        benchmark, tmp_path, "--stages", "household", "population", "--repeats", "1"
    )

    assert benchmark.run(arguments) == 3

    output = (tmp_path / "out").resolve()
    measured_calls = [
        (Path(call[2]).name, call[1][call[1].index("--record") + 1])
        for call in sides.calls
        if call[1][0] == "measure"
    ]
    assert measured_calls == [
        ("baseline", str(output / "baseline" / "household-repeat-1.json")),
        ("candidate", str(output / "candidate" / "household-repeat-1.json")),
        ("baseline", str(output / "baseline" / "population-repeat-1.json")),
        ("baseline", str(output / "baseline" / "household-counted.json")),
        ("candidate", str(output / "candidate" / "household-counted.json")),
        ("baseline", str(output / "baseline" / "population-counted.json")),
    ]
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["samples"]["candidate"] == {"error": sample_error}
    assert report["measurements"][0] == {
        "stage": "household",
        "side": "baseline",
        "repeat": 1,
        "counted": False,
        "error": {"type": "ProcessFailed", "message": "exit code 1: boom"},
    }
    no_sample = {
        "type": "NoSample",
        "message": "this side's population sample could not be made",
    }
    assert report["measurements"][3] == {
        "stage": "population",
        "side": "candidate",
        "repeat": 1,
        "counted": False,
        "error": no_sample,
    }
    assert report["counted"][3] == {
        "stage": "population",
        "side": "candidate",
        "repeat": None,
        "counted": True,
        "error": no_sample,
    }
    assert [record.get("error") is None for record in report["measurements"]] == [
        False,
        True,
        True,
        False,
    ]
    assert capsys.readouterr().err.splitlines()[2:] == [
        "[1/8] household, baseline, repeat-1: failed: ProcessFailed",
        "[2/8] household, candidate, repeat-1: 750.0 ms",
        "[3/8] population, baseline, repeat-1: 500.0 ms",
        "[4/8] population, candidate, repeat-1: failed: NoSample",
        "[5/8] household, baseline, counted: 500.0 ms",
        "[6/8] household, candidate, counted: 750.0 ms",
        "[7/8] population, baseline, counted: 500.0 ms",
        "[8/8] population, candidate, counted: failed: NoSample",
        f"Wrote {output / 'report.md'} and {output / 'report.json'}",
    ]


@pytest.mark.usefixtures("machine_stand_ins")
def test_run_without_the_population_stage_chooses_no_sample(
    benchmark, monkeypatch, tmp_path
):
    sides = SideStandIn()
    monkeypatch.setattr(benchmark, "_run_in_side", sides)
    arguments = run_arguments(benchmark, tmp_path, "--stages", "import")

    assert benchmark.run(arguments) == 0

    output = (tmp_path / "out").resolve()
    assert [call[1][0] for call in sides.calls] == [
        "describe",
        "describe",
        *["measure"] * 12,
    ]
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["samples"] == {}
    assert report["stages"] == ["import"]
    assert report["repeats"] == 5


@pytest.mark.usefixtures("machine_stand_ins")
def test_run_refuses_fewer_than_one_repeat_before_writing_anything(
    benchmark, monkeypatch, tmp_path
):
    sides = SideStandIn()
    monkeypatch.setattr(benchmark, "_run_in_side", sides)
    arguments = run_arguments(benchmark, tmp_path, "--repeats", "0")

    with pytest.raises(benchmark.PlanError, match=r"^--repeats must be at least 1$"):
        benchmark.run(arguments)

    assert not (tmp_path / "out").exists()
    assert sides.calls == []


@pytest.mark.usefixtures("machine_stand_ins")
def test_run_refuses_a_side_that_cannot_run_the_script(
    benchmark, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        benchmark, "_run_in_side", SideStandIn(describe={"baseline": "fail"})
    )
    arguments = run_arguments(benchmark, tmp_path)
    python = benchmark._resolve_side_python(
        "baseline", sys.executable, None, tmp_path, ""
    )

    with pytest.raises(benchmark.SideError) as raised:
        benchmark.run(arguments)

    assert str(raised.value) == (
        f"baseline: {python} could not run this script:\nfirst\nsecond\nno such file"
    )


@pytest.mark.usefixtures("machine_stand_ins")
def test_run_refuses_a_side_that_cannot_import_the_package(
    benchmark, monkeypatch, tmp_path
):
    sides = SideStandIn(
        describe={
            "candidate": {"error": {"type": "ImportError", "message": "no module"}}
        }
    )
    monkeypatch.setattr(benchmark, "_run_in_side", sides)
    arguments = run_arguments(benchmark, tmp_path)
    python = benchmark._resolve_side_python(
        "candidate", sys.executable, None, tmp_path, ""
    )

    with pytest.raises(benchmark.SideError) as raised:
        benchmark.run(arguments)

    assert str(raised.value) == (
        f"candidate: {python} cannot import {TEMPLATE}: ImportError: no module"
    )
    assert [call[1][0] for call in sides.calls] == ["describe", "describe"]


@pytest.mark.usefixtures("machine_stand_ins")
def test_run_reads_no_situation_or_reform_file_it_is_not_given(
    benchmark, monkeypatch, tmp_path
):
    monkeypatch.setattr(benchmark, "_run_in_side", SideStandIn())
    arguments = benchmark._parser().parse_args(
        [
            "run",
            "--country-package",
            TEMPLATE,
            "--baseline-python",
            sys.executable,
            "--candidate-python",
            sys.executable,
            "--stages",
            "import",
            "--repeats",
            "1",
            "--output",
            str(tmp_path / "out"),
        ]
    )

    assert benchmark.run(arguments) == 0

    plan = json.loads((tmp_path / "out" / "plan.json").read_text(encoding="utf-8"))
    defaults = benchmark.PACKAGE_DEFAULTS[TEMPLATE]
    assert plan == {
        "country_package": TEMPLATE,
        "variable": defaults["variable"],
        "period": defaults["period"],
        "situation": defaults["situation"],
        "reform": defaults["reform"],
        "dataset": None,
        "population_size": 1_000,
        "population_seed": "0",
    }


# main


def main_run_arguments(tmp_path, *extra):
    return [
        "run",
        "--country-package",
        TEMPLATE,
        "--baseline-python",
        sys.executable,
        "--candidate-python",
        sys.executable,
        "--output",
        str(tmp_path / "out"),
        *extra,
    ]


@pytest.mark.usefixtures("machine_stand_ins")
def test_main_exits_with_2_on_an_argument_it_cannot_use(benchmark, tmp_path, capsys):
    assert benchmark.main(main_run_arguments(tmp_path, "--repeats", "0")) == 2
    assert capsys.readouterr().err == "error: --repeats must be at least 1\n"


@pytest.mark.usefixtures("machine_stand_ins")
def test_main_exits_with_3_when_a_side_cannot_be_set_up(benchmark, tmp_path, capsys):
    missing = tmp_path / "missing" / "python"
    arguments = main_run_arguments(tmp_path)
    arguments[arguments.index("--baseline-python") + 1] = str(missing)

    assert benchmark.main(arguments) == 3
    assert capsys.readouterr().err == (
        f"error: baseline: no Python interpreter at {missing}\n"
    )


def test_main_exits_with_4_and_prints_the_traceback_when_the_command_fails(
    benchmark, monkeypatch, tmp_path, capsys
):
    def failing_run(arguments):
        message = f"run failed for {arguments.country_package}"
        raise RuntimeError(message)

    monkeypatch.setattr(benchmark, "run", failing_run)

    assert benchmark.main(main_run_arguments(tmp_path)) == 4
    error_text = capsys.readouterr().err
    assert error_text.startswith("Traceback (most recent call last):\n")
    assert error_text.endswith(f"RuntimeError: run failed for {TEMPLATE}\n")


class MeasureCase(NamedTuple):
    extra: list
    sample: object
    counted: bool


@pytest.mark.parametrize(
    "case",
    [
        MeasureCase(extra=[], sample=None, counted=False),
        MeasureCase(
            extra=["--sample", "sample.pkl", "--counted"],
            sample="sample.pkl",
            counted=True,
        ),
    ],
)
def test_main_measure_writes_the_record_measure_stage_returns(
    benchmark, monkeypatch, tmp_path, case
):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(EXPECTED_PLAN), encoding="utf-8")
    record_path = tmp_path / "record.json"
    calls = []

    # ``counted`` is keyword-only, as in ``_benchmark_measurement.measure_stage``.
    def measure_stage(plan, stage, sample_path, *, counted):
        calls.append((plan, stage, sample_path, counted))
        return {"stage": stage, "value": "measured \u2713"}

    monkeypatch.setattr(benchmark, "measure_stage", measure_stage)
    arguments = [
        "measure",
        "--plan",
        str(plan_path),
        "--stage",
        "household",
        "--record",
        str(record_path),
        *case.extra,
    ]

    assert benchmark.main(arguments) == 0
    assert calls == [(EXPECTED_PLAN, "household", case.sample, case.counted)]
    assert record_path.read_text(encoding="utf-8") == json.dumps(
        {"stage": "household", "value": "measured \u2713"}, indent=2
    )


def test_main_measure_without_its_plan_file_exits_with_4(benchmark, tmp_path, capsys):
    arguments = [
        "measure",
        "--plan",
        str(tmp_path / "missing.json"),
        "--stage",
        "import",
        "--record",
        str(tmp_path / "record.json"),
    ]

    assert benchmark.main(arguments) == 4
    assert "FileNotFoundError" in capsys.readouterr().err
    assert not (tmp_path / "record.json").exists()


@pytest.mark.parametrize("fails", [False, True])
def test_main_sample_writes_the_sample_or_its_error(
    benchmark, monkeypatch, tmp_path, fails
):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(EXPECTED_PLAN), encoding="utf-8")
    record_path = tmp_path / "population.json"
    calls = []

    def write_population_sample(plan, sample_path):
        calls.append((plan, sample_path))
        if fails:
            message = "the dataset could not be read"
            raise OSError(message)
        return {"households": 5}

    monkeypatch.setattr(benchmark, "write_population_sample", write_population_sample)
    arguments = [
        "sample",
        "--plan",
        str(plan_path),
        "--output",
        str(tmp_path / "population.pkl"),
        "--record",
        str(record_path),
    ]

    assert benchmark.main(arguments) == 0
    assert calls == [(EXPECTED_PLAN, str(tmp_path / "population.pkl"))]
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if fails:
        assert list(record) == ["error"]
        assert record["error"]["type"] == "OSError"
        assert record["error"]["message"] == "the dataset could not be read"
        assert "write_population_sample" in record["error"]["traceback"]
    else:
        assert record_path.read_text(encoding="utf-8") == json.dumps(
            {"households": 5}, indent=2
        )


@pytest.mark.parametrize("fails", [False, True])
def test_main_describe_writes_the_environment_or_its_error(
    benchmark, monkeypatch, tmp_path, fails
):
    record_path = tmp_path / "environment.json"
    calls = []

    def describe_environment(country_package):
        calls.append(country_package)
        if fails:
            message = f"No module named {country_package!r}"
            raise ModuleNotFoundError(message)
        return {"python": "3.13.0"}

    monkeypatch.setattr(benchmark, "describe_environment", describe_environment)
    arguments = [
        "describe",
        "--country-package",
        "policyengine_xx",
        "--record",
        str(record_path),
    ]

    assert benchmark.main(arguments) == 0
    assert calls == ["policyengine_xx"]
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if fails:
        assert record["error"]["type"] == "ModuleNotFoundError"
        assert record["error"]["message"] == "No module named 'policyengine_xx'"
    else:
        assert record_path.read_text(encoding="utf-8") == json.dumps(
            {"python": "3.13.0"}, indent=2
        )


def test_main_returns_4_for_a_command_it_has_no_branch_for(benchmark, monkeypatch):
    class Parser:
        def parse_args(self, argv):
            return Namespace(command="unknown", argv=argv)

    monkeypatch.setattr(benchmark, "_parser", Parser)

    assert benchmark.main(["unknown"]) == 4
