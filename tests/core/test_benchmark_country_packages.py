"""The country-package benchmark (``scripts/benchmark_country_packages.py``).

The script measures the time and memory a country package takes to import,
build its system, build a reformed simulation, calculate one household and
calculate a small population, in two Python environments side by side. These
tests run it on core's country template, which has the same shape as a
country package and needs no download; unlike policyengine-us and
policyengine-uk, it builds its system when its simulation classes are first
read, not when it is imported. None of them depends on how long anything
takes.
"""

import gc
import importlib.util
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

import policyengine_core
from policyengine_core.simulations._simulation_measurements import _Measurements
from policyengine_core.simulations._simulation_stored_values import _StoredValues

SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "benchmark_country_packages.py"
)
TEMPLATE = "policyengine_core.country_template"


def load_benchmark_script():
    assert SCRIPT_PATH.is_file(), f"{SCRIPT_PATH} does not exist"
    spec = importlib.util.spec_from_file_location(
        "benchmark_country_packages", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def benchmark():
    return load_benchmark_script()


@pytest.fixture
def template_plan(benchmark):
    return benchmark.build_plan(country_package=TEMPLATE)


def run_script(*arguments, timeout=600):
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *arguments],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def failed_measurement(stage, side, repeat, error):
    """Return a record as ``measure`` writes it for a failed measurement."""
    return {
        "stage": stage,
        "side": side,
        "repeat": repeat,
        "counted": False,
        "error": error,
        "wall_seconds": None,
        "cpu_seconds": None,
        "parts": {},
        "peak_rss_bytes": None,
        "rss_growth_bytes": None,
        "result_sum": None,
    }


def measurement(stage, side, repeat, wall_seconds, result_sum=10.0):
    """Return a record as ``measure`` writes it, with the figures the summary reads."""
    return {
        "stage": stage,
        "side": side,
        "repeat": repeat,
        "counted": False,
        "error": None,
        "wall_seconds": wall_seconds,
        "cpu_seconds": wall_seconds / 2,
        "parts": {
            "total": {
                "wall_seconds": wall_seconds,
                "cpu_seconds": wall_seconds / 2,
            }
        },
        "peak_rss_bytes": int(wall_seconds * 1000),
        "rss_growth_bytes": int(wall_seconds * 100),
        "result_sum": result_sum,
    }


# The order of measurements


def test_each_repeat_runs_each_stage_on_both_sides_and_alternates_which_goes_first(
    benchmark,
):
    plan = benchmark.measurement_order(stages=["import", "household"], repeats=3)
    timed = [
        (entry["repeat"], entry["stage"], entry["side"])
        for entry in plan
        if not entry["counted"]
    ]
    assert timed == [
        (1, "import", "baseline"),
        (1, "import", "candidate"),
        (1, "household", "baseline"),
        (1, "household", "candidate"),
        (2, "import", "candidate"),
        (2, "import", "baseline"),
        (2, "household", "candidate"),
        (2, "household", "baseline"),
        (3, "import", "baseline"),
        (3, "import", "candidate"),
        (3, "household", "baseline"),
        (3, "household", "candidate"),
    ]


def test_each_stage_gets_one_counted_run_per_side_after_the_timed_runs(benchmark):
    plan = benchmark.measurement_order(stages=["import", "household"], repeats=2)
    counted = [(entry["stage"], entry["side"]) for entry in plan if entry["counted"]]
    assert counted == [
        ("import", "baseline"),
        ("import", "candidate"),
        ("household", "baseline"),
        ("household", "candidate"),
    ]
    first_counted = next(
        position for position, entry in enumerate(plan) if entry["counted"]
    )
    assert all(entry["counted"] for entry in plan[first_counted:])


# The summary


def test_the_summary_gives_each_sides_median_and_minimum_and_the_difference(
    benchmark,
):
    records = [
        measurement("import", "baseline", 1, 10.0),
        measurement("import", "baseline", 2, 12.0),
        measurement("import", "baseline", 3, 11.0),
        measurement("import", "candidate", 1, 9.0),
        measurement("import", "candidate", 2, 8.0),
        measurement("import", "candidate", 3, 13.0),
    ]
    summary = benchmark.summarise(records)
    baseline = summary["import"]["baseline"]
    candidate = summary["import"]["candidate"]
    assert baseline["measurements"] == 3
    assert baseline["wall_seconds"]["median"] == 11.0
    assert baseline["wall_seconds"]["minimum"] == 10.0
    assert candidate["wall_seconds"]["median"] == 9.0
    assert candidate["cpu_seconds"]["median"] == 4.5
    assert baseline["peak_rss_bytes"]["median"] == 11000
    assert candidate["rss_growth_bytes"]["median"] == 900
    difference = summary["import"]["difference"]
    assert difference["wall_seconds_median"] == pytest.approx(-2.0)
    assert difference["wall_seconds_median_percent"] == pytest.approx(-2.0 / 11.0 * 100)
    assert difference["results_equal"] is True


def test_a_failed_measurement_is_counted_and_left_out_of_the_figures(benchmark):
    records = [
        measurement("household", "baseline", 1, 2.0),
        failed_measurement(
            "household",
            "baseline",
            2,
            error={"type": "ValueError", "message": "no such variable"},
        ),
        measurement("household", "candidate", 1, 3.0),
    ]
    summary = benchmark.summarise(records)
    assert summary["household"]["baseline"]["measurements"] == 1
    assert summary["household"]["baseline"]["failed"] == 1
    assert summary["household"]["baseline"]["wall_seconds"]["median"] == 2.0


def test_different_results_on_the_two_sides_are_reported(benchmark):
    records = [
        measurement("household", "baseline", 1, 2.0, result_sum=100.0),
        measurement("household", "candidate", 1, 2.0, result_sum=101.0),
    ]
    summary = benchmark.summarise(records)
    assert summary["household"]["difference"]["results_equal"] is False


def test_the_report_lists_each_stage_with_both_sides_and_the_difference(benchmark):
    records = [
        measurement("import", "baseline", 1, 10.0),
        measurement("import", "candidate", 1, 8.0),
        measurement("household", "baseline", 1, 2.0),
        measurement("household", "candidate", 1, 3.0),
    ]
    report = {
        "country_package": TEMPLATE,
        "repeats": 1,
        "sides": {
            "baseline": {"versions": {"policyengine-core": "3.47.0"}},
            "candidate": {"versions": {"policyengine-core": "3.48.0"}},
        },
        "machine": {"cpu": "test CPU", "cpu_count": 4, "memory_bytes": 2**34},
        "summary": benchmark.summarise(records),
        "counted": [],
    }
    text = benchmark.render_report(report)
    import_rows = [row for row in text.splitlines() if row.startswith("| import")]
    household_rows = [row for row in text.splitlines() if row.startswith("| household")]
    assert import_rows
    assert household_rows
    assert any("10.00 s" in row and "8.00 s" in row for row in import_rows)
    assert any("-2.00 s" in row and "-20.0%" in row for row in import_rows)
    assert "3.47.0" in text
    assert "3.48.0" in text
    assert "test CPU" in text


# The population sample


def test_households_are_chosen_by_the_seed_whatever_the_row_order(benchmark):
    frame = pd.DataFrame(
        {
            "household_id__2024": [1, 1, 2, 3, 3, 3, 4, 5],
            "age__2024": [30, 31, 40, 50, 51, 9, 60, 70],
        }
    )
    chosen = benchmark.select_households(frame, size=2, seed="0")
    shuffled = frame.sample(frac=1.0, random_state=7)
    chosen_from_shuffled = benchmark.select_households(shuffled, size=2, seed="0")
    assert chosen["household_id__2024"].nunique() == 2
    assert set(chosen["household_id__2024"]) == set(
        chosen_from_shuffled["household_id__2024"]
    )
    # Every member of a chosen household comes with it.
    for household_id in set(chosen["household_id__2024"]):
        assert (chosen["household_id__2024"] == household_id).sum() == (
            frame["household_id__2024"] == household_id
        ).sum()


def test_another_seed_can_choose_other_households(benchmark):
    frame = pd.DataFrame({"household_id__2024": list(range(50))})
    choices = {
        frozenset(
            benchmark.select_households(frame, size=3, seed=str(seed))[
                "household_id__2024"
            ]
        )
        for seed in range(5)
    }
    assert len(choices) > 1


def test_the_population_sample_is_written_and_read_back(
    benchmark, template_plan, tmp_path
):
    template_plan["population_size"] = 1
    sample_path = tmp_path / "population.pkl"
    information = benchmark.write_population_sample(template_plan, sample_path)
    assert sample_path.is_file()
    assert information["households"] == 1
    frame = pd.read_pickle(sample_path)  # noqa: S301  # reads a pickle this test wrote itself
    assert len(set(frame["household_id__ETERNITY"])) == 1


def test_a_dataset_named_by_a_relative_file_path_is_found_from_any_folder(
    benchmark, tmp_path, monkeypatch
):
    # The sample is made in a process that runs in the side's own folder.
    dataset_file = tmp_path / "data.h5"
    dataset_file.write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    plan = benchmark.build_plan(TEMPLATE, dataset="data.h5")
    assert plan["dataset"] == str(dataset_file.resolve())
    remote = "hf://policyengine/example/data.h5@1.0"
    assert benchmark.build_plan(TEMPLATE, dataset=remote)["dataset"] == remote


def test_a_symbolic_link_to_a_dataset_keeps_its_own_name(
    benchmark, tmp_path, monkeypatch
):
    # Hugging Face's cache holds each file as a link named like the file,
    # pointing at a blob without a suffix; country packages choose how to
    # read a dataset file by its suffix.
    blob = tmp_path / "blobs" / "9b65fcc2"
    blob.parent.mkdir()
    blob.write_bytes(b"")
    (tmp_path / "data.h5").symlink_to(blob)
    monkeypatch.chdir(tmp_path)
    plan = benchmark.build_plan(TEMPLATE, dataset="data.h5")
    assert Path(plan["dataset"]).is_absolute()
    assert Path(plan["dataset"]).name == "data.h5"


# Measuring one stage


def test_the_household_stage_times_construction_and_calculation(
    benchmark, template_plan
):
    record = benchmark.measure_stage(template_plan, "household")
    assert record["error"] is None
    assert set(record["parts"]) == {"construct", "calculate"}
    for part in record["parts"].values():
        assert part["wall_seconds"] > 0
        assert part["cpu_seconds"] >= 0
    assert record["wall_seconds"] == pytest.approx(
        sum(part["wall_seconds"] for part in record["parts"].values())
    )
    assert record["rss_before_bytes"] > 0
    assert record["peak_rss_bytes"] >= record["rss_after_bytes"] > 0
    defaults = benchmark.PACKAGE_DEFAULTS[TEMPLATE]
    from policyengine_core.country_template import Simulation

    expected = Simulation(situation=template_plan["situation"]).calculate(
        defaults["variable"], defaults["period"]
    )
    assert record["result_sum"] == pytest.approx(float(expected.sum()))


def test_the_reform_stage_applies_the_reform(benchmark, template_plan):
    record = benchmark.measure_stage(template_plan, "reform")
    assert record["error"] is None
    assert record["wall_seconds"] > 0
    template_plan["reform"] = {"taxes.no_such_rate": 0.2}
    failed = benchmark.measure_stage(template_plan, "reform")
    assert failed["error"] is not None
    assert "no_such_rate" in failed["error"]["message"]


def test_classes_a_package_builds_on_first_read_are_read_before_the_stage(
    benchmark, template_plan, monkeypatch
):
    # Core's country template builds its system and dataset when Simulation
    # or Microsimulation is first read; the stage's timed part mustn't.
    events = []
    package = types.ModuleType("package_built_on_first_read")

    def read_on_first_use(name):
        if name in ("Simulation", "Microsimulation"):
            events.append(f"read {name}")
            return name
        raise AttributeError(name)

    package.__getattr__ = read_on_first_use
    monkeypatch.setitem(sys.modules, package.__name__, package)

    def run_stage(plan, package, sample, record, counted):
        events.append("stage")

    monkeypatch.setitem(benchmark.STAGE_RUNNERS, "reform", run_stage)
    template_plan["country_package"] = package.__name__

    record = benchmark.measure_stage(template_plan, "reform")

    assert record["error"] is None
    assert events == ["read Simulation", "read Microsimulation", "stage"]


def test_a_stage_with_no_runner_is_recorded_as_a_plan_error(benchmark, template_plan):
    record = benchmark.measure_stage(template_plan, "no_such_stage")
    assert record["error"]["type"] == "PlanError"
    assert record["error"]["message"] == "no stage named 'no_such_stage'"
    assert record["wall_seconds"] is None
    assert record["rss_before_bytes"] is None


def test_the_population_stage_without_its_sample_is_recorded_as_a_plan_error(
    benchmark, template_plan
):
    record = benchmark.measure_stage(template_plan, "population")
    assert record["error"]["type"] == "PlanError"
    assert record["error"]["message"] == "the population stage needs its sample"
    assert record["wall_seconds"] is None
    assert record["rss_before_bytes"] is None


def test_the_system_build_stage_builds_a_system(benchmark, template_plan):
    record = benchmark.measure_stage(template_plan, "system_build")
    assert record["error"] is None
    assert record["wall_seconds"] > 0
    assert set(record["parts"]) == {"total"}


def test_the_population_stage_calculates_the_sample(benchmark, template_plan, tmp_path):
    template_plan["population_size"] = 2
    sample_path = tmp_path / "population.pkl"
    benchmark.write_population_sample(template_plan, sample_path)
    record = benchmark.measure_stage(
        template_plan, "population", sample_path=sample_path
    )
    assert record["error"] is None
    assert set(record["parts"]) == {"construct", "calculate"}
    assert record["result_sum"] is not None


def test_a_counted_system_build_records_step_timings(benchmark, template_plan):
    record = benchmark.measure_stage(template_plan, "system_build", counted=True)
    assert record["error"] is None
    names = [step["name"] for step in record["step_timings"]["steps"]]
    assert "TaxBenefitSystem.__init__" in names


def test_a_counted_household_records_counters_and_retained_bytes(
    benchmark, template_plan
):
    record = benchmark.measure_stage(template_plan, "household", counted=True)
    assert record["error"] is None
    counts = record["calculation_counts"]
    assert counts["formulas"]
    assert {cache["cache"] for cache in counts["caches"]} >= {
        "computed_values",
        "stored_values",
    }
    assert record["memory_usage"]["total_nb_bytes"] > 0


def test_a_core_without_the_measuring_tools_is_recorded_as_lacking_them(
    benchmark, template_plan, monkeypatch
):
    monkeypatch.delattr(policyengine_core, "record_step_timings")
    # Deleted from the part of Simulation that defines it.
    monkeypatch.delattr(_Measurements, "count_calculations")
    built = benchmark.measure_stage(template_plan, "system_build", counted=True)
    calculated = benchmark.measure_stage(template_plan, "household", counted=True)
    assert built["error"] is None
    assert calculated["error"] is None
    assert built["step_timings"] is None
    assert "record_step_timings" in built["unavailable"]["step_timings"]
    assert calculated["calculation_counts"] is None
    assert "count_calculations" in calculated["unavailable"]["calculation_counts"]


# The command


def test_measure_runs_the_import_in_a_new_process(benchmark, template_plan, tmp_path):
    # The template builds its system when Simulation, Microsimulation, system
    # or DATASETS is first read, and _first_use is the module that builds
    # them, so importing it builds a system, as importing policyengine-us
    # does. This process has already imported it, so the recorded build
    # shows the import ran in a new process.
    template_plan["country_package"] = f"{TEMPLATE}._first_use"
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(template_plan))
    record_path = tmp_path / "import.json"
    completed = run_script(
        "measure",
        "--plan",
        str(plan_path),
        "--stage",
        "import",
        "--counted",
        "--record",
        str(record_path),
    )
    assert completed.returncode == 0, completed.stderr
    record = json.loads(record_path.read_text())
    assert record["error"] is None
    assert record["wall_seconds"] > 0
    names = [step["name"] for step in record["step_timings"]["steps"]]
    assert "TaxBenefitSystem.__init__" in names


def test_the_country_packages_version_is_found_without_a_files_list(
    benchmark, monkeypatch
):
    # An editable install (as `uv sync` makes of a country package's own
    # checkout) lists no files, so importlib.metadata cannot map its module
    # to its distribution.
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "packages_distributions", dict)
    description = benchmark.describe_environment("pytest_rerunfailures")
    assert description["versions"].get("pytest-rerunfailures") == (
        importlib.metadata.version("pytest-rerunfailures")
    )


def test_run_measures_both_sides_and_writes_the_reports(tmp_path):
    output = tmp_path / "results"
    completed = run_script(
        "run",
        "--country-package",
        TEMPLATE,
        "--baseline-python",
        sys.executable,
        "--candidate-python",
        sys.executable,
        "--stages",
        "household",
        "--repeats",
        "1",
        "--output",
        str(output),
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads((output / "report.json").read_text())
    assert set(report["sides"]) == {"baseline", "candidate"}
    household = report["summary"]["household"]
    assert household["baseline"]["measurements"] == 1
    assert household["candidate"]["measurements"] == 1
    assert household["difference"]["results_equal"] is True
    assert len(report["counted"]) == 2
    markdown = (output / "report.md").read_text()
    assert "| household" in markdown


def test_a_package_without_defaults_needs_a_situation_reform_variable_and_period(
    tmp_path,
):
    completed = run_script(
        "run",
        "--country-package",
        "policyengine_canada",
        "--baseline-python",
        sys.executable,
        "--candidate-python",
        sys.executable,
        "--output",
        str(tmp_path / "results"),
    )
    assert completed.returncode == 2
    assert "--situation" in completed.stderr
    assert not (tmp_path / "results").exists()


def test_a_side_that_cannot_be_set_up_exits_with_3(tmp_path):
    completed = run_script(
        "run",
        "--country-package",
        TEMPLATE,
        "--baseline-python",
        str(tmp_path / "no-such-python"),
        "--candidate-python",
        sys.executable,
        "--stages",
        "household",
        "--repeats",
        "1",
        "--output",
        str(tmp_path / "results"),
    )
    assert completed.returncode == 3
    assert "baseline" in completed.stderr


def test_run_refuses_a_folder_it_did_not_make(tmp_path):
    output = tmp_path / "results"
    output.mkdir()
    (output / "notes.txt").write_text("someone else's file")
    completed = run_script(
        "run",
        "--country-package",
        TEMPLATE,
        "--baseline-python",
        sys.executable,
        "--candidate-python",
        sys.executable,
        "--output",
        str(output),
    )
    assert completed.returncode == 2
    assert (output / "notes.txt").read_text() == "someone else's file"


# Found in review round 1


def run_on_the_template(output, *arguments):
    """Run both sides in this environment, once, into ``output``."""
    return run_script(
        "run",
        "--country-package",
        TEMPLATE,
        "--baseline-python",
        sys.executable,
        "--candidate-python",
        sys.executable,
        "--repeats",
        "1",
        "--output",
        str(output),
        *arguments,
    )


def test_a_reform_file_with_a_date_key_is_read(tmp_path):
    # YAML reads an unquoted date as a date, which JSON cannot hold.
    reform_file = tmp_path / "reform.yaml"
    reform_file.write_text("taxes.income_tax_rate:\n  2022-01-01: 0.2\n")
    output = tmp_path / "results"
    completed = run_on_the_template(
        output, "--stages", "reform", "--reform", str(reform_file)
    )
    assert completed.returncode == 0, completed.stderr
    plan = json.loads((output / "plan.json").read_text())
    assert plan["reform"] == {"taxes.income_tax_rate": {"2022-01-01": 0.2}}


def test_a_side_that_cannot_import_the_package_stops_before_measuring(tmp_path):
    # Importing the package once, untimed, before the timed runs also writes
    # its bytecode, which the first timed import would otherwise pay for.
    situation_file = tmp_path / "situation.yaml"
    situation_file.write_text("persons: {}\n")
    reform_file = tmp_path / "reform.yaml"
    reform_file.write_text("some.parameter: 1\n")
    output = tmp_path / "results"
    completed = run_script(
        "run",
        "--country-package",
        "benchmark_no_such_country_package",
        "--baseline-python",
        sys.executable,
        "--candidate-python",
        sys.executable,
        "--situation",
        str(situation_file),
        "--reform",
        str(reform_file),
        "--variable",
        "income",
        "--period",
        "2022",
        "--stages",
        "household",
        "--repeats",
        "1",
        "--output",
        str(output),
    )
    assert completed.returncode == 3
    assert "benchmark_no_such_country_package" in completed.stderr
    assert not (output / "baseline" / "household-repeat-1.json").exists()


def test_the_peak_memory_on_linux_starts_with_the_process(
    benchmark, tmp_path, monkeypatch
):
    # Linux keeps getrusage's peak across execve, so a new process would
    # start with the peak of the process that started it.
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nVmHWM:\t   12345 kB\nVmRSS:\t     100 kB\n")
    monkeypatch.setattr(benchmark._measurement, "PROCESS_STATUS", status, raising=False)
    assert benchmark._peak_resident_bytes() == 12345 * 1024


def test_memory_growth_counts_what_the_stage_built(
    benchmark, template_plan, monkeypatch
):
    # The memory reading after the stage is taken while what the stage built
    # is still held, so the growth counts it.
    import weakref

    class Built:
        pass

    references = []

    def build(plan, package, sample, record, counted):
        with benchmark._timed_part(record, "total"):
            built = Built()
        references.append(weakref.ref(built))
        return built

    alive_at_each_reading = []

    def resident_bytes():
        alive_at_each_reading.append(bool(references) and references[0]() is not None)
        return 1_000

    monkeypatch.setitem(benchmark.STAGE_RUNNERS, "system_build", build)
    monkeypatch.setattr(benchmark._measurement, "_resident_bytes", resident_bytes)
    record = benchmark.measure_stage(template_plan, "system_build")
    assert record["error"] is None
    assert alive_at_each_reading == [False, True]


def test_a_side_ignores_pythonpath(benchmark, tmp_path, monkeypatch):
    # Each side imports only its own environment's packages.
    shadow = tmp_path / "shadow" / "benchmark_shadow_package"
    shadow.mkdir(parents=True)
    (shadow / "__init__.py").write_text("")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"country_package": "benchmark_shadow_package"}))
    record_path = tmp_path / "record.json"
    monkeypatch.setenv("PYTHONPATH", str(shadow.parent))
    benchmark._run_in_side(
        sys.executable,
        [
            "measure",
            "--plan",
            str(plan_path),
            "--stage",
            "import",
            "--record",
            str(record_path),
        ],
        tmp_path,
    )
    record = json.loads(record_path.read_text())
    assert (record["error"] or {}).get("type") == "ModuleNotFoundError"


def test_script_runs_with_its_parts_from_its_folder(tmp_path):
    # Each side runs this file with -I, which puts no folder on sys.path, and
    # the tests load it by its path; so its parts must come from its folder.
    copied_folder = tmp_path / "scripts"
    copied_folder.mkdir()
    shutil.copy(SCRIPT_PATH, copied_folder)
    parts = sorted(SCRIPT_PATH.parent.glob("_benchmark_*.py"))
    assert parts, f"{SCRIPT_PATH.parent} holds no _benchmark_*.py part to copy"
    for part in parts:
        shutil.copy(part, copied_folder)

    def run_copy():
        return subprocess.run(
            [sys.executable, "-I", str(copied_folder / SCRIPT_PATH.name), "--help"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    loaded = run_copy()
    assert loaded.returncode == 0, loaded.stdout + loaded.stderr
    marker = "the benchmark loaded this part from the copy's folder"
    (copied_folder / "_benchmark_measurement.py").write_text(
        f"raise RuntimeError({marker!r})\n"
    )
    marked = run_copy()
    assert marked.returncode != 0
    assert marker in marked.stderr


def test_households_are_chosen_as_compare_versions_chooses_them(benchmark):
    # The script keeps its own copy, since an older core on a side lacks
    # compare-versions' module; the docs say both choose alike.
    from policyengine_core.tools._version_comparison import recorder

    frame = pd.DataFrame(
        {
            "household_id__2024": [
                household for household in range(40) for _ in (0, 1)
            ],
            "income__2024": range(80),
        }
    )
    for seed in ("0", "7"):
        ours = benchmark.select_households(frame, size=5, seed=seed)
        theirs = recorder.select_households(frame, 5, seed)
        assert set(ours["household_id__2024"]) == set(theirs["household_id__2024"])


def test_the_choice_of_households_does_not_depend_on_the_id_type(benchmark):
    identifiers = [household for household in range(30) for _ in (0, 1)]
    choices = [
        set(
            benchmark.select_households(
                pd.DataFrame(
                    {"household_id__2024": pd.Series(identifiers, dtype=dtype)}
                ),
                size=4,
                seed="0",
            )["household_id__2024"].astype(int)
        )
        for dtype in ("int64", "int32", "float64")
    ]
    assert choices[0] == choices[1] == choices[2]


def test_the_sample_keeps_the_frames_attributes(benchmark):
    # policyengine-uk reads how savings income is held from them.
    frame = pd.DataFrame({"household_id__2024": [1, 1, 2], "income__2024": [1, 2, 3]})
    frame.attrs["contract"] = {"version": 1}
    assert benchmark.select_households(frame, size=1, seed="0").attrs == {
        "contract": {"version": 1}
    }


def test_policyengine_uk_needs_a_dataset_only_for_the_population(benchmark):
    with pytest.raises(benchmark.PlanError, match="--dataset"):
        benchmark.build_plan("policyengine_uk")
    plan = benchmark.build_plan("policyengine_uk", stages=["import", "household"])
    assert plan["variable"] == "household_net_income"


def test_the_report_lists_failures_and_what_a_side_lacked(benchmark):
    failed = failed_measurement("household", "candidate", 1, error="boom")
    failed["error"] = {"type": "ValueError", "message": "boom"}
    counted = {
        "stage": "household",
        "side": "baseline",
        "counted": True,
        "error": None,
        "unavailable": {"calculation_counts": "this core has none"},
    }
    records = [measurement("household", "baseline", 1, 2.0), failed]
    report = {
        "country_package": TEMPLATE,
        "repeats": 1,
        "sides": {side: {"versions": {}} for side in ("baseline", "candidate")},
        "machine": {},
        "summary": benchmark.summarise(records),
        "measurements": records,
        "counted": [counted],
    }
    text = benchmark.render_report(report)
    assert "household, candidate, repeat 1: ValueError: boom" in text
    assert "unavailable: this core has none" in text


# Found in review round 2


def test_the_counted_step_timings_leave_out_the_scripts_garbage_collection(
    benchmark, template_plan, monkeypatch
):
    # Core's "outside every timed step" figure would otherwise include a
    # collection the stage itself does not do.
    import contextlib

    recording = {"open": False}
    open_at_each_collection = []

    class RecordedTimings:
        def to_dict(self):
            return {"wall_seconds": 0.0, "untimed_wall_seconds": 0.0, "steps": []}

    @contextlib.contextmanager
    def record_step_timings():
        recording["open"] = True
        try:
            yield RecordedTimings()
        finally:
            recording["open"] = False

    def collect(*arguments):
        open_at_each_collection.append(recording["open"])
        return 0

    monkeypatch.setattr(
        policyengine_core, "record_step_timings", record_step_timings, raising=False
    )
    monkeypatch.setattr(gc, "collect", collect)
    for stage in ("import", "system_build", "reform"):
        record = benchmark.measure_stage(template_plan, stage, counted=True)
        assert record["error"] is None
    assert open_at_each_collection
    assert True not in open_at_each_collection


def test_results_that_are_not_numbers_on_both_sides_are_the_same(benchmark):
    # The sum leaves out values that are not numbers and records how many.
    records = [
        {
            **measurement("household", side, 1, 1.0, result_sum=3.0),
            "result_nan_count": 1,
        }
        for side in ("baseline", "candidate")
    ]
    summary = benchmark.summarise(records)
    assert summary["household"]["difference"]["results_equal"] is True


def test_a_json_file_indented_with_tabs_is_read(benchmark, tmp_path):
    # YAML forbids tabs where JSON allows them.
    reform_file = tmp_path / "reform.json"
    reform_file.write_text(json.dumps({"taxes.income_tax_rate": 0.2}, indent="\t"))
    try:
        contents = benchmark._read_mapping_file(str(reform_file), "--reform")
    except benchmark.PlanError as error:
        contents = str(error)
    assert contents == {"taxes.income_tax_rate": 0.2}


def test_a_side_cannot_be_the_environment_the_other_side_rebuilds(tmp_path):
    # Installing the candidate makes its environment again, in place.
    output = tmp_path / "results"
    kept_candidate = output / "environments" / "candidate" / "bin" / "python"
    completed = run_script(
        "run",
        "--country-package",
        TEMPLATE,
        "--baseline-python",
        str(kept_candidate),
        "--candidate-install",
        "policyengine-core",
        "--output",
        str(output),
    )
    assert completed.returncode == 2
    assert "environments" in completed.stderr


def test_a_core_without_get_memory_usage_is_recorded_as_lacking_it(
    benchmark, template_plan, monkeypatch
):
    # Deleted from the part of Simulation that defines it.
    monkeypatch.delattr(_StoredValues, "get_memory_usage")
    calculated = benchmark.measure_stage(template_plan, "household", counted=True)
    assert calculated["error"] is None
    assert calculated["memory_usage"] is None
    assert "get_memory_usage" in calculated["unavailable"]["memory_usage"]


def test_a_failed_measurement_is_reported_and_exits_with_3(tmp_path):
    output = tmp_path / "results"
    completed = run_on_the_template(
        output, "--stages", "household", "--variable", "no_such_variable"
    )
    assert completed.returncode == 3
    report = (output / "report.md").read_text()
    assert "## Failures" in report
    assert "household, baseline, repeat 1" in report


# Found in review round 3


def test_a_side_reached_through_a_link_cannot_be_the_environment_being_rebuilt(
    benchmark, tmp_path
):
    import argparse

    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real)
    arguments = argparse.Namespace(
        baseline_python=str(linked / "environments" / "candidate" / "bin" / "python"),
        baseline_install=None,
        candidate_python=None,
        candidate_install=["policyengine-core"],
    )
    try:
        # As run passes it: the output folder resolved.
        benchmark._refuse_an_environment_being_rebuilt(arguments, linked.resolve())
        refused = False
    except benchmark.PlanError:
        refused = True
    assert refused


def test_a_value_that_is_not_a_number_does_not_hide_a_difference(
    benchmark, template_plan
):
    import numpy as np

    class CalculatedValues:
        def __init__(self, values):
            self.values = np.array(values)

        def calculate(self, variable, period):
            return self.values

    def record_for(side, values):
        calculated = {"parts": {}, "unavailable": {}}
        benchmark._calculate(
            CalculatedValues(values), template_plan, calculated, counted=False
        )
        return {
            **measurement("population", side, 1, 1.0),
            "result_sum": calculated["result_sum"],
            "result_nan_count": calculated.get("result_nan_count"),
        }

    different = benchmark.summarise(
        [
            record_for("baseline", [float("nan"), 1.0, 2.0]),
            record_for("candidate", [float("nan"), 1.0, 500.0]),
        ]
    )
    same = benchmark.summarise(
        [
            record_for("baseline", [float("nan"), 1.0, 2.0]),
            record_for("candidate", [float("nan"), 1.0, 2.0]),
        ]
    )
    assert different["population"]["difference"]["results_equal"] is False
    assert same["population"]["difference"]["results_equal"] is True


def test_a_file_that_cannot_be_decoded_is_an_unusable_argument(benchmark, tmp_path):
    reform_file = tmp_path / "reform.yaml"
    reform_file.write_bytes(
        "# £ in Latin-1\ntaxes.income_tax_rate: 0.2\n".encode("latin-1")
    )
    try:
        benchmark._read_mapping_file(str(reform_file), "--reform")
        outcome = "read"
    except benchmark.PlanError:
        outcome = "refused as an argument"
    except Exception as error:  # noqa: BLE001  # any other error is the outcome the assertion compares
        outcome = f"failed with {type(error).__name__}"
    assert outcome == "refused as an argument"


def test_a_mapping_file_is_read_as_utf8_whatever_the_platform_encoding(
    benchmark, tmp_path
):
    # Windows' default encoding (cp1252) reads these UTF-8 bytes without error,
    # as other characters.
    situation_file = tmp_path / "situation.yaml"
    situation_file.write_bytes("people:\n  zoë: {age: 30}\n".encode())
    assert benchmark._read_mapping_file(str(situation_file), "--situation") == {
        "people": {"zoë": {"age": 30}}
    }


def test_the_report_is_written_as_utf8_whatever_the_platform_encoding(tmp_path):
    # The failure rows quote each error, which names the variable; cp1252
    # cannot encode "ż", "ł" or "ć".
    output = tmp_path / "out"
    completed = run_on_the_template(
        output, "--stages", "household", "--variable", "zażółć"
    )
    assert completed.returncode == 3, completed.stderr
    report_text = (output / "report.md").read_bytes().decode("utf-8")
    assert "zażółć" in report_text
