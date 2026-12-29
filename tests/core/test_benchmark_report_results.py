"""The benchmark's Markdown report, text for text (``scripts/_benchmark_report.py``).

``render_report`` writes the report that ``scripts/benchmark_country_packages.py``
saves as ``report.md``. These tests give it reports that reach each of its
sections and record the exact text it writes for them, so a change to how it
is written can be checked against today's output.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "benchmark_country_packages.py"
)
TEMPLATE = "policyengine_core.country_template"


def load_benchmark_script():
    spec = importlib.util.spec_from_file_location(
        "benchmark_country_packages_report_results", SCRIPT_PATH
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


def timed_record(stage, side, repeat, wall_seconds, result_sum):
    # A completed timed measurement, as ``measure`` writes it.
    parts = (
        {"total": {"wall_seconds": wall_seconds, "cpu_seconds": wall_seconds / 2}}
        if stage == "import"
        else {
            "construct": {
                "wall_seconds": wall_seconds / 4,
                "cpu_seconds": wall_seconds / 8,
            },
            "calculate": {
                "wall_seconds": wall_seconds * 3 / 4,
                "cpu_seconds": wall_seconds * 3 / 8,
            },
        }
    )
    return {
        "stage": stage,
        "side": side,
        "repeat": repeat,
        "counted": False,
        "error": None,
        "wall_seconds": wall_seconds,
        "cpu_seconds": wall_seconds / 2,
        "parts": parts,
        "peak_rss_bytes": int(wall_seconds * 2_000_000_000),
        "rss_growth_bytes": int(wall_seconds * 3_000_000) - 4_000_000,
        "result_sum": result_sum,
        "result_nan_count": 0 if result_sum is not None else None,
    }


def failed_record(stage, side, repeat, *, counted=False):
    return {
        "stage": stage,
        "side": side,
        "repeat": repeat,
        "counted": counted,
        "error": {"type": "ValueError", "message": f"{stage} failed on {side}"},
        "wall_seconds": None,
        "cpu_seconds": None,
        "parts": {},
        "peak_rss_bytes": None,
        "rss_growth_bytes": None,
        "result_sum": None,
    }


MEASUREMENTS = [
    timed_record("import", "baseline", 1, 1.5, None),
    timed_record("import", "candidate", 1, 1.25, None),
    timed_record("household", "baseline", 1, 0.5, 1_000.0),
    timed_record("household", "candidate", 1, 0.25, 1_000.0),
    timed_record("population", "baseline", 1, 3.0, 2_000.0),
    timed_record("population", "candidate", 1, 4.0, 2_500.0),
    failed_record("household", "candidate", 2),
]

COUNTED = [
    {
        "stage": "household",
        "side": "baseline",
        "repeat": None,
        "counted": True,
        "error": None,
        "step_timings": {
            "wall_seconds": 0.75,
            "untimed_wall_seconds": 0.125,
            "steps": [
                {"name": "load parameters", "parent_index": None, "wall_seconds": 0.25},
                {"name": "read files", "parent_index": 0, "wall_seconds": 0.125},
                {"name": "load parameters", "parent_index": None, "wall_seconds": 0.25},
                {"name": "load variables", "parent_index": None, "wall_seconds": 2.5},
            ],
        },
        "calculation_counts": {
            "formulas": [
                {"formula_runs": 3, "formula_seconds": 0.5},
                {"formula_runs": 1_200, "formula_seconds": 1.25},
            ],
            "caches": [
                {"cache": "result", "hits": 1_500, "misses": 2},
                {"cache": "result", "hits": 1},
                {"cache": "parameter", "misses": 7},
            ],
        },
        "memory_usage": {"total_nb_bytes": 2_500_000},
        "unavailable": {},
    },
    {
        "stage": "household",
        "side": "candidate",
        "repeat": None,
        "counted": True,
        "error": None,
        "step_timings": None,
        "calculation_counts": None,
        "memory_usage": None,
        "unavailable": {
            "step_timings": "this core has no policyengine_core.record_step_timings",
            "memory_usage": "this core's Simulation has no get_memory_usage",
        },
    },
    {
        "stage": "population",
        "side": "baseline",
        "repeat": None,
        "counted": True,
        "error": None,
        "step_timings": {},
        "calculation_counts": {},
        "memory_usage": {"total_nb_bytes": 1_500_000_000},
        "unavailable": None,
    },
    failed_record("import", "candidate", None, counted=True),
]


def full_report(benchmark):
    return {
        "country_package": TEMPLATE,
        "repeats": 1,
        "sides": {
            "baseline": {
                "python": "3.13.1",
                "versions": {"policyengine-core": "3.47.0", "numpy": "2.1.0"},
            },
            "candidate": {
                "versions": {
                    "policyengine-core": "3.48.0",
                    "pandas": "2.2.3",
                    "numpy": None,
                },
            },
        },
        "machine": {
            "cpu": "test CPU",
            "cpu_count": 8,
            "memory_bytes": 17_179_869_184,
            "platform": "test platform",
            "load_average_start": [1.5, 1.25, 1.0],
            "load_average_end": [2.0, 1.5, 1.25],
        },
        "samples": {
            "baseline": {
                "households": 1_000,
                "people": 2_480,
                "household_ids_sha256": "abc",
            },
            "candidate": {
                "error": {"type": "KeyError", "message": "no household_id column"}
            },
        },
        "summary": benchmark.summarise(MEASUREMENTS),
        "measurements": MEASUREMENTS,
        "counted": COUNTED,
    }


EXPECTED_FULL_REPORT = (
    "# Benchmark of policyengine_core.country_template: baseline and candidate\n"
    "\n"
    "Each stage ran once on each side, each time in a new process, alternating which "
    "side went first. Figures are the median, with the minimum in brackets for "
    "times. Peak memory is the process's highest resident memory since it started, "
    "so for every stage after `import` it includes the import. Memory growth is the "
    "change in resident memory over the stage, read while what the stage built is "
    "still held.\n"
    "\n"
    "## Versions\n"
    "\n"
    "| | Python | policyengine-core | numpy | pandas |\n"
    "|---|---|---|---|---|\n"
    "| baseline | 3.13.1 | 3.47.0 | 2.1.0 | n/a |\n"
    "| candidate | n/a | 3.48.0 | n/a | 2.2.3 |\n"
    "\n"
    "Machine: test CPU, 8 cores, 17.18 GB memory, test platform. Load average at the "
    "start [1.5, 1.25, 1.0], at the end [2.0, 1.5, 1.25].\n"
    "\n"
    "## Time and memory\n"
    "\n"
    "| Stage | Measure | Baseline | Candidate | Difference |\n"
    "|---|---|---|---|---|\n"
    "| import | wall time | 1.50 s (minimum 1.50 s) | 1.25 s (minimum 1.25 s) | "
    "-250.0 ms (-16.7%) |\n"
    "| import | CPU time | 750.0 ms (minimum 750.0 ms) | 625.0 ms (minimum 625.0 ms) "
    "| -125.0 ms (-16.7%) |\n"
    "| import | peak memory | 3.00 GB | 2.50 GB | -500.0 MB (-16.7%) |\n"
    "| import | memory growth | 500.0 kB | -250.0 kB | -750.0 kB |\n"
    "| household | wall time | 500.0 ms (minimum 500.0 ms) | 250.0 ms (minimum 250.0 "
    "ms) | -250.0 ms (-50.0%) |\n"
    "| household | CPU time | 250.0 ms (minimum 250.0 ms) | 125.0 ms (minimum 125.0 "
    "ms) | -125.0 ms (-50.0%) |\n"
    "| household | wall time: construct | 125.0 ms (minimum 125.0 ms) | 62.5 ms "
    "(minimum 62.5 ms) | -62.5 ms (-50.0%) |\n"
    "| household | wall time: calculate | 375.0 ms (minimum 375.0 ms) | 187.5 ms "
    "(minimum 187.5 ms) | -187.5 ms (-50.0%) |\n"
    "| household | peak memory | 1.00 GB | 500.0 MB | -500.0 MB (-50.0%) |\n"
    "| household | memory growth | -2.5 MB | -3.2 MB | -750.0 kB |\n"
    "| population | wall time | 3.00 s (minimum 3.00 s) | 4.00 s (minimum 4.00 s) | "
    "+1.00 s (+33.3%) |\n"
    "| population | CPU time | 1.50 s (minimum 1.50 s) | 2.00 s (minimum 2.00 s) | "
    "+500.0 ms (+33.3%) |\n"
    "| population | wall time: construct | 750.0 ms (minimum 750.0 ms) | 1.00 s "
    "(minimum 1.00 s) | +250.0 ms (+33.3%) |\n"
    "| population | wall time: calculate | 2.25 s (minimum 2.25 s) | 3.00 s (minimum "
    "3.00 s) | +750.0 ms (+33.3%) |\n"
    "| population | peak memory | 6.00 GB | 8.00 GB | +2.00 GB (+33.3%) |\n"
    "| population | memory growth | 5.0 MB | 8.0 MB | +3.0 MB |\n"
    "\n"
    "## Calculated results\n"
    "\n"
    "- household: both sides calculated the same values.\n"
    "- population: **the sides calculated different values**: sums baseline "
    "[2000.0], candidate [2500.0]; values that are not numbers baseline [0], "
    "candidate [0].\n"
    "\n"
    "## Population sample\n"
    "\n"
    "- baseline: 1000 households, 2480 people.\n"
    "- candidate: could not be made: no household_id column\n"
    "\n"
    "## Core's measurements (one more run per stage and side)\n"
    "\n"
    "| Stage | Measure | Baseline | Candidate |\n"
    "|---|---|---|---|\n"
    "| household | step: whole recorded block | 750.0 ms | n/a |\n"
    "| household | step: load parameters | 500.0 ms | n/a |\n"
    "| household | step: load variables | 2.50 s | n/a |\n"
    "| household | step: outside every timed step | 125.0 ms | n/a |\n"
    "| household | formula runs | 1,203 | n/a |\n"
    "| household | formula seconds | 1.75 | n/a |\n"
    "| household | result hits | 1,501 | n/a |\n"
    "| household | result misses | 2 | n/a |\n"
    "| household | parameter hits | 0 | n/a |\n"
    "| household | parameter misses | 7 | n/a |\n"
    "| household | memory kept by the simulation | 2.5 MB | n/a |\n"
    "| household | step timings | n/a | unavailable: this core has no "
    "policyengine_core.record_step_timings |\n"
    "| household | memory usage | n/a | unavailable: this core's Simulation has no "
    "get_memory_usage |\n"
    "| population | memory kept by the simulation | 1.50 GB | n/a |\n"
    "\n"
    "## Failures\n"
    "\n"
    "- household, candidate, repeat 2: ValueError: household failed on candidate\n"
    "- import, candidate, counted run: ValueError: import failed on candidate\n"
)


def test_the_report_of_every_section_is_written_as_before(benchmark):
    assert benchmark.render_report(full_report(benchmark)) == EXPECTED_FULL_REPORT


EXPECTED_MINIMAL_REPORT = (
    "# Benchmark of policyengine_core.country_template: baseline and candidate\n"
    "\n"
    "Each stage ran None times on each side, each time in a new process, alternating "
    "which side went first. Figures are the median, with the minimum in brackets for "
    "times. Peak memory is the process's highest resident memory since it started, "
    "so for every stage after `import` it includes the import. Memory growth is the "
    "change in resident memory over the stage, read while what the stage built is "
    "still held.\n"
    "\n"
    "## Versions\n"
    "\n"
    "| | Python |  |\n"
    "|---|---|\n"
    "| baseline | n/a |  |\n"
    "| candidate | n/a |  |\n"
    "\n"
    "Machine: unknown CPU, ? cores, n/a memory, . Load average at the start n/a, at "
    "the end n/a.\n"
    "\n"
    "## Time and memory\n"
    "\n"
    "| Stage | Measure | Baseline | Candidate | Difference |\n"
    "|---|---|---|---|---|\n"
    "\n"
    "## Calculated results\n"
    "\n"
)


def test_a_report_with_only_its_package_is_written_as_before(benchmark):
    report = {"country_package": TEMPLATE}
    assert benchmark.render_report(report) == EXPECTED_MINIMAL_REPORT


@pytest.mark.parametrize(
    ("baseline_digest", "candidate_digest", "expected_last_line"),
    [
        ("abc", "abc", "- Both sides chose the same households."),
        ("abc", "abd", "- **The sides chose different households.**"),
        ("abc", None, "- candidate: None households, None people."),
    ],
)
def test_the_sample_section_says_whether_the_sides_chose_the_same_households(
    benchmark, baseline_digest, candidate_digest, expected_last_line
):
    samples = {
        "baseline": {
            "households": 3,
            "people": 7,
            "household_ids_sha256": baseline_digest,
        },
        "candidate": {"household_ids_sha256": candidate_digest},
    }
    text = benchmark.render_report({"country_package": TEMPLATE, "samples": samples})
    section = text.split("## Population sample\n\n", 1)[1]
    assert section.splitlines()[0] == "- baseline: 3 households, 7 people."
    assert section.splitlines()[-1] == expected_last_line


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (None, "n/a"),
        (999_999, "1000.0 kB"),
        (1_000_000, "1.0 MB"),
        (-1_000_000, "-1.0 MB"),
        (999_999_999, "1000.0 MB"),
        (1_000_000_000, "1.00 GB"),
        (-2_500_000_000, "-2.50 GB"),
        (1e9, "1.00 GB"),
    ],
)
def test_byte_counts_change_unit_at_a_megabyte_and_a_gigabyte(benchmark, value, text):
    assert vars(benchmark._report)["_bytes"](value) == text
