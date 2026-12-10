"""Measure a country package's time and memory under two versions side by side.

Not written yet: the tests in ``tests/core/test_benchmark_country_packages.py``
describe what it does.
"""

import sys

STAGES = ["import", "system_build", "reform", "household", "population"]
PACKAGE_DEFAULTS: dict = {}


def build_plan(country_package, **options):
    return {
        "country_package": country_package,
        "variable": None,
        "period": None,
        "situation": {},
        "reform": {},
        "dataset": None,
        "population_size": 0,
        "population_seed": "0",
    }


def measurement_order(stages, repeats):
    return []


def _empty_side():
    return {
        "measurements": 0,
        "failed": 0,
        "wall_seconds": {"median": None, "minimum": None},
        "cpu_seconds": {"median": None, "minimum": None},
        "peak_rss_bytes": {"median": None},
        "rss_growth_bytes": {"median": None},
    }


def summarise(records):
    return {
        record["stage"]: {
            "baseline": _empty_side(),
            "candidate": _empty_side(),
            "difference": {
                "wall_seconds_median": None,
                "wall_seconds_median_percent": None,
                "results_equal": None,
            },
        }
        for record in records
    }


def render_report(report):
    return ""


def select_households(frame, size, seed):
    return frame


def write_population_sample(plan, sample_path):
    return {"households": 0}


def measure_stage(plan, stage, sample_path=None, counted=False):
    return {
        "stage": stage,
        "counted": counted,
        "error": {"type": "NotImplementedError", "message": "not written yet"},
        "parts": {},
        "wall_seconds": 0.0,
        "cpu_seconds": 0.0,
        "rss_before_bytes": 0,
        "rss_after_bytes": 0,
        "peak_rss_bytes": 0,
        "result_sum": None,
        "step_timings": None,
        "calculation_counts": None,
        "memory_usage": None,
        "unavailable": {},
    }


def main(argv=None) -> int:
    return 1


if __name__ == "__main__":
    sys.exit(main())
