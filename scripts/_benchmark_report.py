"""The benchmark's summary of both sides' measurements, and its report."""

from __future__ import annotations

import statistics
from typing import TYPE_CHECKING

from ._benchmark_measurement import SIDES, STAGES

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

# The summary and the report


def _statistics(values: Iterable[float | None]) -> dict:
    values = [value for value in values if value is not None]
    if not values:
        return {"median": None, "minimum": None, "maximum": None}
    return {
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def _difference(candidate: float | None, baseline: float | None) -> float | None:
    if candidate is None or baseline is None:
        return None
    return candidate - baseline


def _percent(candidate: float | None, baseline: float | None) -> float | None:
    if candidate is None or baseline in (None, 0):
        return None
    return (candidate - baseline) / baseline * 100


def summarise(records: Sequence[dict]) -> dict:
    """Return each stage's figures on each side and the difference between the sides.

    The figures come from the timed runs (counted runs are left out), and the
    difference is between the sides' medians.
    """
    summary = {}
    stages = [
        stage for stage in STAGES if any(record["stage"] == stage for record in records)
    ]
    for stage in stages:
        stage_summary: dict = {}
        for side in SIDES:
            side_records = [
                record
                for record in records
                if record["stage"] == stage
                and record.get("side") == side
                and not record.get("counted")
            ]
            completed = [record for record in side_records if record["error"] is None]
            part_names = []
            for record in completed:
                for part in record["parts"]:
                    if part not in part_names:
                        part_names.append(part)
            stage_summary[side] = {
                "measurements": len(completed),
                "failed": len(side_records) - len(completed),
                "wall_seconds": _statistics(
                    record["wall_seconds"] for record in completed
                ),
                "cpu_seconds": _statistics(
                    record["cpu_seconds"] for record in completed
                ),
                "parts": {
                    part: {
                        "wall_seconds": _statistics(
                            record["parts"][part]["wall_seconds"]
                            for record in completed
                            if part in record["parts"]
                        ),
                        "cpu_seconds": _statistics(
                            record["parts"][part]["cpu_seconds"]
                            for record in completed
                            if part in record["parts"]
                        ),
                    }
                    for part in part_names
                },
                "peak_rss_bytes": _statistics(
                    record["peak_rss_bytes"] for record in completed
                ),
                "rss_growth_bytes": _statistics(
                    record["rss_growth_bytes"] for record in completed
                ),
                "result_sums": sorted(
                    {
                        record["result_sum"]
                        for record in completed
                        if record["result_sum"] is not None
                    }
                ),
                "result_nan_counts": sorted(
                    {
                        record.get("result_nan_count") or 0
                        for record in completed
                        if record["result_sum"] is not None
                    }
                ),
            }
        baseline, candidate = stage_summary["baseline"], stage_summary["candidate"]
        difference: dict = {}
        for measure in ("wall_seconds", "cpu_seconds", "peak_rss_bytes"):
            difference[f"{measure}_median"] = _difference(
                candidate[measure]["median"], baseline[measure]["median"]
            )
            difference[f"{measure}_median_percent"] = _percent(
                candidate[measure]["median"], baseline[measure]["median"]
            )
        difference["rss_growth_bytes_median"] = _difference(
            candidate["rss_growth_bytes"]["median"],
            baseline["rss_growth_bytes"]["median"],
        )
        if baseline["result_sums"] and candidate["result_sums"]:
            difference["results_equal"] = (
                baseline["result_sums"] == candidate["result_sums"]
                and baseline["result_nan_counts"] == candidate["result_nan_counts"]
            )
        else:
            difference["results_equal"] = None
        stage_summary["difference"] = difference
        summary[stage] = stage_summary
    return summary


def _seconds(value: float | None, sign: str = "") -> str:
    """Return a time as text in seconds, or in milliseconds below one second.

    ``sign="+"`` writes the sign of a difference. ``None`` gives "n/a".
    """
    if value is None:
        return "n/a"
    if abs(value) < 1:
        return f"{value * 1000:{sign}.1f} ms"
    return f"{value:{sign}.2f} s"


# The units the report writes byte counts in.
_BYTES_PER_GIGABYTE = 1e9
_BYTES_PER_MEGABYTE = 1e6
_BYTES_PER_KILOBYTE = 1e3


def _bytes(value: float | None) -> str:
    if value is None:
        return "n/a"
    if abs(value) >= _BYTES_PER_GIGABYTE:
        return f"{value / _BYTES_PER_GIGABYTE:.2f} GB"
    if abs(value) >= _BYTES_PER_MEGABYTE:
        return f"{value / _BYTES_PER_MEGABYTE:.1f} MB"
    return f"{value / _BYTES_PER_KILOBYTE:.1f} kB"


def _signed_seconds(value: float | None) -> str:
    return _seconds(value, sign="+")


def _signed_bytes(value: float | None) -> str:
    if value is None:
        return "n/a"
    return ("+" if value >= 0 else "-") + _bytes(abs(value))


def _signed_percent(value: float | None) -> str:
    return "" if value is None else f" ({value:+.1f}%)"


def _with_minimum(figures: dict, format_value: Callable[[float], str]) -> str:
    if figures["median"] is None:
        return "n/a"
    return (
        f"{format_value(figures['median'])} (minimum "
        f"{format_value(figures['minimum'])})"
    )


STAGE_TITLES = {
    "import": "import",
    "system_build": "system build",
    "reform": "reformed simulation",
    "household": "household",
    "population": "population",
}


def _time_and_memory_rows(stage: str, figures: dict) -> list:
    baseline, candidate = figures["baseline"], figures["candidate"]
    difference = figures["difference"]
    rows = [
        (
            "wall time",
            _with_minimum(baseline["wall_seconds"], _seconds),
            _with_minimum(candidate["wall_seconds"], _seconds),
            _signed_seconds(difference["wall_seconds_median"])
            + _signed_percent(difference["wall_seconds_median_percent"]),
        ),
        (
            "CPU time",
            _with_minimum(baseline["cpu_seconds"], _seconds),
            _with_minimum(candidate["cpu_seconds"], _seconds),
            _signed_seconds(difference["cpu_seconds_median"])
            + _signed_percent(difference["cpu_seconds_median_percent"]),
        ),
    ]
    part_names = [
        part for part in [*baseline["parts"], *candidate["parts"]] if part != "total"
    ]
    for part in dict.fromkeys(part_names):
        baseline_part = baseline["parts"].get(part, {}).get("wall_seconds")
        candidate_part = candidate["parts"].get(part, {}).get("wall_seconds")
        empty = {"median": None, "minimum": None}
        baseline_median = (baseline_part or empty)["median"]
        candidate_median = (candidate_part or empty)["median"]
        rows.append(
            (
                f"wall time: {part}",
                _with_minimum(baseline_part or empty, _seconds),
                _with_minimum(candidate_part or empty, _seconds),
                _signed_seconds(_difference(candidate_median, baseline_median))
                + _signed_percent(_percent(candidate_median, baseline_median)),
            )
        )
    rows += [
        (
            "peak memory",
            _bytes(baseline["peak_rss_bytes"]["median"]),
            _bytes(candidate["peak_rss_bytes"]["median"]),
            _signed_bytes(difference["peak_rss_bytes_median"])
            + _signed_percent(difference["peak_rss_bytes_median_percent"]),
        ),
        (
            "memory growth",
            _bytes(baseline["rss_growth_bytes"]["median"]),
            _bytes(candidate["rss_growth_bytes"]["median"]),
            _signed_bytes(difference["rss_growth_bytes_median"]),
        ),
    ]
    return [
        f"| {STAGE_TITLES.get(stage, stage)} | {measure} | {first} | "
        f"{second} | {change} |"
        for measure, first, second, change in rows
    ]


def _counted_record(report: dict, stage: str, side: str) -> dict | None:
    for record in report.get("counted", []):
        if record["stage"] == stage and record.get("side") == side:
            return record
    return None


def _top_level_steps(step_timings: dict | None) -> dict:
    """Return each top-level step's total wall time, by name.

    The totals also hold the whole recorded block's time and the block's time
    outside every step.
    """
    if not step_timings:
        return {}
    totals: dict = {"whole recorded block": step_timings.get("wall_seconds")}
    for step in step_timings.get("steps", []):
        if step.get("parent_index") is None:
            totals[step["name"]] = totals.get(step["name"], 0.0) + step["wall_seconds"]
    totals["outside every timed step"] = step_timings.get("untimed_wall_seconds")
    return totals


def _counter_totals(calculation_counts: dict | None) -> dict:
    if not calculation_counts:
        return {}
    formulas = calculation_counts.get("formulas", [])
    totals = {
        "formula runs": sum(entry.get("formula_runs", 0) for entry in formulas),
        "formula seconds": sum(entry.get("formula_seconds", 0.0) for entry in formulas),
    }
    for cache in calculation_counts.get("caches", []):
        for outcome in ("hits", "misses"):
            key = f"{cache['cache']} {outcome}"
            totals[key] = totals.get(key, 0) + cache.get(outcome, 0)
    return totals


def _format_count(value: float | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}"
    return f"{value:,}"


def _times(count: int | None) -> str:
    return "once" if count == 1 else f"{count} times"


def _introduction(report: dict) -> list[str]:
    """Return the title, how to read the figures and the versions heading."""
    package = report["country_package"]
    return [
        f"# Benchmark of {package}: baseline and candidate",
        "",
        (
            f"Each stage ran {_times(report.get('repeats'))} on each side, each time "
            "in a new process, alternating which side went first. Figures are the "
            "median, with the minimum in brackets for times. Peak memory is the "
            "process's highest resident memory since it started, so for every "
            "stage after `import` it includes the import. Memory growth is the "
            "change in resident memory over the stage, read while what the stage "
            "built is still held."
        ),
        "",
        "## Versions",
        "",
    ]


def _versions_table(sides: dict) -> list[str]:
    """Return the table of each side's Python and package versions."""
    names = []
    for side in SIDES:
        for name in sides.get(side, {}).get("versions") or {}:
            if name not in names:
                names.append(name)
    lines = [
        "| | Python | " + " | ".join(names) + " |",
        "|---|---|" + "---|" * len(names),
    ]
    for side in SIDES:
        description = sides.get(side, {})
        versions = description.get("versions") or {}
        lines.append(
            f"| {side} | {description.get('python', 'n/a')} | "
            + " | ".join(str(versions.get(name) or "n/a") for name in names)
            + " |"
        )
    return lines


def _machine_and_table_heading(machine: dict) -> list[str]:
    """Return the machine's description and the heading of the time table."""
    return [
        "",
        (
            f"Machine: {machine.get('cpu', 'unknown CPU')}, "
            f"{machine.get('cpu_count', '?')} cores, "
            f"{_bytes(machine.get('memory_bytes'))} memory, "
            f"{machine.get('platform', '')}. Load average at the start "
            f"{machine.get('load_average_start', 'n/a')}, at the end "
            f"{machine.get('load_average_end', 'n/a')}."
        ),
        "",
        "## Time and memory",
        "",
        "| Stage | Measure | Baseline | Candidate | Difference |",
        "|---|---|---|---|---|",
    ]


def _results_section(summary: dict) -> list[str]:
    """Return whether each stage's sides calculated the same values."""
    lines = ["", "## Calculated results", ""]
    for stage, figures in summary.items():
        equal = figures["difference"]["results_equal"]
        if equal is None:
            continue
        lines.append(
            f"- {STAGE_TITLES.get(stage, stage)}: "
            + (
                "both sides calculated the same values."
                if equal
                else "**the sides calculated different values**: sums baseline "
                f"{figures['baseline']['result_sums']}, candidate "
                f"{figures['candidate']['result_sums']}; values that are not "
                f"numbers baseline {figures['baseline']['result_nan_counts']}, "
                f"candidate {figures['candidate']['result_nan_counts']}."
            )
        )
    return lines


def _sample_section(samples: dict) -> list[str]:
    """Return each side's population sample, or nothing without samples."""
    if not samples:
        return []
    lines = ["", "## Population sample", ""]
    for side in SIDES:
        sample = samples.get(side) or {}
        if sample.get("error"):
            lines.append(f"- {side}: could not be made: {sample['error']['message']}")
        else:
            lines.append(
                f"- {side}: {sample.get('households')} households, "
                f"{sample.get('people')} people."
            )
    digests = {(samples.get(side) or {}).get("household_ids_sha256") for side in SIDES}
    if len(digests) == 1 and None not in digests:
        lines.append("- Both sides chose the same households.")
    elif None not in digests:
        lines.append("- **The sides chose different households.**")
    return lines


def _counted_rows(records: dict) -> dict:
    """Return each measure of the counted runs, by name, with each side's value."""
    rows: dict = {}
    for side, record in records.items():
        if record is None:
            continue
        for name, seconds in _top_level_steps(record.get("step_timings")).items():
            rows.setdefault(f"step: {name}", {})[side] = _seconds(seconds)
        for name, value in _counter_totals(record.get("calculation_counts")).items():
            rows.setdefault(name, {})[side] = _format_count(value)
        memory = record.get("memory_usage")
        if memory:
            rows.setdefault("memory kept by the simulation", {})[side] = _bytes(
                memory.get("total_nb_bytes")
            )
        for name, reason in (record.get("unavailable") or {}).items():
            rows.setdefault(name.replace("_", " "), {})[side] = f"unavailable: {reason}"
    return rows


def _counted_section(report: dict, summary: dict) -> list[str]:
    """Return core's own measurements from the counted runs, if any stage has one."""
    counted_stages = [
        stage
        for stage in summary
        if any(_counted_record(report, stage, side) for side in SIDES)
    ]
    if not counted_stages:
        return []
    lines = [
        "",
        "## Core's measurements (one more run per stage and side)",
        "",
        "| Stage | Measure | Baseline | Candidate |",
        "|---|---|---|---|",
    ]
    for stage in counted_stages:
        records = {side: _counted_record(report, stage, side) for side in SIDES}
        for name, values in _counted_rows(records).items():
            lines.append(
                f"| {STAGE_TITLES.get(stage, stage)} | {name} | "
                f"{values.get('baseline', 'n/a')} | "
                f"{values.get('candidate', 'n/a')} |"
            )
    return lines


def _failures_section(report: dict) -> list[str]:
    """Return each failed measurement, timed or counted, if any failed."""
    failures = [
        record
        for record in [*report.get("measurements", []), *report.get("counted", [])]
        if record.get("error")
    ]
    if not failures:
        return []
    lines = ["", "## Failures", ""]
    for record in failures:
        run = (
            "counted run" if record.get("counted") else f"repeat {record.get('repeat')}"
        )
        lines.append(
            f"- {STAGE_TITLES.get(record['stage'], record['stage'])}, "
            f"{record.get('side')}, {run}: {record['error']['type']}: "
            f"{record['error']['message']}"
        )
    return lines


def render_report(report: dict) -> str:
    """Return the Markdown report."""
    lines = _introduction(report)
    lines += _versions_table(report.get("sides", {}))
    lines += _machine_and_table_heading(report.get("machine", {}))
    summary = report.get("summary", {})
    for stage, figures in summary.items():
        lines += _time_and_memory_rows(stage, figures)
    lines += _results_section(summary)
    lines += _sample_section(report.get("samples") or {})
    lines += _counted_section(report, summary)
    lines += _failures_section(report)
    return "\n".join(lines) + "\n"
