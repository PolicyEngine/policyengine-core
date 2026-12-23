"""Write a comparison's ``report.json`` and ``report.md``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core.tools._version_comparison.compare import (
    COUNTED_CATEGORIES,
    FAILED_ON_BOTH_SIDES,
    INFORMATIONAL_CATEGORIES,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from policyengine_core.tools._version_comparison.compare import (
        Comparison,
        Difference,
    )

REPORT_FORMAT = 1
ENTRIES_PER_CATEGORY = 20
DETAIL_CHARACTERS = 300


def _versions(output: Path, side: str) -> dict:
    """Return the package versions a side imported, from its recorder metadata.

    They are read from the first ``meta-*.json`` file that can be read; the
    result is empty if there is none.
    """
    for path in sorted((output / side).glob("*/meta-*.json")):
        try:
            return json.loads(path.read_text()).get("versions") or {}
        except (OSError, ValueError):
            continue
    return {}


def _job_seconds(output: Path, side: str) -> dict:
    seconds = {}
    for path in sorted((output / side).glob("*/meta-*.json")):
        try:
            seconds.update(json.loads(path.read_text()).get("seconds") or {})
        except (OSError, ValueError):
            continue
    return seconds


def _short(value: object) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    if len(text) > DETAIL_CHARACTERS:
        return text[:DETAIL_CHARACTERS] + "…"
    return text


def _difference_line(difference: Difference) -> str:
    line = f"- {difference.part}: `{difference.key}` ({difference.reason})"
    if difference.baseline is not None or difference.candidate is not None:
        line += (
            f"\n  - baseline: `{_short(difference.baseline)}`"
            f"\n  - candidate: `{_short(difference.candidate)}`"
        )
    return line


def _category_sections(
    differences: Sequence[Difference], categories: Iterable[str]
) -> list:
    lines = []
    for category in categories:
        entries = [
            difference for difference in differences if difference.category == category
        ]
        if not entries:
            continue
        lines += ["", f"### {category[:1].upper()}{category[1:]} ({len(entries)})", ""]
        lines += [_difference_line(entry) for entry in entries[:ENTRIES_PER_CATEGORY]]
        if len(entries) > ENTRIES_PER_CATEGORY:
            lines.append(
                f"- … and {len(entries) - ENTRIES_PER_CATEGORY} more in report.json"
            )
    return lines


def _markdown(report: dict, comparison: Comparison) -> str:
    sides = report["sides"]
    package = report["country_package"]
    lines = [
        f"# Version comparison: {package}",
        "",
        "| | Baseline | Candidate |",
        "| --- | --- | --- |",
    ]
    names = []
    for side in sides.values():
        for name in side.get("versions") or {}:
            if name not in names and name != "platform":
                names.append(name)
    lines.extend(
        f"| {name} | {sides['baseline'].get('versions', {}).get(name, '')} "
        f"| {sides['candidate'].get('versions', {}).get(name, '')} |"
        for name in names
    )
    lines += [
        "",
        (
            f"Parts compared: {', '.join(report['parts'])}. "
            f"Years: {', '.join(str(year) for year in report['years'])}."
        ),
    ]
    if "households" in report["parts"]:
        lines.append(
            f"Households: {len(report['households'])}"
            + (
                f" from {report['households_file']}."
                if report["households_file"]
                else "."
            )
        )
    skipped = report["skipped"]
    if any(entry["part"].startswith("population") for entry in skipped):
        lines.append("Population sample: skipped on both sides (see below).")
    elif "population" in report["parts"]:
        lines.append(
            f"Population sample: {report['population']['size']} households"
            + (
                f" from {report['population']['dataset']}."
                if report["population"].get("dataset")
                else " from the default dataset."
            )
        )
    if report["reforms"]:
        lines.append(f"Reforms: {', '.join(report['reforms'])}.")
    if report["switch_on"]:
        lines.append(f"Switched on under: {', '.join(report['switch_on'])}.")
    lines.append("")
    failed = comparison.failed_on_both_sides
    if report["counted_differences"] == 0 and not failed and not skipped:
        lines.append("**No differences** in the compared values.")
    elif report["counted_differences"] == 0:
        lines.append("No counted differences in the compared values.")
    else:
        lines += [
            f"**{report['counted_differences']} differences** in the compared values.",
            "",
            "| Category | Differences |",
            "| --- | --- |",
        ]
        for category in COUNTED_CATEGORIES:
            count = report["counts_by_category"].get(category)
            if count:
                lines.append(f"| {category} | {count} |")
        lines += ["", "## Differences"]
        lines += _category_sections(comparison.counted, COUNTED_CATEGORIES)
    if skipped:
        lines += ["", "**Skipped on both sides**, so not compared:", ""]
        lines += [f"- {entry['part']}: {entry['reason']}" for entry in skipped]
    if failed:
        lines += [
            "",
            f"**{len(failed)} failed on both sides** and could not be compared.",
            "",
            "## Failed on both sides",
            "",
            (
                "Each raised an error of the same type under both versions, so its "
                "values were not compared. An error in a households or reform file "
                "shows up here."
            ),
        ]
        lines += _category_sections(failed, (FAILED_ON_BOTH_SIDES,))
    tests = report.get("test_cases")
    if tests and tests.get("run"):
        changed = [case for case in tests["cases"] if case["changed"]]
        lines += [
            "",
            "## YAML test cases",
            "",
            (
                f"{tests['listed']} of the baseline's test cases check a variable "
                f"whose values differ; {tests['run']} were run on both sides with "
                f"the baseline's test files, and {len(changed)} calculated a "
                "different value."
            ),
            "",
        ]
        lines += [
            f"- `{case['id']}` {case['name'] or ''}".rstrip()
            + (" (changed)" if case["changed"] else "")
            for case in tests["cases"][:100]
        ]
        if len(tests["cases"]) > 100:
            lines.append(f"- … and {len(tests['cases']) - 100} more in report.json")
    if comparison.informational:
        lines += [
            "",
            "## Listed but not counted",
            "",
            "Descriptions, metadata and formula source code.",
        ]
        lines += _category_sections(comparison.informational, INFORMATIONAL_CATEGORIES)
    if report["notes"]:
        lines += ["", "## Notes", ""]
        lines += [f"- {note}" for note in report["notes"]]
    lines += ["", "## Run times (seconds)", "", "| Side | Stage | Seconds |"]
    lines.append("| --- | --- | --- |")
    for side, stages in report["timings"]["stages"].items():
        for stage, seconds in stages.items():
            lines.append(f"| {side} | {stage} | {seconds} |")
    return "\n".join(lines) + "\n"


def write_report(comparison: Comparison, context: dict, output: str | Path) -> dict:
    """Write ``report.json`` and ``report.md`` into ``output``."""
    output = Path(output)
    sides = {
        side: {**details, "versions": _versions(output, side)}
        for side, details in context["sides"].items()
    }
    report = {
        "format": REPORT_FORMAT,
        **{
            key: value
            for key, value in context.items()
            if key not in ("sides", "timings")
        },
        "sides": sides,
        "counted_differences": len(comparison.counted),
        "counts_by_category": comparison.counts_by_category(),
        "differences": [difference.to_dict() for difference in comparison.counted],
        "failed_on_both_sides": [
            difference.to_dict() for difference in comparison.failed_on_both_sides
        ],
        "skipped": list(comparison.skipped),
        "informational": [
            difference.to_dict() for difference in comparison.informational
        ],
        "notes": list(comparison.notes),
        "timings": {
            "stages": context.get("timings") or {},
            "jobs": {side: _job_seconds(output, side) for side in sides},
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (output / "report.md").write_text(_markdown(report, comparison))
    return report
