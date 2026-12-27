"""Compare the records the two sides of a version comparison wrote.

``array_difference`` is the equality rule for arrays between the two sides,
and the category lists below decide which differences count toward the
command's result. Both are kept here so the rule can change in one place;
within one side, ``_recorder_simulations._same_array`` leaves out repeated
arrays and must never call equal two arrays ``recorder.describe_array``
describes differently. What raised an error of the
same type on both sides was not compared at all; it is listed under
``FAILED_ON_BOTH_SIDES`` rather than dropped.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from policyengine_core.tools._version_comparison.recorder import (
    CURRENT_LAW,
    canonical_text,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

# Differences in these categories count: any one makes the command exit 1.
COUNTED_CATEGORIES = (
    "missing records",
    "parameter values",
    "variable definitions",
    "input records",
    "weights and totals",
    "stored arrays",
    "calculation errors",
    "test cases",
)
# These are listed in the report but do not count: they describe the model
# or its code, not the values it calculates.
INFORMATIONAL_CATEGORIES = (
    "parameter metadata",
    "variable descriptions",
    "formula source",
)
# A household, variable, reformed system, test case or parameter that raised
# an error of the same type on both sides: its values could not be compared.
# It does not count, since the two sides agree, but the report lists it beside
# its summary so a mistake in an input file does not read as a pass.
FAILED_ON_BOTH_SIDES = "failed on both sides"
_CATEGORY_ORDER = {
    category: position
    for position, category in enumerate(
        (*COUNTED_CATEGORIES, FAILED_ON_BOTH_SIDES, *INFORMATIONAL_CATEGORIES)
    )
}
# A report lists at most this many of an array's values.
_LISTED_ARRAY_VALUES = 20
# A stored array's key is ``simulation|variable|branch|period``; a key with
# fewer separators, such as ``simulation|arrays equal to the first
# simulation's``, names no variable.
_VARIABLE_ARRAY_KEY_SEPARATORS = 3


@dataclass
class Difference:
    category: str
    part: str
    key: str
    reason: str
    baseline: object = None
    candidate: object = None
    variable: str | None = None

    @property
    def counted(self) -> bool:
        return self.category in COUNTED_CATEGORIES

    def to_dict(self) -> dict:
        return {**asdict(self), "counted": self.counted}


@dataclass
class Comparison:
    differences: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    # Parts skipped on both sides, so not compared: {"part", "reason"}.
    skipped: list = field(default_factory=list)

    def add(self, difference: Difference) -> None:
        self.differences.append(difference)

    def extend(self, other: Comparison) -> None:
        self.differences.extend(other.differences)
        self.notes.extend(other.notes)
        self.skipped.extend(other.skipped)
        self.sort()

    def sort(self) -> None:
        self.differences.sort(
            key=lambda difference: (
                _CATEGORY_ORDER.get(difference.category, len(_CATEGORY_ORDER)),
                difference.part,
                difference.key,
            )
        )

    @property
    def counted(self) -> list:
        return [difference for difference in self.differences if difference.counted]

    @property
    def failed_on_both_sides(self) -> list:
        return [
            difference
            for difference in self.differences
            if difference.category == FAILED_ON_BOTH_SIDES
        ]

    @property
    def informational(self) -> list:
        return [
            difference
            for difference in self.differences
            if difference.category in INFORMATIONAL_CATEGORIES
        ]

    @property
    def changed_variables(self) -> set:
        """Variables whose values differ in a household or population run."""
        return {
            difference.variable
            for difference in self.counted
            if difference.variable is not None and difference.category != "test cases"
        }

    def counts_by_category(self) -> dict:
        counts: dict = {}
        for difference in self.differences:
            counts[difference.category] = counts.get(difference.category, 0) + 1
        return counts


# The equality rule


def array_difference(baseline: dict | None, candidate: dict | None) -> str | None:
    """Why two array descriptions differ, or ``None`` if they are equal.

    Equal means the same ``digest``: the same data type, shape and bytes, with
    enum arrays compared by member name and text arrays by element (see
    ``recorder.describe_array``). A data-type change whose values are equal is
    reported as ``"data type only"``; it still counts.
    """
    if baseline is None or candidate is None:
        return None if baseline is candidate else "only on one side"
    if baseline["digest"] == candidate["digest"]:
        return None
    if baseline["shape"] != candidate["shape"]:
        return "shape"
    if (
        baseline["dtype"] != candidate["dtype"]
        and baseline["value_digest"] == candidate["value_digest"]
    ):
        return "data type only"
    return "values"


@dataclass(frozen=True)
class _ErrorPlace:
    """Where two recorded errors were found: the report part and the record key.

    ``variable`` names the variable the key calculates, if it calculates one.
    """

    part: str
    key: str
    variable: str | None = None


def _add_error_comparison(
    comparison: Comparison,
    place: _ErrorPlace,
    baseline: dict | None,
    candidate: dict | None,
    counted_category: str = "calculation errors",
) -> None:
    """Add what two recorded errors (either may be ``None``) show.

    An error on one side only, or errors of different types, count under
    ``counted_category``. Errors of the same type on both sides are listed as
    failed on both sides, whether or not their messages match.
    """
    if baseline is None and candidate is None:
        return
    if baseline is None or candidate is None:
        side = "baseline" if candidate is None else "candidate"
        category, reason = counted_category, f"raised on the {side} only"
    elif baseline.get("type") != candidate.get("type"):
        category, reason = counted_category, "different error"
    else:
        category = FAILED_ON_BOTH_SIDES
        reason = (
            "same error"
            if baseline.get("message") == candidate.get("message")
            else "different message"
        )
    comparison.add(
        Difference(
            category,
            place.part,
            place.key,
            reason,
            baseline,
            candidate,
            place.variable,
        )
    )


# What a report shows for a difference


def _array_detail(description: dict | None) -> dict | None:
    if description is None:
        return None
    detail = {"dtype": description.get("dtype"), "shape": description.get("shape")}
    if "values" in description:
        values = description["values"]
        detail["values"] = (
            values
            if len(values) <= _LISTED_ARRAY_VALUES
            else [*values[:_LISTED_ARRAY_VALUES], "…"]
        )
    else:
        detail["summary"] = description.get("summary")
    return detail


def _differing_elements(
    baseline: dict, candidate: dict, limit: int = 10
) -> dict | None:
    """Return the first elements that differ, when both sides kept their values.

    The result gives how many elements differ and the first ``limit`` of them;
    it is ``None`` when either side kept no values or the lengths differ.
    """
    if "values" not in baseline or "values" not in candidate:
        return None
    left, right = baseline["values"], candidate["values"]
    if len(left) != len(right):
        return None
    differing = [
        {"index": index, "baseline": left_value, "candidate": right_value}
        for index, (left_value, right_value) in enumerate(
            zip(left, right, strict=False)
        )
        if canonical_text(left_value) != canonical_text(right_value)
    ]
    return {"count": len(differing), "first": differing[:limit]}


def _add_array_differences(
    comparison: Comparison,
    part: str,
    baseline_arrays: dict,
    candidate_arrays: dict,
    category_for: Callable[[str | None], str] | None = None,
) -> None:
    for key in sorted(set(baseline_arrays) | set(candidate_arrays)):
        left, right = baseline_arrays.get(key), candidate_arrays.get(key)
        reason = array_difference(left, right)
        if reason is None:
            continue
        variable = (
            key.split("|")[1]
            if key.count("|") >= _VARIABLE_ARRAY_KEY_SEPARATORS
            else None
        )
        baseline_detail, candidate_detail = _array_detail(left), _array_detail(right)
        if left is not None and right is not None:
            elements = _differing_elements(left, right)
            if elements is not None:
                baseline_detail["differing_elements"] = elements
        category = category_for(variable) if category_for else "stored arrays"
        comparison.add(
            Difference(
                category,
                part,
                key,
                reason,
                baseline_detail,
                candidate_detail,
                variable,
            )
        )


def _add_error_differences(
    comparison: Comparison, part: str, baseline_errors: dict, candidate_errors: dict
) -> None:
    for key in sorted(set(baseline_errors) | set(candidate_errors)):
        _add_error_comparison(
            comparison,
            _ErrorPlace(part, key, key.split("|")[0]),
            baseline_errors.get(key),
            candidate_errors.get(key),
        )


def _unreadable(parameter: dict | None) -> dict | None:
    if parameter is None:
        return None
    return (parameter.get("metadata") or {}).get("unreadable")


# Parameters and variable definitions


def _compare_parameters(
    comparison: Comparison, part: str, baseline: dict, candidate: dict
) -> None:
    for name in sorted(set(baseline) | set(candidate)):
        left, right = baseline.get(name), candidate.get(name)
        if left is None or right is None:
            comparison.add(
                Difference(
                    "parameter values",
                    part,
                    name,
                    "only on one side",
                    None if left is None else left["values"],
                    None if right is None else right["values"],
                )
            )
        elif _unreadable(left) or _unreadable(right):
            _add_error_comparison(
                comparison,
                _ErrorPlace(part, name),
                _unreadable(left),
                _unreadable(right),
                counted_category="parameter values",
            )
        elif canonical_text(left["values"]) != canonical_text(right["values"]):
            comparison.add(
                Difference(
                    "parameter values",
                    part,
                    name,
                    "values",
                    left["values"],
                    right["values"],
                )
            )
        elif canonical_text(left["uprating"]) != canonical_text(right["uprating"]):
            comparison.add(
                Difference(
                    "parameter values",
                    part,
                    name,
                    "uprating",
                    left["uprating"],
                    right["uprating"],
                )
            )
        elif canonical_text(left["metadata"]) != canonical_text(right["metadata"]):
            comparison.add(
                Difference(
                    "parameter metadata",
                    part,
                    name,
                    "metadata",
                    left["metadata"],
                    right["metadata"],
                )
            )


def _changed_fields(left: dict, right: dict) -> tuple:
    names = sorted(
        name
        for name in set(left) | set(right)
        if canonical_text(left.get(name)) != canonical_text(right.get(name))
    )
    return (
        names,
        {name: left.get(name) for name in names},
        {name: right.get(name) for name in names},
    )


def _compare_variables(
    comparison: Comparison, part: str, baseline: dict, candidate: dict
) -> None:
    for name in sorted(set(baseline) | set(candidate)):
        left, right = baseline.get(name), candidate.get(name)
        if left is None or right is None:
            comparison.add(
                Difference(
                    "variable definitions",
                    part,
                    name,
                    "only on one side",
                    None if left is None else left["definition"],
                    None if right is None else right["definition"],
                )
            )
            continue
        for section, category in (
            ("definition", "variable definitions"),
            ("description", "variable descriptions"),
            ("formula_source", "formula source"),
        ):
            fields, left_values, right_values = _changed_fields(
                left[section], right[section]
            )
            if fields:
                comparison.add(
                    Difference(
                        category,
                        part,
                        name,
                        ", ".join(fields),
                        left_values,
                        right_values,
                    )
                )


def _reformed_entries(changes: dict, current_law: dict, keys: Iterable[str]) -> dict:
    """Return the reformed system's entries for ``keys``.

    Each comes from what the reform changes and, for the rest, that side's
    current law. An entry the reform removes is left out.
    """
    removed = set(changes["removed"])
    return {
        key: changes["changed"].get(key, current_law.get(key))
        for key in keys
        if key not in removed and (key in changes["changed"] or key in current_law)
    }


def _compare_reformed_systems(
    comparison: Comparison,
    label: str,
    key: str,
    baseline: dict,
    candidate: dict,
) -> None:
    """Compare each reformed system's entries that either side changes or removes.

    Only the entries either side's reform changes or removes are compared.
    Other entries equal each side's current law, whose differences are
    reported once, under ``systems: baseline``.
    """
    baseline_reformed, candidate_reformed = baseline[key], candidate[key]
    baseline_current_law = baseline["baseline"]
    candidate_current_law = candidate["baseline"]
    for name in sorted(set(baseline_reformed) | set(candidate_reformed)):
        part = f"{label} {name}"
        left, right = baseline_reformed.get(name), candidate_reformed.get(name)
        if left is None or right is None:
            comparison.add(
                Difference("missing records", part, name, "recorded on one side only")
            )
            continue
        _add_error_comparison(
            comparison, _ErrorPlace(part, name), left.get("error"), right.get("error")
        )
        if left.get("error") or right.get("error"):
            continue
        for section, compare_section in (
            ("parameters", _compare_parameters),
            ("variables", _compare_variables),
        ):
            keys = (
                set(left[section]["changed"])
                | set(right[section]["changed"])
                | set(left[section]["removed"])
                | set(right[section]["removed"])
            )
            compare_section(
                comparison,
                part,
                _reformed_entries(left[section], baseline_current_law[section], keys),
                _reformed_entries(right[section], candidate_current_law[section], keys),
            )


def _compare_systems(comparison: Comparison, baseline: dict, candidate: dict) -> None:
    _compare_parameters(
        comparison,
        "systems: baseline",
        baseline["baseline"]["parameters"],
        candidate["baseline"]["parameters"],
    )
    _compare_variables(
        comparison,
        "systems: baseline",
        baseline["baseline"]["variables"],
        candidate["baseline"]["variables"],
    )
    for label, key in (
        ("systems: reform", "reforms"),
        ("systems: switched on", "switches"),
    ):
        _compare_reformed_systems(comparison, label, key, baseline, candidate)


# Households, the population sample and test cases


def _reform_label(record: dict) -> str:
    return record.get("reform") or CURRENT_LAW


def _compare_households(
    comparison: Comparison, baseline: dict, candidate: dict
) -> None:
    reform = _reform_label(baseline)
    # A record-level error: the job could not build its reform.
    _add_error_comparison(
        comparison,
        _ErrorPlace(f"households: {reform}", "reform"),
        baseline.get("error"),
        candidate.get("error"),
    )
    for household in sorted(set(baseline["runs"]) | set(candidate["runs"])):
        part = f"households: {household}, {reform}"
        left, right = baseline["runs"].get(household), candidate["runs"].get(household)
        if left is None or right is None:
            comparison.add(
                Difference("missing records", part, household, "run on one side only")
            )
            continue
        _add_error_comparison(
            comparison, _ErrorPlace(part, "household"), left["error"], right["error"]
        )
        _add_error_differences(comparison, part, left["errors"], right["errors"])
        _add_array_differences(comparison, part, left["arrays"], right["arrays"])


def _weights_or_arrays(variable: str | None) -> str:
    if variable is not None and variable.endswith("_weight"):
        return "weights and totals"
    return "stored arrays"


def _compare_population(
    comparison: Comparison, baseline: dict, candidate: dict
) -> None:
    part = f"population: {_reform_label(baseline)}"
    if baseline.get("skipped") or candidate.get("skipped"):
        if baseline.get("skipped") and candidate.get("skipped"):
            comparison.skipped.append({"part": part, "reason": baseline["skipped"]})
        else:
            comparison.add(
                Difference(
                    "missing records",
                    part,
                    "population",
                    "skipped on one side only",
                    baseline.get("skipped"),
                    candidate.get("skipped"),
                )
            )
        return
    _add_error_comparison(
        comparison,
        _ErrorPlace(part, "population"),
        baseline["error"],
        candidate["error"],
    )
    if canonical_text(baseline["households_selected"]) != canonical_text(
        candidate["households_selected"]
    ):
        comparison.add(
            Difference(
                "input records",
                part,
                "households selected",
                "different households",
                len(baseline["households_selected"]),
                len(candidate["households_selected"]),
            )
        )
    _add_array_differences(
        comparison,
        part,
        {f"export|{column}": value for column, value in baseline["export"].items()},
        {f"export|{column}": value for column, value in candidate["export"].items()},
        category_for=lambda _variable: "input records",
    )
    _add_array_differences(
        comparison,
        part,
        baseline["inputs"],
        candidate["inputs"],
        category_for=lambda _variable: "input records",
    )
    _add_array_differences(
        comparison,
        part,
        baseline["arrays"],
        candidate["arrays"],
        category_for=_weights_or_arrays,
    )
    for key in sorted(set(baseline["totals"]) | set(candidate["totals"])):
        left, right = baseline["totals"].get(key), candidate["totals"].get(key)
        if canonical_text(left) != canonical_text(right):
            comparison.add(
                Difference(
                    "weights and totals",
                    part,
                    f"weighted total|{key}",
                    "values",
                    left,
                    right,
                    key.split("|")[0],
                )
            )
    _add_error_differences(comparison, part, baseline["errors"], candidate["errors"])


def _compare_test_cases(
    comparison: Comparison, baseline: dict, candidate: dict
) -> None:
    for case_id in sorted(set(baseline["results"]) | set(candidate["results"])):
        part = f"test case: {case_id}"
        left, right = (
            baseline["results"].get(case_id),
            candidate["results"].get(case_id),
        )
        if left is None or right is None:
            comparison.add(
                Difference("missing records", part, case_id, "run on one side only")
            )
            continue
        _add_error_comparison(
            comparison,
            _ErrorPlace(part, "case"),
            left["error"],
            right["error"],
            counted_category="test cases",
        )
        for key in sorted(set(left["outputs"]) | set(right["outputs"])):
            left_output, right_output = (
                left["outputs"].get(key),
                right["outputs"].get(key),
            )
            left_error = (left_output or {}).get("error")
            right_error = (right_output or {}).get("error")
            if left_error or right_error:
                _add_error_comparison(
                    comparison,
                    _ErrorPlace(part, key, key.split("|")[0]),
                    left_error,
                    right_error,
                    counted_category="test cases",
                )
                continue
            reason = array_difference(left_output, right_output)
            if reason is not None:
                left_detail, right_detail = (
                    _array_detail(left_output),
                    _array_detail(right_output),
                )
                if left_output is not None and right_output is not None:
                    elements = _differing_elements(left_output, right_output)
                    if elements is not None:
                        left_detail["differing_elements"] = elements
                comparison.add(
                    Difference(
                        "test cases",
                        part,
                        key,
                        reason,
                        left_detail,
                        right_detail,
                        key.split("|")[0],
                    )
                )


def read_record(path: str | Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _record_names(directory: Path) -> set:
    return {path.name[: -len(".json.gz")] for path in directory.glob("*.json.gz")}


def compare_records(
    baseline_directory: str | Path, candidate_directory: str | Path
) -> Comparison:
    """Compare every record the two sides wrote into these directories."""
    baseline_directory, candidate_directory = (
        Path(baseline_directory),
        Path(candidate_directory),
    )
    comparison = Comparison()
    baseline_names = _record_names(baseline_directory)
    candidate_names = _record_names(candidate_directory)
    for name in sorted(baseline_names | candidate_names):
        if name not in baseline_names or name not in candidate_names:
            comparison.add(
                Difference("missing records", name, name, "recorded on one side only")
            )
            continue
        baseline = read_record(baseline_directory / f"{name}.json.gz")
        candidate = read_record(candidate_directory / f"{name}.json.gz")
        kind = baseline.get("kind")
        if kind == "systems":
            _compare_systems(comparison, baseline, candidate)
        elif kind == "households":
            _compare_households(comparison, baseline, candidate)
        elif kind == "population":
            _compare_population(comparison, baseline, candidate)
        elif kind == "test_cases":
            _compare_test_cases(comparison, baseline, candidate)
    # Each households job of a reform records the same reform error.
    unique = {}
    for difference in comparison.differences:
        unique.setdefault(
            (difference.category, difference.part, difference.key, difference.reason),
            difference,
        )
    comparison.differences = list(unique.values())
    comparison.sort()
    return comparison
