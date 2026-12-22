import copy
import math
import os
import typing
import warnings
from collections.abc import Iterable
from itertools import pairwise
from math import inf
from typing import Any

from policyengine_core import commons, parameters, tools
from policyengine_core.errors import ParameterParsingError
from policyengine_core.parameters import AtInstantLike, config, helpers
from policyengine_core.periods.instant_ import Instant
from policyengine_core.taxscales import (
    LinearAverageRateTaxScale,
    MarginalAmountTaxScale,
    MarginalRateTaxScale,
    SingleAmountTaxScale,
    TaxScaleLike,
)
from policyengine_core.warnings import ParameterBracketWarning

_VALUES = ("amount", "average_rate", "rate")
_Histories = dict[str, dict[str, float | None]]


def _histories(bracket: "parameters.ParameterScaleBracket") -> _Histories:
    return {
        key: {entry.instant_str: entry.value for entry in child.values_list}
        for key, child in bracket.children.items()
        if key in ("threshold", *_VALUES) and isinstance(child, parameters.Parameter)
    }


def _file_duplicates(histories: list[_Histories]) -> Iterable:
    """Record every pair over half-open intervals before any updates."""
    dates = {d for row in histories for history in row.values() for d in history}
    rows: list[dict[str, float | None]] = [{} for _ in histories]
    for start, end in pairwise([*sorted(dates), None]):
        for row, changes in zip(rows, histories, strict=True):
            row.update((k, h[start]) for k, h in changes.items() if start in h)
        for left, right, _, _ in _collisions(rows):
            yield left, right, start, end


def _collisions(rows: list[dict]) -> Iterable:
    # Core builds the scale from the first component any bracket has.
    value = next((v for v in _VALUES if any(r.get(v) is not None for r in rows)), "")
    seen: dict[float, list[int]] = {}
    for i, row in enumerate(rows):
        t = row.get("threshold")
        if row.get(value) is None or not isinstance(t, int | float):
            continue
        if -inf < t < inf:
            previous = seen.setdefault(t, [])
            for j in previous:
                yield j, i, t, value
            previous.append(i)


def _bracket_issue(histories: _Histories) -> str | None:
    """Explain why a bracket cannot contribute at any date."""
    histories = histories.copy()
    thresholds = histories.pop("threshold", {})
    if thresholds and all(t == math.inf for t in thresholds.values()):
        return None

    missing = []
    if not any(t is not None for t in thresholds.values()):
        missing.append("a threshold")
    if not any(v is not None for h in histories.values() for v in h.values()):
        missing.append("an amount, rate or average_rate")
    if missing:
        return "it lacks " + " and ".join(missing)

    # Each entry stays in effect until the next change, including an explicit null.
    for history in histories.values():
        threshold = value = None
        for date in sorted(thresholds.keys() | history.keys()):
            threshold = thresholds.get(date, threshold)
            value = history.get(date, value)
            if threshold is not None and value is not None:
                return None
    return "its threshold and value never overlap"


class ParameterScale(AtInstantLike):
    """A scale that rejects duplicate finite thresholds in its source file."""

    # 'unit' and 'reference' are only listed here for backward compatibility
    _allowed_keys = config.COMMON_KEYS.union({"brackets"})

    def __init__(self, name: str, data: dict, file_path: str):
        """:param name: name of the scale, eg "taxes.some_scale"
        :param data: Data loaded from a YAML file. In case of a reform, the data can also be created dynamically.
        :param file_path: File the parameter was loaded from.
        """
        self.name: str = name
        self.file_path: str = file_path
        helpers._validate_parameter(
            self, data, data_type=dict, allowed_keys=self._allowed_keys
        )
        self.description: str = data.get("description")
        self.metadata: dict = {}
        self.metadata.update(data.get("metadata", {}))

        if not isinstance(data.get("brackets", []), list):
            raise ParameterParsingError(
                f"Property 'brackets' of scale '{self.name}' must be of type array.",
                self.file_path,
            )

        histories = []
        brackets = []
        for i, bracket_data in enumerate(data.get("brackets", [])):
            bracket_name = helpers._compose_name(name, item_name=i)
            bracket = parameters.ParameterScaleBracket(
                name=bracket_name, data=bracket_data, file_path=file_path
            )
            histories.append(_histories(bracket))
            if issue := _bracket_issue(histories[-1]):
                label = bracket_name or f"{file_path or 'scale'}[{i}]"
                source = f" in '{file_path}'" if name and file_path else ""
                warnings.warn(
                    f"The scale skips bracket '{label}'{source} because {issue}.",
                    ParameterBracketWarning,
                    stacklevel=2,
                )
            bracket.parent = self
            brackets.append(bracket)
        self.brackets: list[parameters.ParameterScaleBracket] = brackets
        self._file_duplicates = tuple(_file_duplicates(histories)) if file_path else ()
        self.propagate_uprating()
        self.propagate_units()

    def __getitem__(self, key: str) -> Any:
        if isinstance(key, int) and key < len(self.brackets):
            return self.brackets[key]
        raise KeyError(key)

    def __repr__(self) -> str:
        return os.linesep.join(
            ["brackets:"]
            + [
                tools.indent("-" + tools.indent(repr(bracket))[1:])
                for bracket in self.brackets
            ]
        )

    def propagate_units(self) -> None:
        unit_keys = filter(
            lambda k: k in self.metadata,
            parameters.ParameterScaleBracket.allowed_unit_keys(),
        )
        for unit_key in unit_keys:
            child_key = unit_key[:-5]
            for bracket in self.brackets:
                if (
                    child_key in bracket.children
                    and "unit" not in bracket.children[child_key].metadata
                ):
                    bracket.children[child_key].metadata["unit"] = self.metadata[
                        unit_key
                    ]

    def propagate_uprating(self) -> None:
        for bracket in self.brackets:
            bracket.propagate_uprating(
                self.metadata.get("uprating"),
                threshold=self.metadata.get("uprate_thresholds", False),
                threshold_uprating=self.metadata.get("threshold_uprating"),
            )

    def get_descendants(self) -> Iterable:
        for bracket in self.brackets:
            yield bracket
            yield from bracket.get_descendants()

    def clear_parent_cache(self):
        # ParameterScale itself caches nothing, but it sits between a
        # Parameter (inside a ParameterScaleBracket) and the surrounding
        # ParameterNode, so Parameter.update()'s recursive cache-clear has
        # to pass through it. Propagate upward.
        if getattr(self, "parent", None) is not None:
            self.parent.clear_parent_cache()

    def mark_as_modified(self):
        self.modified = True
        if getattr(self, "parent", None) is not None:
            self.parent.mark_as_modified()

    def clone(self) -> "ParameterScale":
        """Copy this scale and its brackets, with no parent (see
        ``ParameterNode.clone``).
        """
        clone = commons.empty_clone(self)
        clone.__dict__ = self.__dict__.copy()
        clone.parent = None

        clone.brackets = [bracket.clone() for bracket in self.brackets]
        for bracket in clone.brackets:
            bracket.parent = clone
        # Own dict, shared values: see ParameterAtInstant.clone.
        clone.metadata = copy.copy(self.metadata)

        return clone

    def _validate_thresholds(self, rows: list[dict], instant: Instant) -> set[int]:
        empty = set()
        for left, right, threshold, value in _collisions(rows):
            if value == "average_rate" or any(
                (left, right) == (i, j)
                and start <= str(instant)
                and (end is None or str(instant) < end)
                for i, j, start, end in self._file_duplicates
            ):
                message = (
                    f"Scale '{self.name}' on {instant} has duplicate threshold "
                    f"{threshold} in brackets {left} and {right}."
                )
                raise ValueError(message)
            if value == "rate" or self.metadata.get("type") == "single_amount":
                empty.add(left)
        return empty

    def _get_at_instant(self, instant: Instant) -> TaxScaleLike:
        brackets = [bracket.get_at_instant(instant) for bracket in self.brackets]
        rows = [b._children for b in brackets]
        if empty := self._validate_thresholds(rows, instant):
            brackets = [b for i, b in enumerate(brackets) if i not in empty]

        if self.metadata.get("type") == "single_amount":
            scale = SingleAmountTaxScale()
            for bracket in brackets:
                if "amount" in bracket._children and "threshold" in bracket._children:
                    amount = bracket.amount
                    threshold = bracket.threshold
                    scale.add_bracket(threshold, amount)
            return scale
        if any("amount" in row for row in rows):
            scale = MarginalAmountTaxScale()
            for bracket in brackets:
                if "amount" in bracket._children and "threshold" in bracket._children:
                    amount = bracket.amount
                    threshold = bracket.threshold
                    scale.add_bracket(threshold, amount)
            return scale
        if any("average_rate" in bracket._children for bracket in brackets):
            scale = LinearAverageRateTaxScale()

            for bracket in brackets:
                if "base" in bracket._children:
                    base = bracket.base
                else:
                    base = 1.0
                if (
                    "average_rate" in bracket._children
                    and "threshold" in bracket._children
                ):
                    average_rate = bracket.average_rate
                    threshold = bracket.threshold
                    scale.add_bracket(threshold, average_rate * base)
            return scale
        scale = MarginalRateTaxScale()

        for bracket in brackets:
            if "base" in bracket._children:
                base = bracket.base
            else:
                base = 1.0
            if "rate" in bracket._children and "threshold" in bracket._children:
                rate = bracket.rate
                threshold = bracket.threshold
                scale.add_bracket(threshold, rate * base)
        return scale
