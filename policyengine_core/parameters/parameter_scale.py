"""The ``ParameterScale`` class: brackets that build a tax scale at each instant."""

import copy
import math
import os
import typing
import warnings
from collections.abc import Iterable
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


def _bracket_issue(bracket: "parameters.ParameterScaleBracket") -> str | None:
    """Explain why a bracket cannot contribute at any date."""
    histories: dict[str, dict[str, float | None]] = {
        key: {entry.instant_str: entry.value for entry in child.values_list}
        for key, child in bracket.children.items()
        if key in ("threshold", "amount", "rate", "average_rate")
        and isinstance(child, parameters.Parameter)
    }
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
    """A parameter scale with unique finite thresholds at each instant.

    Reading the scale raises ValueError if two brackets in use on that date share
    a finite threshold. Retired brackets can share an infinite threshold.
    """

    # 'unit' and 'reference' are only listed here for backward compatibility
    _allowed_keys = config.COMMON_KEYS.union({"brackets"})

    def __init__(self, name: str, data: dict, file_path: str):
        """Build the scale's brackets, description and metadata from ``data``.

        A bracket that can't apply at any date (it lacks a threshold or a value, or
        they never apply at the same date) is kept, with a
        ``ParameterBracketWarning``. The scale's uprating and unit metadata are then
        passed to the brackets' components. Raises ``ParameterParsingError`` when
        ``data`` is not a dictionary or its ``brackets`` is not a list.

        :param name: name of the scale, eg "taxes.some_scale"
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

        brackets = []
        for i, bracket_data in enumerate(data.get("brackets", [])):
            bracket_name = helpers._compose_name(name, item_name=i)
            bracket = parameters.ParameterScaleBracket(
                name=bracket_name, data=bracket_data, file_path=file_path
            )
            if issue := _bracket_issue(bracket):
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
        self.propagate_uprating()
        self.propagate_units()

    def __getitem__(self, key: str) -> Any:
        """Return the bracket at index ``key``.

        Raises ``KeyError`` when ``key`` is not an int below the number of brackets.
        A negative int counts from the end, as for a list, and raises
        ``IndexError`` when it is below minus the number of brackets.
        """
        if isinstance(key, int) and key < len(self.brackets):
            return self.brackets[key]
        raise KeyError(key)

    def __repr__(self) -> str:
        """Return ``brackets:`` followed by each bracket's representation, as a list."""
        return os.linesep.join(
            ["brackets:"]
            + [
                tools.indent("-" + tools.indent(repr(bracket))[1:])
                for bracket in self.brackets
            ]
        )

    def propagate_units(self) -> None:
        """Copy the scale's ``<component>_unit`` metadata to the brackets' components.

        For example, ``rate_unit`` becomes the ``unit`` metadata of each bracket's
        ``rate``, unless that already has a ``unit``.
        """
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
        """Pass the scale's uprating metadata to each bracket's components.

        Gives the scale's ``uprating``, ``uprate_thresholds`` and
        ``threshold_uprating`` metadata to ``ParameterScaleBracket.propagate_uprating``.
        """
        for bracket in self.brackets:
            bracket.propagate_uprating(
                self.metadata.get("uprating"),
                threshold=self.metadata.get("uprate_thresholds", False),
                threshold_uprating=self.metadata.get("threshold_uprating"),
            )

    def get_descendants(self) -> Iterable:
        """Return a generator of the brackets, each followed by its components."""
        for bracket in self.brackets:
            yield bracket
            yield from bracket.get_descendants()

    def clear_parent_cache(self):
        """Clear the cached nodes at instant of each node above the scale."""
        # ParameterScale itself caches nothing, but it sits between a
        # Parameter (inside a ParameterScaleBracket) and the surrounding
        # ParameterNode, so Parameter.update()'s recursive cache-clear has
        # to pass through it. Propagate upward.
        if getattr(self, "parent", None) is not None:
            self.parent.clear_parent_cache()

    def mark_as_modified(self):
        """Set ``modified`` on this scale and on each node above it.

        Each node above also adds one to its ``_change_count``.
        """
        self.modified = True
        if getattr(self, "parent", None) is not None:
            self.parent.mark_as_modified()

    def clone(self) -> "ParameterScale":
        """Copy this scale and its brackets, with no parent.

        See ``ParameterNode.clone``.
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

    def _validate_thresholds(
        self, brackets: list[parameters.ParameterNodeAtInstant], instant: Instant
    ) -> None:
        values = ("amount", "average_rate", "rate")
        # Core builds the scale from the first of these that any bracket has.
        value = next((v for v in values if any(hasattr(b, v) for b in brackets)), "")
        first_index: dict[float, int] = {}
        for index, bracket in enumerate(brackets):
            threshold = getattr(bracket, "threshold", None)
            # Core leaves out a bracket with no threshold or value on this date.
            if not hasattr(bracket, value) or not isinstance(threshold, int | float):
                continue
            if not -inf < threshold < inf:
                continue
            if threshold in first_index:
                message = (
                    f"Scale '{self.name}' on {instant} has duplicate threshold "
                    f"{threshold} in brackets {first_index[threshold]} and {index}."
                )
                raise ValueError(message)
            first_index[threshold] = index

    def _get_at_instant(self, instant: Instant) -> TaxScaleLike:
        brackets = [bracket.get_at_instant(instant) for bracket in self.brackets]
        self._validate_thresholds(brackets, instant)

        if self.metadata.get("type") == "single_amount":
            scale = SingleAmountTaxScale()
            for bracket in brackets:
                if "amount" in bracket._children and "threshold" in bracket._children:
                    amount = bracket.amount
                    threshold = bracket.threshold
                    scale.add_bracket(threshold, amount)
            return scale
        if any("amount" in bracket._children for bracket in brackets):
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
