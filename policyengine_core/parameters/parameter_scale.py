"""The ``ParameterScale`` class: brackets that build a tax scale at each instant."""

import copy
import math
import os
import typing
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from math import inf

from policyengine_core import _text_helpers, commons, parameters
from policyengine_core._public_names.deprecation import warn_deprecated
from policyengine_core.errors import ParameterParsingError
from policyengine_core.parameters import AtInstantLike, config, helpers
from policyengine_core.parameters._tree_state import (
    hand_state_down,
    raise_own_tree_version,
    raise_tree_version,
)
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


@dataclass(frozen=True, slots=True)
class BracketAtInstant:
    """One declared bracket of a scale, at one instant.

    Each value is the one the parameters give, before ``rate`` or
    ``average_rate`` is multiplied by ``base``, and ``None`` if the bracket has
    none at the instant.
    """

    threshold: float | None = None
    amount: float | None = None
    rate: float | None = None
    average_rate: float | None = None
    base: float | None = None


def _values_by_date(
    bracket: "parameters.ParameterScaleBracket",
) -> dict[str, dict[str, float | None]]:
    return {
        key: {entry.instant_str: entry.value for entry in child.values_list}
        for key, child in bracket.children.items()
        if key in ("threshold", *_VALUES) and isinstance(child, parameters.Parameter)
    }


def _loaded_value(
    bracket: "parameters.ParameterScaleBracket", component: str, instant: Instant
) -> float | None:
    """Return what a bracket had on a date when its scale was built.

    The first value also stands for earlier dates, because country models copy it
    back to them.
    """
    history = (bracket.loaded_values or {}).get(component)
    if not history:
        return None
    started = [date for date in history if date <= str(instant)]
    return history[max(started) if started else min(history)]


def _place(
    scale: SingleAmountTaxScale | MarginalAmountTaxScale | MarginalRateTaxScale,
    threshold: float,
    value: float,
) -> None:
    """Give a bracket its own place, but add up the retired ones at infinity."""
    if threshold == inf:
        scale.add_bracket(threshold, value)
    else:
        scale.insert_bracket(threshold, value)


def _bracket_issue(histories: dict[str, dict[str, float | None]]) -> str | None:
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


def _add_amount_brackets(
    scale: SingleAmountTaxScale | MarginalAmountTaxScale, brackets: list
) -> None:
    """Add each bracket that has a threshold and an amount to ``scale``."""
    for bracket in brackets:
        if "amount" in bracket._children and "threshold" in bracket._children:
            amount = bracket.amount
            threshold = bracket.threshold
            _place(scale, threshold, amount)


def _linear_average_rate_scale(brackets: list) -> LinearAverageRateTaxScale:
    """Build the scale of the brackets that have a threshold and an average rate.

    Each rate is multiplied by its bracket's base, 1 by default.
    """
    scale = LinearAverageRateTaxScale()

    for bracket in brackets:
        base = bracket.base if "base" in bracket._children else 1.0
        if "average_rate" in bracket._children and "threshold" in bracket._children:
            average_rate = bracket.average_rate
            threshold = bracket.threshold
            scale.add_bracket(threshold, average_rate * base)
    return scale


def _marginal_rate_scale(brackets: list) -> MarginalRateTaxScale:
    """Build the scale of the brackets that have a threshold and a rate.

    Each rate is multiplied by its bracket's base, 1 by default.
    """
    scale = MarginalRateTaxScale()

    for bracket in brackets:
        base = bracket.base if "base" in bracket._children else 1.0
        if "rate" in bracket._children and "threshold" in bracket._children:
            rate = bracket.rate
            threshold = bracket.threshold
            _place(scale, threshold, rate * base)
    return scale


class ParameterScale(AtInstantLike):
    """A parameter scale.

    A reform, uprating or rounding can move one bracket's threshold onto
    another's. The scale at that date keeps both brackets, the one that applies
    last. Reading a date on which the scale's own file repeats a threshold raises
    ValueError. Retired brackets can share an infinite threshold.
    """

    # 'unit' and 'reference' are only listed here for backward compatibility
    _allowed_keys = config.COMMON_KEYS.union({"brackets"})

    def __init__(self, name: str, data: dict, file_path: str) -> None:
        """Build the scale's brackets, description and metadata from ``data``.

        Each bracket records its threshold, amount, rate and average rate values by
        date, as loaded, in ``loaded_values``. A bracket that can't apply at any date
        (it lacks a threshold or a value, or they never apply at the same date) is
        kept, with a ``ParameterBracketWarning``. The scale's uprating and unit
        metadata are then passed to the brackets' components. Raises
        ``ParameterParsingError`` when ``data`` is not a dictionary or its
        ``brackets`` is not a list.

        :param name: name of the scale, eg "taxes.some_scale"
        :param data: Data loaded from a YAML file. In case of a reform, the data can
            also be created dynamically.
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
            msg = f"Property 'brackets' of scale '{self.name}' must be of type array."
            raise ParameterParsingError(
                msg,
                self.file_path,
            )

        brackets = []
        for i, bracket_data in enumerate(data.get("brackets", [])):
            bracket_name = helpers._compose_name(name, item_name=i)
            bracket = parameters.ParameterScaleBracket(
                name=bracket_name, data=bracket_data, file_path=file_path
            )
            bracket.loaded_values = _values_by_date(bracket)
            if issue := _bracket_issue(bracket.loaded_values):
                label = bracket_name or f"{file_path or 'scale'}[{i}]"
                source = f" in '{file_path}'" if name and file_path else ""
                warnings.warn(
                    f"The scale skips bracket '{label}'{source} because {issue}.",
                    ParameterBracketWarning,
                    stacklevel=2,
                )
            bracket.parent = self
            brackets.append(bracket)
        if any("average_rate" in bracket.children for bracket in brackets):
            # Core reads the package's file, so point at the package.
            warn_deprecated(
                "The key `average_rate` in a parameter file", outside_core=True
            )
        vars(self)["brackets"] = brackets
        for holder in (self, *brackets):
            overrides = (
                holder.metadata.get(key) for key in ("threshold", "base", *_VALUES)
            )
            if any(
                isinstance(metadata, dict) and "calculated" in metadata
                for metadata in (holder.metadata, *overrides)
            ):
                msg = (
                    f"`calculated` metadata on {holder.name} gives no parameter its "
                    "values. A function calculates one parameter: state it on the "
                    "amount, rate or threshold of a bracket."
                )
                raise ParameterParsingError(msg, file_path)
        self.propagate_uprating()
        self.propagate_units()

    @property
    def brackets(self) -> list["parameters.ParameterScaleBracket"]:
        """The scale's brackets, in the order its file gives them."""
        try:
            return self.__dict__["brackets"]
        except KeyError as error:
            raise AttributeError(*error.args) from None

    @brackets.setter
    def brackets(self, brackets: list["parameters.ParameterScaleBracket"]) -> None:
        vars(self)["brackets"] = brackets
        raise_own_tree_version(self)

    def __getitem__(self, key: str) -> "parameters.ParameterScaleBracket":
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
                _text_helpers.indent("-" + _text_helpers.indent(repr(bracket))[1:])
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

    def clear_parent_cache(self) -> None:
        """Raise the version of the tree, so that its cached nodes are made again."""
        raise_tree_version(self)

    def clone(self) -> "ParameterScale":
        """Copy this scale and its brackets, with no parent.

        See ``ParameterNode.clone``. The copied brackets keep the original
        brackets' ``loaded_values``.
        """
        clone = commons.empty_clone(self)
        clone.__dict__ = self.__dict__.copy()
        clone.parent = None

        brackets: list[typing.Any] = [bracket.clone() for bracket in self.brackets]
        for bracket, original in zip(brackets, self.brackets, strict=True):
            bracket.parent = clone
            bracket.loaded_values = original.loaded_values
        clone.brackets = brackets
        # Own dict, shared values: see ParameterAtInstant.clone.
        clone.metadata = copy.copy(self.metadata)

        return clone

    def _file_repeats(
        self, left: int, right: int, value: str, instant: Instant
    ) -> bool:
        """Return whether the scale's file itself repeats a threshold on a date."""
        pair = (self.brackets[left], self.brackets[right])
        thresholds = {_loaded_value(b, "threshold", instant) for b in pair}
        return (
            bool(self.file_path)
            and len(thresholds) == 1
            and thresholds.isdisjoint({None, inf})
            and all(_loaded_value(b, value, instant) is not None for b in pair)
        )

    def _order(self, rows: list[dict], instant: Instant) -> list[int]:
        """Order the brackets, with the one that applies at a shared threshold last.

        That is the one that had the higher threshold when the scale was built,
        or the higher position if both had the same.

        :raises ValueError: if the scale's own file repeats a threshold on this
            date, or if brackets with average rates share one.
        """
        # Core builds the scale from the first component any bracket has.
        value = next((v for v in _VALUES if any(v in row for row in rows)), "")
        sharing: dict[float, list[int]] = {}
        for i, row in enumerate(rows):
            threshold = row.get("threshold")
            # Core leaves out a bracket with no threshold or value on this date.
            if value in row and isinstance(threshold, int | float) and threshold < inf:
                sharing.setdefault(threshold, []).append(i)

        order = list(range(len(rows)))
        if all(len(indices) == 1 for indices in sharing.values()):
            return order
        for indices in sharing.values():
            for left, right in combinations(indices, 2):
                if value == "average_rate" or self._file_repeats(
                    left, right, value, instant
                ):
                    message = (
                        f"Scale '{self.name}' on {instant} has duplicate threshold "
                        f"{rows[right]['threshold']} in brackets {left} and {right}."
                    )
                    raise ValueError(message)

        def loaded_threshold(i: int) -> float:
            loaded = _loaded_value(self.brackets[i], "threshold", instant)
            return rows[i].get("threshold", inf) if loaded is None else loaded

        return sorted(order, key=loaded_threshold)

    def _get_at_instant(self, instant: Instant) -> TaxScaleLike:
        hand_state_down(self.brackets, self)
        brackets = [bracket.get_at_instant(instant) for bracket in self.brackets]
        rows = [b._children for b in brackets]
        ordered = [brackets[i] for i in self._order(rows, instant)]
        scale = self._tax_scale(rows, ordered)
        # The tax scale sorts its brackets, adds up those at infinity and leaves
        # out one with no value, so it doesn't show which bracket was which.
        scale.brackets = tuple(
            BracketAtInstant(
                threshold=row.get("threshold"),
                amount=row.get("amount"),
                rate=row.get("rate"),
                average_rate=row.get("average_rate"),
                base=row.get("base"),
            )
            for row in rows
        )
        return scale

    def _tax_scale(self, rows: list[dict], brackets: list) -> TaxScaleLike:
        """Build the tax scale of the scale's type from its ordered brackets.

        ``rows`` holds each bracket's values by name.
        """
        if self.metadata.get("type") == "single_amount":
            scale = SingleAmountTaxScale()
            _add_amount_brackets(scale, brackets)
            return scale
        if any("amount" in row for row in rows):
            scale = MarginalAmountTaxScale()
            _add_amount_brackets(scale, brackets)
            return scale
        if any("average_rate" in bracket._children for bracket in brackets):
            return _linear_average_rate_scale(brackets)
        return _marginal_rate_scale(brackets)
