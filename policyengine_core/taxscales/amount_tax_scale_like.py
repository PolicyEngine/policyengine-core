"""Base class for tax scales whose brackets hold amounts."""

import abc
import bisect
import os
import typing

from policyengine_core import _text_helpers
from policyengine_core.taxscales.tax_scale_like import TaxScaleLike


class AmountTaxScaleLike(TaxScaleLike, abc.ABC):
    """Base class for amount-based tax scales: single amount, marginal amount, etc."""

    amounts: list

    def __init__(
        self,
        name: str | None = None,
        option: typing.Any = None,
        unit: typing.Any = None,
    ) -> None:
        """Store the name, option and unit, and start with no thresholds or amounts."""
        super().__init__(name, option, unit)
        self.amounts = []

    def __repr__(self) -> str:
        """Return the thresholds and amounts as indented YAML-style text."""
        return _text_helpers.indent(
            os.linesep.join(
                [
                    f"- threshold: {threshold}{os.linesep}  amount: {amount}"
                    for (threshold, amount) in zip(
                        self.thresholds, self.amounts, strict=False
                    )
                ]
            )
        )

    def add_bracket(
        self,
        threshold: float,
        amount: float,
    ) -> None:
        """Add ``amount`` to the bracket at ``threshold``, or insert a bracket there.

        Where brackets share ``threshold``, ``amount`` goes to the last of them.
        Thresholds stay in ascending order. ``insert_bracket`` adds a new bracket
        at a threshold already in the scale instead.
        """
        if threshold in self.thresholds:
            # The last bracket there: see insert_bracket.
            i = self.thresholds.index(threshold) + self.thresholds.count(threshold) - 1
            self.amounts[i] += amount

        else:
            i = bisect.bisect_left(self.thresholds, threshold)
            self.thresholds.insert(i, threshold)
            self.amounts.insert(i, amount)

    def insert_bracket(self, threshold: float, amount: float) -> None:
        """Put a bracket after any others at its threshold.

        Those others then end where they start. ``add_bracket`` adds the
        amounts together instead.
        """
        i = bisect.bisect_right(self.thresholds, threshold)
        self.thresholds.insert(i, threshold)
        self.amounts.insert(i, amount)

    def to_dict(self) -> dict:
        """Return a dictionary from each threshold, as a string, to its amount.

        Where brackets share a threshold, the last one's amount is kept.
        """
        # Where brackets share a threshold, the last one applies.
        amounts = {
            threshold: self.amounts[index]
            for index, threshold in enumerate(self.thresholds)
        }
        return {str(threshold): amount for threshold, amount in amounts.items()}
