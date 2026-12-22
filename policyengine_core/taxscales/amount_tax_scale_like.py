"""Base class for tax scales whose brackets hold amounts."""

import abc
import bisect
import os
import typing

from policyengine_core import tools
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
        return tools.indent(
            os.linesep.join(
                [
                    f"- threshold: {threshold}{os.linesep}  amount: {amount}"
                    for (threshold, amount) in zip(self.thresholds, self.amounts)
                ]
            )
        )

    def add_bracket(
        self,
        threshold: int,
        amount: float,
    ) -> None:
        """Add ``amount`` to the bracket at ``threshold``, or insert a bracket there.

        Thresholds stay in ascending order.
        """
        if threshold in self.thresholds:
            i = self.thresholds.index(threshold)
            self.amounts[i] += amount

        else:
            i = bisect.bisect_left(self.thresholds, threshold)
            self.thresholds.insert(i, threshold)
            self.amounts.insert(i, amount)

    def to_dict(self) -> dict:
        """Return a dictionary from each threshold, as a string, to its amount."""
        return {
            str(threshold): self.amounts[index]
            for index, threshold in enumerate(self.thresholds)
        }
