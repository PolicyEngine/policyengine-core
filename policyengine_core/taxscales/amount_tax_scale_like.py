import abc
import bisect
import os
import typing

from policyengine_core import _text_helpers
from policyengine_core.taxscales.tax_scale_like import TaxScaleLike


class AmountTaxScaleLike(TaxScaleLike, abc.ABC):
    """Base class for various types of amount-based tax scales: single amount,
    marginal amount...
    """

    amounts: list

    def __init__(
        self,
        name: str | None = None,
        option: typing.Any = None,
        unit: typing.Any = None,
    ) -> None:
        super().__init__(name, option, unit)
        self.amounts = []

    def __repr__(self) -> str:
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
        # Where brackets share a threshold, the last one applies.
        amounts = {
            threshold: self.amounts[index]
            for index, threshold in enumerate(self.thresholds)
        }
        return {str(threshold): amount for threshold, amount in amounts.items()}
