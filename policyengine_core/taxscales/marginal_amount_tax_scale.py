"""Tax scale that adds up the amounts of the brackets a tax base reaches."""

from __future__ import annotations

import typing

import numpy as np

from policyengine_core.taxscales import AmountTaxScaleLike

if typing.TYPE_CHECKING:
    NumericalArray = np.int_ | np.float64


class MarginalAmountTaxScale(AmountTaxScaleLike):
    """Tax scale that adds up the amounts of the brackets a tax base reaches."""

    def calc(
        self,
        tax_base: NumericalArray,
        right: bool = False,
    ) -> np.float64:
        """Return the sum of the bracket amounts up to the bracket holding each base.

        Matches the input amount to a set of brackets and returns the sum of
        cell values from the lowest bracket to the one containing the input: a
        bracket counts when the base is above its threshold. Brackets that share
        a threshold all count. ``right`` is not used.
        """
        base1 = np.tile(tax_base, (len(self.thresholds), 1)).T

        thresholds1 = np.tile(self.thresholds, (len(tax_base), 1))

        return np.dot(self.amounts, (base1 > thresholds1).T)

    def to_dict(self) -> dict:
        """Map each threshold to its amount, or the sum if brackets share it."""
        amounts: dict = {}
        for index, threshold in enumerate(self.thresholds):
            amounts[threshold] = amounts.get(threshold, 0) + self.amounts[index]
        return {str(threshold): amount for threshold, amount in amounts.items()}
