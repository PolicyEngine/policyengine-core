from __future__ import annotations

import typing

import numpy

from policyengine_core.taxscales import AmountTaxScaleLike

if typing.TYPE_CHECKING:
    NumericalArray = typing.Union[numpy.int_, numpy.float64]


class MarginalAmountTaxScale(AmountTaxScaleLike):
    def calc(
        self,
        tax_base: NumericalArray,
        right: bool = False,
    ) -> numpy.float64:
        """Matches the input amount to a set of brackets and returns the sum of
        cell values from the lowest bracket to the one containing the input.
        Brackets that share a threshold all count.
        """
        base1 = numpy.tile(tax_base, (len(self.thresholds), 1)).T

        thresholds1 = numpy.tile(self.thresholds, (len(tax_base), 1))

        return numpy.dot(self.amounts, (base1 > thresholds1).T)

    def to_dict(self) -> dict:
        """Map each threshold to its amount, or the sum if brackets share it."""
        amounts: dict = {}
        for index, threshold in enumerate(self.thresholds):
            amounts[threshold] = amounts.get(threshold, 0) + self.amounts[index]
        return {str(threshold): amount for threshold, amount in amounts.items()}
