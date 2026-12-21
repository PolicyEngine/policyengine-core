from __future__ import annotations

import typing

import numpy as np

from policyengine_core.taxscales import AmountTaxScaleLike

if typing.TYPE_CHECKING:
    NumericalArray = typing.Union[np.int_, np.float64]


class MarginalAmountTaxScale(AmountTaxScaleLike):
    def calc(
        self,
        tax_base: NumericalArray,
        right: bool = False,
    ) -> np.float64:
        """Matches the input amount to a set of brackets and returns the sum of
        cell values from the lowest bracket to the one containing the input.
        """
        base1 = np.tile(tax_base, (len(self.thresholds), 1)).T

        thresholds1 = np.tile(np.hstack((self.thresholds, np.inf)), (len(tax_base), 1))

        a = np.maximum(np.minimum(base1, thresholds1[:, 1:]) - thresholds1[:, :-1], 0)

        return np.dot(self.amounts, a.T > 0)
