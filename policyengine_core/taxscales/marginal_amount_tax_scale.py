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
        bracket counts when the base is above its threshold. ``right`` is not
        used.
        """
        base1 = np.tile(tax_base, (len(self.thresholds), 1)).T

        thresholds1 = np.tile(np.hstack((self.thresholds, np.inf)), (len(tax_base), 1))

        a = np.maximum(np.minimum(base1, thresholds1[:, 1:]) - thresholds1[:, :-1], 0)

        return np.dot(self.amounts, a.T > 0)
