"""Base class for tax scales whose brackets hold rates."""

from __future__ import annotations

import abc
import bisect
import os
import typing

import numpy as np

from policyengine_core import _text_helpers
from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning,
    deprecated,
)
from policyengine_core.errors import EmptyArgumentError
from policyengine_core.taxscales.tax_scale_like import TaxScaleLike

if typing.TYPE_CHECKING:
    NumericalArray = np.int_ | np.float64


class RateTaxScaleLike(TaxScaleLike, abc.ABC):
    """Base class for rate-based tax scales: marginal rate, linear average rate, etc."""

    rates: list

    def __init__(
        self,
        name: str | None = None,
        option: object = None,
        unit: object = None,
    ) -> None:
        """Store the name, option and unit, and start with no thresholds or rates."""
        super().__init__(name, option, unit)
        self.rates = []

    def __repr__(self) -> str:
        """Return the thresholds and rates as indented YAML-style text."""
        return _text_helpers.indent(
            os.linesep.join(
                [
                    f"- threshold: {threshold}{os.linesep}  rate: {rate}"
                    for (threshold, rate) in zip(
                        self.thresholds, self.rates, strict=False
                    )
                ]
            )
        )

    def add_bracket(
        self,
        threshold: float,
        rate: float,
    ) -> None:
        """Add ``rate`` to the bracket at ``threshold``, or insert a bracket there.

        Where brackets share ``threshold``, ``rate`` goes to the last of them.
        Thresholds stay in ascending order. ``insert_bracket`` adds a new bracket
        at a threshold already in the scale instead.
        """
        if threshold in self.thresholds:
            # The last bracket there: see insert_bracket.
            i = self.thresholds.index(threshold) + self.thresholds.count(threshold) - 1
            self.rates[i] += rate

        else:
            i = bisect.bisect_left(self.thresholds, threshold)
            self.thresholds.insert(i, threshold)
            self.rates.insert(i, rate)

    def insert_bracket(self, threshold: float, rate: float) -> None:
        """Put a bracket after any others at its threshold.

        Those others then end where they start, so they cover no base and the
        last one's rate applies alone. ``add_bracket`` adds the rates together
        instead.
        """
        i = bisect.bisect_right(self.thresholds, threshold)
        self.thresholds.insert(i, threshold)
        self.rates.insert(i, rate)

    @deprecated(
        "policyengine_core.taxscales.RateTaxScaleLike.multiply_rates is deprecated "
        "and will be removed in a later release. It has no replacement.",
        category=CoreDeprecationWarning,
    )
    def multiply_rates(
        self,
        factor: float,
        inplace: bool = True,
        new_name: str | None = None,
    ) -> RateTaxScaleLike:
        """Multiply every rate by ``factor``, in this scale or in a new one.

        With ``inplace`` (the default), ``new_name`` must be ``None`` and this
        scale is changed and returned. Otherwise the function returns a new
        scale of the same class, named ``new_name`` or this scale's name, with
        the same thresholds.
        """
        if inplace:
            if new_name is not None:
                raise AssertionError

            for i, rate in enumerate(self.rates):
                self.rates[i] = rate * factor

            return self

        new_tax_scale = self.__class__(
            new_name or self.name,
            option=self.option,
            unit=self.unit,
        )

        for threshold, rate in zip(self.thresholds, self.rates, strict=False):
            new_tax_scale.thresholds.append(threshold)
            new_tax_scale.rates.append(rate * factor)

        return new_tax_scale

    def multiply_thresholds(
        self,
        factor: float,
        decimals: int | None = None,
        inplace: bool = True,
        new_name: str | None = None,
    ) -> typing.Self:
        """Multiply every threshold by ``factor``, in this scale or in a new one.

        With ``decimals``, each new threshold is rounded to that many decimals.
        With ``inplace`` (the default), ``new_name`` must be ``None`` and this
        scale is changed and returned. Otherwise the function returns a new
        scale of the same class, named ``new_name`` or this scale's name, with
        the same rates.
        """
        if inplace:
            if new_name is not None:
                raise AssertionError

            for i, threshold in enumerate(self.thresholds):
                if decimals is not None:
                    self.thresholds[i] = np.around(
                        threshold * factor,
                        decimals=decimals,
                    )

                else:
                    self.thresholds[i] = threshold * factor

            return self

        new_tax_scale = self.__class__(
            new_name or self.name,
            option=self.option,
            unit=self.unit,
        )

        for threshold, rate in zip(self.thresholds, self.rates, strict=False):
            if decimals is not None:
                new_tax_scale.thresholds.append(
                    np.around(threshold * factor, decimals=decimals),
                )
            else:
                new_tax_scale.thresholds.append(threshold * factor)

            new_tax_scale.rates.append(rate)

        return new_tax_scale

    def bracket_indices(
        self,
        tax_base: NumericalArray,
        factor: float = 1.0,
        round_decimals: int | None = None,
    ) -> np.int_:
        """Compute the relevant bracket indices for the given tax bases.

        :param ndarray tax_base: Array of the tax bases.
        :param float factor: Factor to apply to the thresholds.
        :param int round_decimals: Decimals to keep when rounding thresholds.

        :returns: Integer array with relevant bracket indices for the given tax
                  bases.

        For instance:

        >>> tax_scale = LinearAverageRateTaxScale()
        >>> tax_scale.add_bracket(0, 0)
        >>> tax_scale.add_bracket(100, 0.1)
        >>> tax_base = array([0, 150])
        >>> tax_scale.bracket_indices(tax_base)
        [0, 1]
        """
        if not np.size(np.array(self.thresholds)):
            raise EmptyArgumentError(
                self.__class__.__name__,
                "bracket_indices",
                "self.thresholds",
                self.thresholds,
            )

        if not np.size(np.asarray(tax_base)):
            raise EmptyArgumentError(
                self.__class__.__name__,
                "bracket_indices",
                "tax_base",
                tax_base,
            )

        base1 = np.tile(tax_base, (len(self.thresholds), 1)).T
        factor = np.ones(len(tax_base)) * factor

        # Adding the machine epsilon of a float (np.finfo(np.float64).eps) to
        # the factor keeps a zero factor from multiplying an infinite threshold,
        # which would give NaN (zero times infinity).
        thresholds1 = np.outer(
            +factor + np.finfo(np.float64).eps,
            np.array(self.thresholds),
        )

        if round_decimals is not None:
            thresholds1 = np.round(thresholds1, round_decimals)

        return (base1 - thresholds1 >= 0).sum(axis=1) - 1

    @deprecated(
        "policyengine_core.taxscales.RateTaxScaleLike.threshold_from_tax_base is "
        "deprecated and will be removed in a later release. It has no replacement.",
        category=CoreDeprecationWarning,
    )
    def threshold_from_tax_base(
        self,
        tax_base: NumericalArray,
    ) -> NumericalArray:
        """Compute the relevant thresholds for the given tax bases.

        :param: ndarray tax_base: Array of the tax bases.

        :returns: Floating array with relevant thresholds
                  for the given tax bases.

        For instance:

        >>> import numpy
        >>> from policyengine_core import taxscales
        >>> tax_scale = taxscales.MarginalRateTaxScale()
        >>> tax_scale.add_bracket(0, 0)
        >>> tax_scale.add_bracket(200, 0.1)
        >>> tax_scale.add_bracket(500, 0.25)
        >>> tax_base = numpy.array([450, 1_150, 10])
        >>> tax_scale.threshold_from_tax_base(tax_base)
        array([200, 500,   0])
        """
        return np.array(self.thresholds)[self.bracket_indices(tax_base)]

    def to_dict(self) -> dict:
        """Return a dictionary from each threshold, as a string, to its rate.

        Where brackets share a threshold, the last one's rate is kept.
        """
        # Where brackets share a threshold, the last one applies.
        rates = {
            threshold: self.rates[index]
            for index, threshold in enumerate(self.thresholds)
        }
        return {str(threshold): rate for threshold, rate in rates.items()}
