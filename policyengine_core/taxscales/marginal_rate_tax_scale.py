"""Tax scale that taxes the part of a base in each bracket at that bracket's rate."""

from __future__ import annotations

import bisect
import itertools
import typing

import numpy as np

from policyengine_core import taxscales
from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning,
    deprecated,
)
from policyengine_core.taxscales.rate_tax_scale_like import RateTaxScaleLike

if typing.TYPE_CHECKING:
    NumericalArray = np.int_ | np.float64


class MarginalRateTaxScale(RateTaxScaleLike):
    """Tax scale that taxes the part of a base in each bracket at the bracket's rate."""

    def add_tax_scale(self, tax_scale: RateTaxScaleLike) -> None:
        """Add the rates of ``tax_scale`` to this scale's rates, bracket by bracket.

        Each bracket's rate is added, with ``combine_bracket``, from its
        threshold up to the next threshold of ``tax_scale``; the last bracket's
        rate is added from its threshold up. An empty ``tax_scale`` changes
        nothing.
        """
        # So as not to have problems with empty scales
        if len(tax_scale.thresholds) > 0:
            for threshold_low, threshold_high, rate in zip(
                tax_scale.thresholds[:-1],
                tax_scale.thresholds[1:],
                tax_scale.rates,
                strict=False,
            ):
                self.combine_bracket(rate, threshold_low, threshold_high)

            # To process the last threshold
            self.combine_bracket(
                tax_scale.rates[-1],
                tax_scale.thresholds[-1],
            )

    def _open_brackets(self) -> tuple[list, list]:
        """Return the thresholds and rates of the brackets that cover some base.

        Where brackets share a threshold, only the last one does: each of the
        others ends where it starts.
        """
        thresholds, rates = self.thresholds, self.rates
        if len(set(thresholds)) == len(thresholds):
            return thresholds, rates
        kept = [
            i
            for i, threshold in enumerate(thresholds)
            if threshold not in thresholds[i + 1 : i + 2]
        ]
        return [thresholds[i] for i in kept], [rates[i] for i in kept]

    def calc(
        self,
        tax_base: NumericalArray,
        factor: float = 1.0,
        round_base_decimals: int | None = None,
    ) -> np.float64:
        """Compute the tax amount for the given tax bases by applying a taxscale.

        :param ndarray tax_base: Array of the tax bases.
        :param float factor: Factor to apply to the thresholds of the taxscale.
        :param int round_base_decimals: Decimals to keep when rounding
                                        thresholds.

        :returns: Float array with tax amount for the given tax bases.

        For instance:

        >>> tax_scale = MarginalRateTaxScale()
        >>> tax_scale.add_bracket(0, 0)
        >>> tax_scale.add_bracket(100, 0.1)
        >>> tax_base = array([0, 150])
        >>> tax_scale.calc(tax_base)
        [0.0, 5.0]
        """
        thresholds, rates = self._open_brackets()
        base1 = np.tile(tax_base, (len(thresholds), 1)).T
        factor = np.ones(len(tax_base)) * factor

        # Adding the machine epsilon of a float (np.finfo(np.float64).eps) to
        # the factor keeps a zero factor from multiplying an infinite threshold,
        # which would give NaN (zero times infinity).
        thresholds1 = np.outer(
            factor + np.finfo(np.float64).eps,
            np.array([*thresholds, np.inf]),
        )

        if round_base_decimals is not None:
            thresholds1 = np.round(thresholds1, round_base_decimals)

        a = np.maximum(np.minimum(base1, thresholds1[:, 1:]) - thresholds1[:, :-1], 0)

        if round_base_decimals is None:
            return np.dot(rates, a.T)

        r = np.tile(rates, (len(tax_base), 1))
        b = np.round(a, round_base_decimals)
        return np.round(r * b, round_base_decimals).sum(axis=1)

    def combine_bracket(
        self,
        rate: float,
        threshold_low: int = 0,
        threshold_high: int | bool | None = False,
    ) -> None:
        """Add ``rate`` to the rates from ``threshold_low`` to ``threshold_high``.

        Each of the two thresholds not in the scale yet is first inserted with
        the rate of the bracket it falls in, which splits that bracket without
        changing its rate (below the lowest threshold, the inserted rate is the
        top rate). ``rate`` is then added to every bracket from ``threshold_low``
        up to, but not including, ``threshold_high``, or to every bracket from
        ``threshold_low`` up if ``threshold_high`` is ``False`` or ``None``. A
        ``threshold_high`` of 0 is a limit.
        """
        # A limit of 0 is a limit, although 0 == False.
        limit = None if threshold_high is False else threshold_high

        # Insert threshold_low and threshold_high without modifying rates
        if threshold_low not in self.thresholds:
            index = bisect.bisect_right(self.thresholds, threshold_low) - 1
            self.add_bracket(threshold_low, self.rates[index])

        if limit is not None and limit not in self.thresholds:
            index = bisect.bisect_right(self.thresholds, limit) - 1
            self.add_bracket(limit, self.rates[index])

        # Add the rate to every bracket from threshold_low up to threshold_high
        i = self.thresholds.index(threshold_low)
        j = len(self.thresholds) if limit is None else self.thresholds.index(limit)

        for k in range(i, j):
            self.rates[k] += rate

    @deprecated(
        "policyengine_core.taxscales.MarginalRateTaxScale.marginal_rates is "
        "deprecated and will be removed in a later release. It has no replacement.",
        category=CoreDeprecationWarning,
    )
    def marginal_rates(
        self,
        tax_base: NumericalArray,
        factor: float = 1.0,
        round_base_decimals: int | None = None,
    ) -> np.float64:
        """Compute the marginal tax rates relevant for the given tax bases.

        :param ndarray tax_base: Array of the tax bases.
        :param float factor: Factor to apply to the thresholds of a tax scale.
        :param int round_base_decimals: Decimals to keep when rounding
                                        thresholds.

        :returns: Float array with relevant marginal tax rate for the given tax
                  bases.

        For instance:

        >>> tax_scale = MarginalRateTaxScale()
        >>> tax_scale.add_bracket(0, 0)
        >>> tax_scale.add_bracket(100, 0.1)
        >>> tax_base = array([0, 150])
        >>> tax_scale.marginal_rates(tax_base)
        [0.0, 0.1]
        """
        bracket_indices = self.bracket_indices(
            tax_base,
            factor,
            round_base_decimals,
        )

        return np.array(self.rates)[bracket_indices]

    def rate_from_bracket_indice(
        self,
        bracket_indice: np.int_,
    ) -> np.float64:
        """Compute the relevant tax rates for the given bracket indices.

        :param: ndarray bracket_indice: Array of the bracket indices.

        :returns: Floating array with relevant tax rates
                  for the given bracket indices.

        For instance:

        >>> import numpy
        >>> tax_scale = MarginalRateTaxScale()
        >>> tax_scale.add_bracket(0, 0)
        >>> tax_scale.add_bracket(200, 0.1)
        >>> tax_scale.add_bracket(500, 0.25)
        >>> tax_base = numpy.array([50, 1_000, 250])
        >>> bracket_indice = tax_scale.bracket_indices(tax_base)
        >>> tax_scale.rate_from_bracket_indice(bracket_indice)
        array([0.  , 0.25, 0.1 ])
        """
        if bracket_indice.max() > len(self.rates) - 1:
            msg = (
                f"bracket_indice parameter ({bracket_indice}) "
                f"contains one or more bracket indice which is unavailable "
                f"inside current {self.__class__.__name__} :\n"
                f"{self}"
            )
            raise IndexError(msg)

        return np.array(self.rates)[bracket_indice]

    @deprecated(
        "policyengine_core.taxscales.MarginalRateTaxScale.rate_from_tax_base is "
        "deprecated and will be removed in a later release. It has no replacement.",
        category=CoreDeprecationWarning,
    )
    def rate_from_tax_base(
        self,
        tax_base: NumericalArray,
    ) -> np.float64:
        """Compute the relevant tax rates for the given tax bases.

        :param: ndarray tax_base: Array of the tax bases.

        :returns: Floating array with relevant tax rates
                  for the given tax bases.

        For instance:

        >>> import numpy
        >>> tax_scale = MarginalRateTaxScale()
        >>> tax_scale.add_bracket(0, 0)
        >>> tax_scale.add_bracket(200, 0.1)
        >>> tax_scale.add_bracket(500, 0.25)
        >>> tax_base = numpy.array([1_000, 50, 450])
        >>> tax_scale.rate_from_tax_base(tax_base)
        array([0.25, 0.  , 0.1 ])
        """
        return self.rate_from_bracket_indice(self.bracket_indices(tax_base))

    @deprecated(
        "policyengine_core.taxscales.MarginalRateTaxScale.inverse is deprecated and "
        "will be removed in a later release. It has no replacement.",
        category=CoreDeprecationWarning,
    )
    def inverse(self) -> MarginalRateTaxScale:
        """Return a new MarginalRateTaxScale that inverts this one.

        Invert a taxscale:

            Assume tax_scale composed of bracket whose thresholds are expressed
            in terms of gross revenue.

            The inverse is another MarginalRateTaxScale whose thresholds are
            expressed in terms of net revenue.

            If net = gross_revenue - tax_scale.calc(gross_revenue)
            Then gross = tax_scale.inverse().calc(net)

        The inverse leaves out brackets that end where they start.
        """
        # Threshold of net revenue.
        net_threshold: int = 0

        # Threshold of gross revenue.
        threshold: int

        # The intercept of the segments of the different thresholds in a
        # representation of taxable revenue as a piecewise linear function
        # of gross revenue.
        theta: int

        # Actually 1 / (1 - global_rate)
        inverse = self.__class__(
            name=str(self.name) + "'",
            option=self.option,
            unit=self.unit,
        )

        thresholds, rates = self._open_brackets()

        for threshold, rate in zip(thresholds, rates, strict=False):
            if threshold == 0:
                previous_rate = 0
                theta = 0

            # We calculate the taxable revenue threshold of the considered
            # bracket.
            net_threshold = (1 - previous_rate) * threshold + theta
            inverse.add_bracket(net_threshold, 1 / (1 - rate))
            theta = (rate - previous_rate) * threshold + theta
            previous_rate = rate

        return inverse

    @deprecated(
        "policyengine_core.taxscales.MarginalRateTaxScale.scale_tax_scales is "
        "deprecated and will be removed in a later release. It has no replacement.",
        category=CoreDeprecationWarning,
    )
    def scale_tax_scales(self, factor: float) -> MarginalRateTaxScale:
        """Scale all the MarginalRateTaxScales in the node."""
        scaled_tax_scale = self.copy()
        return scaled_tax_scale.multiply_thresholds(factor)

    @deprecated(
        "policyengine_core.taxscales.MarginalRateTaxScale.to_average is deprecated "
        "and will be removed in a later release. It has no replacement.",
        category=CoreDeprecationWarning,
    )
    def to_average(self) -> taxscales.LinearAverageRateTaxScale:
        """Convert the scale to a LinearAverageRateTaxScale.

        The average scale has the same thresholds, then a last threshold of
        infinity that carries the top rate, so ``to_marginal`` gives this
        scale back. Its rate at each threshold is the tax there divided by
        the threshold, or 0 where both are 0. So the two scales levy the same
        tax at every threshold.

        One bracket from 0 instead gets its rate at both thresholds. Its
        average rate is the same at every base, so the two scales levy the
        same tax at every base. With two or more brackets,
        ``LinearAverageRateTaxScale.calc`` keeps the average rate of the last
        finite threshold above it. That matches this scale's tax only when
        the top rate is that average rate. Brackets that end where they start
        are left out.

        :raises ValueError: if no average rate scale levies the tax at every
            threshold or, for one bracket, at every base. This is so for one
            bracket with a nonzero rate whose threshold is not 0, and for a
            threshold of 0 at which the tax is not 0.
        """
        average_tax_scale = taxscales.LinearAverageRateTaxScale(
            name=self.name,
            option=self.option,
            unit=self.unit,
        )

        thresholds, rates = self._open_brackets()

        if not thresholds:
            average_tax_scale.add_bracket(0, 0)
            return average_tax_scale

        # A first threshold of 0 stays the integer 0, as it has always been.
        first_threshold = thresholds[0] if thresholds[0] != 0 else 0

        if len(thresholds) == 1:
            # As for longer scales, rates past the paired ones are ignored.
            rate = rates[0]
            if first_threshold != 0 and rate != 0:
                # The tax is rate * (base - threshold) from the threshold up,
                # so the average rate is rate * (1 - threshold / base). A
                # linear average rate scale cannot follow it.
                msg = (
                    f"{self.__class__.__name__}.to_average cannot convert one "
                    f"bracket with threshold {first_threshold} and rate "
                    f"{rate}: no linear average rate scale levies its tax. "
                    "Only one bracket with threshold 0 or rate 0 converts."
                )
                raise ValueError(msg)
            # From 0, the average rate is the rate at every base. At rate 0 it
            # is 0 at every base. Starting at a rate of 0 and interpolating
            # toward infinity would levy no tax.
            average_tax_scale.add_bracket(first_threshold, rate)
            average_tax_scale.add_bracket(float("Inf"), rate)
            return average_tax_scale

        # The tax at the first threshold is 0, so its average rate is 0.
        average_tax_scale.add_bracket(first_threshold, 0)

        i = 0
        previous_threshold = first_threshold
        previous_rate = rates[0]

        for threshold, rate in itertools.islice(
            zip(thresholds, rates, strict=False),
            1,
            None,
        ):
            i += previous_rate * (threshold - previous_threshold)
            if threshold != 0:
                average_tax_scale.add_bracket(threshold, i / threshold)
            elif i == 0:
                # Every average rate taxes a base of 0 at 0.
                average_tax_scale.add_bracket(threshold, 0)
            else:
                msg = (
                    f"{self.__class__.__name__}.to_average cannot convert a "
                    f"threshold of 0 at which the tax is {i}: an average rate "
                    "scale taxes a base of 0 at 0."
                )
                raise ValueError(msg)
            previous_threshold = threshold
            previous_rate = rate

        # ``to_marginal`` reads the top rate from the infinite threshold.
        # ``LinearAverageRateTaxScale.calc`` does not use it.
        average_tax_scale.add_bracket(float("Inf"), previous_rate)

        return average_tax_scale
