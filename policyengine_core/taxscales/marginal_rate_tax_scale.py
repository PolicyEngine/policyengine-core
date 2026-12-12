from __future__ import annotations

import bisect
import itertools
import math
import typing
from fractions import Fraction

import numpy

from policyengine_core import taxscales
from policyengine_core.taxscales.rate_tax_scale_like import RateTaxScaleLike

if typing.TYPE_CHECKING:
    NumericalArray = typing.Union[numpy.int_, numpy.float64]


_FLOAT64_INTEGER_LIMIT = 2**53
_WIDE_INTEGER_BYTES = numpy.dtype(numpy.int64).itemsize


def _split_large_integer_bases(
    bases: numpy.ndarray,
) -> tuple[numpy.ndarray, dict[int, int]]:
    if bases.ndim != 1 or numpy.ma.isMaskedArray(bases):
        return bases, {}

    kind = bases.dtype.kind
    if kind == "O":
        if not all(isinstance(base, (int, float, numpy.integer)) for base in bases):
            return bases, {}
        exact = {
            index: int(base)
            for index, base in enumerate(bases)
            if isinstance(base, (int, numpy.integer))
            and abs(int(base)) > _FLOAT64_INTEGER_LIMIT
        }
    elif kind in "iu" and bases.dtype.itemsize >= _WIDE_INTEGER_BYTES:
        outside_range = bases > _FLOAT64_INTEGER_LIMIT
        if kind == "i":
            outside_range |= bases < -_FLOAT64_INTEGER_LIMIT
        exact = {
            int(index): int(bases[index]) for index in numpy.flatnonzero(outside_range)
        }
    else:
        return bases, {}

    if exact:
        # Leave these rows out of the floating-point calculation.
        bases = bases.copy()
        bases[list(exact)] = 0
    if kind == "O":
        bases = bases.astype(numpy.float64)
    return bases, exact


def _tax_on_large_integer_base(
    base: int, thresholds: numpy.ndarray, rates: list[float], decimals: int | None
) -> float:
    total: Fraction | float = Fraction(0)
    for (lower_threshold, upper_threshold), bracket_rate in zip(
        itertools.pairwise(thresholds), rates, strict=True
    ):
        lower = float(lower_threshold)
        upper = min(float(upper_threshold), base)
        rate = float(bracket_rate)
        if math.isfinite(lower) and upper > -math.inf and math.isfinite(rate):
            # Keep the widths and products exact through decimal rounding.
            width = max(Fraction(upper) - Fraction(lower), Fraction(0))
            if decimals is not None:
                width = round(width, decimals)
            tax = width * Fraction(rate)
        else:
            width_float = max(float(upper) - lower, 0.0)
            if decimals is not None:
                width_float = round(width_float, decimals)
            tax = width_float * rate
        total += round(tax, decimals) if decimals is not None else tax
    return float(total)


class MarginalRateTaxScale(RateTaxScaleLike):
    def add_tax_scale(self, tax_scale: RateTaxScaleLike) -> None:
        # So as not to have problems with empty scales
        if len(tax_scale.thresholds) > 0:
            for threshold_low, threshold_high, rate in zip(
                tax_scale.thresholds[:-1],
                tax_scale.thresholds[1:],
                tax_scale.rates,
            ):
                self.combine_bracket(rate, threshold_low, threshold_high)

            # To process the last threshold
            self.combine_bracket(
                tax_scale.rates[-1],
                tax_scale.thresholds[-1],
            )

    def calc(
        self,
        tax_base: NumericalArray,
        factor: float = 1.0,
        round_base_decimals: int | None = None,
    ) -> numpy.float64:
        """Compute the tax amount for the given tax bases by applying a taxscale.

        :param ndarray tax_base: Array of the tax bases.
        :param float factor: Factor to apply to the thresholds of the taxscale.
        :param int round_base_decimals: Decimals to keep when rounding
                                        thresholds.

        :returns: Float array with tax amount for the given tax bases.

        Large integer bases use exact arithmetic with the scaled thresholds
        and rates before conversion to the floating-point result.

        For instance:

        >>> tax_scale = MarginalRateTaxScale()
        >>> tax_scale.add_bracket(0, 0)
        >>> tax_scale.add_bracket(100, 0.1)
        >>> tax_base = array([0, 150])
        >>> tax_scale.calc(tax_base)
        [0.0, 5.0]
        """
        bases, exact_bases = _split_large_integer_bases(numpy.asanyarray(tax_base))
        base1 = numpy.tile(bases, (len(self.thresholds), 1)).T
        factor = numpy.ones(len(tax_base)) * factor

        # To avoid the creation of:
        #
        #   numpy.nan = 0 * numpy.inf
        #
        # We use:
        #
        #   numpy.finfo(float_).eps
        thresholds1 = numpy.outer(
            factor + numpy.finfo(numpy.float64).eps,
            numpy.array(self.thresholds + [numpy.inf]),
        )

        if round_base_decimals is not None:
            thresholds1 = numpy.round(thresholds1, round_base_decimals)

        a = numpy.maximum(
            numpy.minimum(base1, thresholds1[:, 1:]) - thresholds1[:, :-1], 0
        )

        if round_base_decimals is None:
            result = numpy.dot(self.rates, a.T)
        else:
            r = numpy.tile(self.rates, (len(tax_base), 1))
            b = numpy.round(a, round_base_decimals)
            result = numpy.round(r * b, round_base_decimals).sum(axis=1)
        for index, base in exact_bases.items():
            result[index] = _tax_on_large_integer_base(
                base, thresholds1[index], self.rates, round_base_decimals
            )
        return result

    def combine_bracket(
        self,
        rate: float,
        threshold_low: int = 0,
        threshold_high: int | bool = False,
    ) -> None:
        # Insert threshold_low and threshold_high without modifying rates
        if threshold_low not in self.thresholds:
            index = bisect.bisect_right(self.thresholds, threshold_low) - 1
            self.add_bracket(threshold_low, self.rates[index])

        if threshold_high and threshold_high not in self.thresholds:
            index = bisect.bisect_right(self.thresholds, threshold_high) - 1
            self.add_bracket(threshold_high, self.rates[index])

        # Use add_bracket to add rates where they belongs
        i = self.thresholds.index(threshold_low)

        if threshold_high:
            j = self.thresholds.index(threshold_high) - 1

        else:
            j = len(self.thresholds) - 1

        while i <= j:
            self.add_bracket(self.thresholds[i], rate)
            i += 1

    def marginal_rates(
        self,
        tax_base: NumericalArray,
        factor: float = 1.0,
        round_base_decimals: int | None = None,
    ) -> numpy.float64:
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

        return numpy.array(self.rates)[bracket_indices]

    def rate_from_bracket_indice(
        self,
        bracket_indice: numpy.int_,
    ) -> numpy.float64:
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
            raise IndexError(
                f"bracket_indice parameter ({bracket_indice}) "
                f"contains one or more bracket indice which is unavailable "
                f"inside current {self.__class__.__name__} :\n"
                f"{self}"
            )

        return numpy.array(self.rates)[bracket_indice]

    def rate_from_tax_base(
        self,
        tax_base: NumericalArray,
    ) -> numpy.float64:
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

    def inverse(self) -> MarginalRateTaxScale:
        """Returns a new instance of MarginalRateTaxScale.

        Invert a taxscale:

            Assume tax_scale composed of bracket whose thresholds are expressed
            in terms of gross revenue.

            The inverse is another MarginalRateTaxScale whose thresholds are
            expressed in terms of net revenue.

            If net = gross_revenue - tax_scale.calc(gross_revenue)
            Then gross = tax_scale.inverse().calc(net)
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

        for threshold, rate in zip(self.thresholds, self.rates):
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

    def scale_tax_scales(self, factor: float) -> MarginalRateTaxScale:
        """Scale all the MarginalRateTaxScales in the node."""
        scaled_tax_scale = self.copy()
        return scaled_tax_scale.multiply_thresholds(factor)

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
        the top rate is that average rate.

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

        if not self.thresholds:
            average_tax_scale.add_bracket(0, 0)
            return average_tax_scale

        # A first threshold of 0 stays the integer 0, as it has always been.
        first_threshold = self.thresholds[0] if self.thresholds[0] != 0 else 0

        if len(self.thresholds) == 1:
            # As for longer scales, rates past the paired ones are ignored.
            rate = self.rates[0]
            if first_threshold != 0 and rate != 0:
                # The tax is rate * (base - threshold) from the threshold up,
                # so the average rate is rate * (1 - threshold / base). A
                # linear average rate scale cannot follow it.
                raise ValueError(
                    f"{self.__class__.__name__}.to_average cannot convert one "
                    f"bracket with threshold {first_threshold} and rate "
                    f"{rate}: no linear average rate scale levies its tax. "
                    "Only one bracket with threshold 0 or rate 0 converts."
                )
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
        previous_rate = self.rates[0]

        for threshold, rate in itertools.islice(
            zip(self.thresholds, self.rates),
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
                raise ValueError(
                    f"{self.__class__.__name__}.to_average cannot convert a "
                    f"threshold of 0 at which the tax is {i}: an average rate "
                    "scale taxes a base of 0 at 0."
                )
            previous_threshold = threshold
            previous_rate = rate

        # ``to_marginal`` reads the top rate from the infinite threshold.
        # ``LinearAverageRateTaxScale.calc`` does not use it.
        average_tax_scale.add_bracket(float("Inf"), previous_rate)

        return average_tax_scale
