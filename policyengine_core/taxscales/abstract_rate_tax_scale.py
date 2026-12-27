from __future__ import annotations

import typing

from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning,
    deprecated,
)
from policyengine_core.taxscales.rate_tax_scale_like import RateTaxScaleLike

if typing.TYPE_CHECKING:
    import numpy

    NumericalArray = typing.Union[numpy.int_, numpy.float64]


@deprecated(
    "policyengine_core.taxscales.AbstractRateTaxScale is deprecated and will be "
    "removed in a later release: use policyengine_core.taxscales.RateTaxScaleLike "
    "instead.",
    category=CoreDeprecationWarning,
)
class AbstractRateTaxScale(RateTaxScaleLike):
    """Base class for various types of rate-based tax scales: marginal rate,
    linear average rate...
    """

    def __init__(
        self,
        name: str | None = None,
        option: typing.Any = None,
        unit: typing.Any = None,
    ) -> None:
        super().__init__(name, option, unit)

    def calc(
        self,
        tax_base: NumericalArray,
        right: bool,
    ) -> typing.NoReturn:
        raise NotImplementedError(
            f"Method 'calc' is not implemented for {self.__class__.__name__}",
        )
