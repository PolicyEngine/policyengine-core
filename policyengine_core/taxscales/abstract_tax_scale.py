from __future__ import annotations

import typing

from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning,
    deprecated,
)
from policyengine_core.taxscales.tax_scale_like import TaxScaleLike

if typing.TYPE_CHECKING:
    import numpy

    NumericalArray = typing.Union[numpy.int_, numpy.float64]


@deprecated(
    "policyengine_core.taxscales.AbstractTaxScale is deprecated and will be "
    "removed in a later release: use policyengine_core.taxscales.TaxScaleLike "
    "instead.",
    category=CoreDeprecationWarning,
)
class AbstractTaxScale(TaxScaleLike):
    """Base class for various types of tax scales: amount-based tax scales,
    rate-based tax scales...
    """

    def __init__(
        self,
        name: str | None = None,
        option: typing.Any = None,
        unit: numpy.int_ = None,
    ) -> None:
        super().__init__(name, option, unit)

    def __repr__(self) -> typing.NoReturn:
        raise NotImplementedError(
            f"Method '__repr__' is not implemented for {self.__class__.__name__}",
        )

    def calc(
        self,
        tax_base: NumericalArray,
        right: bool,
    ) -> typing.NoReturn:
        raise NotImplementedError(
            f"Method 'calc' is not implemented for {self.__class__.__name__}",
        )

    def to_dict(self) -> typing.NoReturn:
        raise NotImplementedError(
            f"Method 'to_dict' is not implemented for {self.__class__.__name__}",
        )
