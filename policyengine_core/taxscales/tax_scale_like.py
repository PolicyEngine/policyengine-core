"""Base class of all tax scales."""

from __future__ import annotations

import abc
import copy
import typing

from policyengine_core import commons

if typing.TYPE_CHECKING:
    import numpy as np

    from policyengine_core.parameters import BracketAtInstant

    NumericalArray = np.int_ | np.float64


class TaxScaleLike(abc.ABC):  # noqa: PLW1641  # __eq__ only refuses comparison, so unhashable on purpose
    """Base class for tax scales: amount-based scales, rate-based scales, etc."""

    name: str | None
    option: typing.Any
    unit: typing.Any
    thresholds: list

    brackets: tuple[BracketAtInstant, ...] = ()
    """The brackets a parameter scale declares, in the order of its file, with the
    values they have at the instant it was read at. Unlike ``thresholds``, it
    keeps a bracket's place when a threshold passes another's, and holds each of
    several retired brackets. Empty for a tax scale built in code, or pickled by a
    version of core without it. It is what the parameters gave: changing the tax
    scale does not change it."""

    @abc.abstractmethod
    def __init__(
        self,
        name: str | None = None,
        option: object = None,
        unit: object = None,
    ) -> None:
        """Store the name (``"Untitled TaxScale"`` if none), option and unit.

        The scale starts with no thresholds.
        """
        self.name = name or "Untitled TaxScale"
        self.option = option
        self.unit = unit
        self.thresholds = []

    def __eq__(self, _other: object) -> typing.NoReturn:
        """Raise ``NotImplementedError``: tax scales do not support ``==``."""
        msg = f"Method '__eq__' is not implemented for {self.__class__.__name__}"
        raise NotImplementedError(
            msg,
        )

    def __ne__(self, _other: object) -> typing.NoReturn:
        """Raise ``NotImplementedError``: tax scales do not support ``!=``."""
        msg = f"Method '__ne__' is not implemented for {self.__class__.__name__}"
        raise NotImplementedError(
            msg,
        )

    @abc.abstractmethod
    def __repr__(self) -> str:
        """Return the scale's thresholds and their values as text."""

    @abc.abstractmethod
    def calc(
        self,
        tax_base: NumericalArray,
        right: bool,
    ) -> np.float64:
        """Return the scale's result for each base in ``tax_base``."""

    @abc.abstractmethod
    def to_dict(self) -> dict:
        """Return a dictionary from each threshold, as a string, to its value."""

    def copy(self) -> typing.Self:
        """Return a copy of the scale, with deep copies of its attributes."""
        new = commons.empty_clone(self)
        new.__dict__ = copy.deepcopy(self.__dict__)
        return new
