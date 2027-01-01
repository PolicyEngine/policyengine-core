"""A country's tax year. Declared only, so the tests that describe it can fail."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from policyengine_core.parameters import Parameter, ParameterAtInstant
    from policyengine_core.periods import Period
    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )


@dataclass(frozen=True)
class TaxYear:
    """A tax year, which does nothing yet."""

    starts: tuple[int, int]
    read_on: tuple[int, int]
    named_after: str = "start"
    folders: tuple[str, ...] | None = None
    years: tuple[int, int] | None = None

    def period(self, year: int) -> Period:
        """Not written yet."""
        raise NotImplementedError

    def value_for(self, parameter: Parameter, year: int) -> object:
        """Not written yet."""
        raise NotImplementedError


def _converted_values(
    tax_year: TaxYear, parameter: Parameter, values: list[ParameterAtInstant]
) -> list[ParameterAtInstant] | None:
    del tax_year, parameter, values
    return None


def convert_parameters(
    system: TaxBenefitSystem, changed_paths: list[str] | None
) -> None:
    """Not written yet."""
    del system, changed_paths
