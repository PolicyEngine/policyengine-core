"""Report of the structural reforms a country package applied when building a system.

The report is what a country package returns about the structural reforms it
applied when it built a tax-benefit system (see
:meth:`policyengine_core.taxbenefitsystems.TaxBenefitSystem.structural_reform_report`).

A country package may turn parameter values into structural reforms when it
builds a system: new or replaced variables chosen by reading parameters
before any formula runs. No recorded parameter read shows such a choice, so
a seeded reform run (see :mod:`policyengine_core.simulations.reform_matching`)
reuses no value when the reform changes which structural reforms apply, or
changes a parameter path that decides it.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, FrozenSet

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclasses.dataclass(frozen=True)
class StructuralReformReport:
    """The structural reforms a tax-benefit system applied when it was built.

    - ``applied``: the names of the structural reforms the system applied.
      Two systems with the same names applied the same structural reforms,
      so their variables are compared as any others are.
    - ``detection_paths``: the parameter paths read to decide which
      structural reforms apply. A reform that changes one of them, a path
      under one of them or a path above one of them runs without seeds.
    - ``paths_without_seeds``: other parameter paths whose change makes a
      reform run without seeds, because the country package reads them in a
      way the dependency recorder does not see (for example, values kept on
      the simulation object outside core's storage).

    Each field takes any iterable of strings and keeps a frozenset.
    """

    applied: frozenset[str] = frozenset()
    detection_paths: frozenset[str] = frozenset()
    paths_without_seeds: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        """Store each field as a frozenset; a single string raises ``TypeError``."""
        for field in dataclasses.fields(self):
            value: Iterable[str] = getattr(self, field.name)
            if isinstance(value, str):
                msg = (
                    f"StructuralReformReport.{field.name} takes an iterable of "
                    f"strings, not the string {value!r}."
                )
                raise TypeError(msg)
            object.__setattr__(self, field.name, frozenset(value))
