"""Whose current-law parameters a recorded simulation's formulas read."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from policyengine_core.simulations import Simulation


class RecordedCurrentLaw:
    """The current law of the outermost simulation recorded, as recording begins.

    ``parameters.current_law(period)`` gives the parameters of the system a
    simulation compares with, or the simulation's own if it compares with
    nothing. A dependency record stands for the system the outermost simulation
    ran under, which has to be current law of the reform run it is matched
    against. :meth:`is_read_by` tells the simulations whose reads gave that
    system's values, and give current law's in the reform run too.

    It refers to the simulation and its system weakly.
    """

    def __init__(self, simulation: Simulation) -> None:
        outermost = simulation
        parent = getattr(outermost, "parent_branch", None)
        while parent is not None:
            outermost = parent
            parent = getattr(outermost, "parent_branch", None)
        self._system = weakref.ref(outermost.tax_benefit_system)
        # Its record of where its current-law values come from, which its
        # branches share until ``baseline`` is assigned on one.
        source = outermost.__dict__.get("_current_law")
        self._source = None if source is None else weakref.ref(source)
        self._is_its_own_system: bool | None = None

    def is_read_by(self, simulation: Simulation) -> bool:
        """Return whether ``simulation`` reads the outermost one's own system.

        ``False`` when ``simulation`` has a tax-benefit system or ``baseline``
        of its own, since whether it compares with current law then decides
        what it reads; and when the outermost simulation compares with a
        system whose parameters differ from its own, as a run with a reform
        does.
        """
        source = None if self._source is None else self._source()
        if source is None or simulation.__dict__.get("_current_law") is not source:
            return False
        system = simulation.tax_benefit_system
        if system is not self._system():
            return False
        if not source.compares:
            return True
        is_its_own_system = self._is_its_own_system
        if is_its_own_system is None:
            # Compared once: a country package's tree has thousands of paths.
            is_its_own_system = source.has_parameters_of(system)
            self._is_its_own_system = is_its_own_system
        return is_its_own_system
