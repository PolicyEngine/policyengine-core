"""Type aliases for formulas and the arguments a formula receives.

A ``Formula`` takes a population (``People``), a period and a callable that
returns the parameters at an instant (``Params``), and returns a numpy array.
"""

from collections.abc import Callable
from typing import Union

import numpy

from policyengine_core.parameters.parameter_node_at_instant import (
    ParameterNodeAtInstant,
)
from policyengine_core.periods import Instant, Period
from policyengine_core.populations import GroupPopulation, Population

#: A collection of :obj:`.Entity` or :obj:`.GroupEntity`.
People = Union[Population, GroupPopulation]

#: A callable to get the parameters for the given instant.
Params = Callable[[Instant], ParameterNodeAtInstant]

#: A callable defining a calculation, or a rule, on a system.
Formula = Callable[[People, Period, Params], numpy.ndarray]
