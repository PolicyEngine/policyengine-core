"""Simulations: the classes that calculate a country model's variables.

The package exports ``Simulation``, ``Microsimulation`` (a simulation with
weighted entities), ``SimulationBuilder``, the deprecated ``IndividualSim``,
the records of what a calculation read (``DependencyRecord`` and its parts),
the supplied current-law values (``CurrentLawValues``), and helper functions.
"""

from policyengine_core.errors import CycleError, NaNCreationError, SpiralError

from .current_law_values import (
    CurrentLawValues,
    PeriodKey,
    export_current_law_values,
)
from .formula_parameters import FormulaParameters as FormulaParameters
from .helpers import (
    calculate_output_add,
    calculate_output_divide,
    check_type,
    transform_to_strict_syntax,
)
from .microsimulation import Microsimulation
from .simulation import Simulation
from .simulation_builder import SimulationBuilder

# individual_sim imports reforms, which imports parameters, and parameters'
# Parameter imports commons, whose formulas import parameters back. Importing
# simulation first loads commons before parameters, so the individual_sim
# import must stay after it; the split stops import sorting from moving the
# imports below it above the ones before it.
# isort: split
from policyengine_core.tracers.dependency_recorder import order_only_check

from .dependency_record import (
    CurrentLawCallRecord,
    DependencyKey,
    DependencyRecord,
    KeyRecord,
    KnownPeriodsRead,
    StoreMark,
    SystemChange,
)
from .individual_sim import IndividualSim
