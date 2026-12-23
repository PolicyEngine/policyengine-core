"""Shared engine that country packages use to define and compute tax-benefit models.

The package's top level exports ``Simulation``, ``Microsimulation``,
``TaxBenefitSystem``, ``get_runtime_metadata``, the step-timing tools
``StepTiming``, ``StepTimings`` and ``record_step_timings``, and
``CoreDeprecationWarning``, the warning category of core's deprecated names.
"""

from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning as CoreDeprecationWarning,
)
from policyengine_core._step_timings import (
    StepTiming,
    StepTimings,
    record_step_timings,
)
from policyengine_core.build_metadata import get_runtime_metadata
from policyengine_core.simulations import Microsimulation, Simulation
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
