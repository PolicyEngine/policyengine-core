"""Shared engine that country packages use to define and compute tax-benefit models.

The package's top level exports the names an application imports, which
``__all__`` lists: the simulation and system classes, ``Dataset``, ``Reform``,
``Variable``, ``Enum``, ``Population``, ``ArrayLike``, the period and parameter
names, the reading of a reform dictionary, the error classes,
``get_runtime_metadata``, the two download functions, the step-timing tools
and two warning categories: ``CoreDeprecationWarning``, of core's deprecated
names, and ``CoreInternalUseWarning``, of the methods for core's own use.
"""

from policyengine_core._public_names.deprecation import CoreDeprecationWarning
from policyengine_core._public_names.internal import CoreInternalUseWarning
from policyengine_core._step_timings import (
    StepTiming,
    StepTimings,
    record_step_timings,
)
from policyengine_core.build_metadata import get_runtime_metadata
from policyengine_core.simulations import (
    Microsimulation,
    Simulation,
    SimulationBuilder,
)
from policyengine_core.taxbenefitsystems import TaxBenefitSystem

# Parameter imports commons, whose formulas import parameters back. Importing
# simulations first loads commons before parameters, as the package did before
# it declared __all__; the split stops import sorting from moving the imports
# below it above the ones before it.
# isort: split
from policyengine_core.data import Dataset
from policyengine_core.enums import Enum
from policyengine_core.errors import (
    CurrentLawValuesMismatchError,
    CycleError,
    EmptyArgumentError,
    NaNCreationError,
    NonDeterministicFormulaError,
    ParameterNotFoundError,
    ParameterParsingError,
    PeriodMismatchError,
    ReadOnlySimulationError,
    SituationParsingError,
    SpiralError,
    UndeclaredCurrentLawReadError,
    VariableNameConflictError,
    VariableNotFoundError,
)
from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    ParameterScale,
    ParameterScaleBracket,
    get_parameter,
    load_parameter_file,
)
from policyengine_core.periods import (
    DAY,
    ETERNITY,
    MONTH,
    YEAR,
    Instant,
    Period,
    instant,
    period,
)
from policyengine_core.populations import Population
from policyengine_core.reforms import (
    Reform,
    ReformDictionaryError,
    parameter_changes_from_dict,
    read_period_key,
    separate_overlapping_changes,
)
from policyengine_core.tools.google_cloud import download_gcs_file
from policyengine_core.tools.hugging_face import download_huggingface_dataset
from policyengine_core.types import ArrayLike
from policyengine_core.variables import Variable

# The names an application imports from core. Country packages import
# policyengine_core.country_api, and formula files star-import
# policyengine_core.model_api. Core's subpackages stay importable, but only
# these three modules are public: see docs/usage/public_modules.md.
__all__ = [
    "DAY",
    "ETERNITY",
    "MONTH",
    "YEAR",
    "ArrayLike",
    "CoreDeprecationWarning",
    "CoreInternalUseWarning",
    "CurrentLawValuesMismatchError",
    "CycleError",
    "Dataset",
    "EmptyArgumentError",
    "Enum",
    "Instant",
    "Microsimulation",
    "NaNCreationError",
    "NonDeterministicFormulaError",
    "Parameter",
    "ParameterNode",
    "ParameterNotFoundError",
    "ParameterParsingError",
    "ParameterScale",
    "ParameterScaleBracket",
    "Period",
    "PeriodMismatchError",
    "Population",
    "ReadOnlySimulationError",
    "Reform",
    "ReformDictionaryError",
    "Simulation",
    "SimulationBuilder",
    "SituationParsingError",
    "SpiralError",
    "StepTiming",
    "StepTimings",
    "TaxBenefitSystem",
    "UndeclaredCurrentLawReadError",
    "Variable",
    "VariableNameConflictError",
    "VariableNotFoundError",
    "download_gcs_file",
    "download_huggingface_dataset",
    "get_parameter",
    "get_runtime_metadata",
    "instant",
    "load_parameter_file",
    "parameter_changes_from_dict",
    "period",
    "read_period_key",
    "record_step_timings",
    "separate_overlapping_changes",
]
