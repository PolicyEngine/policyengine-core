"""The names a country package imports from core to define its model.

A country package builds its tax-benefit system, entities, parameters,
reforms and its own simulation classes from these names. Its variable files
star-import ``policyengine_core.model_api`` instead, and applications import
the top-level package. Every name here is defined elsewhere in core and
only re-exported, so it is the same object as at its other import paths.
See docs/usage/public_modules.md.
"""

from policyengine_core._public_names.deprecation import CoreDeprecationWarning
from policyengine_core._public_names.internal import CoreInternalUseWarning
from policyengine_core.build_metadata import get_runtime_metadata
from policyengine_core.data import Dataset
from policyengine_core.entities import build_entity
from policyengine_core.enums import Enum, EnumArray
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
from policyengine_core.holders import Holder
from policyengine_core.parameters import (
    Parameter,
    ParameterAtInstant,
    ParameterChange,
    ParameterNode,
    ParameterScale,
    ParameterScaleBracket,
    RemovedParameterError,
    ValueSource,
    get_parameter,
    load_parameter_file,
    resolve_parameter_path,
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
from policyengine_core.populations import GroupPopulation, Population
from policyengine_core.projectors import Projector
from policyengine_core.reforms import (
    Reform,
    ReformDictionaryError,
    parameter_changes_from_dict,
    read_period_key,
    separate_overlapping_changes,
)
from policyengine_core.simulations import (
    FormulaParameters,
    Microsimulation,
    Simulation,
    SimulationBuilder,
)
from policyengine_core.taxbenefitsystems import (
    ParameterStep,
    TaxBenefitSystem,
    TaxYear,
)
from policyengine_core.tools.google_cloud import download_gcs_file
from policyengine_core.tools.hugging_face import download_huggingface_dataset
from policyengine_core.types import ArrayLike
from policyengine_core.variables import QuantityType, Variable
from policyengine_core.warnings import (
    LibYAMLWarning,
    ParameterKeyWarning,
    TempfileWarning,
)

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
    "EnumArray",
    "FormulaParameters",
    "GroupPopulation",
    "Holder",
    "Instant",
    "LibYAMLWarning",
    "Microsimulation",
    "NaNCreationError",
    "NonDeterministicFormulaError",
    "Parameter",
    "ParameterAtInstant",
    "ParameterChange",
    "ParameterKeyWarning",
    "ParameterNode",
    "ParameterNotFoundError",
    "ParameterParsingError",
    "ParameterScale",
    "ParameterScaleBracket",
    "ParameterStep",
    "Period",
    "PeriodMismatchError",
    "Population",
    "Projector",
    "QuantityType",
    "ReadOnlySimulationError",
    "Reform",
    "ReformDictionaryError",
    "RemovedParameterError",
    "Simulation",
    "SimulationBuilder",
    "SituationParsingError",
    "SpiralError",
    "TaxBenefitSystem",
    "TaxYear",
    "TempfileWarning",
    "UndeclaredCurrentLawReadError",
    "ValueSource",
    "Variable",
    "VariableNameConflictError",
    "VariableNotFoundError",
    "build_entity",
    "download_gcs_file",
    "download_huggingface_dataset",
    "get_parameter",
    "get_runtime_metadata",
    "instant",
    "load_parameter_file",
    "parameter_changes_from_dict",
    "period",
    "read_period_key",
    "resolve_parameter_path",
    "separate_overlapping_changes",
]
