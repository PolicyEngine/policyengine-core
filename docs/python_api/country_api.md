# Country-package module

`policyengine_core.country_api` holds the names a country package imports from
core to define its model, outside its formula files: its tax-benefit system,
entities, parameters, reforms, datasets and its own simulation classes.
Formula files star-import `policyengine_core.model_api` instead, and
applications import the top-level package: see
[Public modules](../usage/public_modules.md).

```python
from policyengine_core.country_api import (
    Microsimulation,
    Simulation,
    TaxBenefitSystem,
    build_entity,
)
```

Every name is defined elsewhere in core and only re-exported, so it is the same
object as at its other import paths.

| Group | Names |
|---|---|
| Systems and simulations | `TaxBenefitSystem`, `Simulation`, `Microsimulation`, `SimulationBuilder`, `Dataset` |
| Declarations | `Variable`, `Reform`, `QuantityType`, `Enum`, `EnumArray`, `build_entity` |
| Formula arguments | `Population`, `GroupPopulation`, `Holder`, `Projector`, `ArrayLike`, `FormulaParameters` |
| Periods | `Period`, `Instant`, `period`, `instant`, `DAY`, `MONTH`, `YEAR`, `ETERNITY` |
| Parameters | `Parameter`, `ParameterNode`, `ParameterScale`, `ParameterScaleBracket`, `ParameterAtInstant`, `ParameterChange`, `ParameterStep`, `TaxYear`, `ValueSource`, `get_parameter`, `load_parameter_file`, `resolve_parameter_path` |
| Reform dictionaries | `parameter_changes_from_dict`, `read_period_key`, `separate_overlapping_changes`, `ReformDictionaryError` |
| Run information and downloads | `get_runtime_metadata`, `download_huggingface_dataset`, `download_gcs_file` |
| Errors | `CurrentLawValuesMismatchError`, `CycleError`, `EmptyArgumentError`, `NaNCreationError`, `NonDeterministicFormulaError`, `ParameterNotFoundError`, `ParameterParsingError`, `PeriodMismatchError`, `ReadOnlySimulationError`, `RemovedParameterError`, `SituationParsingError`, `SpiralError`, `UndeclaredCurrentLawReadError`, `VariableNameConflictError`, `VariableNotFoundError` |
| Warnings | `CoreDeprecationWarning`, `CoreInternalUseWarning`, `LibYAMLWarning`, `ParameterKeyWarning`, `TempfileWarning` |

```{eval-rst}
.. automodule:: policyengine_core.country_api
```
