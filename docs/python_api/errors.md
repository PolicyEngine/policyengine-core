# Errors

`policyengine_core.errors` contains error definitions specific to simulations.

## CurrentLawValuesMismatchError

Raised by `Simulation.supply_current_law_values`, and so by
`Simulation(..., current_law_values=...)`, when supplied current-law values do
not fit the simulation: an entity's ID array differs from the saved one
(`entity` names it), or a saved Enum value names a member the variable's Enum
class lacks (`variable` names it).

```{eval-rst}
.. autoclass:: policyengine_core.errors.current_law_values_mismatch_error.CurrentLawValuesMismatchError
    :members:
    :undoc-members:
    :show-inheritance:
```

## NANCreationError
    
```{eval-rst}
.. autoclass:: policyengine_core.errors.nan_creation_error.NaNCreationError
    :members:
    :undoc-members:
    :show-inheritance:
```

## ParameterNotFoundError
    
```{eval-rst}
.. autoclass:: policyengine_core.errors.parameter_not_found_error.ParameterNotFoundError
    :members:
    :undoc-members:
    :show-inheritance:
```

## ParameterParsingError
    
```{eval-rst}
.. autoclass:: policyengine_core.errors.parameter_parsing_error.ParameterParsingError
    :members:
    :undoc-members:
    :show-inheritance:
```

## PeriodMismatchError
    
```{eval-rst}
.. autoclass:: policyengine_core.errors.period_mismatch_error.PeriodMismatchError
    :members:
    :undoc-members:
    :show-inheritance:
```

## ReadOnlySimulationError

Raised when an operation would change a simulation made read-only with
`Simulation.make_read_only()`, and by its next calculation once its parameters
have changed.

```{eval-rst}
.. autoclass:: policyengine_core.errors.read_only_simulation_error.ReadOnlySimulationError
    :members:
    :undoc-members:
    :show-inheritance:
```

## SituationParsingError
    
```{eval-rst}
.. autoclass:: policyengine_core.errors.situation_parsing_error.SituationParsingError
    :members:
    :undoc-members:
    :show-inheritance:
```

## SpiralError
    
```{eval-rst}
.. autoclass:: policyengine_core.errors.spiral_error.SpiralError
    :members:
    :undoc-members:
    :show-inheritance:
```

## UndeclaredCurrentLawReadError

Raised by `Population.current_law` for a variable that does not declare
`current_law_read = True` in the current-law tax-benefit system.

```{eval-rst}
.. autoclass:: policyengine_core.errors.undeclared_current_law_read_error.UndeclaredCurrentLawReadError
    :members:
    :undoc-members:
    :show-inheritance:
```

## VariableNameConflictError
    
```{eval-rst}
.. autoclass:: policyengine_core.errors.variable_name_conflict_error.VariableNameConflictError
    :members:
    :undoc-members:
    :show-inheritance:
```

## VariableNotFoundError
    
```{eval-rst}
.. autoclass:: policyengine_core.errors.variable_not_found_error.VariableNotFoundError
    :members:
    :undoc-members:
    :show-inheritance:
```