# Errors

`policyengine_core.errors` contains error definitions specific to simulations.

## CurrentLawValuesMismatchError

Raised by `Simulation.supply_current_law_values`, and so by
`Simulation(..., current_law_values=...)`, when supplied current-law values do
not fit the simulation. `entity` names the entity whose ID array differs from
the saved one, or that is in one and not the other. `variable` names the
variable whose array length differs from its entity's ID array, whose saved
Enum value names a member, or holds a position, the variable's Enum class in
the current-law system does not have, or that is an Enum in one and not the
other.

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

## SeedsMismatchError

Raised by `Simulation.attach_seeds` when seeds do not fit the simulation.
`entity` names the entity whose ID array differs from the saved one, or that
is in one and not the other, or the group entity whose members or roles
differ. `variable` names the variable whose saved array length differs from
its entity here, whose saved Enum value names a member, or holds a position,
the variable's Enum class here does not have, or that is an Enum in one and
not the other. Neither is set when the digest of the current-law parameter
tree differs.

```{eval-rst}
.. autoclass:: policyengine_core.errors.seeds_mismatch_error.SeedsMismatchError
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