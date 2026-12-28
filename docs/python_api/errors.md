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

## SpiralLimitWarning

Suppose you supply a deposit of 50,000 in 2024 and its formula adds 1 to
the previous year's deposit. If you ask for 2035 first, the default limit
of 10 stops the calculation at 2025. Core uses the default value of 0 for
2025 and returns 10 for 2035. It warns that the calculation stopped before
reaching the 2024 input.

Set the limit before calculating so the formula can reach the input.
With this deposit formula and input, the result is 50,011.

```python
simulation.max_spiral_loops = 20
simulation.calculate("Deposit", 2035)
```

Core warns at most once per variable in each simulation and branch. It
stays silent if the branch has no input for that variable starting before
the period where the calculation stopped.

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