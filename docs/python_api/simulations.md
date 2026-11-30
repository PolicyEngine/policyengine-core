# Simulations

The `policyengine_core.simulations` module contains the definition of `Simulation`, the singular most important class in the repo. `Simulations` combine the logic of a country package with data, and can use the country logic and parameters to calculate the values of unknown variables. The class `SimulationBuilder` can create `Simulation`s from a variety of inputs: JSON descriptions, or dataset arrays.

## Simulation

```{eval-rst}
.. autoclass:: policyengine_core.simulations.simulation.Simulation
    :members:
    :undoc-members:
    :inherited-members:
    :show-inheritance:
```

### Exporting flat-file inputs

`Simulation.to_input_dataframe(period=...)` exports stored inputs for the
requested period, all-time inputs, and the inputs the simulation carries or
uprates for that period. It also exports person IDs, group membership and
roles. A group appears in the file if it has at least one member. A formula
that reads another period needs inputs from that period too. Omit `period`
to include inputs from every stored period.

### Mapping text and enums

A group receives the text or enum value its members share. Members with
different values raise a `ValueError`. An empty group receives an empty string
or the first enum member. Enum mapping returns an `EnumArray` by default. Use
`calculate(..., map_to=..., decode_enums=True)` to compare enum labels, such
as `"IA"`. If you need arithmetic on enum codes, convert the source values to
a numeric array before mapping.

## Microsimulation

```{eval-rst}
.. autoclass:: policyengine_core.simulations.microsimulation.Microsimulation
    :members:
    :undoc-members:
    :inherited-members:
    :show-inheritance:
```

## SimulationBuilder

Country models can override `TaxBenefitSystem.preprocess_situation(situation,
default_period)` to fill missing groups before an entity-form situation is
built. `SimulationBuilder.build_from_entities` passes it a deep copy of the
situation, with any `axes` still present, and it must return a dict for the
builder's normal validation. `default_period` is the builder's default period
as set, so it may be `None`, a string, an integer or a `Period`.
`Simulation(situation=...)` and the YAML runner reach it through
`build_from_dict`, which expands singular entity aliases first; a direct
`build_from_entities` call passes the caller's keys as given. The hook runs
before the builder validates entities, so it may receive a situation with no
persons. A `Reform` runs its country system's hook with the reform as the
system, so the hook sees reformed parameters and variables. Only the country
system's hook runs: a `Reform` subclass that overrides it is skipped when
another reform wraps it, and a hook set on the country system instance itself
stays bound to that instance and reads the baseline's values. Dataset and
variable-only construction do not call the hook. The default hook returns its
input unchanged.

```{eval-rst}
.. autoclass:: policyengine_core.simulations.simulation_builder.SimulationBuilder
    :members:
    :undoc-members:
    :inherited-members:
    :show-inheritance:
```
