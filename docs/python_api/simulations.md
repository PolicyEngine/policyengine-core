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

### Read-only simulations

`Simulation.make_read_only()` makes a simulation refuse every change to its
inputs, stored values and tax-benefit system, while it still calculates and
keeps values it does not hold yet.

- `set_input` and `delete_arrays` (on the simulation or a holder),
  `drop_computed_arrays`, `invalidate_cache_entry`, `apply_reform`,
  `subsample`, `build_from_dataset`, `build_from_populations`,
  `SimulationBuilder` building into it, the `set_input_dispatch_by_period` and
  `set_input_divide_by_period` helpers, and assigning or deleting
  `tax_benefit_system` raise `ReadOnlySimulationError`.
- Every array it stores, reads back from disk storage or reads from the macro
  cache is non-writable, so a formula that writes in place into an array it
  read raises numpy's `ValueError`.
- A parameter change after `make_read_only()` is not refused, since other
  simulations may share the parameter tree; the read-only simulation's next
  calculation raises `ReadOnlySimulationError` instead.
- `get_branch` with a new name returns a branch that is not kept in `branches`
  and is not read-only itself.
- `temporary_branch` gives a new branch for each `with` block and never keeps
  it in `branches`. As on any simulation, it refuses the simulation's own branch
  name and the name of a branch it holds (one registered before
  `make_read_only`).

The method's docstring lists what is not detected.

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
