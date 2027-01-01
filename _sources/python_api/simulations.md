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

### Applying a reform to a built simulation

`Simulation.apply_reform(reform)` changes the simulation's tax-benefit system in
place. If the system's class declares `recalculates_after_reforms`, the
parameters get the same values as when the reform is given to
`Simulation(reform=...)`. Otherwise, amounts that grow or are calculated from a
changed parameter stay as they were ("Reforms applied to a system that is
already built" in the parameters guide, which also lists the edits that a reform
has to make when the simulation is built).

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

### Current-law reads

A simulation built with a reform compares with current law. Formulas read
current law through declared calls, each reported to the simulation's tracer
(`record_current_law_call`, kept as `TraceNode.current_law_calls` by the full
tracer):

- `population.current_law(variable, period)` returns the variable's value under
  current law, for a variable that declares `current_law_read = True` in the
  current-law tax-benefit system; any other variable raises
  `UndeclaredCurrentLawReadError`. Without a reform it returns the
  simulation's own value.
- `parameters.current_law(period)`, on a formula's `parameters` argument (a
  `FormulaParameters`, below), returns current law's parameters on the first day of
  the period: the parameters of `simulation.current_law_system`. It isn't
  reported as a current-law call. The tracer records each path read
  (`record_current_law_parameter_access`, kept as
  `TraceNode.current_law_parameters` by the full tracer, and not shown in a
  `FlatTrace`).
- `simulation.compares_with_current_law` says whether the simulation compares
  with current law.
- `simulation.current_law_system` is the current-law tax-benefit system. In a
  run whose reform sets values on parameters marked `index_parameter: true`, it
  has those values ("Current law in a run that changes an index" in the
  parameters guide).
- `simulation.current_law_simulation()` is the simulation that calculates
  current-law values: the simulation itself without a reform.

Which of these a formula may use, and for what, is the rule
`core.formulas.current-law`, explained in
`docs/engineering/skills/formula-rules.md` ("current-law").

Construction no longer branches a copy under current law. The copy is built the
first time something needs it, by the overridable
`_build_current_law_simulation()`: a branch named `baseline`, under
`current_law_system`, holding the inputs the simulation holds
then and none of its calculated values. `compares_with_current_law`,
`current_law_system` and `parameters.current_law` never build it. The first declared call that reaches it
makes it read-only (see above). A read-only simulation registers the copy it
builds in `branches`, unlike its other branches. Branches read their parent's
copy; `clone()` and `subsample()` keep a copy only if one was built.

`simulation.baseline` is deprecated. It returns the copy (built if needed, and
left writable) or `None`, and each read is reported to the tracer. Assigning a
simulation to it makes that simulation the copy, kept as it is given;
assigning `None` stops the comparison. Assigning it on a read-only simulation
raises `ReadOnlySimulationError`.

### Stored current-law values

A simulation without a reform can save the current-law values a reform
simulation over the same population would otherwise calculate again
(`policyengine_core.simulations.current_law_values`):

- `export_current_law_values(simulation, period, source_run_id=None)`
  calculates every variable that declares `current_law_read = True`: a yearly
  variable for the calculation year `period` (by default the simulation's
  `default_calculation_period`), a monthly variable for each of
  its twelve months, an eternal variable once. It returns a `CurrentLawValues`
  holding those arrays, keyed by variable and `PeriodKey` (unit, first day,
  size), each entity's ID array, and `source_run_id`. Numbers, booleans,
  dates, strings and Enum values are kept; an Enum value as positions with its
  member names. It refuses a simulation that compares with current law.
- `values.save(path)` writes one HDF5 file. Its root attribute `manifest` is a
  JSON manifest naming the format (`FORMAT_NAME`) and its version
  (`FORMAT_VERSION`), the core version that wrote it, `source_run_id`, and
  each dataset with its variable, period and dtype. `CurrentLawValues.load(path)`
  reads it back, refusing another format or a newer version, and ignoring
  groups the manifest does not list.

A simulation takes them with `Simulation(..., current_law_values=values)`, or
with `simulation.supply_current_law_values(values)` once its population is in
place (for a caller that builds the population after construction, or a
simulation that does not run core's constructor). Core checks only that each
entity's ID array equals the saved one, element by element. To build arrays it
can read, it also maps each Enum value to the variable's Enum class in the
current-law system by member name and checks each array's length against its
variable's entity. Any of these failing raises `CurrentLawValuesMismatchError`,
naming the entity or the variable. Every other check on where the values came
from belongs to the caller. In a run that changes a parameter marked
`index_parameter: true`, current law has the run's values of it, so supply only
values that were calculated with the same ones.

While the simulation compares with current law, `population.current_law(...)`
without options returns a supplied value, not writable, without building the
current-law copy, and `simulation.supplied_current_law_value(variable, period)`
returns it or `None` (a declared call); neither uses a supplied value where the
simulation held an input for that variable and period when the values were
supplied. A copy core builds
starts from the supplied values as calculated values; a simulation assigned to
`baseline` is kept as given. Supplied values are never inputs, so no uprating or
carry-over starts from them.

The values describe current law for the inputs the simulation holds when they
are supplied. Branches made with `get_branch` read them. A clone made before the
copy is built does not keep them and builds its own copy from its own inputs; a
clone made once the copy exists keeps a copy of it and the values; a deep copy
or pickle keeps them with its inputs. Inputs set later on the simulation, or on
its copy through `baseline`, are not reflected in them. `subsample` and
`build_from_populations` drop them and log a warning on the
`policyengine_core.simulations.current_law_values` logger, as does a read or a
copy built after the population changed some other way. Supplying values to a
branch (or a clone of one), or once the copy core builds exists, raises
`ValueError`.

### Counting calculations and cache lookups

`Simulation.count_calculations()` counts, for the length of a `with` block,
what the simulation and its branches calculate, without tracing and without
keeping any array:

```python
with simulation.count_calculations() as counts:
    simulation.calculate("income_tax", "2017-01")
report = counts.to_dict()
```

- `report["formulas"]` has one record per variable, period and branch:
  `calculations` and `calculation_seconds` (calls of `calculate` that the cache
  of computed values did not answer, and their time including the calculations
  they ran), and `formula_runs` and `formula_seconds` (the formula's own time,
  without the counted calculations it ran in the same thread). A branch is given by its name (`branch`)
  and the names of the simulations it was branched from (`parent_branches`),
  so branches of one name made from different simulations are kept apart.
- `report["caches"]` gives `hits` and `misses` per branch for the cache of
  computed values, stored values, results a calculation run again may reuse,
  and the parameter values at a date, and for the whole process for the
  period-parsing caches.
- `count_calculations(peak_memory=True)` also gives each formula's
  `peak_bytes` (the highest over the record's runs), measured with
  `tracemalloc`, which slows every allocation while it runs.

Branches made during the block are counted, and so is a simulation a country
package assigns to `baseline` if it is also held in `branches`. Copies made
with `clone` and pickled or deep-copied simulations are not counted. A block
opened on a branch does not count the current-law copy that branch reads,
which belongs to the simulation the branch was made from. A second block on a
simulation already counted raises `RuntimeError`. The method's docstring
defines each figure.

### Recording what each stored value was calculated from

`Simulation.record_dependencies()` records, for the length of a `with` block,
what each value the simulation and its branches store was calculated from,
without keeping any array:

```python
with simulation.record_dependencies() as recorder:
    simulation.calculate("income_tax", "2017-01")
record = recorder.record()
record.save("dependencies.json.gz")
```

`record.keys` maps each value stored during the block to a `KeyRecord`. A key
(`DependencyKey`) is the branch path of the simulation that stored the value
(the names from the outermost simulation down, such as `("default",)` or
`("default", "baseline", "itemizing")`), the variable and the period storage
keys the value under. Each `KeyRecord` lists the keys the value read (the
calculations its formula asked for, stored values read directly, values read
from the simulations its own was branched from, and inputs), the parameter
paths read (`parameter_paths`), those read in current law's parameters
(`current_law_parameter_paths`), the variables whose known periods it listed,
the inputs its formula set on branches, the declared current-law calls its
formula made and its reads of current law's parameters that can give something
else in a reform run (either makes it `flagged`), the store-history records written while it was calculated
(`store_marks`), and whether it is an input, was stored twice with different
arrays, or had a formula that built or calculated a simulation not recorded
with it. `record.branch_creations` counts how many times each branch path was
made, and `record.system_changes` lists the branch paths whose tax-benefit
system a formula replaced. `record.dependents()` gives, for each key, the
recorded keys that read it. The reads can form cycles (an input a formula
sets on a branch reads the formula's key, and the formula reads what the
branch calculated from it), so follow them with a set of keys already seen.
`DependencyRecord.load` reads a saved record back; it refuses a record of
another format version.

A read the running calculation makes inside `order_only_check()` (from
`policyengine_core.simulations`) is recorded as deciding only the order of
calculations, not as something the value depends on: use it for checks such
as whether a value has been calculated yet. A calculation started inside the
block is recorded as usual.

During the block each recorded simulation is traced, with a `RecordingTracer`
that passes parameter reads to the recorder; assigning `trace` keeps it.
Simulations that share a tracer outside the block share one inside it, so
cycle and spiral checks behave as in an unrecorded run. A recording tracer
keeps no trees of calculations, so computation logs do not work during the
block. Afterwards each simulation has the `trace` and tracer it had before,
and the recorder keeps no simulation alive. A second block on a simulation
already recorded raises `RuntimeError`. The recorder assumes calculations run
in one thread at a time.

Two things outside core keep what the block gave them. When `trace` is set
back after the block, a country package's `trace` setter sees the tracer that
setting made, not the one then assigned back. An object that kept a
simulation's tracer during the block (such as a parameter tree a country
package traces per simulation) keeps the recording tracer; reads reaching it
after the block are not recorded. Reads of `_user_input_keys` made directly,
not through a holder, are not recorded either. A formula that reads another
simulation's stored values directly (`get_holder(...).get_array` or
`get_known_periods`) rather than through `calculate` is not flagged as using
a simulation that is not recorded with it.

A copy or pickle of a recorded simulation made during the block is not
recorded, as a clone is not: it has no recorder, and an empty `SimpleTracer`
stands in for its recording tracer.

## FormulaParameters

```{eval-rst}
.. autoclass:: policyengine_core.simulations.formula_parameters.FormulaParameters
    :members:
```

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

`SimulationBuilder.expand_axes` raises `ValueError` before expansion if two
axes target the same variable, period string and entity index, even across
groups. An omitted index defaults to zero. An omitted or `None` period uses
the builder's default period. A year and one of its months have distinct keys.

```{eval-rst}
.. autoclass:: policyengine_core.simulations.simulation_builder.SimulationBuilder
    :members:
    :undoc-members:
    :inherited-members:
    :show-inheritance:
```

## Deprecated names

Core 4.0.0 removes these names. [Core's record of deprecated names](https://github.com/PolicyEngine/policyengine-core/blob/master/policyengine_core/_public_names/deprecated_names.toml) gives the first release that warned.

| Name | Use instead | What gives a `CoreDeprecationWarning` |
|---|---|---|
| `IndividualSim` | `Simulation(situation=...)` | Making one, or one of a subclass; declaring a subclass gives none |
| The macro cache, which stores calculated values in files beside a dataset: `macro_cache_read`, `macro_cache_write`, `check_macro_cache` and `SimulationMacroCache` | No replacement | A simulation's first calculation with a setting on, once for each setting; setting one to `False` gives none |
| `Variable.exhaustive_parameter_dependencies` and `TaxBenefitSystem.data_modified`, which core reads only for the macro cache | No replacement | Adding a variable that declares the first; using the second gives none |
| Storing values on disk: `memory_config` and `data_storage_dir` | No replacement | Making a [`MemoryConfig`](experimental.md) |
