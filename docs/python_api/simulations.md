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

### Partial inputs

A root entity's variable that can be calculated (it has a formula, `adds` or
`subtracts`) can be supplied for some records and calculated for the others.
Mark the records that do not supply it with `set_input(..., supplied=mask)`,
`null` in a situation, or a missing value (`NaN` or `None`) in a table loaded
with `set_inputs_from_table(..., missing="not_supplied")` or a dataset with
`Dataset.missing = "not_supplied"`. The formula runs for every record, and the
supplied values replace its results where `mask` is true, also where
`defined_for` is false. A variable without a formula takes its default for the
records marked, and `Population.supplied` reports them. A record that leaves a
variable out of a situation supplies the default, as before, except for people
and groups that take partial inputs (below). A situation's
`null` is refused (`SituationParsingError`) where the other records give the
variable for different periods, such as one a year and another a month.

A missing value is otherwise an error, as it may be a fault in the data:
`NaN` in an array given to `set_input` without `supplied=` raises, and so does
a table or a dataset's root table with a missing value unless the caller opts
in with `missing="not_supplied"`. The error names each column and its count of
missing values, and nothing is stored. An export (`to_entity_dataframe`)
writes a missing value where a record did not supply a value, so it loads back
with the same records marked only with `missing="not_supplied"`. A table's
column that names no variable warns (`UnknownColumnWarning`) and is returned,
as before.

A year's partial input to a monthly variable is spread over its months by the
variable's `set_input` helper, and each month keeps the mask, so the records
that did not supply it are calculated for every month. An input for the same
year replaces what it spread; one for another period over it is refused. A
variable with no helper refuses it. A partial input to an `ETERNITY` variable,
given for any period, stands for every period read.

People and their groups take partial inputs only where the country builds
them with `build_entity(..., takes_partial_inputs=True)`
(`Entity.takes_partial_inputs`). Then they take them as root entities do: `null`
beside another record's value is calculated, for a monthly variable given a
year's value and an `ETERNITY` variable too, and an axis replaces a `null` for
its record at every point while the other records' `null` stays calculated at
every point. A person or group that leaves the variable out is treated as if it
gave `null`, also for a period that only other records give, so each gets the
value it would get alone. Records may then give a variable with a formula for
different periods, `null` included. Otherwise, a record left out supplies the
default, and for a variable of theirs with a formula, `null` in a
situation beside another record's value is the variable's default, as it was
before, and a mask that leaves records out raises. Country packages find inputs
with `Holder.get_known_periods` and `Holder.get_array`, to move or keep them,
and expect one value per record: a package must read a partial input with
`Holder.get_partial_input` before it turns the flag on, since `get_array`
refuses one. For a variable without a formula, a
mask is allowed for any entity, as its values are stored for every record; a
package that moves the values does not move the mask.

A partial input is never read as no input. `get_known_periods` lists its
period, and `get_array` raises `PartialInputError` until the formula has
calculated the other records; `Holder.get_partial_input` gives the mask and the
values supplied. An input for a longer period (a year's value for a monthly
variable) raises if it covers a partial one. An input that is refused leaves
the one before it as it was. A partial input is not uprated or carried to a later
year for which the variable has no formula, as an input for every record is;
`PartialInputNotCarriedWarning` says when that happens.

`Population.supplied(variable, period)` says which records supplied a value
for exactly that period. The record follows clones, branches, reforms,
`build_from_populations` and dumps; a full `set_input` or `delete_arrays`
clears it, and `drop_computed_arrays` keeps it.
`Holder.get_partial_input_periods` lists the periods with one, which
`get_known_periods` does not, as no value is stored until it is calculated.

Core never passes `supplied=` to `Holder.set_input` itself: situations,
`Simulation.set_input(..., supplied=)` and dumps store the input with a plain
`Holder.set_input`, then call `Holder.mark_supplied(period, mask, branch)`.
So a package that replaces `Holder.set_input` with a function that takes no
`supplied` still sees every input.

### Entity tables over time

`set_inputs_from_table(entity_key, table, period)` loads one table for any
entity, a root entity (see `RootEntity`) or not, and needs nothing
entity-specific to give later years. A table loaded once, for its data year,
gives the years after it by the mechanisms household data uses:

- A column named by a variable alone is an input for the table's period. A
  column `variable__<period>` is an input for exactly that period, such as a
  value from a revaluation given ahead of time (`turnover__2026`). An
  entity's ids do not change by period: a column `<key>_id__<period>` must
  give the same ids as the table's other id column.
- A period with no input and no formula result takes the latest earlier input,
  grown by the variable's `uprating` index (the ratio of the index's levels),
  or carried unchanged where the system sets
  `auto_carry_over_input_variables`. Otherwise it takes the default. Nothing
  carries backwards, and a formula runs where it has no input, after a later
  input as before one.
- `Population.supplied(variable, period)` reports inputs for exactly that
  period. With `follow_inputs=True` it follows the value: a value grown or
  carried from an input was supplied by the records that supplied that
  input, whether or not it has been calculated. A formula's value, or a
  default, was supplied by none either way.
- `to_entity_dataframe(entity_key, period, projected=True)` writes the table as
  of `period`: each grown or carried value, missing for the records that did
  not supply its source; no column for a formula variable without an input
  there; and later inputs as `variable__<period>` columns. Loaded once for
  `period`, it gives the same values from then on.

An uprating index read where it is zero, or has no value at all, carries the
value unchanged, as before, and now warns (`UpratingIndexWarning`). A
flat-file dataset's `root_tables` load once, for the dataset's
`time_period`.

`tests/fixtures/template_firms.py` adds firms to core's country template in
this way, as a country package would: a root entity, an index parameter, an
uprated input, an input for later years and a formula.
`tests/core/test_template_firms.py` tests them.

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
- `simulation.compares_with_current_law` says whether the simulation compares
  with current law.
- `simulation.current_law_system` is the current-law tax-benefit system.
- `simulation.current_law_simulation()` is the simulation that calculates
  current-law values: the simulation itself without a reform.

Which of these a formula may use, and for what, is the rule
`core.formulas.current-law`, explained in
`docs/engineering/skills/formula-rules.md` ("current-law").

Construction no longer branches a copy under current law. The copy is built the
first time something needs it, by the overridable
`_build_current_law_simulation()`: a branch named `baseline`, under
`default_tax_benefit_system_instance`, holding the inputs the simulation holds
then and none of its calculated values. `compares_with_current_law` and
`current_law_system` never build it. The first declared call that reaches it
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
from belongs to the caller.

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
paths read, the variables whose known periods it listed, the inputs its
formula set on branches, the declared current-law calls its formula made
(`flagged`), the store-history records written while it was calculated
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
