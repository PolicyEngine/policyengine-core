# Branches

A branch is a copy of a simulation that calculates under different inputs or
policy without changing the simulation it came from. Formulas use branches to
compare alternatives (for example, tax liability if itemizing), and marginal
tax rates use them to recalculate with slightly higher earnings.

```python
branch = simulation.get_branch("itemizing")
branch.set_input("tax_unit_itemizes", 2026, itemizes)
tax_if_itemizing = branch.calculate("income_tax", 2026)
```

New branch names cannot contain a colon (`:`). Core uses the first colon
in an in-memory storage key to separate the branch name from the period.
Period strings such as `year:2027-02` remain valid.

`get_branch` and `temporary_branch` raise `ValueError` before cloning or
registering a new branch whose name contains a colon. `get_branch` still
returns the current simulation or an existing branch if the name matches.

## What a branch starts with

The first `get_branch(name)` call returns a new branch holding every value its
parent holds at that moment: inputs and calculated values alike. Later calls
with the same name return that branch as it is. What the parent stores after
the branch is created does not reach the branch, and what the branch stores
does not reach the parent. A branch of a branch reads its own values first,
then its parent's, then those of the simulation at the root.

## Temporary branches

A formula that needs a branch only while it calculates, and should leave
nothing behind, uses `temporary_branch`:

```python
with simulation.temporary_branch("raised_earnings") as branch:
    branch.set_input("employment_income", 2026, raised_earnings)
    raised_net_income = branch.calculate("household_net_income", 2026)
```

The branch is made by `get_branch`, so it starts with everything described
above. The simulation holds it in `branches` only while the block runs: when
the block ends, normally or by raising, the branch is removed, unless the block
already removed it or put another branch under its name. A read-only
simulation (see `make_read_only`) never keeps it, so each block gets a new
branch and there is nothing to remove.

Without `clone_system=True` the branch shares the simulation's tax-benefit
system, so a change to the system or its parameters made through the branch
also changes the simulation, and stays after the block. Use
`clone_system=True` for such changes, as described under "Dropping calculated
values" below.

A name the simulation already holds, or its own branch name, raises
`ValueError` before the block runs, because `get_branch` would return that
branch or the simulation itself.

## Inputs set on a branch

`set_input` on a branch stores the new value and drops every value the branch
holds that may have been calculated from the value it replaces. What the branch
calculates next therefore uses the input, as a simulation given the input
before calculating anything would, whatever its parent had calculated before
the branch was created.

To decide what to drop, every stored value carries a sequence number from one
counter shared by the whole process, so a larger number means a later store.
Each simulation also keeps a store history: for each variable and period, the
number of the first store its values may have been calculated from, and for
each variable, the first time one of its values was uprated or carried over
from another period. The history records:

- the simulation's own stores, including values a holder calculates but does
  not keep (`variables_to_drop`, the cache blacklist), values read from the
  macro cache, and the default a spiral returns;
- the number from which values may have been calculated from anything: the
  first value read from the macro cache (what it was calculated from was
  never calculated here) and the values restored from a dump (see below), so
  an input for any variable drops them;
- a copy of its parent's history, taken when the branch is created;
- the history of any simulation its formulas calculate in, taken in each time
  `calculate` there returns or raises (a formula that branches, sets an input
  and calculates in the branch hands back values calculated there); a branch
  calculated from a thread with no formula context hands its history to every
  ancestor with a calculation running.

When `set_input(variable, period, value)` is called on a branch, the branch
drops each value it holds, other than an input, whose number is at least the
earliest recorded store of the variable for a period that shares a day with
`period`, or the earliest recorded uprated or carried-over value of the
variable. It then forgets the records numbered from there on (its remaining
values were all stored earlier) and records again the inputs it keeps, unless a
formula is still running in the branch: such a formula may hold, in its own
variables, a value it read before the drop, so the records stay. Each drop
counts as an input change of the branch. A calculation running in the branch
then (one whose formula sets an input, say) may have read the replaced value,
so its result is kept neither in storage nor in the macro cache. Neither is any
result calculated from a value the branch gave before the change, in any
simulation: each calculation notes, for every other simulation it got a value
from (directly or through the calculations it called), that simulation's count
of input changes when the value's calculation began, and keeps its own result
only if none has changed since. Nested calculations in the same simulation
share this record while it is current. After it becomes stale, later nested
calculations can still keep results that use only that simulation's own values.
During these stale attempts, results that read another simulation, change inputs,
write raw cache values, create branches, or observe untracked activity remain
absent from holder storage, the fast cache and the macro cache so the caller's
retry observes the same reads and repeats those operations. Read-only results
that read another simulation can be reused temporarily within the same attempt.
Reuse checks the input-change and input-store counts in the calculating
simulation and every simulation read, the registrations of named branches, and
whether activity occurred without the formula's context. Named branch
registrations, including registered ancestor links, are captured when the
value's calculation begins or a cached value is read. Existing `get_branch`
lookups also capture the name resolved, including aliases whose names differ
from the branch object's own name. Replacing a registration while the producing
formula runs prevents reuse of its earlier read. Nested calculations and reused
results pass these captured registrations and the original dependency reads
back to the caller, so a later input change still
makes that caller stale. Observed mutations, including deletes and raw cache
writes, and branch creations clear this temporary reuse; mutations, creations
and untracked activity within a calculation prevent its result from entering it.
The temporary results are discarded when the outer attempt restarts or ends.

Within a stable phase of one stale attempt, each distinct variable and period in
an eligible read-only foreign-read dependency graph needs at most one formula
evaluation per simulation. Formula calls therefore grow at most linearly with
the graph's distinct calculations, even when many calculations share the same
descendants. Dependency validation and replay still visit their recorded reads.
This reuse retains the result arrays and dependency records in memory until
invalidated entries are removed, the attempt restarts or the outer calculation
ends; it does not make those values part of the simulation's stored values.

Raw writes through `Holder.put_in_cache` without `derived=True` count as mutation
activity too, including writes from threads without the formula's context, while
remaining excluded from the supplied-input record used for reform replay and
input export. So a parent formula
calculating in a branch whose formula calls back into the parent and then changes
the branch's input does not keep what it got, nor does a
formula that read a branch and then calculated there something that changed the
branch's input, or set an input on it directly. A value calculated in a thread
started without the formula's context counts too: with no calculation above it
in that thread, every calculation running in the simulation's ancestors notes
it (`asyncio.to_thread` and `contextvars.copy_context` keep the context, so the
formula notes it directly). A calculation whose call into another simulation
settled before returning keeps its result, and unrelated simulations keep
caching. The outermost calculation running in each simulation that does not
keep its result (a `calculate`, or a direct `calculate_add`, whose terms run
within it) then runs again, inner calculations included, until a run reads
nothing that has changed since, and keeps that result, as a simulation given
the new inputs first would. After ten reruns it stops: a formula that keeps
changing inputs returns its last result without keeping it. The budget is per
simulation, so calculations nested across several such simulations can rerun
more.

An outermost `calculate` or `calculate_add` can also settle a repeated input
transition in branches other than the simulation doing the calculation. Two
consecutive stale attempts must make exactly the same ordered input stores and
deletions and return exactly the same numeric result. Each store is compared
after conversion to the variable's stored dtype; comparisons include dtype,
shape, enum type and floating-point sign bits. Mutations identify the variable,
period and branch. The attempts must also read the same set of simulation
paths. Branches created by `get_branch` during each attempt compare by their
path of names from the same existing ancestor, so a branch recreated under the
same name on each attempt can settle too. A branch created during an earlier
attempt of this calculation also keeps its path while its original parent and
name still register that same object; this is checked both before restarting
and when comparing transitions. Other existing branches, saved snapshots and
direct clones retain separate identities even when their names match. Using
multiple distinct branches at the same path within one attempt prevents this
shortcut. Exact comparisons copy input and result array bytes and retain the
current and previous transition signatures while the calculation is running.

Every intervening drop in a simulation whose values were read must have been
observed in the calculation's context. A read from a thread without that
context, an unexplained drop, an explicit cache reset for a policy change, an
object, string or masked stored input or result, or an input change in the simulation
doing the calculation prevents this shortcut. After a fixed point is proved,
the calculation retains its dependencies at their settled input-change counts
and keeps the result using the usual rules that preserve inputs and respect
cache restrictions. A persistent branch that deletes an input, reads another
value and sets the deleted input to the same value on each attempt can
therefore settle without exhausting the retry budget.

An input set again with the value the branch already reads for that very
period, as an input (not through a `set_input` helper that spreads it over
other periods, and not `-0.0` for `0.0`), does not trigger branch dependency
invalidation or count as an input change. One exception is an input a formula
supplied for the requested period during a month-to-year ADD or year-to-month
DIVIDE. Repeating that conversion uses the formula's input. Replacing it
explicitly makes the conversion use its source periods again, so the branch
invalidates dependent calculations even if the new amount is the same.

An input stored for the very period
being calculated after the calculation began (by its own formula, say; under the
branch's name or any it reads, such as `default` through `Holder.set_input`) is the result,
as it would be had it been set first.

Input helpers that divide or dispatch a larger-period input replace calculated
sub-periods while retaining supplied inputs in their storage tiers. Their shared
overlap cleanup also runs for an input at a non-eternal variable's own period and
removes calculated sums or twelfths for the variable, including inherited values
in the branch's storage, without changing the parent.
Branch dependency invalidation additionally drops later calculated values that
may depend on the replaced input. On a simulation without a parent,
overlap cleanup still runs while branch dependency invalidation does not.

A custom `set_input` handler that calculates values between its own stores
calculates them from inputs it has not yet replaced, so if it calculated
anything (through `calculate`, `calculate_add` or `_calculate`), the branch
drops again, by the same rule, once the handler returns or raises (the inputs
it stored before raising stay).

When a situation gives a variable for different periods in different rows, the
builder sets each group of rows with the same periods on its own copy of the
population (`holder.population`), so it can call the handler more than once for
the same period. `holder.simulation` is still the real simulation, which doesn't
see what the handler has stored on that copy. So a handler that reads its own
stores, or sets another variable, should do so through
`holder.population.get_holder(...)`.

If there is no such record, branch dependency invalidation drops nothing. That is
the case when a formula creates the branch while it is still calculating the
variable the branch overrides, unless another branch the formula created for the same
comparison already handed back a value calculated from that variable: then the
branch drops what came back and what was calculated after it.

A value written into a holder's storage directly, not through the storage's
`put`, has no number; an input for a variable holding such a value drops every
calculated value.

### Why this is sound

A formula's result is stored after everything the formula read was stored or
recorded, so a calculated value carries a larger number than each value it was
calculated from, directly or through other calculated values. Every value a
simulation holds was calculated there, inherited from its parent, handed back
by another simulation's `calculate`, or restored from a dump. In the first
three cases, for every variable it was calculated from, the simulation's
history holds a record of that variable for an overlapping period numbered no
later than the value read (for a value summed or divided from other periods,
the record may be of those periods), unless it was calculated from a
macro-cache read; restored values and values calculated from a macro-cache
read are covered by the record that values from a number on may depend on
anything. So any value that depends on the overridden variable at an
overlapping period was stored after the earliest record that applies. Uprating
and carry-over read which periods hold inputs, so a value they give can change
with an input for any period of the variable, which is why the first uprated
or carried-over value also counts. A result whose calculation was
running when an input changed is not kept unless it was calculated again from
the new inputs. An input set again with the value the branch
already reads for that period, as an input, changes no value read anywhere, so
skipping dependency invalidation then is sound; one set where the value was
calculated still drops, since it changes which periods hold inputs.

The rule can drop more than it needs to (a value stored later that does not
depend on the input is calculated again) but not less, within these limits:

- **Policy changes are not tracked.** A branch whose tax-benefit system or
  parameters differ from its parent's still holds the parent's values
  calculated under the parent's policy. Call `branch.drop_computed_arrays()`
  after changing them.
- **Formulas must not write into arrays they read.** A formula that changes a
  cached array in place (`array += x`) changes a value after its sequence
  number was assigned, so values calculated from it may be dropped too late or
  not at all.
- **Formulas should calculate, not inspect storage.** A formula that reads
  `holder.get_known_periods()`, `simulation.get_array()` or another
  simulation's storage directly, and acts on what it finds, depends on values
  that are not recorded.
- **Unrelated simulations in other threads.** A formula that calculates in a
  simulation other than its own branches, from a thread it starts without
  copying its context (`contextvars.copy_context`, which `asyncio.to_thread`
  does), does not take in that simulation's history, nor note what it read
  there. Its own branches are covered: their history, and what was read in
  them, go to every ancestor with a calculation running.
- **Concurrent use of one simulation is not supported.** A formula can wait for
  a calculation in a branch from a worker thread, but simultaneous calculations
  or mutations in the same simulation or branch are not covered by these
  guarantees.
- **A branch a formula keeps between calls is a snapshot.** It holds what its
  parent held when it was created, so inputs set on the parent afterwards do
  not reach what the formula reads from it.
- **Inputs on the root simulation skip dependency invalidation.** `set_input`
  on a simulation that is not a branch keeps values calculated from the replaced
  input. Input helpers still remove overlapping calculated values of the
  variable they write. A formula's input for its own period is still returned
  as described above, and results calculated while an input is being set do not
  enter the fast cache. When uprating or automatic carry-over finds no source
  input, the root returns the fallback default without caching it, including
  when repeated branch mutations converge to a fixed point. Period conversion
  preserves this rule: a divided, summed or stock-selected value containing
  such a fallback also stays uncached. If a formula supplies an input for the
  requested period during conversion, that input is returned on the first
  call, before deciding whether to cache the converted result. Setting an
  earlier input can therefore change the next calculation of the requested period.
  Branches can cache these defaults because later inputs invalidate them.
- **Existing child branches keep their values.** An input set on a branch does
  not reach branches already created from it.
- **Values kept elsewhere stay.** A value one simulation calculated from
  another's (its branch's, its parent's, or another family's) and kept stays
  when that other simulation's input changes after the calculation ended: only
  calculations still running then are not kept, and run again. A rerun reads
  such a kept value as it is. Variables in `cache_blacklist` or
  `variables_to_drop` are still kept in the simulation's fast cache, as
  before, so this applies to them too.
- **Branch resets that do not settle.** A formula that reads a branch and then
  sets an input the branch does not hold can trigger a rerun, whether the branch
  is new or the formula deleted that input. If its transition and result do not
  settle under the rules above, it uses the full retry budget and returns its
  last result without keeping it. Each later `calculate` or `calculate_add`
  pays those reruns again; the result is also absent from dumps and the macro
  cache.

With disk storage (`MemoryConfig`, deprecated), dropping a value removes it from the
storage's index and leaves its file on disk, since a clone may still read it.
Cloned and copied storages in the same process keep the storage that owns
cleanup, and the containing temporary directory, alive. Unpreserved storage
directories are removed when their cleanup owners are collected; a simulation's
temporary directory is removed when nothing in that process keeps it alive, or
at interpreter exit, except explicitly preserved storage subdirectories and
the folders leading to them. Readers in another process do not extend that
lifetime.
Storing a dropped key again reuses a file only if that storage wrote it and has
not shared it since; cloning, copying or forking can require a new file instead
(see `OnDiskStorage._path_to_write`).

A simulation dump (`dump_simulation`, deprecated) holds the values the simulation reads
(on a branch, its own and those it inherited) and records which were
calculated (`derived_periods.txt`). `restore_simulation` restores the others
as inputs and every calculated value under one later number. The dump does not
say what each value was calculated from, nor what was read without being kept,
so the restored simulation records that values from that number on may depend
on anything: an input set for any variable on a branch of it drops all of them.
A dump written before calculated values were recorded is restored with every
value as an input, as before, so such values never drop. Disk storage splits
keys at the last underscore, so branch names containing `_` also round-trip
through dumps and restoration.

Two related behaviours: a branch stops reading files of the macro cache (deprecated) once an input
is set on it, even one it already reads, since they are keyed by branch name and
period but not by inputs (a file for its name may have been written by this
branch before the input, or by another simulation's branch of the same name),
and a branch that read one drops, on any input that changes what it reads,
everything calculated from the first read on; and
`requires_computation_after` is satisfied by a prerequisite successfully
requested earlier, even if its values were deleted, dropped, or not kept.

A formula that reads a branch and then changes an input may return the value
from a rerun with the new input, as if the input had been set first. Use two
branches for comparisons that need both the earlier and the later values.

## Dropping calculated values

`simulation.drop_computed_arrays()` deletes every value the simulation holds
except inputs (the dataset or situation it was built from, values set with
`set_input` on it, and, for a branch, values set on the simulations it was
created from before it was created), and returns how many arrays it deleted.
Values cached with `Holder.put_in_cache`, including those without `derived=True`,
and values a custom `set_input` handler calculates are excluded from supplied
inputs. Use it on a
branch after changing its policy:

```python
branch = simulation.get_branch("pre_reform_rules", clone_system=True)
branch.tax_benefit_system.parameters.gov.some_rate.update(period="2026", value=0.2)
branch.drop_computed_arrays()
```
