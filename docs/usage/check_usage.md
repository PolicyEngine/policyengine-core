# Checking how a package uses core

`policyengine-core check-usage` lists where a country package, or any other
package built on core, uses core in a way that core doesn't support. Such code
can stop working with any release of core, because only the names in the
[public modules](public_modules.md) are kept or deprecated first.

```bash
policyengine-core check-usage policyengine_us
```

The command reads the package's files without importing them. It compares them
with the core installed beside the command, so run it in the environment that
the package uses. It reads no environment variable and connects to nothing.

A `tests` folder, a file named `test_*.py` and a `conftest.py` are left out
unless you add `--include-tests`.

## What it prints

Each kind of use has a heading with its number of findings, and one row per
finding, in the form `<path> :: <function> :: <expression>`:

```
private-names: 2 findings
policyengine_us/saved_values.py :: <module> :: from policyengine_core.simulations.simulation import _latest_input_key
policyengine_us/saved_values.py :: is_saved :: simulation._fast_cache

assignments: 1 finding
policyengine_us/start_up.py :: install :: Simulation.clone

overrides: 1 finding
policyengine_us/system.py :: Microsimulation.set_input :: Simulation.set_input
```

`<function>` is the function or method that holds the use, or `<module>`
outside one. A row has no line number, so it stays the same when the code
around it moves.

`private-names`
: A name of core's that starts with an underscore: an import of it, an
  expression that reads, sets or calls it, or a call that gives it as text,
  such as `getattr(simulation, "_fast_cache")`. Use a public name instead, or
  ask for one in core.

`assignments`
: An assignment onto one of core's classes or modules, such as
  `Simulation.clone = slower_clone` or `setattr(Simulation, name, function)`.
  It changes core for every package in the same process.

`overrides`
: A method that replaces one that core's class defines, or a private attribute
  of it, with that class's name in the expression. The methods that core asks
  a package to define aren't listed: `TaxBenefitSystem.preprocess_situation`, a
  variable's `formula` functions, `Reform.apply` and `Dataset.generate`.
  Setting a class attribute, or a table that a class declares, is how a package
  configures core, and is never listed.

It exits with 0 when it finds nothing, 1 when it finds something and 2 when the
folder can't be checked.

A use of `_uprating_index_value` or `_latest_input_key` in a formula is also
reported by `policyengine-core check-formulas`, and one fix clears both.

## What it can't tell

Reading the files doesn't always tell what an object is. Where it doesn't, a
private name counts as core's when one of core's classes defines it and no
class of the package defines a name of its own like it. So a package that gives
one of its own attributes the name of a private one of core's can hide a use.

A private name that the package puts together while it runs isn't found, nor is
a method that replaces core's in a class based on another package's class.
