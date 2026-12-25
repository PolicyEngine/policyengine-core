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

The folder can also be one inside a package, such as `policyengine_us/variables`.
The command then lists what it would list for those files in the whole package.

A `tests` folder, a file named `test_*.py` and a `conftest.py` are left out
unless you add `--include-tests`. The option only adds rows: a class that a test
defines, such as a stand-in for a simulation, changes nothing in what is listed
for the package's other files.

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

`<function>` is the function, method or class that holds the use, or `<module>`
outside them. A row has no line number, so it stays the same when the code
around it moves.

`private-names`
: A name of core's that starts with an underscore: an import of it, an
  expression that reads, sets or calls it, or a call that gives it as text,
  such as `getattr(simulation, "_fast_cache")`. Use a public name instead, or
  ask for one in core.

`assignments`
: An assignment onto one of core's classes, modules or functions, such as
  `Simulation.clone = slower_clone` or `setattr(Simulation, name, function)`.
  It changes core for every package in the same process.

`overrides`
: A method that replaces one that core's class defines, or a private attribute
  of it, with that class's name in the expression. The methods that core asks
  a package to define aren't listed: `TaxBenefitSystem.preprocess_situation`, a
  variable's `formula` functions, `Reform.apply` and `Dataset.generate`.
  Setting a class attribute, or a table that a class declares, is how a package
  configures core, and is never listed.

  Two methods are listed although core's docstrings say that a country package
  may define them: `TaxBenefitSystem.structural_reform_report`, which core
  plans to replace, and `Simulation._build_current_law_simulation`, which is
  private.

It exits with 0 when it finds nothing, 1 when it finds something and 2 when the
folder can't be checked.

A use of `_uprating_index_value` or `_latest_input_key` in a formula is also
reported by `policyengine-core check-formulas`, and one fix clears both.

## What it can't tell

Reading the files doesn't always tell what an object is. Where it doesn't, a
private name counts as core's when core gives one of its objects that name and
no class of the package defines a name of its own like it. So a package that
gives one of its own attributes the name of a private one of core's can hide a
use.

These aren't found:

- a private name that the package puts together while it runs, or passes to a
  function that uses it. One that is written in full is found in the call
  itself, and in a tuple, list, set or dictionary that a loop goes over;
- an assignment onto a class, module or function of core's that a function
  returns;
- a method that replaces core's in a class based on another package's class, or
  that is assigned onto the package's own class after its body.
