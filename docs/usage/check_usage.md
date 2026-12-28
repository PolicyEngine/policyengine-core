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
for the package's other files. Hidden files and folders, virtual environments,
installed packages and links to folders inside the folder are never read.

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

  A class can also be joined to core's while the package runs, as
  `type(name, (Mixin, type(system)), {})` does. So a class that has no base, or
  is based on `type(system)`, counts as based on core's when only one of core's
  classes has all the methods that it calls on `super()`.

  Two methods are listed although core's docstrings say that a country package
  may define them: `TaxBenefitSystem.structural_reform_report`, which core
  plans to replace, and `Simulation._build_current_law_simulation`, which is
  private.

With a folder, it exits with 0 when it finds nothing, 1 when it finds something and
2 when the folder can't be checked.

A use of `_uprating_index_value` or `_latest_input_key` in a formula is also
reported by `policyengine-core check-formulas`, and one fix clears both.

## Checking a pull request

With `--base-ref`, the command compares the package with what it was where the
branch left a git ref, and prints only what the branch adds:

```bash
policyengine-core check-usage --base-ref origin/main
```

The package, and the findings that it accepts, are in the repository's
`rules/registry.toml`, which includes core's shared usage rules by name:

| Rule | Kind | A new finding |
| --- | --- | --- |
| `core.usage.replaced-methods` | `overrides` | fails when there are more than before, whatever the registry accepts |
| `core.usage.swapped-functions` | `assignments` | fails when there are more than before, whatever the registry accepts |
| `core.usage.private-names` | `private-names` | fails, unless the registry accepts it with a reason |

It exits with 1 when the branch adds a finding, or leaves an exception behind that
accepts nothing, and with 2 when the command can't run. The
[usage rules guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/usage-rules.md)
explains each rule, and says what to declare instead of replacing one of core's
methods.

## What it can't tell

Reading the files doesn't always tell what an object is. Where it doesn't, a
private name counts as core's when core gives one of its objects that name and
the package gives none of its own objects a name like it. So a package that gives
one of its own objects the name of a private one of core's can hide a use.

A name that a function gives several values keeps all of them, wherever they are
given. So a use can be listed because of a value that the name had before, such as
an earlier loop's.

These aren't found:

- a private name that is given as text, unless it is written in full in one of
  these places: the call that uses it; a default value; a call, by name, of a
  function of the same file; a tuple, list, set or dictionary that a loop goes
  over. The loop can name the collection if the same file defines it, or imports
  it by name from the file that does;
- an assignment onto a class, module or function of core's that comes from a
  function's result, a call of a method or of another file's function, an object's
  attribute or a dictionary;
- a method that replaces core's in a class based on another package's class, or
  that is assigned onto the package's own class after its body;
- a value or an import that a class body gives the name of one of core's methods,
  such as `clone = None`;
- a private name used on an object that the package imports from another package
  built on core, such as `policyengine_us.system.system`.
