# Checking how a package uses core

`policyengine-core check-usage` lists where a country package, or any other
package built on core, uses core in a way that core doesn't support, or that core
has deprecated. Code that core doesn't support can stop working with any release,
because only the names in the [public modules](public_modules.md) are kept or
deprecated first. Deprecated code stops working when core removes the name, at least
90 days after it first warns.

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
finding, in the form `<path> :: <function> :: <expression>`. A row under
`deprecated` ends with what to use instead:

```
private-names: 2 findings
policyengine_us/saved_values.py :: <module> :: from policyengine_core.simulations.simulation import _latest_input_key
policyengine_us/saved_values.py :: is_saved :: simulation._fast_cache

core-internal: 1 finding
policyengine_us/system.py :: CountryTaxBenefitSystem.version :: super().get_package_metadata

assignments: 1 finding
policyengine_us/start_up.py :: install :: Simulation.clone

overrides: 1 finding
policyengine_us/system.py :: Microsimulation.set_input :: Simulation.set_input

deprecated: 3 findings
policyengine_us/parameters/rate.yaml :: metadata :: uprating :: use the four parts `index`, `grow_from`, `rounding` and `limits`, which ...
policyengine_us/saved_values.py :: <module> :: from policyengine_core.simulations.simulation import _latest_input_key :: no public path: it is private to core
policyengine_us/system.py :: <module> :: from policyengine_core.simulations import Microsimulation :: use policyengine_core.country_api.Microsimulation
```

`<function>` is the function, method or class that holds the use, or `<module>`
outside them. In a parameter file, it is the key that holds the deprecated one, such
as `metadata` or `brackets.0.amount.metadata`. A row has no line number, so it stays
the same when the code around it moves.

`private-names`
: A name of core's that starts with an underscore: an import of it, an
  expression that reads, sets or calls it, or a call that gives it as text,
  such as `getattr(simulation, "_fast_cache")`. Use a public name instead, or
  ask for one in core.

`core-internal`
: A method or property that core marks as for its own use, with `@internal`: an
  expression that reads, sets or calls it, also on `super()`. It has no underscore,
  because core's own classes call each other's, but core can change or remove it in
  any release. `policyengine_core/_public_names/public_names.json` lists these names
  under `core_internal`. Use a public name instead, or ask for one in core.

  With the environment variable `POLICYENGINE_CORE_WARN_INTERNAL_USE` set to `1` before
  Python starts, core also gives a `policyengine_core.CoreInternalUseWarning` for each
  such call while your tests run. That finds the calls that this command can't tell.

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
  configures core, and isn't listed here.

  A class can also be joined to core's while the package runs, as
  `type(name, (Mixin, type(system)), {})` does. So a class that has no base, or
  is based on `type(system)`, counts as based on core's when only one of core's
  classes has all the methods that it calls on `super()`.

  Two methods are listed although core's docstrings say that a country package
  may define them: `TaxBenefitSystem.structural_reform_report`, which core
  plans to replace, and `Simulation._build_current_law_simulation`, which is
  private.

`deprecated`
: Two things that still work and that core plans to remove.

  The first is a name that core has deprecated, by its record
  (`policyengine_core/_public_names/deprecated_names.toml`): an import of it, an
  expression that reads or sets it, a class body that gives core's attribute or method
  one of its own, a call with a deprecated argument, shown as
  `simulation.calculate(map_to=...)`, a call of `modify_parameters` with a function
  that returns no parameter tree, or a deprecated key in a parameter file. A name that
  a star import hands over is listed where it is read. The row ends with the
  replacement that the record gives, or with "no replacement".

  The second is an import from a module of core's other than the three public ones and
  the example country, `policyengine_core.country_template`. The row ends with the
  name's path in a public module, or with "no public path" and what to do instead. A
  package that defines a tax-benefit system, not only reforms of one, is given the
  path in `policyengine_core.country_api`, and any other the path in
  `policyengine_core`, where both have the name. An import of a whole module, or of
  everything in it, is answered for each name that the file reads from it, or from a
  module inside it. These imports don't warn yet.

  A private name that is imported from such a module is under `private-names` too.

With a folder, it exits with 0 when it finds nothing, 1 when it finds something and
2 when the folder can't be checked.

A use of `_uprating_index_value` or `_latest_input_key` in a formula is also
reported by `policyengine-core check-formulas`, and one fix clears both.

## Checking a pull request

With `--base-ref`, the command compares the package with what it was where the
branch left a git ref. It prints each rule's count on both sides, and names what the
branch adds when there is more than before:

```bash
policyengine-core check-usage --base-ref origin/main
```

The package, and the findings that it accepts, are in the repository's
`rules/registry.toml`, which includes core's shared usage rules by name:

| Rule | Kind | A new finding |
| --- | --- | --- |
| `core.usage.replaced-methods` | `overrides` | fails when there are more than before, whatever the registry accepts |
| `core.usage.swapped-functions` | `assignments` | fails when there are more than before, whatever the registry accepts |
| `core.usage.private-names` | `private-names` | fails when there are more than before that the registry doesn't accept with a reason |
| `core.usage.core-internal-names` | `core-internal` | fails when there are more than before that the registry doesn't accept with a reason |
| `core.usage.deprecated-names` | `deprecated` | fails when there are more than before that the registry doesn't accept with a reason |

Findings are counted for each rule, so replacing one with another passes. The command
exits with 1 when a rule fails, or when the branch leaves an exception behind that
accepts nothing, and with 2 when it can't run. The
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

A deprecated method, property or attribute, or a core-internal one, is told by its
object in the same way.
Where the files don't say what the object is, it is told by its name if core's own
functions take their objects under that name, as `parameters` and `simulation` are.
Otherwise it is listed only if nothing else, in core or in the package, has a member
of that name. A parameter isn't core's when its annotation names only classes that come
with Python, such as `dict` or `argparse.Namespace`. A name from `typing` or
`collections` doesn't tell, and another library's class can be based on core's.

These aren't found:

- a private name that is given as text, unless it is written in full in one of
  these places: the call that uses it; a default value; a call, by name, of a
  function of the same file; a tuple, list, set or dictionary that a loop goes
  over. The loop can name the collection if the same file defines it, or imports
  it by name from the file that does;
- a deprecated or core-internal name that is given as text to a local name, or in a
  collection that a loop goes over. It is found in the call that uses it, as in
  `getattr(holder, "fits_definition")`, in a default value, and in a call, by name, of
  a function of the same file;
- an assignment onto a class, module or function of core's that comes from a
  function's result, a call of a method or of another file's function, an object's
  attribute or a dictionary;
- a method that replaces core's in a class based on another package's class, or
  that is assigned onto the package's own class after its body;
- a value or an import that a class body gives the name of one of core's methods,
  such as `clone = None`;
- a private name used on an object that the package imports from another package
  built on core, such as `policyengine_us.system.system`;
- a deprecated argument that is passed in a dictionary or a list, as
  `calculate(**options)` does, or in a call that doesn't name its method: `calc` for
  `Simulation.calculate`, an object that is itself called, as `person("age", period)`
  does, or a name that stands for one of several functions;
- most ways of giving `modify_parameters` a function that returns no parameter tree. One
  is found if the call names the function itself, a method included, if every
  definition of that name is a plain `def` with code in it and at most
  `@staticmethod` or `@classmethod`, and if none of its `return` statements gives a
  value other than a constant. A lambda, `functools.partial(change, 1)`, a second name
  for the function and a function that another one makes aren't found, nor is a call on
  a system whose own `modify_parameters` doesn't pass the function on unchanged;
- a deprecated name in a quoted annotation, such as `scale: "ParameterScale"` after a
  star import;
- a deprecated key in a YAML file that core can't load, such as a template;
- an import by text, such as `importlib.import_module("policyengine_core.periods")`.
