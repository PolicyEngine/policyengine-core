# Deprecations

Read this before deprecating or removing a name that code outside core may use.

Core never removes a public name, or a module that other packages can import,
without warning first. A deprecated name keeps working, with a warning, for at
least 90 days after the first release that warns, and its removal is a breaking
change. Two rules check this:

- `core.compatibility.deprecated-names-recorded`: every deprecated name is in
  one record, and every one whose use core can detect warns with
  `CoreDeprecationWarning`.
- `core.compatibility.removed-names-waited`: a pull request that removes a
  public name or a module fails unless 90 days have passed and it adds a `breaking`
  changelog fragment, and only the release writes a version into the record.

## The record

`policyengine_core/_public_names/deprecated_names.toml` lists every deprecated
name, one `[[deprecated_name]]` table each. A new entry looks like this (the
names are examples):

```toml
[[deprecated_name]]
name = "policyengine_core.Simulation.old_method"
kind = "method"
first_release = "next"
replacement = "policyengine_core.Simulation.new_method"
```

| Key | Meaning |
| --- | --- |
| `name` | The name's full path. For a name of a public module, its path in that module (`policyengine_core.model_api.where`); for a member of a public class, the class's path in a public module and the member (`policyengine_core.Simulation.derivative`). For a key in a parameter file, a phrase that starts the warning's sentence (``The key `average_rate` in a parameter file``). The removal check matches these paths with the snapshot of public names as text, and `test_recorded_public_names_use_their_public_path` fails on an entry that names a public object by another path. |
| `kind` | `function`, `class`, `method`, `property`, `attribute`, `constant`, `module`, `call` (a way of calling a method, such as an argument) or `parameter key` (a key in a parameter file). A `parameter key` entry with a name in words needs its keys in `ENTRIES_BY_FORM` (`policyengine_core/tools/_usage_check/parameter_files.py`), or `check-usage` can't find it; it finds one that is named by the key, or by its path, such as `metadata.uprating`, without that. A `call` entry about what a call passes, other than an argument by its name, starts its name with the method's path and needs a function in `CALLS_BY_FORM` (`policyengine_core/tools/_usage_check/call_forms.py`), for the same reason. |
| `first_release` | The first release that warns. Write `first_release = "next"` on a text line of its own: the release's version script (`.github/bump_version.py`) writes its version in, and `test_the_release_can_fill_every_unreleased_entry_of_the_record` fails on a `"next"` written in a form it can't rewrite. Leave the key out for a name whose use core can't detect, such as one that only a star import hands over: nothing warns about it, the tests ask for no decorator or `warn_deprecated` call, and the removal check refuses its removal. A pull request that adds an entry, or changes an entry's `first_release`, with a release fails the removal check: only the pull request that added the record gave the releases of earlier warnings. Renaming an entry, for example to follow a name's new public path, counts as adding one, so its `first_release` goes back to `"next"` and its 90 days start again. |
| `replacement` | What to use instead, as it reads after "use": a full path, or a short phrase. Write `replacement = "none"` for a name that nothing replaces. |
| `covered_by` | Optional: for a name without a warning of its own, of any kind, the name of the entry whose warning reaches its users, such as its deprecated class for a method. That entry can't have a `covered_by` itself: the record refuses entries that name each other or form a chain. Both entries need a `first_release`, since the removal check refuses the removal of a name whose entry has none. |

The wheel ships the record (`.github/check_distributions.py` refuses a wheel
without it): `warn_deprecated` reads each message from it. Each warning says:

```text
<name> is deprecated and will be removed in a later release: use <replacement> instead.
```

or, for a name with `replacement = "none"`:

```text
<name> is deprecated and will be removed in a later release. It has no replacement.
```

`deprecation_message` builds that text from the record. Print it for a new
entry:

```bash
uv run --frozen --all-extras python -c "from policyengine_core._public_names.deprecation import deprecation_message as m; print(m('policyengine_core.taxscales.AbstractTaxScale'))"
```

### Import paths

Other packages import core's names from the three public modules
([docs/usage/public_modules.md](../../usage/public_modules.md)). The record's one
`[import_paths]` table deprecates every other path at once, so a name's path in an
internal module needs no entry of its own:

| Key | Meaning |
| --- | --- |
| `kept` | The modules that stay importable beside the public ones, with the modules inside them: core's example country. |
| `no_public_path` | A table of the names, and whole modules, that country packages import and no public module exports. Each key is the path that a package imports, and its text says what to do instead, as it reads after "no public path:". It stands for the same name at every other path. |

Nothing warns about these paths, so the table has no `first_release` and allows no
removal. The record refuses a name that is both in `no_public_path` and in an entry
of its own: an entry's `replacement` says what to use instead, so remove the name
from `no_public_path` when you deprecate it. When a name in `no_public_path` gets a
public path, remove it there too:
`test_each_name_listed_without_a_public_path_has_none` fails until you do.

## Deprecating a name

Add the record entry with `first_release = "next"`, then make the name warn,
then run `make public-names`: the snapshot's `deprecated` key lists the
record's names that are still public, and
`test_snapshot_lists_the_recorded_names_that_are_still_public` fails until
it holds the new one.

A name that several public modules export, such as `Variable`, which all
three do, is removed from each of them, and the removal check asks for an
entry for each module's path. Add one entry for each path: the one the
warning names, and for each other path an entry whose `covered_by` names
that one, all with `first_release = "next"`. A class's member needs one
entry, `<module>.<Class>.<member>` under any public module that exports the
class, since the snapshot lists a class's members once, under the class's
name. A member that public subclasses inherit is listed under each of them, so
it needs an entry for each: `Simulation.macro_cache_read` and
`Microsimulation.macro_cache_read`, the second with a `covered_by`.

A module whose names are all retired gets an entry of kind `module` with
`first_release = "next"`, so that its file can go with them. Its `covered_by`
names the entry of one of its names that warns, unless importing the module
warns.

Import the helper from `policyengine_core._public_names.deprecation`. It isn't
public: country packages deprecate their own names with their own tools.
`CoreDeprecationWarning` is public, from `policyengine_core` and
`policyengine_core.country_api`, so that code using core can filter it.

### A function, method, property or class

Mark it with `deprecated`, which is `typing_extensions.deprecated`. Pass the
message `deprecation_message` prints, written out as a literal string, since
type checkers read only a literal, and `category=CoreDeprecationWarning`.
Apply it as a decorator, or as `name = deprecated(...)(name)` in the module
that defines the function, at module or class level: the test reads only
these two forms there, and no alias such as `new = deprecated(...)(old)`.

```python
from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning,
    deprecated,
)


@deprecated(
    "policyengine_core.taxscales.AbstractTaxScale is deprecated and will be "
    "removed in a later release: use policyengine_core.taxscales.TaxScaleLike "
    "instead.",
    category=CoreDeprecationWarning,
)
class AbstractTaxScale(TaxScaleLike): ...
```

A function or method warns when it is called; a class when it is called and
when a subclass is declared; a property, with `@property` above
`@deprecated`, when it is read. Pyright and mypy report every use of a marked
name. `test_record_and_decorators_agree` fails when a decorator and the record
disagree: a decorator without an entry, or whose entry has no
`first_release`, an entry of these kinds with a `first_release` but without a
decorator or `covered_by`, a message other than the record's, a message that
isn't a literal, or another category.

For a class derived from `abc.ABC`, as both retired tax-scale classes are, the
warning about a subclass is attributed to the `abc` module, which the error
filter in `pytest.ini` doesn't match. So core may not subclass a deprecated
class: `test_core_declares_no_subclass_of_a_deprecated_class` reads core's
source for one.

Mark the constructor instead of the class when a country package only declares
a subclass: `IndividualSim.__init__` warns where the subclass is built, while a
mark on the class would warn at every import of the package. The class's own
entry then has a `covered_by` that names the constructor's.

A decorator adds a call between a function and its caller, so a `warnings.warn`
in the function needs a `stacklevel` one higher to point at the same caller.

### Anything else

A decorator can't mark a constant, a module attribute, a class attribute, a way
of calling a method or a key in a parameter file. Call `warn_deprecated` with
the entry's name where the old form is used:

```python
from policyengine_core._public_names.deprecation import warn_deprecated


def calculate(self, variable_name, period=None, old_argument=None):
    if old_argument is not None:
        warn_deprecated("policyengine_core.Simulation.calculate.old_argument")
    ...
```

(`old_argument` stands for an argument being retired, with an entry of kind
`call`.)

It warns with the record's message, attributed to the caller of the function
that calls it; pass `stacklevel` to point further out. It raises `KeyError` for
a name the record doesn't have. Pass the name as a literal string:
`test_record_and_warn_deprecated_calls_agree` reads each call in core, and
fails on a name the record doesn't have, or whose entry has no
`first_release`, on a name that isn't a literal, and on an entry of these
kinds, with a `first_release` and without `covered_by`, that no call names.

Pass `outside_core=True` for a name that core itself reads on its users' behalf:
a key in a parameter file (`average_rate`, the older forms of `uprating`), an
attribute of a variable (`exhaustive_parameter_dependencies`) or a setting of a
simulation (`macro_cache_read`). Core's own functions lie between the user and
the call, so a fixed `stacklevel` would attribute the warning to a module of
core, and `pytest.ini` would turn it into an error. With `outside_core=True` the
warning is attributed to the nearest caller outside core. `pytest.ini` then
can't catch core's own use of the name, so don't pass it where core could stop
using the name.

For a setting of a simulation, pass `methods_of=self` too. Country packages
override `calculate`, and the nearest caller outside core would be their
function. With `methods_of`, a function whose `self` is the simulation doesn't
count, so the warning points at the code that called the simulation's method. A
country package's function that takes the simulation by another name still
counts.

The warning for the older forms of `uprating` metadata
(`policyengine_core/parameters/operations/uprate_parameters.py`) is given once
for each build, and the log says which files use them, since the warning's text
holds only what the record says. `test_todays_uprating_forms_warn` in
`tests/core/test_parameter_growth.py` tests both.

### A module

Before you rename or remove an internal module, or move its names to another one,
leave a module at the old path that warns. The removal check asks for that
unless a part of the module's path starts with an underscore or is a `tests` folder.
Record it with the kind `module`:

```toml
[[deprecated_name]]
name = "policyengine_core.old_module"
kind = "module"
first_release = "next"
replacement = "policyengine_core.new_module"
```

In the module at the old path, keep nothing but its names and a `__getattr__` that
warns. Python runs a module once, so a warning at its top reaches only the first
file that imports it. `__getattr__` runs for each file that imports a name, and the
warning is attributed to that file:

```python
"""Deprecated: these names are in ``policyengine_core.new_module``."""

from policyengine_core import new_module
from policyengine_core._public_names.deprecation import warn_deprecated

__all__ = ["one_name", "another_name"]


def __getattr__(name: str) -> object:
    """Return a name of the new module, and warn that this one is deprecated."""
    if name not in __all__:
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)
    warn_deprecated("policyengine_core.old_module")
    return getattr(new_module, name)
```

List in `__all__` every name that packages import from the old path: a star import
reads its names there. Change core's own imports of the old path in the same pull
request.

A package that becomes a single module of the same name, or the reverse, isn't
removed, and needs none of this. Each module of a package that stays needs its own
entry; a package that goes needs one entry, for the package.

### Tests

Test the warning with `pytest.warns(CoreDeprecationWarning)`. `pytest.ini`
turns a `CoreDeprecationWarning` that core's own code causes into an error, so
core itself stops using a name as soon as it is deprecated; a test that uses
the name only warns. Where core keeps using one until its removal, as it builds
a `LinearAverageRateTaxScale` for a parameter file's `average_rate`, the tests
that reach that code allow the one warning with a filter from
`tests/fixtures/retired_names.py`.

## Removing a name

A public name is one that `policyengine_core/_public_names/public_names.json`
lists. A module counts too, public or not, unless a part of its path starts with
an underscore or is a `tests` folder. A pull request that removes one (a rename
counts as a removal and an addition) passes `.github/check_removed_names.py`, in the
`check-changelog` job, only when:

1. the record at the merge base has the name's entry, with a `first_release`
   that has been released (not `"next"`, not left out). For a module, the entry
   has the kind `module`: the `[import_paths]` table isn't enough, since nothing
   has warned about its paths;
2. that release's date in `CHANGELOG.md` is at least 90 days before the day
   the check runs; the check names the date from which the name may go; and
3. the pull request adds a `breaking` changelog fragment; one that the base
   branch already holds, waiting for its release, doesn't count.

A class's member that the pull request marks `@internal` isn't removed: it still works,
and moves from the snapshot's `classes` to its `core_internal`. It needs no entry, no
waiting period and no `breaking` fragment. A name that `core_internal` lists at the merge
base isn't public, and may be removed at any time. `docs/engineering/skills/public-names.md`
says when a public name may get the mark.

The check compares the snapshot at the merge base with the pull request's. A
class that leaves the snapshot counts as one removed name, the class's own;
its members don't need entries of their own. It compares the files in
`policyengine_core/` as well, and a package that is gone counts as one removed
module. In the pull request's
description, name the release that first warned. Remove the record entry in
the same pull request, and run `make public-names`.
