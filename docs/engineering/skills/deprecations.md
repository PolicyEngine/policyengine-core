# Deprecations

Read this before deprecating or removing a name that code outside core may use.

Core never removes a public name without warning first. A deprecated name keeps
working, with a warning, for at least 90 days after the first release that
warns, and its removal is a breaking change. Two rules check this:

- `core.compatibility.deprecated-names-recorded`: every deprecated name is in
  one record, and warns with `CoreDeprecationWarning`.
- `core.compatibility.removed-names-waited`: a pull request that removes a
  public name fails unless 90 days have passed and it adds a `breaking`
  changelog fragment.

## The record

`policyengine_core/_public_names/deprecated_names.toml` lists every deprecated
name, one `[[deprecated_name]]` table each:

```toml
[[deprecated_name]]
name = "policyengine_core.taxscales.AbstractTaxScale"
kind = "class"
first_release = "1.0.1"
replacement = "policyengine_core.taxscales.TaxScaleLike"
```

| Key | Meaning |
| --- | --- |
| `name` | The name's full path. For a name of a public module, its path in that module (`policyengine_core.model_api.where`); for a member of a public class, the class's path in a public module and the member (`policyengine_core.Simulation.derivative`). The removal check matches these paths with the snapshot of public names as text, and `test_recorded_public_names_use_their_public_path` fails on an entry that names a public object by another path. |
| `kind` | `function`, `class`, `method`, `property`, `attribute`, `constant`, `module`, `call` (a way of calling a method, such as an argument) or `parameter key` (a key in a parameter file). |
| `first_release` | The first release that warns. Write `"next"`: the release's version script (`.github/bump_version.py`) writes its version in. Leave the key out while nothing warns. |
| `replacement` | What to use instead, as it reads after "use": a full path, or a short phrase. |
| `covered_by` | Optional: the name of the entry whose warning reaches this name's users, for a name of a kind a decorator marks that has no decorator of its own. |

The wheel ships the record (`.github/check_distributions.py` refuses a wheel
without it): `warn_deprecated` reads each message from it. Each warning says:

```text
<name> is deprecated and will be removed in a later release: use <replacement> instead.
```

`deprecation_message` builds that text from the record. Print it for a new
entry:

```bash
uv run --frozen --all-extras python -c "from policyengine_core._public_names.deprecation import deprecation_message as m; print(m('policyengine_core.taxscales.AbstractTaxScale'))"
```

## Deprecating a name

Add the record entry with `first_release = "next"`, then make the name warn.
Import the helper from `policyengine_core._public_names.deprecation`. It isn't
public: country packages deprecate their own names with their own tools.
`CoreDeprecationWarning` is public, from `policyengine_core`, so that code
using core can filter it.

### A function, method, property or class

Mark it with `deprecated`, which is `typing_extensions.deprecated`. Pass the
message `deprecation_message` prints, written out as a literal string, since
type checkers read only a literal, and `category=CoreDeprecationWarning`:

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
disagree: a decorator without an entry, an entry of these kinds without a
decorator or `covered_by`, a message other than the record's, a message that
isn't a literal, or another category.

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
a name the record doesn't have.

### Tests

Test the warning with `pytest.warns(CoreDeprecationWarning)`. `pytest.ini`
turns a `CoreDeprecationWarning` that core's own code causes into an error, so
core itself stops using a name as soon as it is deprecated; a test that uses
the name only warns.

## Removing a name

A public name is one that `policyengine_core/_public_names/public_names.json`
lists. A pull request that removes one (a rename counts as a removal and an
addition) passes `.github/check_removed_names.py`, in the `check-changelog`
job, only when:

1. the record at the merge base has the name's entry, with a `first_release`
   that has been released (not `"next"`, not left out);
2. that release's date in `CHANGELOG.md` is at least 90 days before the day
   the check runs; the check names the date from which the name may go; and
3. the pull request adds a `breaking` changelog fragment.

The check compares the snapshot at the merge base with the pull request's. A
class that leaves the snapshot counts as one removed name, the class's own;
its members don't need entries of their own. In the pull request's
description, name the release that first warned. Remove the record entry in
the same pull request.
