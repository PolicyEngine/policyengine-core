# Public, core-internal and private names

Read this before you add a method or property to one of core's public classes, call a
method of one core class from another, or mark a method `@internal`.

Core's public names are the ones that a country package or an application may use. Core
keeps them, or deprecates them first (`deprecations.md`). Every other name can change or
go in any release. So a name that only core uses should say so, before another package
starts to use it.

## Which kind a name is

| Who calls it | Kind | How it is written |
| --- | --- | --- |
| A country package or an application | Public | A plain name, in the `__all__` of a public module or a member of a class there |
| Another class or module of core's, and no other package | Core-internal | A plain name with `@internal` on the method |
| Only its own class or module | Private | A name that starts with an underscore |

- `make public-names` lists the public and the core-internal names in
  `policyengine_core/_public_names/public_names.json`, so a pull request that changes
  the kind of a name shows it. See "Public names" in `rules-registry.md`.
- `rules/public-names.toml` says which kind each name of core's main classes should
  have. See "The chosen names" in `rules-registry.md`.
- A function that a module shares with core's other modules needs no mark: a name is
  public only when a public module exports it.

## Marking a method

Put `@internal` directly on the method's function, under `@property`, `@staticmethod`
or `@classmethod`:

```python
from policyengine_core._public_names.internal import internal


class Holder:
    @internal
    def fits_definition(self, variable: "Variable") -> bool:
        """Return whether ``variable`` fits this holder's entity and storage."""

    @property
    @internal
    def is_shared(self) -> bool:
        """Return whether another simulation reads this holder's arrays."""
```

Then run `make public-names`, and commit the file.

- The mark is an attribute on the function. `@internal` returns the function that it is
  given, so a call costs nothing more.
- A subclass inherits the mark with the method. A method that replaces a marked one
  needs a mark of its own.
- The mark is the function's, so a second name for a marked function has it too, and so
  does a function that `functools.wraps` makes from one.
- Core refuses the mark, when it is imported, on anything but a method: on a function
  outside a class, or on a `property` or `staticmethod` object.
- `make public-names` refuses the mark on a method whose name another public class has
  as a public name. `policyengine-core check-usage` can't always tell which class an
  object has, and would report uses of the public one. Give the method another name.

### Marking a name that is public today

Another package may already use it. The pull request's description shows a search of the
nine checked repositories that finds no use of the name: policyengine-us, policyengine-uk,
policyengine.py, policyengine-api, policyengine-sim-api, policyengine-household-api,
policyengine-canada, policyengine-il and policyengine-ng. Search their tests too, and
calls through `super()`. If one uses the name, change that repository first, or keep the
name public.

A marked name needs no entry in the record of deprecated names and no waiting period: it
still works, and only stops being public. Once it is marked, a later pull request may
rename or remove it at any time. So don't mark a name that the record already has: its
users were promised 90 days of warnings.

## What another package sees

- `policyengine-core check-usage` reports each use of a marked name under
  `core-internal`, and packages include the rule `core.usage.core-internal-names`
  (`usage-rules.md`).
- The API reference leaves it out: `docs/skip_internal_names.py`.
- With the environment variable `POLICYENGINE_CORE_WARN_INTERNAL_USE` set to `1` when
  core is imported, each call from a module outside `policyengine_core` gives a
  `CoreInternalUseWarning`, which points at the call. It finds the calls that
  `check-usage` can't tell. Any other value, or none, leaves it off. When the standard
  library makes the call, as `ThreadPoolExecutor.submit` does, the warning points there.

The setting is for a test job, since it makes each call of a marked method slower. Core
reads it once, so set it before Python starts, for example in the `env:` of the job, and
turn the warnings into errors in the package's pytest configuration. An application names
its own modules, so that another package's calls fail nothing:

```ini
filterwarnings =
    error::policyengine_core.CoreInternalUseWarning:policyengine_household_.*
```

A country package leaves out the last part, since core gives each variable's file a
module name of its own, which doesn't start with the package's:

```ini
filterwarnings =
    error::policyengine_core.CoreInternalUseWarning
```

For the same reason, a call in a formula of core's example country warns, although
`policyengine_core.country_template` is inside `policyengine_core`.
