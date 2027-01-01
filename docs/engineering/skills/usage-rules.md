# Usage Rules

Read this before a country package, or any other package built on core, replaces a
method of core's, assigns onto one of core's classes, or uses a name of core's that
starts with an underscore, is marked `@internal` or is deprecated, and before you add an
exception to one of these rules.

Core keeps, or deprecates first, only the names in its public modules
(`docs/usage/public_modules.md`). A package that changes how core itself works can
stop working, or give other results, with any release of core. The rules below refuse
that. `policyengine-core check-usage` finds what breaks them, in the source text and
without importing the package. Core declares the rules in
`policyengine_core/tools/_rules/shared_rules.toml`, and a package includes them by name
in its own `rules/registry.toml`: see "Including core's shared rules" in
`rules-registry.md`.

## What the command reads

```bash
policyengine-core check-usage policyengine_uk              # every finding
policyengine-core check-usage --base-ref origin/main       # what this branch adds
```

- With a folder, it prints every finding under a heading for each kind, and exits 1
  when there is one. It needs no registry. `docs/usage/check_usage.md` says what each
  kind holds, and what the command can't find.
- `--base-ref` reads each `[[include]]` of `check-usage` in the registry, and compares
  the package with what it was where the branch left the ref. It prints each rule's
  count on both sides, and exits 1 when a rule has more findings than there, or when
  an exception accepts nothing any more. It scans nothing when neither a Python or
  parameter file of the package nor the registry changed. `--root` names the repository's folder, if it
  isn't the current one or a folder above it.

Both versions of the package are compared with the core that is installed, so a newer
core adds no finding to a pull request. Tests are left out.

## Two lists that only shrink

`core.usage.replaced-methods` and `core.usage.swapped-functions` have
`only_shrinks = true` in core's shared rules. The check counts what the package has
before any exception accepts it, and fails when a pull request leaves more than the base
branch has. No exception row changes that. The message names what was added, and links
to this guide instead of printing a row.

- A replacement that only moves to another file, in a class of the same name, isn't
  added. Give its row the new path.
- Removing one and adding another in the same pull request leaves as many as before. If
  the removed one had a row, the check fails until the new one has a row in its place,
  and prints that row.
- A package that moves to another folder, or gets another name, is compared with what it
  was, when it is the only package that the pull request takes out of the registry or
  puts in. A class that moves to another package in the registry counts as added there.

## Accepting a finding

A package that starts to use the rules gives each finding that it has a row, so that the
list is in one file, with the reason for each. For a name in `core.usage.private-names`
that you can't avoid, add the row that the command prints, and say why:

```toml
[[include.exception]]
rule = "core.usage.private-names"
path = "policyengine_us/saved_values.py"
function = "is_saved"
finding = "simulation._fast_cache"
reason = "Core has no public way to ask whether a value is already calculated."
until = "Core has one (link to the issue)"
```

A row accepts one expression in one function or class, however often it is there. A
finding at the top of a file, outside any function or class, has a row without
`function`, which covers the whole file. When you remove a use of core, remove its row
too: the check fails on a row that accepts nothing, unless the base branch already has
that row and it accepts nothing there either.

## replaced-methods

`core.usage.replaced-methods`: a package's class doesn't define a method or a property in
place of a method or a private name of core's class, except a variable's `formula`
methods, `TaxBenefitSystem.preprocess_situation`, `Reform.apply` and `Dataset.generate`.
A replacement works only until core changes the method, or what calls it.

Declare what the package needs instead:

| What packages replace | Declare instead |
| --- | --- |
| `Variable.__init__`, to store values with about fifteen digits | `dtype = np.float64` in the variable's class |
| `Variable.default_array`, `Variable.check_set_value`, to refuse or fill in values | None yet |
| `TaxBenefitSystem.__init__`, to load variables and parameters | `entities`, `variables_dir` and `parameters_dir` in the system's class |
| `TaxBenefitSystem.__init__`, to change the parameters while it builds them | `parameter_steps`, `skipped_parameter_steps`, `first_parameter_instant`, `index_reading_day` and `tax_year` |
| `TaxBenefitSystem.__init__`, for another setting of the system | `parameter_aliases`, `removed_parameters`, `auto_carry_over_input_variables` and the other attributes that the class declares |
| `TaxBenefitSystem.modify_parameters`, `apply_reform_set`, `clone`, `load_variable`, `load_extension`, `add_abolition_parameters`, `neutralize_variable` | None yet |
| `TaxBenefitSystem.structural_reform_report` | None yet. Core's docstring asks for this method, and core plans to replace it |
| `Simulation.__init__`, for the system, data or period that it starts with | `default_tax_benefit_system`, `default_dataset`, `default_input_period`, `default_calculation_period` and `default_role` in the simulation's class |
| Any other method of `Simulation`, such as `calculate`, `set_input`, `get_branch`, `subsample` and `apply_reform` | None yet |
| The methods of `Parameter`, `ParameterNode`, `ParameterScale` and `ParameterNodeAtInstant` | None yet |

A declaration is a class attribute. For example, instead of a constructor that sets the
number type after core's own:

```python
class net_worth(Variable):
    value_type = float
    entity = Household
    definition_period = YEAR
    label = "net worth"
    dtype = np.float64
```

Where core has none yet, open an issue in core that says what the package has to change,
and why.

## swapped-functions

`core.usage.swapped-functions`: a package doesn't assign onto one of core's classes,
modules or functions, as `Simulation.clone = faster_clone` or
`setattr(Holder, name, function)` does. The assignment changes core for every package in
the process, also for those that never asked, and its effect depends on which package
was imported first.

| What packages swap | Do instead |
| --- | --- |
| A method of `Simulation`, `Holder` or `SimulationBuilder`, to change its result | What "replaced-methods" lists for it. Core has no declaration for most of them yet |
| A method of core's, to make it faster or to correct a bug | Change core |
| A function of `policyengine_core.tools.simulation_dumper` or of `policyengine_core.holders.helpers` | None yet |
| A method of core's, to count or time its calls | Core's tracer, or `Simulation.count_calculations` |

A test can swap a function of core's for its own length, with pytest's `monkeypatch`:
the rules leave out tests.

## private-names

`core.usage.private-names`: a package doesn't import, read, set or call a name of core's
that starts with an underscore, also not through `getattr` with the name as text. Core
renames and removes these names in any release, without a warning.

Look for a public name first: `docs/usage/public_modules.md` lists the modules, and the
page of each class in `docs/python_api/` its methods. When there is none, ask for one in
core. A row can accept a new use in the meantime, with an `until` that names the issue.

## core-internal-names

`core.usage.core-internal-names`: a package doesn't read, set or call a method or property
of core's classes that core marks `@internal`, also not through `super()`. Such a method
has no underscore because core's own classes call each other's. It isn't public, and core
changes or removes it in any release, without a warning.

Look for a public name first, and ask for one in core when there is none, as for a private
name. The [snapshot of core's names](https://github.com/PolicyEngine/policyengine-core/blob/master/policyengine_core/_public_names/public_names.json)
lists the marked ones under `core_internal`. A row can accept a new use in the meantime,
with an `until` that names the issue.

The check can't always tell what an object is. To find the calls that it misses, run the
package's tests with the environment variable `POLICYENGINE_CORE_WARN_INTERNAL_USE` set to
`1`: each then gives a `policyengine_core.CoreInternalUseWarning`. See `public-names.md`.

## deprecated-names

`core.usage.deprecated-names`: a package doesn't use what core has deprecated, such as a
name, an argument or a parameter key, and imports core's names from its public modules.
Core removes a deprecated name at least 90 days after the first release that warns
about it.

The message says what to use instead, from core's record of deprecated names, and so does
`policyengine-core check-usage <folder>` for each use that a package already has. Where it
says "no public path", core has no public name for what the package reads: ask for one in
core. This list doesn't only shrink, so a row can accept a new use until then.

In a parameter file, a row's `function` is the key that holds the deprecated one:

```toml
[[include.exception]]
rule = "core.usage.deprecated-names"
path = "policyengine_us/parameters/gov/census/spm/work_expense/weekly_amount.yaml"
function = "metadata"
finding = "uprating"
reason = "Its new form has four parts, which scripts/rewrite_uprating_metadata.py writes."
```
