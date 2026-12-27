# Formula Rules

Read this before writing or reviewing a formula, in core's country template or in
a country package, and before you add an exception to one of these rules.

A formula takes its inputs from the population and the parameters it is given, and
returns its result. The 14 rules below refuse everything else. `policyengine-core
check-formulas` finds what breaks them, in the source text and without importing the
package. Core declares the rules in `policyengine_core/tools/_rules/shared_rules.toml`,
and a country package includes them by name in its own `rules/registry.toml`: see
"Including core's shared rules" in `rules-registry.md`.

## What the command reads

```bash
policyengine-core check-formulas --package policyengine_uk         # every finding
policyengine-core check-formulas --base-ref origin/main            # what this branch adds
```

- `--package` prints every finding of all 14 rules in a package's folder, then each
  rule's count. It needs no registry, and exits 0.
- `--base-ref` reads each `[[include]]` of `check-formulas` in the registry and
  compares the package with what it was where the branch left the ref. It prints each
  rule's count on both sides, and exits 1 when a rule has more findings than there. It
  scans nothing when neither a Python file of the package nor the registry changed. In a
  branch that renames the package's folder, every finding counts as new.

It reads formula code, and nothing else in the package:

- each method named `formula` or `formula_<date>` of a class, including a class that a
  reform function defines, and a function that a class assigns to that name;
- each function of the package that one of those reaches by name, through imports
  inside functions too.

It leaves out `tests` folders, and functions that no formula reaches, such as those
that build the system, a dataset or a scenario.

It follows names, and doesn't run anything, so it misses some code. Don't use any of
these to get past a rule:

- a name built while the formula runs, such as `getattr(simulation, name)` with a
  variable;
- a method of an object that the formula builds, or that a class inherits;
- what a decorator does around a function;
- a formula assigned to a class from outside it (`tax.formula_2024 = rate`), or one that
  a call wraps (`formula = staticmethod(rate)`);
- a use of an undated parameter before the same name is given its date, except
  `values_list`;
- a change to a part of a simulation's or a module's object that the code took out
  first, as in `rates = CACHE[period]; rates[state] = 1`, or that a function was passed;
- a table that a module reads from a data file when it is imported;
- a copy of a current-law value kept as a parameter of its own.

A name that leads nowhere in the source text, such as a helper's argument when no call
shows what it is, counts as what it is called: `simulation`, `system`, `parameters` or
`holder`, or a name that ends in `_simulation`, `_system` or `_holder`, such as
`reform_system`. If such an argument is something else, annotate it with its class:
`parameters: DrawSettings`. A call that passes an attribute with another name, such as
`draw(record.draw_settings)`, shows that too.

## Accepting a finding

Change the formula to the accepted form if there is one. When there is a reason not to,
add the row that the command prints to the package's `[[include]]`, and say why:

```toml
[[include.exception]]
rule = "core.formulas.current-law"
path = "policyengine_uk/utils/labour_supply_responses.py"
function = "measurement_branches"
finding = "simulation.current_law_simulation()"
reason = "Shared helper. It recalculates current law with hours held fixed."
```

A row accepts one expression in one function, however often the function has it. Any
other expression in the same function is still reported. A finding at the top of a file,
such as an import, belongs to no function, so its row leaves `function` out and covers
the whole file.

## current-law

`core.formulas.current-law`: a formula that compares a reform with current law reads
current law through one call for each thing it can need. The simulation records each
of these calls, so a run shows which current-law values a formula read.

In a formula, with `simulation = person.simulation`:

| What you need | Use | Example |
| --- | --- | --- |
| A variable's value | `<entity>.current_law(variable, period)` | `person.current_law("income_tax", period)` |
| A parameter's value | `parameters.current_law(period)`, once core has it; until then, `simulation.current_law_system.parameters(period)`, as a temporary exception | `simulation.current_law_system.parameters(period).taxes.income_tax_rate` |
| Whether there is a reform to compare with | `simulation.compares_with_current_law` | `if not simulation.compares_with_current_law:` |

- The variable must declare `current_law_read = True`; otherwise the call
  raises `UndeclaredCurrentLawReadError`.
- Add an exception row for each parameter read through
  `simulation.current_law_system`, with `until` naming what ends it.
- Without a reform to compare with, the first two return the simulation's own
  values.
- A test reads current law with the same calls, for example
  `simulation.persons.current_law("income_tax", "2017-01")`. The command doesn't read
  tests, so check this when you review one.
- Don't keep a copy of a current-law value as a parameter. A reform or a change of the
  law leaves the copy behind, and the command can't see it.

A formula uses none of these:

| Refused | Example | Use instead |
| --- | --- | --- |
| `simulation.baseline`, also through `getattr` | `simulation.baseline.calculate("income_tax", period)` | `person.current_law("income_tax", period)` |
| `parameters.baseline`, also after a date | `parameters(period).baseline.taxes.income_tax_rate` | the parameter call above |
| a system's `.baseline` | `simulation.tax_benefit_system.baseline.parameters(period)` | the parameter call above |
| `simulation.supplied_current_law_value(...)` | `simulation.supplied_current_law_value("income_tax", period)` | the variable call above |
| `base_tax_benefit_system` and `default_tax_benefit_system_instance` | `simulation.default_tax_benefit_system_instance` | the parameter call above |
| an import of the package's own system | `from policyengine_us.system import system` | the variable or parameter call above |
| `simulation.current_law_simulation()`, or `simulation.current_law_system` for anything but the temporary exception above | `simulation.current_law_simulation().calculate("income_tax", period)` | the variable call above, or a shared helper |

Only a shared helper function may use the last two calls, and only to recalculate
current law with some inputs held fixed or to compare the two systems' variable
definitions. The package's registry names each such helper in an exception row.

**The package's own system.** Importing a country package builds one unreformed system
and keeps it in a module, such as `system = CountryTaxBenefitSystem()`. The command
finds that module, and each module that passes one of its names on, and reports each
import of such a name: at the top of a file with a formula, or in formula code. The
finding is the module and the name, such as `policyengine_us.system.system`, whatever
the file calls it. `from policyengine_us.system import *` is reported once for each such
name that a formula reads. A class passes, and so does a function that takes arguments. A
function without arguments is reported, because it can only return what the module holds.

## population-calls

`core.formulas.population-calls`: a formula gets another variable's value from the
population. `simulation.calculate` and its variants skip the population's own
conversion between entities and periods, and give a value for another simulation when
the formula holds one.

| Refused | Use instead |
| --- | --- |
| `person.simulation.calculate("income_tax", period)`, also as `calc` | `person("income_tax", period)` |
| `simulation.calculate_add("wages", period)` | `person("wages", period, options=[ADD])` |
| `simulation.map_result(values, "person", "household")` | `household.sum(values)` |

## branches

`core.formulas.branches`: a formula runs in one simulation. A branch, a copied system
or a second simulation repeats a large part of the calculation for each formula that
makes one, and values stored in one can reach another. The command reports
`get_branch`, `temporary_branch`, `.branches`, `.parent_branch`, a comparison with
`.branch_name`, `clone` or `deepcopy` of a simulation or system, a call that changes a
system such as `neutralize_variable`, and building a simulation or a system.

To get a tax with and without a credit, calculate both amounts as variables:

```python
def formula(tax_unit, period, parameters):
    tax = tax_unit("tax_before_credits", period)
    return tax - tax_unit("credit", period)
```

## stored-values

`core.formulas.stored-values`: what a holder has stored depends on what was calculated
earlier, so a formula that reads it can give two answers for the same inputs. The same
goes for `requires_computation_after`, which makes a variable depend on the order of
calculation. Ask for the value instead: `person("wages", period.last_year)`.

The command reports `get_array`, `get_known_periods`, `get_known_branch_periods`,
`stored_after`, `_memory_storage`, `_disk_storage`, `_fast_cache`, `_holders`, and a
class with a formula that sets `requires_computation_after`.

## state-outside-values

`core.formulas.state-outside-values`: an attribute that a formula writes on the
simulation, or a module's variable that it changes, passes information to later
formulas without a variable for it, and a copied simulation or a second one in the same
process keeps the old state. Return the value from a variable, and let the other formula
ask for that variable.

## parameters-argument

`core.formulas.parameters-argument`: the `parameters` argument holds the parameters of
the simulation that runs the formula, and core records what a formula reads through it.
Parameters reached through `simulation.tax_benefit_system` aren't recorded.

| Refused | Use instead |
| --- | --- |
| `person.simulation.tax_benefit_system.parameters(period)` | `parameters(period)` |
| a helper `def rate(person, period)` that reads them through the system | `def rate(parameters, period)`, called with the formula's `parameters` |

## dated-parameters

`core.formulas.dated-parameters`: a parameter has a value only at a date. A formula that
reads `values_list`, or goes through `children`, sees every date's value, so an
amendment for a later year changes the result for this one.

| Refused | Use instead |
| --- | --- |
| `parameters.gov.tax.rate.values_list[0].value` | `parameters(period).gov.tax.rate` |
| `for band in parameters.gov.tax.bands.children.values():` | the names of the bands, each read as `parameters(period).gov.tax.bands[name]` |

Taking a node further, as in `tax = parameters.gov.tax` and then `tax.rate(period)`, is
accepted, and so is passing it to another function, which is checked itself.

## formula-functions

`core.formulas.formula-functions`: a formula that runs another variable's formula as a
function, such as `income_tax.formula(person, period, parameters)`, skips that
variable's inputs, its `defined_for`, its dated formulas and any reform of it. Ask the
population for the variable. When two formulas share a calculation, move it to a function
that both call.

## variable-definitions

`core.formulas.variable-definitions`: a formula that asks how another variable is
defined, for example whether it is neutralised or has a formula, changes its result with
how a reform is written and not only with what the reform does. Ask for the variable's
value: a neutralised variable gives its default. To ask whether there is a reform, use
`simulation.compares_with_current_law`.

The command reports a system's `variables` and `get_variable`, a holder's `variable`,
`is_neutralized`, `is_input_variable` and `get_formula`, and two tax-benefit systems
compared or passed to one call.

## outside-data

`core.formulas.outside-data`: a figure in a data file, in the simulation's dataset or on
another attribute of the system can't be changed by a reform, and doesn't appear in the
parameters that a user can look up. Put it in a parameter, or in an input variable if it
differs between households.

## stores-values

`core.formulas.stores-values`: core stores a formula's result. A formula that calls
`set_input`, `put_in_cache` or `delete_arrays` changes what other formulas read, and the
order of calculation then decides the result. So does one that stores a partial input or
its mask, with `mark_supplied`, `set_input_mask` or `set_inputs_from_table`. Return the
value, and give each stored amount a variable of its own.

## growth

`core.formulas.growth`: a formula that divides an index's values at two dates grows a
value itself, where core already grows an input to later years by the variable's
`uprating`. The two can disagree about the index or the first year. The command reports a
product in which one parameter is multiplied at one date and divided at another, and the
private functions `_uprating_index_value` and `_latest_input_key`. Set `uprating` on the
variable. A formula that converts an amount into another year's prices needs an exception
row, with that as its reason.

## supplied-inputs

`core.formulas.supplied-inputs`: a result that depends on whether a value was supplied
differs between two households with the same values. The command reports
`get_input_periods`, `has_any_input`, `is_derived`, `input_variables`,
`get_input_variables`, `true_input_variables`, `_is_input` and `_user_input_keys`, and
the calls that say which records supplied a partial input: `supplied`,
`get_partial_input`, `get_partial_input_periods`, `get_input_mask` and `value_source`. It
also reports each call of a function that asks, because such a function passes the
answer on. A function asks if it does so itself or through other functions of its own
module; a call that reaches the question through a second module is reported there, not
at the formula. Read an input variable that says what the formula needs to know.

Core has no accepted call for this question yet, so a country package leaves this rule
out of its include until core has one.

## survey-data

`core.formulas.survey-data`: a result that depends on whether the simulation was built
from survey data (`is_over_dataset`, `built_from_dataset`) differs between one household
and the same household in a survey. The command also reports each call of a function that
asks, as for `supplied-inputs`. Give the survey's records an input variable that says what differs about them.

Core has no accepted call for this question yet, so a country package leaves this rule
out of its include until core has one.
