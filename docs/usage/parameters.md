# Writing parameters

**Parameters** are values that can change over time (but are the same for an entire country package, i.e. they can't be different for different entities). The `parameters/` folder of a country package contains the **parameter tree**, a tree of parameter nodes (objects that hold parameters as children) containing parameters or subnodes. A parameter node can be represented either as a folder, or a YAML file. Parameters are stored in parameter files. For example, a parameter tree might have the following structure in a country repo:

```{eval-rst}
.. code:: none

   parameters/
   ├── child_benefit/
   │   ├── basic.yaml
   │   ├── child.yaml
   |   ├── family.yaml
   │   └── index.yaml # Contains metadata for the child_benefit node.
   ├── income_tax/
   │   ├── basic.yaml
   │   ├── personal.yaml
   │   └── thresholds.yaml
   ├── national_insurance/
   │   ├── basic.yaml
   │   ├── employee.yaml
   │   └── thresholds.yaml
   └── universal_credit/
       ├── basic.yaml
       ├── child.yaml
       └── family.yaml
```

## Parameter values

Parameters are defined as a function of time, and are evaluated at a given instant. To achieve this, parameters must be defined with a **value history**: a set of time-dated values (where the value at a given instant is the last-set value before that instant). For example, the `child_benefit.basic.amount` parameter might have the following value history:

```yaml
values:
   2019-04-01: 20.00
   2019-04-02: 21.00
   2019-04-03: 22.00
   2019-04-04: 23.00
   2019-04-05: 24.00

```

## Reading parameters in a formula

A formula's third argument, `parameters`, gives the parameter tree's values on the first day of a period. It is a `FormulaParameters`, which a country package imports from `policyengine_core.country_api`:

```python
def formula(person, period, parameters):
    rate = parameters(period).taxes.income_tax_rate
    current_law_rate = parameters.current_law(period).taxes.income_tax_rate
    return person("salary", period) * (rate - current_law_rate)
```

- `parameters(period)` gives the values of the simulation's own tax-benefit system. In a simulation with a reform, those are the reform's.
- `parameters.current_law(period)` gives current law's values on the same day. It is the one way a formula reads a parameter's value under current law. In a simulation that doesn't compare with current law, such as one without a reform, it gives the same values as `parameters(period)`.
- Any other name is read from the simulation's own tree, so `parameters.taxes.income_tax_rate(period)` works too.

A traced simulation keeps the two kinds of read apart: `TraceNode.parameters` and `KeyRecord.parameter_paths` list what a formula read with `parameters(period)`, and `TraceNode.current_law_parameters` and `KeyRecord.current_law_parameter_paths` what it read with `parameters.current_law(period)`.

### Current law in a run that changes an index

Amounts and inputs often grow from an index, such as a price index or a wage forecast. Mark each such parameter with `index_parameter: true`:

```yaml
description: Consumer price index.
values:
  2025-01-01: 321.9
metadata:
  index_parameter: true
```

A run that changes a marked parameter compares its policy with current law grown the same way. Its current-law side has:

- the values that the run's reform sets on marked parameters, on the dates it sets them, with the later values of a change that states its `indexing`;
- current law's values of every other parameter;
- the amounts that grow or are calculated from the marked parameters, calculated again from those. A reform applied to a system that is already built calculates them again only if the system declares `recalculates_after_reforms` (see "Reforms applied to a system that is already built" below). In another system they stay as they were on both sides.

A reform's value is one set with `Parameter.update` or a reform dictionary. So is each value of a `values_list` that a reform assigns and that lacks a date the parameter had, if the reform is given when the system is built, or later to a system that declares `recalculates_after_reforms`. The current-law side doesn't take a change of another kind, such as an edit of the law's own values, the removal of its later ones, a value set together with `remove_after=True`, or another parameter put in the place of a marked one.

`parameters.current_law(period)`, `simulation.current_law_system`, `simulation.current_law_simulation()` and the branch named `baseline` all use this one system. Core builds it the first time something reads current law, as a copy, so the system that a country package's simulations share is never changed. A run that changes no marked parameter uses the shared system itself. If `simulation.apply_reform` changes a marked parameter later, current law takes the new values too: the next read builds a new current-law simulation from the run's inputs. What was set on the one before is lost, and code that kept it still has the earlier values.

Mark the parameters that a run changes, not what core works out from them: an index with `uprating` or `calculated` metadata is calculated again without a mark of its own, as long as the parameters it follows are marked. The mark counts on a parameter, or on a bracket's rate, amount or threshold. On a folder it has an effect only if the folder passes its metadata on with `propagate_metadata_to_children`. Core finds a marked parameter by its path, so a reform that removes a scale's bracket puts another bracket's values in its place. A simulation that a country package assigns to `simulation.baseline` keeps the system it was built with.

## Metadata

Each parameter (or parameter node) can also set **metadata**: data that describes the parameter, such as its name, description, and units. While the metadata for each parameter and node is freeform, using the schemas defined in `policyengine_core.data_structures` will ensure consistency between country packages, and better maintainability.

Here's an example metadata specification for the `child_benefit.basic.amount` parameter:

```yaml
description: The UK provides this Child Benefit per child.

metadata:
    label: Child Benefit
    period: year
    unit: currency-GBP
    reference: 
        - label: GOV.UK | Child Benefit
          href: https://www.gov.uk/government/publications/child-benefit-rates-and-thresholds/child-benefit-rates-and-thresholds
```

### Metadata in copies

`clone()` on a parameter tree, which `TaxBenefitSystem.clone()`, reforms and simulation clones use, gives every node, parameter, dated value and scale in the copy its own metadata dict. The values in that dict are the same objects as in the source. Setting, updating or removing a key changes only the tree it is made on. To change a nested value, such as one entry of a `reference` list, replace the key with a new value instead of editing the list or dict in place, which would change every copy that shares it:

```python
parameter.metadata["reference"] = [*parameter.metadata["reference"], new_reference]
```

In the tree of a system with a reform, a dated value is itself the law's until code reads or assigns `values_list`, `stated_values` or `values_before_steps` of its parameter, updates or prints the parameter, copies it with `copy.copy`, or compares it with another. The parameter then gets copies of its own, so what the code sets in place never reaches the law. Reading a value, as in `parameter("2026-01-01")`, makes no copy. A dated value set in place in the law's tree after the reform was applied shows in the reform's tree too, until that has its own copies. `Parameter.update` and assigning `values_list` don't show there.

The same holds within one tree: a dated value written in dictionary form (`value:`, with or without `metadata:`) holds its parameter's metadata values, and `propagate_parameter_metadata` gives a node's descendants the node's values.

## How a system's parameters are built

`TaxBenefitSystem.__init__` builds the parameters in named steps, in this order:

| Step | What it does |
|---|---|
| `load` | Reads the files in `parameters_dir`, and declares the old and removed paths (see [Renaming or removing a parameter](#renaming-or-removing-a-parameter)). |
| `match_variable_structure` | Adds the missing members of nodes broken down by a variable's values (`homogenize_parameter_structures`). |
| `propagate_metadata` | Gives the members of a node the metadata it passes on (`propagate_parameter_metadata`). |
| `interpolate` | Fills in the values between two dated values, where the metadata asks for it (`interpolate_parameters`). |
| `grow` | Adds values after the last one from an index (`uprate_parameters`; see [Uprating](#uprating)). |
| `propagate_metadata_again` | Passes metadata on once more, to what growth added. |
| `backdate` | Copies each parameter's first value to `first_parameter_instant`. Does nothing when that is `None`, the default. |
| `convert_to_tax_year` | Gives each parameter, on 1 January of each year, its value for the tax year with that number (see [Tax years](#tax-years)). Only in a system that declares `tax_year`. |
| `add_abolition_switches` | Adds a switch under `gov.abolitions` for each calculated numeric variable. |

After the last step, the build checks that the parameters fit the declared old and removed paths.

A country package changes the sequence with class attributes, instead of repeating it in its own constructor:

```python
from policyengine_core.country_api import ParameterStep, TaxBenefitSystem


def add_forecasts(system):
    system.parameters.add_child("forecasts", read_forecasts())


class CountryTaxBenefitSystem(TaxBenefitSystem):
    parameters_dir = PARAMETERS_FOLDER
    first_parameter_instant = "2015-01-01"
    parameter_steps = (ParameterStep("add_forecasts", add_forecasts, after="load"),)
    skipped_parameter_steps = ("add_abolition_switches",)
```

A step's function is called with the system. It changes `system.parameters` or replaces it. Steps that follow the same step run in the order they are declared.

### What happens when a reform is applied

A reform given to the constructor is applied once, to a clone of the built parameters. Then only what follows from its changes is worked out again: parameters grow again where the values they grow from changed, or where the index did.

The clone shares the law's dated values until code reads or changes them (see [Metadata in copies](#metadata-in-copies)). Of core's own steps, `match_variable_structure`, `propagate_metadata` and `propagate_metadata_again` run again only if they may have something to change:

- the reform added, removed, moved or replaced a member of the tree, changed a member's metadata, or asked for a parameter's interpolation again; or
- a node lacks a child that its `breakdown` asks for, or a member lacks metadata that a node passes on. The reform can cause this, with another variable for example. So can a change to the law's tree since the steps ran, such as loading an extension or a later step of the country's, and then every reform runs them again.

`interpolate` runs again then too, and if the reform changed a law value. Otherwise only the parameters whose dated values the reform reached are compared with the law's.

A country's own step doesn't run again, unless it is declared with `runs_again_after_changes=True`. Such a step follows `backdate` or a later step. A step that runs once can't change the same parameters after it: the build raises `ValueError`, since a reform would take that change back. The function takes the system and the paths of the parameters whose values changed, or `None` when the system is built. In a system that declares `recalculates_after_reforms`, it also runs after a reform applied to the built system:

```python
def round_to_cents(system, changed_paths):
    for parameter in amounts_to_round(system.parameters, changed_paths):
        ...


ParameterStep(
    "round_to_cents", round_to_cents, after="backdate", runs_again_after_changes=True
)
```

A step that follows `backdate` runs before `convert_to_tax_year`, and one that follows `convert_to_tax_year` runs after it. After a reform, each step that runs again gets the paths of the parameters whose values the reform changed, or an earlier step changed after it. It reads the other parameters as they are after every step. In a system with a tax year, that means converted to the tax year, even for a step that runs before the conversion: such a step can't read an unchanged parameter's values from before the conversion. What it writes from them is then converted again, so it can differ from the build's values, in years before the reform too, where the step reads those values on other days than the reading day, or writes a parameter marked `fiscal_year_blend` or `also_read_on`.

The function can write in any way: assign `values_list`, change a dated value in place, or call `Parameter.update`. What it writes counts as calculated. A reform's changes apply to the values from before such steps, which `Parameter.values_before_steps` gives, so the function always gets values it hasn't changed yet.

After a reform applied with `Reform(system)`, the function is called with another system of the country's class, which has the parameters and variables of the `Reform`. Core takes `system.parameters` back from it, and nothing else that the function sets on it. Everything else on that system is the original system's: an attribute that the reform sets on itself isn't there, and what the function adds to a list or a dictionary of the system reaches the original system.

A reform can also change parameters without `Parameter.update`. Its edits are read date by date, whether it makes them before or after a call of `update`:

- Setting a law value in place, adding a dated value to `values_list`, and changing the `uprating` or `interpolation` metadata change the law's values. What follows from them is worked out again.
- Setting a calculated value, or a value the reform gave, in place is a reform's change, from its date to the next dated value. So is adding a dated value on a day that a change of the reform already covers.
- Assigning a `values_list` that lacks a date the parameter had replaces all its values with the reform's. Each value in the list applies from its date to the day before the next one, and the last one from then on, so growth and interpolation don't replace them. The first one is copied to earlier dates, as the law's first value is. A value that a step which runs again wrote, and that the list keeps, stays the same when the step runs again.

A simulation given the reformed system and the same reform doesn't apply it again. There are two exceptions. A reform that reads `self.simulation` applies to each simulation as well (see [the reforms notebook](reforms.ipynb)), and so do the reforms after it in a tuple, so that they still apply last. A reform dictionary whose content has changed since applies again.

### Tax years

A country whose tax year doesn't start on 1 January declares it, and core gives each parameter its value for each tax year:

```python
from policyengine_core.country_api import TaxBenefitSystem, TaxYear


class CountryTaxBenefitSystem(TaxBenefitSystem):
    tax_year = TaxYear(
        starts=(4, 6), read_on=(4, 30), folders=("gov",), years=(2015, 2041)
    )
```

The step `convert_to_tax_year` then writes, on 1 January of each year, the value in force on the reading day of the tax year with that number. Here tax year 2026 runs from 6 April 2026 to 5 April 2027, and its reading day is 30 April 2026. An allowance that rises from 26.05 to 27.05 on 6 April 2026 reads 27.05 for 2026, as a formula for 2026 reads it, where it would read 26.05 without the declaration:

```yaml
values:
  2025-04-06: 26.05
  2026-04-06: 27.05
```

| Read | With the tax year | Without it |
|---|---|---|
| `parameter("2026-01-01")`, and a formula for 2026 or January 2026 | 27.05 | 26.05 |
| `parameter("2026-12-31")` | 27.05 | 27.05 |
| `parameter("2025-12-31")` | 26.05 | 26.05 |

- `named_after`: `"start"`, the default, numbers a tax year by the calendar year it starts in. `"end"` numbers it by the year it ends in: with `TaxYear(starts=(7, 1), read_on=(7, 1), named_after="end")`, 2026 is the tax year from 1 July 2025 to 30 June 2026.
- `folders`: the paths of the folders whose parameters follow the tax year. The others keep their values on their own dates. `None`, the default, is every parameter. A folder that holds no parameter, such as a misspelt one, raises `ValueError` when the system is built.
- `years`: the first and the last year that always get a value of their own, whether or not the value changes in them. The years that a dated value affects are added, from the first year on, and the values before the first year stay as they are. Without it, only the years that a dated value affects get a value.

Three keys of a parameter's metadata change what the step writes for it:

| Key | The parameter's value for a year |
|---|---|
| `fiscal_year_blend: true` | The average of its values over the tax year's days, each weighted by the days it applies. Where a value in the tax year is missing or isn't a number, the reading day's value. |
| `preserve_calendar_dates: true` | Nothing is written: its values keep their own dates. |
| `also_read_on: "10-06"` | The reading day's value, or the average with `fiscal_year_blend`, and also, from 6 October to the end of the year, the value in force on 6 October, where that differs. The next year reads its own value again from 1 January. |

A reform's changes apply to the values from before the conversion, and the step runs again for the parameters whose values changed (see [What happens when a reform is applied](#what-happens-when-a-reform-is-applied)). So a reform of `2026-04-06.onward` changes tax year 2026 and the later ones. This holds for a reform given to the system when it's built. A reform applied to a system that is already built, with `Simulation.apply_reform` for example, is converted only if the system declares `recalculates_after_reforms` (see [Reforms applied to a system that is already built](#reforms-applied-to-a-system-that-is-already-built)). Otherwise its values keep their own dates, and a value from 6 April 2026 is read from tax year 2027. For a formula that needs them, `TaxYear.value_for(parameter, year)` gives the value that stands for a tax year, worked out from those values, and `TaxYear.period(year)` the tax year's days.

Every parameter's values are worked out before any is written. A parameter whose tax years need a day after 31 December 9999 raises `ValueError`, and leaves every parameter as it was. The tax year is separate from `index_reading_day`, the day on which an index is read while a value grows.

### Where a value comes from

Each dated value in `Parameter.values_list` has a `source`, a `ValueSource`. On a day that several could give, a parameter reads, in this order:

1. `REFORM`: a reform's value, inside its own dates.
2. `LAW`: a value stated in a parameter file, or written before a reform was applied. It applies until the next law value.
3. `CALCULATED`: a value after the last law value, worked out by growth. Interpolated values, and those written by a step declared with `runs_again_after_changes=True`, have this source too.
4. `BACKDATED`: the first law value, copied to an earlier date.

So a reform value for 2028 doesn't stop 2026 and 2027 from growing, and after a range ends the parameter reads what it would have read without the reform. `Parameter.stated_values` gives the law's own values, and `Parameter.reform_values` the reform's changes.

Core marks a system's own tree when a reform applies: `apply_reform_set` and `Simulation.apply_reform` call `TaxBenefitSystem.record_reform_writes()`. A country package whose system keeps its tree elsewhere than in its `parameters` attribute, or shares it with other systems, overrides that method to name the tree the reform writes to:

```python
class CountrySystem(TaxBenefitSystem):
    def record_reform_writes(self, tree=None):
        super().record_reform_writes(self.kept_tree if tree is None else tree)
```

If the system declares `recalculates_after_reforms`, core also notes the tree's version the first time it is named while a reform applies, and compares it once the reform has applied. So a system that copies its tree when a reform first reads it can leave the method as it is, and call `self.record_reform_writes(copied_tree)` as it makes the copy, before the reform writes to it. It can call it again at each read. Core doesn't see a tree that a reform then assigns to `parameters` and doesn't read again, so refuse one.

`parameters.baseline` is deprecated, and warns with `CoreDeprecationWarning`. Without a child of that name, core makes a copy of the law's parameters when it is read. Read `system.parameters` of the system without the reform instead.

### Parameter changes

`Reform.from_changes` makes a reform from `ParameterChange` records:

```python
from policyengine_core.country_api import ParameterChange, Reform

reform = Reform.from_changes(
    [
        ParameterChange("taxes.income_tax_rate", "2026-01-01", value=0.2),
        ParameterChange("benefits.basic_income", "2026-01-01", "2027-12-31", value=800),
    ]
)
```

A path can be an old one that the country declares. The dates are full dates, and both the first and the last day are included. A change with no end date keeps its value on every later day, and doesn't grow. Where two changes cover the same day of a parameter, the later one in the list applies.

### Reform dictionaries

`Reform.from_dict` makes the same changes from a dictionary, which maps each parameter's path to its values by date key. `parameter_changes_from_dict` is the conversion it uses, and it is public:

```python
from policyengine_core.country_api import (
    parameter_changes_from_dict,
    separate_overlapping_changes,
)

changes = parameter_changes_from_dict(
    {
        "taxes.income_tax_rate": {
            "2026-01-01.onward": 0.2,
            "2028-01-01.2028-12-31": 0.25,
        }
    }
)
```

The changes come in the order they apply: each parameter's by their first day, and those that start together as they were given. The conversion doesn't look a path up in a parameter tree. Applying the reform does, and raises an error for a path that doesn't exist.

- **Ranges that don't overlap:** `separate_overlapping_changes(changes)` rewrites one parameter's changes so that each day has one. Here it gives 0.2 for 2026 and 2027, 0.25 for 2028, and 0.2 from 2029. An indexed value that resumes goes on growing as if nothing had interrupted it: its `indexing` states the amount and the years it grows from, and its `value` is that amount, not the value on its first day.
- **Other meanings for some keys:** pass `read_period_key=`, a function that takes a key and its path and returns the first and the last day, with `None` for no end date. It can call core's own `read_period_key` for the keys it doesn't read itself. The key is `None` for a value given with no key.
- **A reform's changes:** `Reform.parameter_changes` gives the changes of a class made by `from_dict` or `from_changes`. It is `None` on any other reform class, and on a subclass with an `apply` of its own. A class made by `from_dict` converts its dictionary at each read, so reading its changes raises an error if a key can't be read.
- **Errors:** a dictionary or key that can't be read raises `ReformDictionaryError`, a `ValueError`. For a key, it names the parameter's path, the key and the two forms to use.

Write a key as `YYYY-MM-DD.YYYY-MM-DD`, or as `YYYY-MM-DD.onward` for a value with no end date. Core reads other forms too, but policyengine-uk and .py (the `policyengine` package) read some of them differently or not at all. The last column says which forms a later release of core will warn about before it stops reading them. The packages' readings are those of policyengine-uk 3.26 and `policyengine` 6.31.

| Key | In core | In a UK reform dictionary | In .py | Will warn |
|---|---|---|---|---|
| `2026-01-01.2027-12-31` | The first day to the last | The same | The same | No |
| `2026-01-01.onward` | From that day, with no end date | Refused | Refused | No |
| A range that ends on or after 2100-12-31 | From the first day, with no end date | From the first day to the last | From the first day to the last | Yes |
| `2026-01-01` | From that day, with no end date | That day only, on the parameter's yearly values, or calendar year 2026 for a parameter with calendar-year values | From that day to the day before the next value starts | Yes |
| `2026-01` | From 1 January 2026, with no end date | That month only, on the parameter's yearly values | Refused | Yes |
| `2026` | From 1 January 2026, with no end date | The fiscal year from 6 April 2026, or calendar year 2026 for a parameter with calendar-year values | Refused | Yes |
| `year:2026:5`, `month:2026-01:3` | The five years 2026 to 2030, the three months January to March | The same | Refused | Yes |
| `ETERNITY` | All time | Refused | Refused | Yes |
| A value with no key | 2000 to 2099 | From 1 January 2023 in `Simulation(reform=...)`, 2000 to 2099 in `Scenario(parameter_changes=...)` | From 1 January of the simulated year | Yes |

A key's value can also be `{"value": …, "indexing": {…}}` (see [Indexed reform values](#indexed-reform-values)). Months and days have two digits, and core refuses any other key. policyengine-uk reads a class made by core's `Reform.from_dict` by core's meanings, not those of its own dictionaries, except that policyengine-uk 3.26 refuses `onward` there too.

## Renaming or removing a parameter

Reforms, saved policies and formulas in other packages name a parameter by its path, so moving or deleting its file breaks them. A country package keeps them working by declaring the change on its system class:

```python
class CountryTaxBenefitSystem(TaxBenefitSystem):
    parameter_aliases = {
        # old path: current path
        "gov.example.rates.main": "gov.example.income_tax[1].rate",
        "gov.example.labor_supply": "gov.example.labour_supply",
    }
    removed_parameters = {
        # removed path: what to do instead
        "gov.example.age.male": "Change gov.example.age.by_birth_date instead.",
    }
```

An old path can stand for a parameter, a scale, a value of a scale's bracket or a folder. An old path of a folder reaches everything below it. Every read and write of an old path reaches the current parameter: `get_child`, `get_parameter`, attributes of the tree, attributes and items of the tree at an instant, `update`, reform dictionaries, a change's `indexing`, and `uprating` and `calculated` metadata. A trace records the current path. If a reform dictionary changes one parameter by two paths, the changes apply as if they were given for one path: in order of start date, and in the order given where they start together. A value given with no date replaces what was given before it. `ParameterChange` records apply in the order given, whichever path each names.

Reading or changing a removed path raises `RemovedParameterError`, with the text "The parameter gov.example.age.male has been removed. Change gov.example.age.by_birth_date instead." It is both a `ValueError` and an `AttributeError`, so code that catches either still does. A removed path can be a folder that still holds parameters, which are read as before. `get_child`, `get_parameter` and a reform dictionary raise for the path itself. Reading it as an attribute, or at an instant, returns the folder, and calling `update` on that raises.

Neither kind of path is in the tree. `children`, `get_descendants()`, iterating over a node at an instant, and reading one by an array of names all leave them out.

`resolve_parameter_path(system, path)`, from `policyengine_core.country_api`, returns the current path of an old one, and any other path unchanged. It raises `RemovedParameterError` for a removed path.

A system that sets `parameters_dir` on its class checks its declarations when it is built, after its own `parameter_steps` and before a `reform` is applied. So an old path can stand for a parameter that a step adds. A system that calls `load_parameters` itself calls `check_parameter_paths(system)`, from `policyengine_core.parameters`, once its parameters are complete. The check raises a `ValueError` that lists every declaration that can't work:

- an old path that is still in the parameters, or a removed one that still names a parameter
- an old path that stands for a path that is not in the parameters, is removed, or is itself an old path. A bracket is given by its place, as in `rates[1].threshold`, and not as `rates[-1]`.
- an old or removed path in a copy of the parameters that the country keeps in the tree, such as `current_law.gov.example.old`. A copy has the declared paths itself.
- an old or removed path in a folder that is not in the parameters. An attribute read such as `rates.main` starts in that folder, so keep it, with only a `README.md` if it holds no parameter now. When a whole folder is gone, declare the folder's own path. When the folder is itself declared as an old path, declare the path in the current folder.
- an old or removed path that names a scale's bracket or a value of one, such as `rates[7].rate`

## When two brackets start at the same amount

A reform can close a band by moving one bracket's threshold onto another's. For example, setting the UK basic rate limit to £0 leaves no income in the 20% band. The 40% rate then applies from the first pound of taxable income. Thresholds that meet through uprating or rounding follow the same rules.

The bracket with the higher threshold in the file on that date applies. For a scale built in code, compare the thresholds it was built with; if two brackets were built with the same threshold, the one listed later applies. The same goes for file brackets that both start at `.inf`. This holds for rates and for `single_amount`. Marginal amounts add together. Average rates raise an error, because Core cannot interpolate between two rates at one threshold.

A closed band has no width, but it keeps its place. Code that reads thresholds and rates by position still finds every bracket:

```python
scale = parameters("2026-01-01").gov.example.income_tax  # its second threshold is now 0
scale.thresholds  # [0, 0, 125_140]
scale.rates  # [0.2, 0.4, 0.45]
```

`thresholds` and `rates` are in the order the rates apply, which is not the order in the file once a reform moves a threshold past another. To read a bracket by its place in the file, use `brackets`. It holds the `threshold`, `rate`, `amount`, `average_rate` and `base` that each bracket has on the date, and `None` for one it doesn't have:

```python
scale.brackets[1].threshold  # 0
scale.brackets[1].rate  # 0.4
```

`brackets` keeps what the parameters gave. Changing the scale you read, with `add_bracket` or `multiply_rates` for example, does not change it.

Thresholds of `-.inf` follow the same rules. Brackets at `.inf` are retired, so they need no order: Core merges them into one.

If a parameter file itself repeats a threshold below `.inf`, and both brackets have a value on a date, reading the scale for that date raises an error.

## Uprating

A parameter's `uprating` metadata extends its values with another parameter, the index, such as a price index. When a tax-benefit system builds its parameters, core adds values after the parameter's last law value, each the index's growth times an earlier amount. Growth never changes a law value, so a new law value always replaces a grown one. An index can itself grow with another index; core calculates it first, and refuses a cycle with an error that names the parameters in it.

An index of 0 on a date that an amount other than 0 grows from or to raises an error, which names the parameter, the index and the year.

The short form names the index alone. The parameter then gets a value on each date the index has one after the parameter's last law value, with no rounding:

```yaml
metadata:
  uprating: gov.example.price_index
```

### The four parts of a rule

A rule states up to four parts. Only `index.parameter` is required, and core refuses a key or a choice that isn't listed here, with an error that names the parameter and its file.

```yaml
metadata:
  uprating:
    index:
      parameter: gov.example.price_index
      read:
        month: 9
        day: 1
        years_before: 1
      values_start:
        month: 4
        day: 6
    grow_from: previous_value
    rounding:
      type: nearest
      interval: 5
      halves: up
    limits:
      minimum: previous_value
```

This parameter gets a value on 6 April of each year: the last law value times the index's growth between the Septembers before the two years, rounded to the nearest 5, and never below the year before's value.

| Part | Key | Choices | When left out |
|---|---|---|---|
| `index` | `parameter` | The path of a parameter | Required |
| `index` | `read` | `month`, `day` and `years_before` (0 or more): the value for year Y takes the index's value on that day of year Y − `years_before` | The parameter gets a value on each of the index's own dates |
| `index` | `values_start` | `month` and `day`: the day of the year on which each value starts. Only with `read` | 1 January |
| `grow_from` | one choice | `previous_value`: the last law value, times the index's growth since its date. `previous_rounded_value`: the value before, as rounded, times the index's growth since that value's date. `base`: a fixed amount (see below) | `previous_value` |
| `rounding` | `type`, `interval` | `nearest`, `upwards` or `downwards`, to a multiple of a positive number | No rounding |
| `rounding` | `halves` | With `nearest`, an exact half goes `up`, or to the `even` multiple | `up` |
| `rounding` | `applies_to` | `amount`, or with `base` also `increase`: the increase over the base amount is rounded, then added | `amount` |
| `limits` | `minimum` | `previous_value`: never below the value before. `base`, only with `grow_from.base`: never below the base amount. A limit applies after rounding | No limit |

`read: {}`, or a `read` without its month or day, takes the missing ones from the tax-benefit system's `index_reading_day`, which is 1 January unless a country package sets it. No day may be 29 February, which most years don't have.

**The years that get a value.** Without `read`, they are the index's own dates. With `read` and `values_start`, the last is the latest year whose reading day is on or before the index's last own date. With `read` alone, values go up to the calendar year of the index's last own date. The last value then holds for every later date. Where a reform sets the index, the value it sets counts on each of the law's own dates of the index too, so the parameter has as many values as without the reform.

**Arithmetic.** A rounded value is calculated exactly, in rational arithmetic on the decimals that the amount, the index's values and the interval print as. A 40% rise on \$1,400 is exactly \$560, though floats give 559.9999999999998, so rounding down to \$10 keeps all of it. Core doesn't guess an index's precision or move an amount onto a nearby boundary: an index value of `100.69999999999999` is below `100.7` and can round to a lower amount. Without rounding, the value is the amount times the ratio of the two index values as floats. An infinite amount, such as a scale's `-.inf` lowest threshold, stays infinite.

### Growth from a base amount

Some statutes index a fixed base amount and round the increase rather than the increased amount. 26 U.S.C. 63(c)(7)(B)(ii), for example, increases the \$23,625 head-of-household standard deduction by the cost-of-living adjustment since 2024 and rounds that increase down to a multiple of \$50:

```yaml
metadata:
  uprating:
    index:
      parameter: gov.example.price_index
    grow_from:
      base:
        period: 2025
        value: 23_625
    rounding:
      type: downwards
      interval: 50
      applies_to: increase
    limits:
      minimum: base
```

Each value after the last law value, and after the base period, is then

```none
value(t) = base + round(base × (index(t) / index(base.period) − 1))
```

- `base.period` is a year, such as `2025`, or a date, such as `1997-01-01`. It names the base in the index's own periods, since core reads the index there. Where the index's value for period `Y` measures calendar year `Y − 1`, as in the example above, a statute's base year `Y − 1` is `period: Y`. With `read`, a year is one that a value starts in, and the index is read for it as for any other.
- `base.value` defaults to the parameter's own value at `base.period`. When the parameter has a value there, a stated `base.value` must match it to one part in a billion, which catches a period one year off. State it when the parameter has no value at the base period, such as a 1997 base for a parameter whose history starts later.
- `base.first_year` is the first year that gets a value, for an amount that a statute holds until then.
- `limits.minimum: base` keeps every value at or above the base amount. Statutes that add "the percentage (if any) by which" an index exceeds its base-year level say so; 26 U.S.C. 1(f)(3), which sets the cost-of-living adjustment in the example above, is one.

Rounding the increase and rounding the amount give different values. A rounded amount is a multiple of the interval. A rounded increase leaves the base plus a multiple of it, and a base off the interval's grid stays off it. Rev. Proc. 2026-35 prints two 2027 amounts of this kind:

- Section 3.15 sets the head-of-household standard deduction at \$24,925: the \$23,625 base plus \$1,300, a multiple of \$50. \$24,925 is not.
- Section 3.29 sets the long-term care premium limit for ages 41 to 50 at \$945: the \$375 base in 26 U.S.C. 213(d)(10)(A) plus \$570, an increase that section 213(d)(10)(B)(i) rounds to the nearest \$10. \$945 is not a multiple of \$10.

Growth from a published, rounded value also carries its rounding forward. Take a \$2,000 base, an increase rounded down to \$100, and an index 4.9% above its base level in year 1 and 10% above it in year 2. The year-1 amount is \$2,000, since \$98 rounds down to \$0. The base gives \$2,200 for year 2. The year-1 amount gives \$2,000 × 1.10 / 1.049 = \$2,097.24, which rounds down to \$2,000.

### Calculated parameters

A parameter whose values the four parts can't state names a function in `calculated` metadata, in place of `uprating`:

```yaml
metadata:
  calculated:
    function: policyengine_example.parameter_calculations.indexes:average_of
    inputs:
      - gov.example.price_index
      - gov.example.earnings_index
    arguments:
      weight: 0.5
```

```python
def average_of(inputs: CalculationInputs) -> dict[str, float]:
    weight = inputs.arguments["weight"]
    averages = {}
    for path in inputs.parameters:
        for entry in inputs.input_values(path):
            prices, earnings = (inputs(name, entry.date) for name in inputs.parameters)
            if prices is not None and earnings is not None:
                averages[entry.date] = weight * prices + (1 - weight) * earnings
    return averages
```

Core calls the function with a `CalculationInputs` once every input has its values, and the function returns the parameter's values by date. They fill the dates on which the parameter has no law value, between two law values too; a law value of `null` counts as none, so where the function returns nothing for its date either, the value before it goes on. A function that combines inputs should return a value for the dates of each of them, as this one does: with the dates of the prices alone, it would miss a change in earnings between two of them. An input has no value before its first one, which can be after another input's, as when a reform changes one input from an earlier date. A value for all time has the date `0000-01-01`. A function can read an input on it and return a value for it, but `datetime.date` doesn't accept it. The function can read:

- `inputs(path, instant)`: the value of a declared input on a date.
- `inputs.input_values(path)`: every dated value of a declared input, newest first, each with its `date`, `value`, `metadata` and `source` (the law, a reform or a calculation). Where a reform changes the input, its values take the place of the law's, on the law's dates too.
- `inputs.law_values(path)`: the input's law values alone, with none of a reform's changes.
- `inputs.own_values`: the parameter's own law values.
- `inputs.own_changes`: a reform's changes to the parameter itself, as `ParameterChange`s in the order they apply, and empty without a reform.
- `inputs.arguments`: the settings under `arguments`.

A reform that changes an input, or the parameter itself, runs the function again. The reform's changes to the parameter then apply on top of what the function returns, as they apply on top of law values. So a function reads `own_changes` only to have the values after a change follow it, as where next year's threshold is indexed from the one a reform sets. Go by the value in force on a day, not by the days on which changes start: the same reform can come as changes that overlap or as [ranges that don't](#reform-dictionaries), which start on other days.

The function must be in the country package that owns the parameter's file, or in core's own `policyengine_core.parameters.calculations`, so that loading a parameter file can't run other code. A parameter can't have `calculated` together with `uprating` or `interpolation` of its own, and its function takes the place of either one that its scale, bracket or folder gives it.

Core has one function, `grow_at_own_rate`, which keeps a parameter growing at its own last yearly rate:

```yaml
metadata:
  calculated:
    function: policyengine_core.parameters.calculations:grow_at_own_rate
```

### Growth and reforms

A reform changes the days its own dates cover. Growth starts from the law's values, so the other years stay as they are. Take the head-of-household example and a reform that sets \$30,000:

- For 2026 only (`2026-01-01.2026-12-31`), 2027 is \$24,925, as without the reform.
- From 2026 with no end date (`2026-01-01.onward`), every later year is \$30,000, unless the reform states how the value is indexed (see below).
- For 2025 only (`2025-01-01.2025-12-31`), the base period's year, 2026 and 2027 still follow from the law's base of \$23,625.

A reform that changes an index also changes the grown values, calculated parameters and indexed values that use it, and a reform that changes an input runs the functions that read it again. That holds for a reform given when the system is built, as in `CountryTaxBenefitSystem(reform=...)`, or by a simulation that builds its own system. For any other, see the next section.

Calling `uprate_parameters` on a tree of your own is different: a value written with `Parameter.update` counts as the law's there, so a base left out of the metadata follows it, and one that contradicts a stated `base.value` raises an error.

### Reforms applied to a system that is already built

Four things give a reform to a system that is already built: `Simulation.apply_reform`, `TaxBenefitSystem.apply_reform_set`, `Simulation(tax_benefit_system=..., reform=...)` and `Reform.from_dict(...)(system)`. What follows from the reform's changes then moves only if the system's class declares it:

```python
class CountrySystem(TaxBenefitSystem):
    recalculates_after_reforms = True
```

Take an amount of \$1,000 in 2026 that grows with an index, which goes from 100 in 2026 to 120 in 2027. A reform sets the index to 240 in 2027:

| The reform is given | The amount in 2027 |
|---|---|
| when the system is built | \$2,400 |
| later, to a system that declares `recalculates_after_reforms` | \$2,400 |
| later, to any other system | \$1,200, as without the reform |

In a system that doesn't declare it, such a reform sets only its own values, and the years after them that it indexes. Core 4.0.0 recalculates in every system, and doesn't read the attribute.

Core does this work once, after the whole reform or tuple of reforms has applied. So a reform in a tuple reads an amount as it was before the changes of the others. Apply them one after the other if it needs the amount that follows from those. A simulation, or a branch with a system of its own, that a reform makes while it applies keeps such earlier amounts. A reform that writes no parameter costs nothing more.

Core finds the changes that `Parameter.update` and reform dictionaries record in the system's own parameters, and a new `values_list` that lacks a date. What follows from any other edit can be missing, so give a reform when the system is built if it does something else, such as:

- it assigns a `values_list` that has every date the parameter had, or adds a value to the list that is there. Core finds one that lacks a date;
- it replaces a scale's `brackets`, or adds to them, or puts another parameter in a parameter's place;
- it calls `update` with `remove_after=True`;
- it changes a dated value in place, as in `values_list[0].value = 240`, or a parameter's `metadata`;
- it adds a parameter or a folder, or loads or makes a new parameter tree. What it adds can lack its own growth and interpolation, the settings that its folder passes on, a value from `first_parameter_instant`, and what the country's steps write;
- it adds a variable with a formula, or gives an input variable one. The variable then has no switch under `gov.abolitions`;
- it changes the possible values of a variable that a folder of parameters is broken down by.

Two combinations of reforms can also give other results than a build:

- one sets a parameter to the very value that a step which runs again gives it, and another changes that parameter, or its index. The build compares the end result with the law, and a later reform is compared with what the parameter held before it. Either way can leave the step out where the other runs it;
- one changes a parameter, and a later one sets the law's value again. A function that calculates a parameter from it and reads its `source` then gets `REFORM`, where the build may not run the function again.

The work can raise an error, as a build does: an index of 0, for example, raises `ValueError: Failed to uprate gov.example.benefit (in …): Cannot uprate a nonzero amount: the index gov.example.price_index is 0 in 2027.` The parameters then have the values that the reform set, and all others as they were before it. Anything else that a country's step changed before the error, such as `metadata`, stays changed. Build a new system and a new simulation after an error.

### Indexed reform values

A reform can state how a value grows after the year it starts:

```python
reform = {
    "gov.example.standard_deduction": {
        "2026-01-01": {
            "value": 18_000,
            "indexing": {
                "index": {"parameter": "gov.example.price_index"},
                "grow_from": {"base": {"period": 2026, "first_year": 2027}},
                "rounding": {"type": "downwards", "interval": 50},
            },
        }
    }
}
```

The value for 2027 is \$18,000 times the index's growth from 1 January 2026 to 1 January 2027, rounded down to a multiple of \$50. Growth ends where a range such as `2026-01-01.2029-12-31` ends. `ParameterChange` takes the same rule: `indexing=UpratingRule.from_dict({...})`.

`indexing` takes the four parts, with other defaults than a file's rule:

- `index.parameter` is `current_law`: the value grows as the parameter's own current-law values do, even where the reform also changes their index.
- `index.read` is always yearly, on the system's `index_reading_day`.
- `grow_from` is a `base`, whose value is always the one the reform sets, at the year the change starts. `first_year` is the year after. A base that states its `value` and `period` can have an earlier `first_year`: the value has then already grown by the day the change starts. `separate_overlapping_changes` writes such a base for an indexed value that resumes after another one.
- `rounding` has the `type` and the `interval` that the parameter's own file states, but not its `halves` or `applies_to`. Without them it is to the nearest whole number, or cent for a value with cents.

An index that names a parameter reads the values that the reform gives that parameter. Where the index has no value on the date growth is measured from, the reform's value stays fixed. An index of 0 raises an error, as it does for a value in a file. With `current_law`, a value that current law has at 0 on that date stays fixed too, and a later 0 in current law makes the reform's value 0.

### Older forms

Core still reads the forms of `uprating` metadata it had before the four parts, each with the values it always gave. They are deprecated: a system build that meets one gives a deprecation warning, and logs the number of files and the first five paths. `python scripts/rewrite_uprating_metadata.py <folder>`, in core's repository, writes them in the four parts and keeps their comments; `--check` only lists the files it would change.

| Older form | Read as |
|---|---|
| `parameter: <path>` in a mapping | `index.parameter`, with `grow_from: previous_value` |
| `rounding: {type: nearest, …}` without `base` | The same, with `halves: even` |
| `rounding: 0.01`, a bare number | `type: nearest` with that `interval` |
| `start_instant` | `grow_from.base.period`, with no `value` |
| `at_defined_interval` | `index.read` from `start` and `end`, `index.values_start` from `enactment`, and `grow_from: previous_rounded_value` |
| `rounding.carry_unrounded: true` with `at_defined_interval` | `grow_from: previous_value` |
| `base` | `grow_from.base`, with `rounding.applies_to: increase` |
| `base.floor: true` | `limits.minimum: base` |
| `parameter: self`, or `uprating: self` | `calculated`, with `grow_at_own_rate` |

The script leaves a block as it is, and gives the reason, where the four parts would give other values:

- a cadence with a first date (`effective`), of months or days, over more than one year, or whose dates fall on other days in some years, such as one that reads the index on 28 February for a value from 1 July
- a cadence on a parameter that ends with more than one `null`
- a `start_instant` between the parameter's own law values, or after its last value ended
- `parameter: self` with `at_defined_interval` or `start_instant`, or beside `interpolation`
- `base.floor` with a base amount below 0

It also leaves a block in braces that has a comment inside them, a block with a setting written as a block of text (`|` or `>`), a block that shares its text with another through a YAML anchor, and a block of growth from a base or a `start_instant` that no parameter of its file takes.

An older form without `base` multiplies floats and then rounds, except where its interval is a fraction. A product a little above or below an exact multiple of the interval can then round to another multiple than the four parts give.

The script reads one file at a time, so it doesn't see the index, or the metadata that a folder's `index.yaml` passes on to the parameters in other files. Where a folder passes on `uprating` or `interpolation` to a parameter with `uprating: self`, the rewritten `calculated` takes their place and gives other values, so check those parameters by hand. A rewritten cadence raises an error where the index starts after the parameter's last value, for which the older form added no values. Values can also differ where the index is `null` or infinite on a date.

### Metadata for parameters

```{eval-rst}
.. autoclass:: policyengine_core.data_structures.ParameterMetadata
    :members:
```

### Metadata for parameter nodes

```{eval-rst}
.. autoclass:: policyengine_core.data_structures.ParameterNodeMetadata
    :members:
```

## Specifying references

```{eval-rst}
.. autoclass:: policyengine_core.data_structures.Reference
    :members:
```

## Units

```{eval-rst}
.. autoclass:: policyengine_core.data_structures.Unit
    :members:
```

## Other specifications

```{eval-rst}
.. automodule:: policyengine_core.data_structures.parameter_metadata
    :members:
    :show-inheritance:
    :exclude-members: ParameterMetadata, Reference, Unit

.. automodule:: policyengine_core.data_structures.parameter_node_metadata
    :members:
    :show-inheritance:
    :exclude-members: ParameterNodeMetadata
```
