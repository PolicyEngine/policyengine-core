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

The same holds within one tree: a dated value written in dictionary form (`value:`, with or without `metadata:`) holds its parameter's metadata values, and `propagate_parameter_metadata` gives a node's descendants the node's values.

## When two brackets start at the same amount

A reform can close a band by moving one bracket's threshold onto another's. For example, setting the UK basic rate limit to £0 leaves no income in the 20% band. The 40% rate then applies from the first pound of taxable income. Thresholds that meet through uprating or rounding follow the same rules.

The bracket with the higher threshold in the file on that date applies. For a scale built in code, compare the thresholds it was built with; if two brackets were built with the same threshold, the one listed later applies. The same goes for file brackets that both start at `.inf`. This holds for rates and for `single_amount`. Marginal amounts add together. Average rates raise an error, because Core cannot interpolate between two rates at one threshold.

A closed band has no width, but it keeps its place. Code that reads thresholds and rates by position still finds every bracket:

```python
scale = parameters("2026-01-01").gov.example.income_tax  # its second threshold is now 0
scale.thresholds  # [0, 0, 125_140]
scale.rates  # [0.2, 0.4, 0.45]
```

Thresholds of `-.inf` follow the same rules. Brackets at `.inf` are retired, so they need no order: Core merges them into one.

If a parameter file itself repeats a threshold below `.inf`, and both brackets have a value on a date, reading the scale for that date raises an error.

## Uprating

A parameter's `uprating` metadata extends its values with another parameter, the index, such as a price index. When a tax-benefit system builds its parameters, core adds values after the parameter's last law value, each the index's growth times an earlier amount. Growth never changes a law value, so a new law value always replaces a grown one. An index can itself grow with another index; core calculates it first, and refuses a cycle with an error that names the parameters in it.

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

**The years that get a value.** Without `read`, they are the index's own dates. With `read` and `values_start`, the last is the latest year whose reading day is on or before the index's last own date. With `read` alone, values go up to the calendar year of the index's last own date. The last value then holds for every later date.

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
    prices, earnings = inputs.parameters
    weight = inputs.arguments["weight"]
    return {
        entry.date: weight * inputs(prices, entry.date)
        + (1 - weight) * inputs(earnings, entry.date)
        for path in inputs.parameters
        for entry in inputs.input_values(path)
    }
```

Core calls the function with a `CalculationInputs` once every input has its values, and the function returns the parameter's values by date. They fill the dates on which the parameter has no law value, between two law values too; a law value of `null` counts as none, so where the function returns nothing for its date either, the value before it goes on. A function that combines inputs should return a value for the dates of each of them, as this one does: with the dates of the prices alone, it would miss a change in earnings between two of them. The function can read:

- `inputs(path, instant)`: the value of a declared input on a date.
- `inputs.input_values(path)`: every dated value of a declared input, newest first, each with its `date`, `value` and `metadata`.
- `inputs.own_values`: the parameter's own law values, in the same form.
- `inputs.arguments`: the settings under `arguments`.

The function must be in the country package that owns the parameter's file, or in core's own `policyengine_core.parameters.calculations`, so that loading a parameter file can't run other code. A parameter can't have `calculated` together with `uprating` or `interpolation` of its own, and its function takes the place of either one that its scale, bracket or folder gives it.

Core has one function, `grow_at_own_rate`, which keeps a parameter growing at its own last yearly rate:

```yaml
metadata:
  calculated:
    function: policyengine_core.parameters.calculations:grow_at_own_rate
```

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
