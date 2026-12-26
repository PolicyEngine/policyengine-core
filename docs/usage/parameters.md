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

An old path can stand for a parameter, a scale, a value of a scale's bracket or a folder. An old path of a folder reaches everything below it. Every read and write of an old path reaches the current parameter: `get_child`, `get_parameter`, attributes of the tree, attributes and items of the tree at an instant, `update`, reform dictionaries and `uprating` metadata. A trace records the current path. If a reform dictionary changes one parameter by two paths, the changes apply as if they were given for one path: in order of start date, and in the order given where they start together. A value given with no date replaces what was given before it.

Reading or changing a removed path raises `RemovedParameterError`, with the text "The parameter gov.example.age.male has been removed. Change gov.example.age.by_birth_date instead." It is both a `ValueError` and an `AttributeError`, so code that catches either still does. A removed path can be a folder that still holds parameters, which are read as before. `get_child`, `get_parameter` and a reform dictionary raise for the path itself. Reading it as an attribute, or at an instant, returns the folder, and calling `update` on that raises.

Neither kind of path is in the tree. `children`, `get_descendants()`, iterating over a node at an instant, and reading one by an array of names all leave them out.

`resolve_parameter_path(system, path)`, from `policyengine_core.parameters`, returns the current path of an old one, and any other path unchanged. It raises `RemovedParameterError` for a removed path.

A system that sets `parameters_dir` on its class checks its declarations when it is built, unless it is given a `reform`. One that calls `load_parameters` itself calls `check_parameter_paths(system)`, from `policyengine_core.parameters`, after its last build step. The check raises a `ValueError` that lists every declaration that can't work:

- an old path that is still in the parameters, or a removed one that still names a parameter
- an old path that stands for a path that is not in the parameters, is removed, or is itself an old path. A bracket is given by its place, as in `rates[1].threshold`, and not as `rates[-1]`.
- an old or removed path in a copy of the parameters that is kept in the tree, such as `baseline.gov.example.old`. A copy has the declared paths itself.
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

A parameter's `uprating` metadata extends its value history with another parameter, the index, such as a price index. When a tax-benefit system loads its parameters, `uprate_parameters` adds a value at each instant where the index has a value after the parameter's last explicit value (or, in chained mode, after `start_instant` when the metadata sets one). Uprating never changes an explicit value, so a new explicit value always replaces a projection.

### Chained mode

By default, uprating scales the last explicit value, at instant `L`, by the index's change since then:

```none
value(t) = value(L) × index(t) / index(L)
```

```yaml
metadata:
  uprating:
    parameter: gov.example.price_index
    rounding:
      type: downwards # or nearest, or upwards
      interval: 50
```

`rounding` rounds the uprated amount to a multiple of `interval`. The `nearest` type takes an exact half to the even multiple. A bare float, such as `rounding: 0.01`, rounds to the nearest multiple. Chained mode also accepts `start_instant` to project from a chosen date, `at_defined_interval` to set a cadence, and `parameter: self` to extend the parameter's own growth.

With `at_defined_interval`, cadence rounding feeds each rounded projection into the next adjustment by default. Set `carry_unrounded: true` in the `rounding` mapping alongside `type` and `interval` to use the previous unrounded amount for the next adjustment. The calculation uses exact arithmetic on finite decimal inputs before publishing each rounded value. Appending index values and uprating the same parameter tree again continues from the stored unrounded amount. An explicit numeric value resets the carry to its stated amount and takes the place of any projection on the same date. An explicit `null` removes the parameter and pauses projections until an explicit numeric value reinstates it.

An explicit numeric value sets the historical rate and seeds the carry with the same amount. With an index ratio of 340.3 / 335.123 and rounding down to cents, entering the published rate of \$4.36 keeps that historical rate and projects \$4.42. Entering the preceding unrounded amount of \$4.3695 projects \$4.43 and sets the historical rate to \$4.3695.

### Base mode

Some statutes index a fixed base amount and round the increase rather than the increased amount. 26 U.S.C. 63(c)(7)(B)(ii), for example, increases the \$23,625 head-of-household standard deduction by the cost-of-living adjustment since 2024 and rounds that increase down to a multiple of \$50. A `base` block opts a parameter into this rule:

```yaml
metadata:
  uprating:
    parameter: gov.example.price_index
    base:
      period: 2025
      value: 23_625
      floor: true
    rounding:
      type: downwards
      interval: 50
```

For each instant `t` where the index has a value after the last explicit value, and no earlier than `base.period`, base mode computes

```none
value(t) = base + round(base × (index(t) / index(base.period) − 1))
```

applying `rounding`'s type and interval to the increase. A bare number, such as `rounding: 10`, rounds to the nearest multiple. Without `rounding`, `value(t) = base × index(t) / index(base.period)`.

- `base.period` is a year, such as `2025`, or a date, such as `1997-01-01`. It names the base in the index's own periods, since base mode reads the index there. Where the index's value at period `Y` measures calendar year `Y − 1`, as in the example above, a statute's base year `Y − 1` is `period: Y`.
- `base.value` defaults to the parameter's own value at `base.period`. When the parameter has a value there, a stated `base.value` must match it to one part in a billion, which catches a period one year off. State it when the parameter has no value at the base period, such as a 1997 base for a parameter whose history starts later; elsewhere, leaving it out lets the base follow a reform (see below).
- `base.floor: true` counts the index as no lower than its base-period level: base mode uses `max(index(t) / index(base.period), 1)` as the ratio, so a positive base never projects below itself. Statutes that add "the percentage (if any) by which" an index exceeds its base-year level floor the adjustment this way; 26 U.S.C. 1(f)(3), which sets the cost-of-living adjustment in the example above, is one. Without `floor`, an index below its base-period level gives a value below the base.
- Base mode takes only `parameter`, `base` and `rounding`. It raises an error for `start_instant`, `at_defined_interval`, `parameter: self` and any other key, rather than ignore them.
- Base mode computes the increase exactly, in rational arithmetic on the decimals the base, the index values and the interval print as, so an index written as `102.6` counts as 102.6. A 40% rise on \$1,400 is exactly \$560, though floats compute it as 559.9999999999998, so rounding down to \$10 keeps all of it. `nearest` takes an exact half up: a \$25 increase on a \$10 interval becomes \$30.
- Every recorded decimal is exact, including the printed value of a computed float. Base mode does not guess an index's precision from its digit count or move an increase onto a nearby rounding boundary. Supply the intended precision in the index itself; for example, a recorded value of `100.69999999999999` is below `100.7` and can round to a lower amount.
- An infinite base, such as a scale's `-.inf` lowest threshold, stays infinite.

### Base mode and reforms

Base mode's projections depend on the explicit values only through the base amount, not on the values just before them. That matters where reforms apply before uprating, as in a `TaxBenefitSystem` that loads its parameters and receives a `reform`: it applies the reform, then uprates. Take the head-of-household example and a reform that sets \$30,000 from some date on:

- From 2026 on, the reform sets 2026 to \$30,000, and the base is still \$23,625, so 2027 follows the statute again. Chained mode would instead project 2027 from \$30,000.
- From 2020 on, the reform also sets the base period's value. With `base.value` left out, \$30,000 becomes the base and the projections index it. A stated `base.value` of \$23,625 no longer matches, and uprating raises an error that says to leave it out.

A reform that should hold its value in later years can give it a range covering them, such as `2026-01-01.2100-12-31`. Country packages that apply reforms after uprating, as PolicyEngine US does, see projected values as before: a reform replaces them from its start.

### How the modes differ

Without rounding, the modes agree up to floating-point error whenever the explicit values follow the index from the base: if `value(L) = base × index(L) / index(base)`, chained mode's `value(L) × index(t) / index(L)` equals base mode's `base × index(t) / index(base)`.

With rounding, they round different quantities. Chained mode rounds the whole amount, so every value it projects is a multiple of the interval. Base mode rounds the increase, so its values are the base plus a multiple of the interval, and a base off the interval's grid stays off it. Rev. Proc. 2026-35 prints two 2027 amounts of this kind, which chained mode cannot produce:

- Section 3.15 sets the head-of-household standard deduction at \$24,925: the \$23,625 base plus \$1,300, a multiple of \$50. \$24,925 is not.
- Section 3.29 sets the long-term care premium limit for ages 41 to 50 at \$945: the \$375 base in 26 U.S.C. 213(d)(10)(A) plus \$570, an increase that section 213(d)(10)(B)(i) rounds to the nearest \$10. \$945 is not a multiple of \$10.

Chained mode also carries rounding forward when it starts from a published, rounded value. Take a \$2,000 base, an increase rounded down to \$100, and an index 4.9% above its base level in year 1 and 10% above it in year 2. The year-1 amount is \$2,000, since \$98 rounds down to \$0. Base mode gives \$2,200 for year 2. Chained mode from the year-1 amount gives \$2,000 × 1.10 / 1.049 = \$2,097.24, which rounds down to \$2,000.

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
