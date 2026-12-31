# Public modules

Core has three public modules. Each serves one kind of caller and declares the
names it exports in `__all__`. A name that more than one kind of caller needs,
such as `Simulation`, is exported from each of their modules, and is the same
object in each.

| Module | Who imports it | What it holds |
|---|---|---|
| `policyengine_core.model_api` | Formula files of a country package, with `from policyengine_core.model_api import *` | What a variable's formula uses: `Variable`, the period constants, the formula helpers such as `where`, `select` and `max_`, and the libraries formulas read, such as `np` |
| `policyengine_core.country_api` | The rest of a country package: its tax-benefit system, entities, parameters, reforms, datasets and its own simulation classes | The classes a country package builds its model from, the period and parameter types, the run information and download functions, core's error classes, three of its warning classes, `CoreDeprecationWarning`, the category of its deprecation warnings, and `CoreInternalUseWarning`, the category for [a method that only core should call](check_usage.md). See [Country-package module](../python_api/country_api.md) |
| `policyengine_core` | Applications that run a country package's model, such as an API or an analysis script | The simulation and system classes, the period and parameter types, the step timings, the run information and download functions, core's error classes, `CoreDeprecationWarning` and `CoreInternalUseWarning` |

```python
# In a variable's file:
from policyengine_core.model_api import *

# In a country package's system.py:
from policyengine_core.country_api import Simulation, TaxBenefitSystem, build_entity

# In an application:
from policyengine_core import Microsimulation
```

## Names formula files use

These are the names `policyengine_core.model_api` approves, its
`APPROVED_NAMES`:

| Group | Name | What it is |
|---|---|---|
| Variables | `Variable` | The class every variable extends. |
|  | `Enum` | The class of a variable's possible values, when they are a fixed list. |
|  | `Reform` | The class of a change to the rules, which a file of reform variables extends. |
|  | `STOCK` | The `quantity_type` of an amount held at a point in time, such as savings. |
|  | `FLOW` | The `quantity_type` of an amount over a period, such as earnings. |
|  | `TAX` | The `category` of a tax. |
|  | `BENEFIT` | The `category` of a benefit. |
| Periods | `YEAR` | A `definition_period` of a year. |
|  | `MONTH` | A `definition_period` of a month. |
|  | `DAY` | A `definition_period` of a day. Also a unit to move a date by, as in `instant.offset(-1, DAY)`. |
|  | `ETERNITY` | The `definition_period` of a value that never changes, such as a date of birth. |
|  | `MONTHS_IN_YEAR` | 12. |
|  | `WEEKS_IN_YEAR` | 52. |
|  | `Period` | The class of a formula's `period` argument, for annotations. |
| Reading other variables | `add` | Sums a list of variables for each member of the population. |
|  | `any_` | The same function as `add`, for yes-or-no variables: above zero where any of them is true. |
|  | `and_` | Multiplies a list of variables. For yes-or-no variables, above zero where all of them are true. |
|  | `ADD` | The option that sums a variable over the shorter periods in `period`. |
|  | `DIVIDE` | The option that divides a yearly variable's value among the year's months. |
|  | `Population` | The class of a formula's first argument, for annotations. |
| Values | `where` | Chooses between two values by a condition: `numpy.where`. |
|  | `select` | Chooses the value of the first condition that holds: `numpy.select`. |
|  | `max_` | The larger of two values: `numpy.maximum`. |
|  | `min_` | The smaller of two values: `numpy.minimum`. |
|  | `clip` | Keeps a value between two bounds: `numpy.clip`. |
|  | `round_` | Rounds to a number of decimals: `numpy.round`. |
|  | `not_` | Reverses a condition: `numpy.logical_not`. |
|  | `is_in` | Whether each value is one of a list. |
|  | `inf` | Infinity: `numpy.inf`. |
|  | `random` | Raises an error: a formula can't draw random values. |
| Inputs and outputs over other periods | `set_input_divide_by_period` | A `set_input` that shares an input among the variable's shorter periods. |
|  | `set_input_dispatch_by_period` | A `set_input` that gives each of the variable's shorter periods the whole input. |
|  | `calculate_output_add` | A `calculate_output` that sums the variable over the period asked for. |
| Parameters | `Parameter` | One parameter and its dated values. |
|  | `ParameterNode` | A folder of parameters. |
| Libraries and types | `np` | NumPy. |
|  | `numpy` | NumPy, under its full name. |
|  | `pd` | pandas. |
|  | `date` | Python's `datetime.date`. |
|  | `ArrayLike` | A sequence of values, for annotations. |
|  | `Callable` | A function, for annotations: `collections.abc.Callable`. |
|  | `List` | A list, for annotations: `typing.List`. |
|  | `Type` | A class, for annotations: `typing.Type`. |

A star import also hands over 37 names that no country package uses. They are
deprecated: they stay until core 4.0.0, and
`policyengine_core/_public_names/deprecated_names.toml` gives each one's
replacement. The 15 formula helpers among them, such as `switch` and `uprated`,
warn with a `CoreDeprecationWarning` when they are called. The other 22, such as
`json` and `period`, can't warn. Search your files for all 37: Python hides these
warnings in an ordinary run, pytest shows them, and a package that calls
`warnings.filterwarnings("ignore")` hides them in its tests too.

## Names outside the three modules

Core's other modules, such as `policyengine_core.periods` or
`policyengine_core.simulations`, are internal to core, and importing a name from
one of them is deprecated. That includes another path to a name that the three
modules export, such as `from policyengine_core.simulations import Simulation`.
Only core's example country, `policyengine_core.country_template`, and the modules
inside it can be imported too.

Nothing warns about these imports yet, and they keep working.
[`policyengine-core check-usage`](check_usage.md) lists the ones in your package,
each with the name's public path. Core warns with a
`CoreDeprecationWarning` for at least 90 days before it removes or renames one of
its modules, unless a part of the module's path starts with an underscore. Inside
a module, a name that none of the three modules exports may change or go without
notice.

### Where each name is now

These are the names that country packages and applications import from core's other
modules, with the public modules that export them. Each is the same object. Use the
module for your kind of file, as the first table on this page says.

| Old module | Name | `policyengine_core` | `country_api` | `model_api` |
|---|---|---|---|---|
| `policyengine_core.commons.formulas` | `MONTHS_IN_YEAR`, `WEEKS_IN_YEAR` | | | yes |
| `policyengine_core.data`, `policyengine_core.data.dataset` | `Dataset` | yes | yes | |
| `policyengine_core.entities` | `build_entity` | | yes | |
| `policyengine_core.enums` | `Enum` | yes | yes | yes |
| | `EnumArray` | | yes | |
| `policyengine_core.errors` | `CycleError`, `ParameterNotFoundError`, `SituationParsingError` | yes | yes | |
| `policyengine_core.holders`, `policyengine_core.holders.holder` | `Holder` | | yes | |
| `policyengine_core.parameters` | `Parameter`, `ParameterNode` | yes | yes | yes |
| | `ParameterScale`, `ParameterScaleBracket`, `get_parameter` | yes | yes | |
| `policyengine_core.parameters.operations.get_parameter` | `get_parameter` | yes | yes | |
| `policyengine_core.parameters.parameter_at_instant` | `ParameterAtInstant` | | yes | |
| `policyengine_core.periods` | `DAY`, `MONTH`, `YEAR`, `ETERNITY`, `Period` | yes | yes | yes |
| | `Instant`, `instant`, `period` | yes | yes | |
| `policyengine_core.populations`, `policyengine_core.populations.population` | `Population` | yes | yes | yes |
| `policyengine_core.projectors` | `Projector` | | yes | |
| `policyengine_core.reforms` | `Reform` | yes | yes | yes |
| `policyengine_core.simulations` | `Simulation`, `Microsimulation` | yes | yes | |
| `policyengine_core.simulations.simulation` | `Simulation`, `get_parameter` | yes | yes | |
| `policyengine_core.simulations.simulation_builder` | `SimulationBuilder` | yes | yes | |
| `policyengine_core.taxbenefitsystems` | `TaxBenefitSystem` | yes | yes | |
| `policyengine_core.tools.google_cloud` | `download_gcs_file` | yes | yes | |
| `policyengine_core.tools.hugging_face` | `download_huggingface_dataset` | yes | yes | |
| `policyengine_core.types` | `ArrayLike` | yes | yes | yes |
| `policyengine_core.variables` | `Variable` | yes | yes | yes |
| | `QuantityType` | | yes | |

### Names without a public path

Packages also import names that none of the three modules exports. The
`[import_paths.no_public_path]` table of
`policyengine_core/_public_names/deprecated_names.toml` lists them, each with what
to do instead. A name with a part that starts with an underscore is private to core
and isn't listed there. If your package needs one of these names, ask for a public
one as below.

## Proposing a new public name

If your package needs a name that none of the three modules exports, open an
issue in this repository. Say which module it belongs in and what your package
uses it for. The pull request that makes it public:

- imports it in the module and adds it to that module's `__all__`, sorted as
  Ruff's RUF022 rule wants. In `model_api`, add it to the first list, which
  `APPROVED_NAMES` copies, and to the table of names that formula files use;
- adds it to the module's expected names, and changes their number, in
  `tests/core/test_public_modules.py`. For `model_api`, it does the same in both
  lists of names in `tests/core/model_api/test_star_exports.py`;
- regenerates the snapshot of public names with `make public-names`;
- if the name is in `[import_paths.no_public_path]` in `deprecated_names.toml`,
  removes it there, and adds it to the table of where each name is now.

To approve one of `model_api`'s deprecated names, move it from the second list to
the first instead, and to the table of names that formula files use. Remove its entry from
`deprecated_names.toml`, and for a function its `@deprecated` decorator and its row
in the `DEPRECATED_HELPER_CALLS` of `test_star_exports.py`. In that file, add it to
`APPROVED_NAMES` and change the numbers. Then run `make public-names`: the snapshot
lists the deprecated names too.

A name only re-exported in a public module stays defined where it is: the
three modules import names, and define none of their own, apart from
`model_api`'s variable-type constants such as `STOCK` and `INCOME`.
