# Public modules

Core has three public modules. Each serves one kind of caller and declares the
names it exports in `__all__`. A name that more than one kind of caller needs,
such as `Simulation`, is exported from each of their modules, and is the same
object in each.

| Module | Who imports it | What it holds |
|---|---|---|
| `policyengine_core.model_api` | Formula files of a country package, with `from policyengine_core.model_api import *` | What a variable's formula uses: `Variable`, the period constants, the formula helpers such as `where`, `select` and `max_`, and the libraries formulas read, such as `np` |
| `policyengine_core.country_api` | The rest of a country package: its tax-benefit system, entities, parameters, reforms, datasets and its own simulation classes | The classes a country package builds its model from, the period and parameter types, the run information and download functions, core's error classes, three of its warning classes and `CoreDeprecationWarning`, the category of its deprecation warnings. See [Country-package module](../python_api/country_api.md) |
| `policyengine_core` | Applications that run a country package's model, such as an API or an analysis script | The simulation and system classes, the period and parameter types, the step timings, the run information and download functions, core's error classes and `CoreDeprecationWarning` |

```python
# In a variable's file:
from policyengine_core.model_api import *

# In a country package's system.py:
from policyengine_core.country_api import Simulation, TaxBenefitSystem, build_entity

# In an application:
from policyengine_core import Microsimulation
```

## Names outside the three modules

Core's other modules, such as `policyengine_core.periods` or
`policyengine_core.simulations`, stay importable, but their names are internal
to core. Core may deprecate any import path outside the three modules,
including another path to a name they export, such as
`from policyengine_core.simulations import Simulation`. A deprecated path keeps
working, with a `CoreDeprecationWarning`, for at least 90 days. After that, a
name that none of the three modules exports may change or go without notice.

## Proposing a new public name

If your package needs a name that none of the three modules exports, open an
issue in this repository. Say which module it belongs in and what your package
uses it for. The pull request that makes it public:

- imports it in the module and adds it to that module's `__all__`, sorted as
  Ruff's RUF022 rule wants;
- adds it to the module's expected names in
  `tests/core/test_public_modules.py`;
- regenerates the snapshot of public names with `make public-names`.

A name only re-exported in a public module stays defined where it is: the
three modules import names, and define none of their own, apart from
`model_api`'s variable-type constants such as `STOCK` and `INCOME`.
