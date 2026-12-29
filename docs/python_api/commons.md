# Commons

The `policyengine_core.commons` module contains a number of classes and functions that are used throughout the rest of the library.

## formulas

Formula files take these helpers from `policyengine_core.model_api`: see
"Names formula files use" in [Public modules](../usage/public_modules.md).
`any_` is another name for `add`, and `clip`, `select` and `inf` are NumPy's own.
The module's other functions, such as `concat` and `switch`, are deprecated:
they still work, and each warns with its replacement.

### add

```{eval-rst}
.. autofunction:: policyengine_core.commons.formulas.add
```

### and_

```{eval-rst}
.. autofunction:: policyengine_core.commons.formulas.and_
```

### is_in

```{eval-rst}
.. autofunction:: policyengine_core.commons.formulas.is_in
```

### random

```{eval-rst}
.. autofunction:: policyengine_core.commons.formulas.random
```
