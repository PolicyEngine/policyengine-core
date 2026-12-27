# Warnings

The `policyengine_core.warnings` module contains specific definitions for individual warnings raised by other classes.

## LibYAMLWarning

```{eval-rst}
.. autoclass:: policyengine_core.warnings.LibYAMLWarning
    :members:
    :inherited-members:
    :show-inheritance:
```

## MemoryConfigWarning

Deprecated, with no replacement, and core no longer gives it: making a `MemoryConfig` gives a `CoreDeprecationWarning` instead. Core 4.0.0 removes the class. [Core's record of deprecated names](https://github.com/PolicyEngine/policyengine-core/blob/master/policyengine_core/_public_names/deprecated_names.toml) gives the first release that warned.

```{eval-rst}
.. autoclass:: policyengine_core.warnings.MemoryConfigWarning
    :members:
    :inherited-members:
    :show-inheritance:
```

## ParameterBracketWarning

```{eval-rst}
.. autoclass:: policyengine_core.warnings.ParameterBracketWarning
```

## TempfileWarning

```{eval-rst}
.. autoclass:: policyengine_core.warnings.TempfileWarning
    :members:
    :inherited-members:
    :show-inheritance:
```
