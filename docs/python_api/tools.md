# Tools

The `policyengine_core.tools` module contains miscellaneous utility functions, including for running YAML tests.

## run_tests

```{eval-rst}
.. autofunction:: policyengine_core.tools.test_runner.run_tests
```

## dump_simulation

Deprecated, with no replacement: a call gives a `CoreDeprecationWarning`, and core 4.0.0 removes `dump_simulation` and `restore_simulation`. [Core's record of deprecated names](https://github.com/PolicyEngine/policyengine-core/blob/master/policyengine_core/_public_names/deprecated_names.toml) gives the first release that warned.

```{eval-rst}
.. autofunction:: policyengine_core.tools.simulation_dumper.dump_simulation
```

## restore_simulation

Deprecated, with no replacement, as `dump_simulation` is.

```{eval-rst}
.. autofunction:: policyengine_core.tools.simulation_dumper.restore_simulation
```

## get_trace_tool_link

Deprecated, with no replacement: a call gives a `CoreDeprecationWarning`, and core 4.0.0 removes it. [Core's record of deprecated names](https://github.com/PolicyEngine/policyengine-core/blob/master/policyengine_core/_public_names/deprecated_names.toml) gives the first release that warned.

```{eval-rst}
.. autofunction:: policyengine_core.tools.get_trace_tool_link
```

## dependency_map

```{eval-rst}
.. automodule:: policyengine_core.tools.dependency_map
    :members: build_dependency_map, trace_yaml_tests, trace_microdata, model_fingerprint
```
