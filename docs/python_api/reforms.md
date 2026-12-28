# Reforms

The `policyengine_core.reforms` module contains the definition for `Reform`, a class which can be used to edit a `TaxBenefitSystem` instance.

## Reform

```{eval-rst}
.. autoclass:: policyengine_core.reforms.Reform
    :members:
```

## Reform dictionaries

`parameter_changes_from_dict` turns the dictionary that `Reform.from_dict` takes into `ParameterChange` records, and `Reform.from_dict` applies what it returns. [Reform dictionaries](../usage/parameters.md#reform-dictionaries) in the parameters guide lists every date key and what it means in core, in policyengine-uk and in .py.

```{eval-rst}
.. autofunction:: policyengine_core.reforms.parameter_changes_from_dict

.. autofunction:: policyengine_core.reforms.read_period_key

.. autofunction:: policyengine_core.reforms.separate_overlapping_changes

.. autoexception:: policyengine_core.reforms.ReformDictionaryError
```

## Structural reforms a country package applies

A country package may turn parameter values into structural reforms while it builds a system: variables added or replaced because a parameter, read before any formula runs, switches them on. No recorded parameter read shows that choice, so the package reports it through `TaxBenefitSystem.structural_reform_report()`, which returns a `StructuralReformReport`:

- `applied`: the names of the structural reforms the system applied;
- `detection_paths`: the parameter paths read to decide which structural reforms apply;
- `paths_without_seeds`: other parameter paths whose change must make a reform run without seeds, because the package reads them in a way the dependency recorder does not see (for example, values it keeps on the simulation object outside core's storage).

Core's default returns `None`: the package does not report its structural reforms, and no reform run reuses recorded values. A package with no structural reforms returns an empty report, as the country template does. A `Reform` reports what the system it was built on reports.

```{eval-rst}
.. autoclass:: policyengine_core.reforms.StructuralReformReport
    :members:

.. automethod:: policyengine_core.taxbenefitsystems.TaxBenefitSystem.structural_reform_report
```

## Matching a reform's changes to recorded values

`policyengine_core.simulations.reform_matching` works out which values a baseline run recorded (see `Simulation.record_dependencies()`) a reform run may reuse. `classify_keys(record, reform_simulation)` compares the reform simulation's built parameter tree with current law's, path by path at every date, and sorts the recorded keys:

- **recomputed:** the key read a changed parameter path, or depends, directly or through other keys, on a key that did. A path read matches a changed path when it is the same path, lies above it or lies under it, with bracket indices as path components: a change to `scale[2].rate` matches a read recorded at the scale's own path. A path read in current law's parameters (`parameters.current_law(period)`) is not compared with the changed paths when the reform run compares with current law, whose values the reform leaves as they are. A changed `gov.abolitions.<variable>` changes every key of that variable.
- **flagged:** the key's formula made a declared current-law call, or a read of current law's parameters that can give something else in a reform run (on a branch with parameters or a `baseline` of its own, or in a recorded run whose current law isn't the system it ran under); or the key is on a branch whose system was replaced by a formula that made such a call. It is never reusable.
- **reusable:** every other key, except keys on a branch created more than once while recording or under one, keys stored twice, keys on a branch whose system a formula replaced or under one, and keys with no stored value. A key whose value came from an unknown source (a macro-cache read) is recomputed whenever the reform changes any parameter path.
- **conditional:** the reusable keys that depend on flagged keys, each with those flagged keys. A key that depends on a flagged key without exactly one value (never stored, stored twice, or on a branch created more than once) is not reusable.

It refuses, giving the reason in `refusal`, when the reform changes a parameter marked `index_parameter: true`, whose value the run's current law takes too; when there is no current-law system to compare with; when either system's `structural_reform_report()` is `None`; when the two systems applied different structural reforms; when the reform changes a path that is, lies above or lies under a reported detection path or path without seeds; when the reform adds a parameter path; when the reform adds, removes, replaces, neutralises or restores a variable (compared by name, neutralisation and where the variable's class was defined); and when a recorded formula built or calculated a simulation not recorded with it. `parameter_tree_digest(parameters)` gives a SHA-256 digest of a parameter tree: two builds of the same system give the same digest, and any change of a value at any date, or of the set of paths, changes it (it also tells `1` from `1.0`, which the comparison treats as one value).

What the comparison cannot see:

- The record must come from a run under the current-law system the reform is compared with. Nothing in the record says which system that was, so the caller checks it, for example by saving the current-law tree's digest with the record and comparing it before reusing values.
- Variables are compared by name, neutralisation and where their class was defined, so a variable whose object a reform changes in place counts as unchanged.
- A `Reform` reports the structural reforms of the system it was built on.

```{eval-rst}
.. automodule:: policyengine_core.simulations.reform_matching
    :members: classify_keys, KeyClassification, compare_parameter_trees, ParameterChanges, parameter_tree_digest, path_components
```
