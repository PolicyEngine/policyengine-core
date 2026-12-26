# Step timings

`policyengine_core.record_step_timings` records how long each step of building a tax-benefit system, deriving a reform system and loading and processing parameters takes. It is a `with` block: core records the steps that run inside it and nothing outside it.

```python
from policyengine_core import record_step_timings
from policyengine_core.country_template import CountryTaxBenefitSystem

with record_step_timings() as timings:
    system = CountryTaxBenefitSystem()

for step in timings.steps:
    print(step.name, step.parent_index, step.wall_seconds, step.counts)
print(timings.to_dict())
```

The block can hold any code: an import that builds a system, a reform's construction, or a `Simulation` built with a reform.

## What is timed

Each step is timed wherever it is called from, so the steps a country package's own constructor calls are recorded too:

- `TaxBenefitSystem.__init__` and its steps: `add_variables_from_directory`, `_check_defined_for_variables`, `load_parameters`, `apply_reform_set`, `add_abolition_parameters` and `add_modelled_policy_metadata`;
- `TaxBenefitSystem.add_variables`;
- each copy of a parameter tree (`ParameterNode.clone`), such as the ones a system makes to apply its reform, and those `Reform.__init__` and `TaxBenefitSystem.clone` make;
- the parameter operations `homogenize_parameter_structures`, `propagate_parameter_metadata`, `interpolate_parameters` and `uprate_parameters`;
- reform derivation: `Reform.__init__` and the reform's `apply` it calls (`Reform.apply`); `Reform.modify_parameters` and its deep copy of the baseline parameters (`copy.deepcopy`); `TaxBenefitSystem.modify_parameters`; and `TaxBenefitSystem.clone`;
- the system a `Simulation` builds when it is given no system (`Simulation.default_tax_benefit_system`): for a reform, or when its class keeps no ready-built system; and the current-law copy a reform simulation builds when it first needs one (`Simulation._build_current_law_simulation`).

A country package's own steps, which core does not time, count in the time of the block outside every step (`untimed_wall_seconds`). A step that calls itself, such as `add_variables_from_directory` for each subdirectory or `ParameterNode.clone` for each node below the one copied, is recorded once. A parameter scale is not a node: a scale copied on its own, outside a node copy, records each of its brackets' copies as a separate `ParameterNode.clone` step.

## What each step records

Each step records its name, the step it ran inside (`parent_index`), its elapsed time by the monotonic clock (`wall_seconds`), the CPU time the whole process used during it (`cpu_seconds`), and whether it completed without raising. A step that produces a parameter tree also records the tree's size after the step (`counts`): its nodes, scales and scale brackets (`parameter_nodes`, the top of the tree included), its parameters and their dated values. Counting walks the whole tree, so it runs after the step's clocks stop, and its time is left out of every step and block it ran inside; the block reports it as `counting_wall_seconds`. If a tree cannot be counted, the step is still recorded as completed, with no counts. Steps run while a tree is counted, such as a copy made when a country package's `parameters` attribute is read, are not recorded.

Outside a block, each timed step costs one context-variable read. Blocks may be nested; each records the steps run inside it. A block records only the steps run in the thread that opened it, while it is open: steps run in another thread, or after the block ends in a context copied inside it (an asynchronous task started inside it, for example), are not recorded.

## Limitations

- To find the tree a method step produced, counting reads the system's `parameters` attribute. If a country package defines `parameters` as a property that does work when read, such as copying a tree it shares with another system, that work runs only while recording. Its time is left out of every step, as counting time.
- A block identifies its thread by `threading.get_ident()`, which Python reuses once a thread ends. A block opened in a thread that ends without closing it can record the steps of a later thread given the same identifier.
- `StepTiming.counts` is a dictionary, so a `StepTiming` with counts cannot be hashed.

## API

```{eval-rst}
.. autofunction:: policyengine_core.record_step_timings
```

```{eval-rst}
.. autoclass:: policyengine_core.StepTimings
    :members:
```

```{eval-rst}
.. autoclass:: policyengine_core.StepTiming
    :members:
```
