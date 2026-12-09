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

- the steps of `TaxBenefitSystem.__init__`: `add_variables_from_directory`, `_check_defined_for_variables`, `load_parameters`, the copy of the parameters kept as `baseline` (`ParameterNode.clone`), `apply_reform_set`, `add_abolition_parameters` and `add_modelled_policy_metadata`;
- the parameter operations `homogenize_parameter_structures`, `propagate_parameter_metadata`, `interpolate_parameters` and `uprate_parameters`;
- reform derivation: `Reform.__init__`, with its copy of the parameters (`ParameterNode.clone`) and its `Reform.apply`; the deep copy in `Reform.modify_parameters` (`copy.deepcopy`); `TaxBenefitSystem.modify_parameters`; and `TaxBenefitSystem.clone`, with its copy of the parameters;
- the system a `Simulation` builds when it is given a reform and no system (`Simulation.default_tax_benefit_system`), and the current-law copy a reform simulation builds when it first needs one (`Simulation._build_current_law_simulation`).

A country package's own steps, which core does not time, count in the time of the block outside every step (`untimed_wall_seconds`). A step that calls itself, such as `add_variables_from_directory` for each subdirectory, is recorded once.

## What each step records

Each step records its name, the step it ran inside (`parent_index`), its elapsed time by the monotonic clock (`wall_seconds`), the CPU time the whole process used during it (`cpu_seconds`), and whether it completed without raising. A step that produces a parameter tree also records the tree's size after the step (`counts`): its nodes, scales and scale brackets (`parameter_nodes`, the top of the tree included), its parameters and their dated values. Counting walks the whole tree, so it runs after the step's clocks stop, and its time is left out of every step and of the block's total.

Outside a block, each timed step costs one context-variable read. Blocks may be nested; each records the steps run inside it. A block records the steps of the thread that opened it.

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
