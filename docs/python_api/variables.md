# Variables

The `policyengine_core.variables` module contains the definition of `Variable`, which can have a value for each entity instance in a simulation, for each period in a simulation, dependent on the parameters in that period, as well as other entity instances.

## Variable

```{eval-rst}
.. autoclass:: policyengine_core.variables.variable.Variable
    :members:
    :inherited-members:
    :show-inheritance:
```

### How many digits a value keeps

Core stores the values of a `float` variable as `np.float32`, which keeps about seven
digits. A variable that needs more, such as one that adds large amounts up to the cent,
declares `np.float64`, which keeps about fifteen and takes twice the memory:

```python
class net_worth(Variable):
    value_type = float
    entity = Household
    definition_period = YEAR
    label = "net worth"
    dtype = np.float64
```

Only a variable with `value_type = float` can declare `dtype`, as `np.float32` or
`np.float64`. Any other value raises `ValueError` when the tax-benefit system loads the
variable. A class based on another variable's class has its `dtype`, unless it declares
its own. A reform's version of a variable that declares none keeps the `dtype` of the
variable that it replaces, if both are `float`.
