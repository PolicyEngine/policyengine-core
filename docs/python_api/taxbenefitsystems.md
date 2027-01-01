# Tax-benefit systems

The `policyengine_core.taxbenefitsystems` module contains the definition of `TaxBenefitSystem`, the class that represents a country's tax-benefit system: the logic, parameters and entities, not the input data.

## TaxBenefitSystem

```{eval-rst}
.. autoclass:: policyengine_core.taxbenefitsystems.tax_benefit_system.TaxBenefitSystem
    :members:
    :inherited-members:
    :show-inheritance:
```

A country package's class sets the attributes above that say how the parameters are worked out, such as `parameter_steps`, `first_parameter_instant`, `tax_year` and `recalculates_after_reforms`. The parameters guide explains them. A `Reform` made from a system takes them from it.

## ParameterStep

```{eval-rst}
.. autoclass:: policyengine_core.taxbenefitsystems.parameter_build.ParameterStep
    :members:
    :show-inheritance:
```

## TaxYear

```{eval-rst}
.. autoclass:: policyengine_core.taxbenefitsystems.tax_year.TaxYear
    :members:
    :show-inheritance:
```
