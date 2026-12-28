# Tax scales

The `policyengine_core.taxscales` module contains classes used to represent tax scales (parameters that are numeric functions of a variable).

## Deprecated names

Each of these gives a `CoreDeprecationWarning` when it is used, and core 4.0.0 removes it. [Core's record of deprecated names](https://github.com/PolicyEngine/policyengine-core/blob/master/policyengine_core/_public_names/deprecated_names.toml) gives the first release that warned.

| Name | Use instead |
|---|---|
| `AbstractTaxScale` | `TaxScaleLike` |
| `AbstractRateTaxScale` | `RateTaxScaleLike` |
| `LinearAverageRateTaxScale` | No replacement |
| `combine_tax_scales` | No replacement |
| `MarginalRateTaxScale.inverse`, `marginal_rates`, `rate_from_tax_base`, `scale_tax_scales` and `to_average` | No replacement |
| `RateTaxScaleLike.multiply_rates` and `threshold_from_tax_base` | No replacement |
| The key `average_rate` of a bracket in a parameter file | No replacement |

## TaxScaleLike

```{eval-rst}
.. autoclass:: policyengine_core.taxscales.tax_scale_like.TaxScaleLike
    :members:
    :inherited-members:
    :show-inheritance:
```

## RateTaxScaleLike

```{eval-rst}
.. autoclass:: policyengine_core.taxscales.rate_tax_scale_like.RateTaxScaleLike
    :members:
    :inherited-members:
    :show-inheritance:
```

## AbstractTaxScale

```{eval-rst}
.. autoclass:: policyengine_core.taxscales.abstract_tax_scale.AbstractTaxScale
    :members:
    :inherited-members:
    :show-inheritance:
```

## AbstractRateTaxScale

```{eval-rst}
.. autoclass:: policyengine_core.taxscales.abstract_rate_tax_scale.AbstractRateTaxScale
    :members:
    :inherited-members:
    :show-inheritance:
```

## AmountTaxScaleLike

```{eval-rst}
.. autoclass:: policyengine_core.taxscales.amount_tax_scale_like.AmountTaxScaleLike
    :members:
    :inherited-members:
    :show-inheritance:
```

## SingleAmountTaxScale

```{eval-rst}
.. autoclass:: policyengine_core.taxscales.single_amount_tax_scale.SingleAmountTaxScale
    :members:
    :inherited-members:
    :show-inheritance:
```

## MarginalRateTaxScale

```{eval-rst}
.. autoclass:: policyengine_core.taxscales.marginal_rate_tax_scale.MarginalRateTaxScale
    :members:
    :inherited-members:
    :show-inheritance:
```

## MarginalAmountTaxScale

```{eval-rst}
.. autoclass:: policyengine_core.taxscales.marginal_amount_tax_scale.MarginalAmountTaxScale
    :members:
    :inherited-members:
    :show-inheritance:
```

## LinearAverageRateTaxScale

```{eval-rst}
.. autoclass:: policyengine_core.taxscales.linear_average_rate_tax_scale.LinearAverageRateTaxScale
    :members:
    :inherited-members:
    :show-inheritance:
```
