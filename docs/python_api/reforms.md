# Reforms

The `policyengine_core.reforms` module contains the definition for `Reform`, a class which can be used to edit a `TaxBenefitSystem` instance.

## Reform

An instance reform copies parameter values and metadata from its baseline.
A replacement tree returned by a modifier must have its own nodes, as a clone
does. The reform copies the replacement's values and metadata before installing
it, so later modifiers can edit them in place.

When `modify_parameters` exits, it refreshes future dated reads through the
system, the tree passed to the modifier, and the currently installed tree.
This also applies when the modifier raises or returns an invalid value.

```{eval-rst}
.. autoclass:: policyengine_core.reforms.Reform
    :members:

    .. automethod:: modify_parameters
```
