# Entities

The `policyengine_core.entities` module contains the classes that define how entities (and group entities) function.

## Entity

```{eval-rst}
.. autoclass:: policyengine_core.entities.entity.Entity
    :members:
    :undoc-members:
    :show-inheritance:
```

## GroupEntity

```{eval-rst}
.. autoclass:: policyengine_core.entities.group_entity.GroupEntity
    :members:
    :undoc-members:
    :show-inheritance:
```

## RootEntity

A root entity is a population of its own, with no members: neither the person
entity nor a group of persons. A firm, with its own records and weights, is
one. Build one with `build_entity(..., is_root=True)`. Its population is a
`RootPopulation`, which a situation fills from its own block (for example
`firms:`) and a dataset of arrays from its `<key>_id` array. Simulations keep
it through clones, branches and reforms. Values do not project, map or
aggregate between it and any other population, and person-level exports leave
its variables out.

```{eval-rst}
.. autoclass:: policyengine_core.entities.root_entity.RootEntity
    :members:
    :undoc-members:
    :show-inheritance:
```

## Role

```{eval-rst}
.. autoclass:: policyengine_core.entities.role.Role
    :members:
    :undoc-members:
    :show-inheritance:
```

## build_entity

```{eval-rst}
.. autofunction:: policyengine_core.entities.helpers.build_entity
```
