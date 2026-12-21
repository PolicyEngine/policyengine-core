# Country template

The `policyengine_core.country_template` module contains a template for a country model. It is intended to be used as a starting point for new country models. To create a new country model, simply copy the contents into a new repo, renaming the `country_template` folder to the name of your country, then remove the starter code at will. The template's system, its simulation classes and its dataset are in `_first_use.py`, and are built when one of `system`, `Simulation`, `Microsimulation` or `DATASETS` is first read, so importing the template builds nothing and creates no folder. Read them by name: `from policyengine_core.country_template import *` doesn't give them. A copied package may keep that, or build them in its `__init__.py`.

## CountryTaxBenefitSystem
```{eval-rst}
.. autoclass:: policyengine_core.country_template.CountryTaxBenefitSystem
    :members:
    :undoc-members:
    :show-inheritance:
```