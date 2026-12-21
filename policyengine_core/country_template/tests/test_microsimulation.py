import numpy as np

from policyengine_core import periods

# taxes.income_tax_rate in the country template's parameters.
INCOME_TAX_RATE = 0.15


def test_microsimulation():
    from policyengine_core.country_template import Microsimulation

    sim = Microsimulation()
    month = periods.period("2022-01")
    assert month is not None

    income_tax = sim.calculate("income_tax", month)

    salary = sim.calculate("salary", month)
    assert np.allclose(np.asarray(income_tax), np.asarray(salary) * INCOME_TAX_RATE)
