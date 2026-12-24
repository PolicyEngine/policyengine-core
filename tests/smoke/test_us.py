import os

import numpy as np
import pytest


@pytest.mark.smoke
@pytest.mark.skipif(
    os.getenv("RUN_SMOKE_TESTS") != "1",
    reason="Skip smoke tests unless explicitly enabled",
)
def test_policyengine_us_microsimulation_runs():
    from policyengine_us import Microsimulation

    baseline = Microsimulation()
    baseline.subsample(100)

    household_net_income = baseline.calculate("household_net_income")

    assert len(household_net_income) > 0
    assert np.isfinite(household_net_income.values).all()
