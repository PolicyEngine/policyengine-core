"""Subsampling with a fixed seed draws the same households as before.

``Simulation.subsample`` draws households with numpy's global random state,
seeded from ``seed``, and rescales the weights of the households it keeps.
Rewriting how it reads its pandas columns must not change which households it
draws or the weights they get. The expected values were recorded on core
3.49.36 (``master`` at ``026721ba``), before the style fixes.
"""

from pathlib import Path

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import Microsimulation
from policyengine_core.data import Dataset
from policyengine_core.periods import ETERNITY, Instant, Period

HOUSEHOLDS = 12
#: 2022, the year the dataset's weights are for.
YEAR = Period((periods.YEAR, Instant((2022, 1, 1)), 1))

#: The household IDs and weights each kind of subsample gave at the base.
RECORDED_DRAWS = {
    True: (
        [3, 5, 7, 9, 10, 11],
        [9_750.0, 9_750.0, 19_500.0, 9_750.0, 9_750.0, 19_500.0],
    ),
    False: (
        [0, 6, 8, 9, 10],
        [1_200.0, 16_800.0, 10_800.0, 36_000.0, 13_200.0],
    ),
}


def template_microsimulation(folder: Path) -> Microsimulation:
    """Build the country template's microsimulation for 12 weighted households.

    Each household has two people; household ``i`` weighs ``1,000 * (i + 1)``.
    The dataset file is written in ``folder``.
    """

    class TwelveHouseholds(Dataset):
        name = "twelve_households"
        label = "Twelve households"
        file_path = folder / "twelve_households.h5"
        data_format = Dataset.TIME_PERIOD_ARRAYS

        def generate(self) -> None:
            household_ids = np.repeat(np.arange(HOUSEHOLDS), 2)
            self.save_dataset(
                {
                    "person_id": {ETERNITY: np.arange(2 * HOUSEHOLDS)},
                    "household_id": {ETERNITY: np.arange(HOUSEHOLDS)},
                    "person_household_id": {ETERNITY: household_ids},
                    "person_household_role": {
                        ETERNITY: ["parent", "child"] * HOUSEHOLDS
                    },
                    "salary": {
                        periods.period("2022-01"): np.arange(2 * HOUSEHOLDS) * 100.0
                    },
                    "household_weight": {YEAR: np.arange(1, HOUSEHOLDS + 1) * 1_000.0},
                }
            )

    return Microsimulation(dataset=TwelveHouseholds)


@pytest.mark.parametrize(
    "quantize_weights",
    list(RECORDED_DRAWS),
    ids=["quantized", "rescaled"],
)
def test_subsample_draws_the_households_recorded_at_the_base(
    tmp_path: Path, *, quantize_weights: bool
) -> None:
    sample = template_microsimulation(tmp_path).subsample(
        n=8, seed="recorded", quantize_weights=quantize_weights
    )

    household_ids, household_weights = RECORDED_DRAWS[quantize_weights]
    np.testing.assert_array_equal(
        np.asarray(sample.calculate("household_id", YEAR)), household_ids
    )
    np.testing.assert_array_equal(
        np.asarray(sample.calculate("household_weight", YEAR)),
        np.array(household_weights, dtype=np.float32),
    )
