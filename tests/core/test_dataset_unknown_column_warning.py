import logging

import numpy as np
import pandas as pd

from policyengine_core.country_template import CountryTaxBenefitSystem, Microsimulation
from policyengine_core.data import Dataset


def test__given_unknown_dataset_column__then_warns_and_still_loads(caplog):
    # Given a dataset carrying a column that matches no variable (e.g. an
    # input that was renamed or removed from the model after the dataset
    # was built).
    data = {
        "person_id__2022": [0, 1, 2],
        "person_household_id__2022": [0, 0, 1],
        "person_household_role__2022": ["parent", "child", "parent"],
        "household_weight__2022": [10.0, 10.0, 20.0],
        "salary__2022-01": [100.0, 200.0, 300.0],
        "a_removed_input__2022": [1.0, 2.0, 3.0],
    }

    # When the simulation is built from it
    with caplog.at_level(logging.WARNING):
        simulation = Microsimulation(
            dataset=Dataset.from_dataframe(pd.DataFrame(data), "2022")
        )
        salary = simulation.calculate("salary", "2022-01")

    # Then the unknown column is reported instead of vanishing silently
    warnings = [
        record.message
        for record in caplog.records
        if "a_removed_input__2022" in record.message
    ]
    assert warnings, "expected a warning naming the ignored column"
    assert "ignored" in warnings[0]

    # And the known columns still load normally
    np.testing.assert_array_equal(salary.values, np.array([100.0, 200.0, 300.0]))


def test__given_only_known_columns__then_no_unknown_column_warning(caplog):
    data = {
        "person_id__2022": [0, 1],
        "person_household_id__2022": [0, 0],
        "person_household_role__2022": ["parent", "child"],
        "household_weight__2022": [10.0, 10.0],
        "salary__2022-01": [100.0, 200.0],
    }

    with caplog.at_level(logging.WARNING):
        Microsimulation(
            dataset=Dataset.from_dataframe(pd.DataFrame(data), "2022")
        ).calculate("salary", "2022-01")

    assert not [
        record
        for record in caplog.records
        if "do not match any variable" in record.message
    ]


def _load_with_removed_inputs(removed, columns):
    class Model(CountryTaxBenefitSystem):
        removed_inputs = removed

    data = {
        "person_id": [0],
        "person_household_id": [0],
        "person_household_role": ["parent"],
        "household_weight": [1.0],
        "salary__2024-01": [123.75],
        **dict.fromkeys(columns, 0),
    }
    return Microsimulation(
        tax_benefit_system=Model(),
        dataset=Dataset.from_dataframe(pd.DataFrame(data), "2024"),
    )


def test_removed_input_after_ten_raw_columns_has_its_own_warning(caplog):
    raw = [f"RAW_{i:02}" for i in range(12)]
    name = "first_home_mortgage_interest"
    with caplog.at_level(logging.WARNING):
        simulation = _load_with_removed_inputs(
            {name: "Use mortgage_interest"}, [name, *reversed(raw)]
        )

    assert caplog.messages == [
        (
            "The dataset contains removed or renamed inputs that were ignored: "
            f"{name}: Use mortgage_interest"
        ),
        "The dataset contains 12 column(s) that do not match any variable in "
        "the tax-benefit system and were ignored: "
        + ", ".join(raw[:10])
        + ", … (2 more)",
    ]
    np.testing.assert_array_equal(
        simulation.calculate("salary", "2024-01").values, [123.75]
    )


def test_all_removed_columns_keep_their_period_and_guidance(caplog):
    removed = {"old_input": "Use new_input", "other": "Drop this column"}
    columns = [f"old_input__{year}" for year in range(2014, 2025)]
    with caplog.at_level(logging.WARNING):
        _load_with_removed_inputs(removed, ["other", *columns])

    assert len(caplog.messages) == 1
    for column in columns:
        assert f"{column}: Use new_input" in caplog.messages[0]
    assert "other: Drop this column" in caplog.messages[0]


def test_known_columns_with_removed_input_registry_stay_quiet(caplog):
    with caplog.at_level(logging.WARNING):
        simulation = _load_with_removed_inputs({"old_input": "Use salary"}, [])

    assert not caplog.messages
    np.testing.assert_array_equal(
        simulation.calculate("salary", "2024-01").values, [123.75]
    )
