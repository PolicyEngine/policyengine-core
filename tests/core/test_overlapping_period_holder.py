import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.holders import Holder, helpers
from policyengine_core.simulations import SimulationBuilder


def test_joint_publication_scans_holder_keys_once(tax_benefit_system, monkeypatch):
    check_overlap = helpers._is_calculated_overlapping
    year_count = 1_000
    month_count = 12 * year_count
    visits = 0

    def count_key(*args):
        nonlocal visits
        visits += 1
        if visits > month_count:
            pytest.fail("Joint publication repeatedly scans the holder's storage keys")
        return check_overlap(*args)

    monkeypatch.setattr(helpers, "_is_calculated_overlapping", count_key)
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {"A": {}},
            "households": {
                "A": {
                    "parents": ["A"],
                    "rent": {"2000-01": 1, f"year:2000:{year_count}": month_count},
                }
            },
        },
    )

    holder = simulation.get_holder("rent")
    input_periods = holder.get_input_periods()
    total = sum(np.asarray(holder.get_array(period)).item() for period in input_periods)
    assert visits == month_count
    assert len(input_periods) == month_count
    assert total == month_count
    february = periods.period("2000-02")
    assert february is not None
    np.testing.assert_array_equal(simulation.calculate("rent", february), [1])


def test_joint_publication_keeps_class_level_holder_setter(
    tax_benefit_system, monkeypatch
):
    original_set_input = Holder.set_input
    written = []

    def record_set_input(holder, period, array):
        written.append(period)
        original_set_input(holder, period, array)

    monkeypatch.setattr(Holder, "set_input", record_set_input)
    SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {"A": {}},
            "households": {
                "A": {"parents": ["A"], "rent": {"2022-01": 10, "2022": 120}}
            },
        },
    )
    year = periods.period("2022")
    assert year is not None
    assert written == year.get_subperiods(periods.MONTH)


def test_incremental_divide_fills_vacancies_per_household(tax_benefit_system):
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {"A": {}, "B": {}},
            "households": {
                "A": {"parents": ["A"], "rent": {"2022-01": 10, "2022": 120}},
                "B": {"parents": ["B"]},
            },
        },
    )
    year = periods.period("2022")
    assert year is not None
    months = year.get_subperiods(periods.MONTH)
    with pytest.raises(ValueError, match=r"Inconsistent input: variable rent"):
        simulation.set_input("rent", year, [121, 240])
    for month in months:
        np.testing.assert_array_equal(simulation.calculate("rent", month), [10, 0])

    simulation.set_input("rent", year, [120, 240])

    holder = simulation.get_holder("rent")
    for month in months:
        np.testing.assert_array_equal(holder.get_array(month), [10, 20])
        np.testing.assert_array_equal(simulation.calculate("rent", month), [10, 20])
