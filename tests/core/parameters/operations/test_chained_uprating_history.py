from numpy.testing import assert_array_equal

import pytest

from policyengine_core.parameters import ParameterNode, uprate_parameters


def chained_parameters(values, index, uprating="index", derived=None):
    data = {
        "amount": {"values": values, "metadata": {"uprating": uprating}},
        "index": {"values": index},
    }
    if derived is not None:
        data["derived"] = {"values": derived, "metadata": {"uprating": "amount"}}
    return uprate_parameters(ParameterNode(data=data))


def history(parameter):
    return [(entry.instant_str, entry.value) for entry in parameter.values_list]


def test_chained_uprating_projects_before_terminal_null():
    root = chained_parameters(
        {"2024-01-01": 100, "2026-01-01": None},
        {"2024-01-01": 100, "2025-01-01": 125, "2026-01-01": 150, "2027-01-01": 175},
        {"parameter": "index", "start_instant": "2024-01-01"},
    )

    assert root.amount("2025-01-01") == 125
    assert root.amount("2026-01-01") is None
    assert root.amount("2027-01-01") is None
    assert history(root.amount) == [
        ("2026-01-01", None),
        ("2025-01-01", 125),
        ("2024-01-01", 100),
    ]


@pytest.mark.parametrize(
    "occupied_index, rounding",
    [
        pytest.param(None, {}, id="null"),
        pytest.param(200, {}, id="numeric"),
        pytest.param(float("inf"), {"rounding": 1.0}, id="infinite"),
    ],
)
def test_chained_uprating_keeps_explicit_value_for_dependents(occupied_index, rounding):
    root = chained_parameters(
        {"2024-01-01": 100, "2025-01-01": 125},
        {"2024-01-01": 100, "2025-01-01": occupied_index, "2026-01-01": 150},
        {"parameter": "index", "start_instant": "2024-01-01", **rounding},
        derived={"2024-01-01": 50},
    )

    assert history(root.amount) == [
        ("2026-01-01", 150),
        ("2025-01-01", 125),
        ("2024-01-01", 100),
    ]
    assert history(root.derived) == [
        ("2026-01-01", 75),
        ("2025-01-01", 62.5),
        ("2024-01-01", 50),
    ]


def test_chained_uprating_skips_undefined_index_after_zero_anchor():
    root = chained_parameters(
        {"2024-01-01": 100},
        {"2024-01-01": 0, "2025-01-01": 100, "2026-01-01": None},
        derived={"2025-01-01": 90},
    )

    assert root.derived("2026-01-01") == 90
    assert history(root.amount) == [("2025-01-01", 0), ("2024-01-01", 100)]
    assert history(root.derived) == [("2025-01-01", 90)]


@pytest.mark.parametrize(
    "amount, anchor",
    [
        pytest.param(float("-inf"), 0, id="infinite-amount"),
        pytest.param(-90, -0.0, id="negative-zero-anchor"),
    ],
)
def test_chained_uprating_projects_zero_from_zero_anchor(amount, anchor):
    root = chained_parameters(
        {"2024-01-01": amount}, {"2024-01-01": anchor, "2025-01-01": 100}
    )

    assert root.amount("2025-01-01") == 0


def test_chained_uprating_rounds_negative_amount_at_monthly_index_dates():
    root = chained_parameters(
        {"2025-01-01": -20},
        {"2025-01-01": 100, "2025-02-01": 125, "2025-03-01": 0},
        {"parameter": "index", "rounding": {"type": "nearest", "interval": 10}},
    )

    assert history(root.amount) == [
        ("2025-03-01", 0),
        ("2025-02-01", -20),
        ("2025-01-01", -20),
    ]


@pytest.mark.parametrize(
    "end_date, effective, projections",
    [
        pytest.param("2017-04-01", {}, [], id="already-ended"),
        pytest.param(
            "2019-04-01",
            {"effective": "2018-04-01"},
            [("2018-04-01", 3)],
            id="project-before-end",
        ),
    ],
)
def test_cadence_uprating_stops_at_terminal_null(end_date, effective, projections):
    root = chained_parameters(
        {"2016-04-01": 2, end_date: None},
        {"2016-10-01": 4, "2017-10-01": 6, "2018-10-01": 3},
        {
            "parameter": "index",
            "at_defined_interval": {
                "start": "2000-10-01",
                "end": "2001-10-01",
                "enactment": "2002-04-01",
                **effective,
            },
        },
    )

    assert root.amount(end_date) is None
    assert root.amount("2020-04-01") is None
    assert history(root.amount) == [(end_date, None), *projections, ("2016-04-01", 2)]


def test_chained_uprating_supplies_pre_end_income_tax_rate_to_formula():
    from policyengine_core.country_template import system
    from policyengine_core.simulations import SimulationBuilder

    tax_benefit_system = system.clone()
    tax_benefit_system.parameters = uprate_parameters(
        ParameterNode(
            data={
                "taxes": {
                    "income_tax_rate": {
                        "values": {"2024-01-01": 0.20, "2026-01-01": None},
                        "metadata": {
                            "uprating": {
                                "parameter": "synthetic_index",
                                "start_instant": "2024-01-01",
                            }
                        },
                    }
                },
                "synthetic_index": {
                    "values": {
                        "2024-01-01": 100,
                        "2025-01-01": 125,
                        "2026-01-01": 150,
                        "2027-01-01": 175,
                    }
                },
            }
        )
    )
    simulation = SimulationBuilder().build_from_entities(
        tax_benefit_system,
        {
            "persons": {
                "adult1": {"salary": {"2025-01": 10_000}},
                "adult2": {"salary": {"2025-01": 20_000}},
            },
            "households": {"home": {"parents": ["adult1", "adult2"]}},
        },
    )

    assert_array_equal(simulation.calculate("income_tax", "2025-01"), [2500, 5000])
