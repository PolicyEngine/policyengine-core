"""``get_memory_usage`` on storages, holders, populations and simulations.

``total_nb_bytes`` is the memory that stored arrays occupy, with each block of
memory counted once: an array stored under several periods, the whole array
that a view keeps in memory, and memory that several holders, or a simulation
and its branches, refer to. Memory that several holders refer to is counted in
the ``total_nb_bytes`` of the first of them (a simulation before its branches,
holders in the order they were made, the fast cache after the holders); each
later one reports it in ``shared_nb_bytes``. A holder's
``fast_cache_nb_bytes`` is the part of its ``total_nb_bytes`` that only the
simulation's fast cache holds.
"""

import sys

import numpy

from policyengine_core import periods
from policyengine_core.country_template import Simulation, situation_examples
from policyengine_core.data_storage import InMemoryStorage
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import VALUE_TYPES

MONTH = periods.period("2017-01")
FLOAT_DTYPE = numpy.dtype(VALUE_TYPES[float]["dtype"])
SALARY_NB_BYTES = 2 * FLOAT_DTYPE.itemsize


def _figures(usage: dict, expected: dict) -> dict:
    """The figures ``expected`` names, as ``usage`` reports them (``None`` if missing)."""
    return {key: usage.get(key) for key in expected}


def _couple(tax_benefit_system):
    return SimulationBuilder().build_from_entities(
        tax_benefit_system, situation_examples.couple
    )


def _sum_of_holders(usage: dict) -> int:
    return sum(entry["total_nb_bytes"] for entry in usage["by_variable"].values())


def test_storage_adds_the_size_of_each_array():
    storage = InMemoryStorage(is_eternal=False)
    storage.put(numpy.zeros(1, dtype=numpy.float32), "2017-01")
    storage.put(numpy.zeros(10, dtype=numpy.float32), "2017-02")

    assert storage.get_memory_usage()["total_nb_bytes"] == 4 + 40


def test_storage_counts_the_whole_array_a_view_keeps_in_memory():
    whole = numpy.zeros(100, dtype=numpy.float32)
    storage = InMemoryStorage(is_eternal=False)
    storage.put(whole[:10], "2017-01")

    assert storage.get_memory_usage()["total_nb_bytes"] == whole.nbytes


def test_object_array_counts_its_pointers_and_each_distinct_object_once():
    # Built at run time, so that no other code refers to the same string.
    long_text = "".join(["postal code ", "75001"])
    first = numpy.array([long_text, long_text, "short"], dtype=object)
    second = numpy.array([long_text], dtype=object)
    storage = InMemoryStorage(is_eternal=False)
    storage.put(first, "2017-01")
    storage.put(second, "2017-02")

    assert storage.get_memory_usage()["total_nb_bytes"] == (
        first.nbytes + second.nbytes + sys.getsizeof(first[0]) + sys.getsizeof(first[2])
    )


def test_a_holder_reports_memory_an_earlier_holder_counted_as_shared(
    tax_benefit_system,
):
    simulation = _couple(tax_benefit_system)
    area = numpy.asarray([100.0], dtype=FLOAT_DTYPE)
    simulation.set_input("accommodation_size", MONTH, area)
    simulation.set_input("rent", MONTH, area)

    for usage in (
        simulation.get_memory_usage(),
        simulation.household.get_memory_usage(),
    ):
        by_variable = usage["by_variable"]
        assert _figures(
            by_variable["accommodation_size"],
            {"total_nb_bytes": area.nbytes, "shared_nb_bytes": 0},
        ) == {"total_nb_bytes": area.nbytes, "shared_nb_bytes": 0}
        assert _figures(
            by_variable["rent"], {"total_nb_bytes": 0, "shared_nb_bytes": area.nbytes}
        ) == {"total_nb_bytes": 0, "shared_nb_bytes": area.nbytes}
        assert usage["total_nb_bytes"] == _sum_of_holders(usage)


def test_the_variables_filter_leaves_each_holders_figures_unchanged(
    tax_benefit_system,
):
    simulation = _couple(tax_benefit_system)
    area = numpy.asarray([100.0], dtype=FLOAT_DTYPE)
    simulation.set_input("accommodation_size", MONTH, area)
    simulation.set_input("rent", MONTH, area)

    usage = simulation.get_memory_usage(variables=["rent"])

    assert _figures(
        usage["by_variable"]["rent"],
        {"total_nb_bytes": 0, "shared_nb_bytes": area.nbytes},
    ) == {"total_nb_bytes": 0, "shared_nb_bytes": area.nbytes}
    assert usage["total_nb_bytes"] == 0


def test_a_branch_counts_the_arrays_it_shares_with_its_parent_once(
    tax_benefit_system,
):
    simulation = _couple(tax_benefit_system)
    branch = simulation.get_branch("branch")

    usage = simulation.get_memory_usage()
    branch_usage = usage.get("by_branch", {}).get("branch", {})
    branch_salary = branch_usage.get("by_variable", {}).get("salary", {})
    expected = {"total_nb_bytes": 0, "shared_nb_bytes": SALARY_NB_BYTES}
    assert _figures(branch_salary, expected) == expected
    assert usage["by_variable"]["salary"]["total_nb_bytes"] == SALARY_NB_BYTES
    assert usage["total_nb_bytes"] == _sum_of_holders(usage)

    # The branch copies the array the first time it reads it.
    branch.calculate("salary", MONTH)

    usage = simulation.get_memory_usage()
    branch_usage = usage["by_branch"]["branch"]
    expected = {"total_nb_bytes": SALARY_NB_BYTES, "shared_nb_bytes": 0}
    assert _figures(branch_usage["by_variable"]["salary"], expected) == expected
    assert branch_usage["total_nb_bytes"] == _sum_of_holders(branch_usage)
    assert usage["total_nb_bytes"] == (
        _sum_of_holders(usage) + branch_usage["total_nb_bytes"]
    )


def test_the_current_law_copy_is_reported_as_the_baseline_branch():
    simulation = Simulation(
        situation=situation_examples.couple,
        reform={"taxes.income_tax_rate": {"2017-01-01": 0.42}},
    )
    simulation.current_law_simulation()

    usage = simulation.get_memory_usage()
    copy_usage = usage.get("by_branch", {}).get("baseline", {})

    # The copy holds a copy of the salaries it was given, not the reform
    # simulation's arrays.
    copy_salary = copy_usage.get("by_variable", {}).get("salary", {})
    expected = {"total_nb_bytes": SALARY_NB_BYTES, "shared_nb_bytes": 0}
    assert _figures(copy_salary, expected) == expected
    assert usage["total_nb_bytes"] == (
        _sum_of_holders(usage) + copy_usage["total_nb_bytes"]
    )


def test_an_array_only_the_fast_cache_holds_is_counted_for_its_variable(
    tax_benefit_system,
):
    simulation = _couple(tax_benefit_system)
    simulation.calculate("disposable_income", MONTH)
    # A spiral's default value is kept in the fast cache without being stored
    # (see ``Simulation._calculate``); this sets one up directly.
    default = numpy.zeros(2, dtype=FLOAT_DTYPE)
    simulation._fast_cache[("income_tax", periods.period("2017-02"))] = default

    holder_usage = simulation.person.get_holder("income_tax").get_memory_usage()
    simulation_usage = simulation.get_memory_usage()

    expected = {
        "nb_arrays": 1,
        "total_nb_bytes": SALARY_NB_BYTES + default.nbytes,
        "fast_cache_nb_bytes": default.nbytes,
    }
    assert _figures(holder_usage, expected) == expected
    assert _figures(simulation_usage["by_variable"]["income_tax"], expected) == expected
    # The fast cache's other entries are the stored arrays themselves.
    stored_only = {"fast_cache_nb_bytes": 0, "total_nb_bytes": SALARY_NB_BYTES}
    assert (
        _figures(simulation_usage["by_variable"]["disposable_income"], stored_only)
        == stored_only
    )
    assert simulation_usage["total_nb_bytes"] == _sum_of_holders(simulation_usage)


def test_a_masked_array_counts_its_data_and_its_mask():
    data = numpy.zeros(10, dtype=numpy.float32)
    values = numpy.ma.array(data, mask=numpy.zeros(10, dtype=bool))
    storage = InMemoryStorage(is_eternal=False)
    storage.put(values, "2017-01")

    assert storage.get_memory_usage()["total_nb_bytes"] == data.nbytes + 10


def test_an_array_over_a_bytes_buffer_counts_the_whole_buffer():
    buffer = bytes(40)
    storage = InMemoryStorage(is_eternal=False)
    storage.put(numpy.frombuffer(buffer, dtype=numpy.float32)[:2], "2017-01")

    assert storage.get_memory_usage()["total_nb_bytes"] == len(buffer)


def test_the_fast_cache_adds_nothing_for_a_stored_object_array(tax_benefit_system):
    simulation = _couple(tax_benefit_system)
    # A text variable without ``max_length`` is stored as an ``object`` array.
    # The role is built at run time, so that no other code refers to it.
    role = "".join(["first ", "parent"])
    simulation.set_input(
        "person_household_role", "ETERNITY", numpy.array([role, role], dtype=object)
    )
    holder = simulation.person.get_holder("person_household_role")
    stored = holder.get_array("ETERNITY")
    # A formula variable's fast-cache entry is its stored array.
    simulation._fast_cache[("person_household_role", periods.period("ETERNITY"))] = (
        stored
    )

    expected = {
        "total_nb_bytes": stored.nbytes + sys.getsizeof(role),
        "fast_cache_nb_bytes": 0,
    }
    assert _figures(holder.get_memory_usage(), expected) == expected
    by_variable = simulation.get_memory_usage()["by_variable"]
    assert _figures(by_variable["person_household_role"], expected) == expected


def test_branches_of_branches_are_nested_and_filtered(tax_benefit_system):
    simulation = _couple(tax_benefit_system)
    branch = simulation.get_branch("branch")
    inner = branch.get_branch("inner")
    # The inner branch copies the salaries it reads; the outer one shares them.
    inner.calculate("salary", MONTH)

    usage = simulation.get_memory_usage(variables=["salary"])

    branch_usage = usage["by_branch"]["branch"]
    inner_usage = branch_usage["by_branch"]["inner"]
    assert list(branch_usage["by_variable"]) == ["salary"]
    assert list(inner_usage["by_variable"]) == ["salary"]
    assert branch_usage["by_variable"]["salary"]["total_nb_bytes"] == 0
    assert inner_usage["by_variable"]["salary"]["total_nb_bytes"] == SALARY_NB_BYTES
    assert branch_usage["total_nb_bytes"] == SALARY_NB_BYTES
    assert usage["total_nb_bytes"] == 2 * SALARY_NB_BYTES


def test_a_branch_registered_under_two_names_is_reported_once(tax_benefit_system):
    simulation = _couple(tax_benefit_system)
    branch = simulation.get_branch("branch")
    simulation.branches["other_name"] = branch

    assert list(simulation.get_memory_usage()["by_branch"]) == ["branch"]
