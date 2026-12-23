"""A synthetic system for derived values and branches inside formulas."""

import atexit
import shutil
import tempfile
import weakref

import numpy as np

from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.holders import set_input_divide_by_period
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import Variable


def _yearly(name, formula=None, **attributes):
    namespace = dict(
        value_type=float,
        entity=entities.Person,
        definition_period=periods.YEAR,
        label=name,
        **attributes,
    )
    if formula is not None:
        namespace["formula"] = formula
    return type(name, (Variable,), namespace)


def _inner_branch_formula(person, period):
    """Calculate a value in a branch that exists only while this formula runs."""
    simulation = person.simulation
    inner = simulation.get_branch("inner")
    try:
        inner.set_input("p_switch", period, np.ones(person.count))
        inner_value = inner.calculate("p_inner_only", period)
    finally:
        del simulation.branches["inner"]
    return inner_value + person("p_sum", period)


def _imported_uprating_formula(person, period):
    """Return an uprated value calculated in a temporary branch.

    The value is ``p_up`` doubled, calculated in a branch that exists only
    while this runs.
    """
    simulation = person.simulation
    temporary = simulation.get_branch("temporary_uprating")
    try:
        return temporary.calculate("p_up", period) * 2
    finally:
        del simulation.branches["temporary_uprating"]


def _monthly_formula(person, period):
    return (
        person("p_a", period)
        + person("p_b", period.this_year) / 12
        + person("p_m", period)
    )


def _monthly(name, formula=None, **attributes):
    namespace = dict(
        value_type=float,
        entity=entities.Person,
        definition_period=periods.MONTH,
        label=name,
        **attributes,
    )
    if formula is not None:
        namespace["formula"] = formula
    return type(name, (Variable,), namespace)


SYNTHETIC_VARIABLES = [
    # Inputs. p_up is uprated by a parameter that changes every year from
    # 2012 to 2015; p_c is given for 2012 only, and carried over where the
    # system carries inputs over.
    _yearly("p_a"),
    _yearly("p_b"),
    _yearly("p_up", uprating="taxes.income_tax_rate"),
    _yearly("p_c"),
    _yearly(
        "p_sum",
        lambda person, period: person("p_a", period) + 2 * person("p_b", period),
    ),
    _yearly(
        "p_prod",
        lambda person, period: (
            person("p_sum", period) * (1 + person("p_up", period) / 100)
        ),
    ),
    _yearly(
        "p_cond",
        lambda person, period: np.where(
            person("p_sum", period) > 60,
            person("p_prod", period),
            person("p_c", period),
        ),
    ),
    _yearly(
        "p_lag",
        lambda person, period: (
            person("p_sum", period.last_year) + person("p_a", period)
        ),
    ),
    # A monthly input; an input for a year is divided between its months.
    _monthly("p_m", set_input=set_input_divide_by_period),
    _monthly("p_month", _monthly_formula),
    _yearly("p_months", lambda person, period: person("p_month", period)),
    _yearly("p_switch", lambda person, period: np.zeros(person.count)),
    _yearly(
        "p_inner_only",
        lambda person, period: 3 * person("p_a", period) + person("p_switch", period),
    ),
    _yearly("p_inner", _inner_branch_formula),
    _yearly("p_imported_up", _imported_uprating_formula),
    # Reads itself a year earlier, back until core's spiral detection gives
    # up and returns the default.
    _yearly(
        "p_spiral", lambda person, period: person("p_spiral", period.last_year) + 1
    ),
]


def _synthetic_system(carry_over):
    class System(CountryTaxBenefitSystem):
        auto_carry_over_input_variables = carry_over

    system = System()
    system.add_variables(*SYNTHETIC_VARIABLES)
    # Not stored by simulations that opt out of the cache (``opt_out_cache``).
    system.cache_blacklist = {"p_sum", "p_inner_only"}
    return system


# Carry-over is left out of the property test's random programs: core's
# carry-over itself depends on calculation order (a later period calculated
# first stops an earlier input being carried into the years between), in any
# simulation.
SYNTHETIC_SYSTEM = _synthetic_system(carry_over=False)
CARRY_OVER_SYSTEM = _synthetic_system(carry_over=True)

PEOPLE = 3
YEARS = ["2012", "2013", "2014", "2015"]


_RUN_DIRECTORY = None


def _run_directory():
    """Return a directory for this process's simulation directories, removed at exit.

    A run killed before it can remove them leaves this one directory behind,
    not one for each simulation still alive.
    """
    global _RUN_DIRECTORY
    if _RUN_DIRECTORY is None:
        _RUN_DIRECTORY = tempfile.mkdtemp(prefix="policyengine-branch-tests-")
        atexit.register(shutil.rmtree, _RUN_DIRECTORY, ignore_errors=True)
    return _RUN_DIRECTORY


def synthetic_simulation(
    inputs, memory_config=None, system=SYNTHETIC_SYSTEM, *, opt_out_cache=False
):
    """Build a simulation of ``PEOPLE`` people given ``inputs`` before anything else."""
    simulation = SimulationBuilder().build_default_simulation(system, count=PEOPLE)
    simulation.opt_out_cache = opt_out_cache
    if memory_config is not None:
        # A directory of its own, removed once the simulation is
        # garbage-collected, or at interpreter exit if it is still alive then
        # (a system keeps the last simulation built with it). Its branches
        # keep it alive (``parent_branch``), so the directory lasts while any
        # of them can read it. Not a pytest ``tmp_path``: the property test
        # builds simulations in each of its examples.
        directory = tempfile.mkdtemp(dir=_run_directory())
        weakref.finalize(simulation, shutil.rmtree, directory, ignore_errors=True)
        simulation._data_storage_dir = directory
        simulation.memory_config = memory_config
        # Holders read the memory configuration when created; nothing is
        # stored yet, so create them again. Create them all here, so every
        # branch's holders are copies of these: a holder first created in a
        # branch would own (and remove on deletion) a directory the whole
        # family's disk storage shares.
        for population in simulation.populations.values():
            population._holders = {}
        for variable in system.variables:
            disk_storage = simulation.get_holder(variable)._disk_storage
            # The directory is removed as a whole, above. A disk storage
            # removing its own subdirectory too, when collected with the
            # simulation, could find it already gone.
            if disk_storage is not None:
                disk_storage.preserve_storage_dir = True
    for (variable, period), values in sorted(
        inputs.items(),
        key=lambda item: periods.key_period_size(periods.period(item[0][1])),
    ):
        simulation.set_input(variable, period, np.asarray(values, dtype=float))
    return simulation


ROOT_INPUTS = {
    **{("p_a", year): (10.0 * i, 20.0, 35.0 + i) for i, year in enumerate(YEARS)},
    **{("p_b", year): (5.0, 15.0 + i, 25.0) for i, year in enumerate(YEARS)},
    ("p_up", "2012"): (100.0, 200.0, 300.0),
    ("p_c", "2012"): (7.0, 8.0, 9.0),
    **{
        ("p_m", f"{year}-{month:02d}"): (1.0 * month, 2.0, 0.5 * month)
        for year in (2013, 2014)
        for month in range(1, 13)
    },
}


# ----- A system whose formulas choose between branches, as itemization does ----- #

# How many times each counted formula ran.
FORMULA_RUNS = {"agi": 0}


def _agi(person, period):
    FORMULA_RUNS["agi"] += 1
    return person("earn", period) * 1.0


def _tax_if(choice):
    """Tax with ``choose`` set to ``choice``, from a branch deleted afterwards."""

    def formula(person, period):
        simulation = person.simulation
        name = f"choose_{choice}"
        branch = simulation.get_branch(name)
        try:
            branch.set_input("choose", period, np.full(person.count, float(choice)))
            return branch.calculate("tax", period)
        finally:
            del simulation.branches[name]

    return formula


def _marginal_rate(person, period):
    """Net income with one more unit of earnings, from a branch, as MTRs are."""
    simulation = person.simulation
    branch = simulation.get_branch("raise")
    try:
        branch.set_input("earn", period, person("earn", period) + 1)
        return branch.calculate("net", period) - person("net", period)
    finally:
        del simulation.branches["raise"]


def _from_persistent_branch(person, period):
    """Read a value from a branch kept between calls."""
    return person.simulation.get_branch("persistent").calculate("tax", period)


BRANCHING_VARIABLES = [
    _yearly("earn"),
    _yearly("agi", _agi),
    _yearly(
        "tax",
        lambda person, period: (
            person("agi", period) * (0.2 - 0.05 * person("choose", period))
        ),
    ),
    _yearly("tax_if_chosen", _tax_if(1)),
    _yearly("tax_if_not_chosen", _tax_if(0)),
    _yearly(
        "choose",
        lambda person, period: (
            (person("tax_if_chosen", period) < person("tax_if_not_chosen", period))
            * 1.0
        ),
    ),
    _yearly(
        "net", lambda person, period: person("agi", period) - person("tax", period)
    ),
    _yearly("marginal_rate", _marginal_rate),
    _yearly("from_persistent_branch", _from_persistent_branch),
]

BRANCHING_SYSTEM = CountryTaxBenefitSystem()
BRANCHING_SYSTEM.add_variables(*BRANCHING_VARIABLES)


def branching_simulation(earn=(10.0, 20.0, 30.0), period="2020"):
    simulation = SimulationBuilder().build_default_simulation(
        BRANCHING_SYSTEM, count=len(earn)
    )
    simulation.set_input("earn", period, np.asarray(earn))
    return simulation


# ----- Simulations of the country template, for the examples ----- #


JANUARY = periods.period("2017-01")

SITUATION = {
    "persons": {
        "a": {"birth": {"ETERNITY": "1980-01-01"}, "salary": {"2017-01": 4000}},
        "b": {"birth": {"ETERNITY": "1985-01-01"}, "salary": {"2017-01": 1000}},
    },
    "households": {
        "h": {
            "parents": ["a", "b"],
            "accommodation_size": {"2017-01": 80},
            "housing_occupancy_status": {"2017-01": "tenant"},
            "rent": {"2017-01": 900},
        }
    },
}


def _build(tax_benefit_system, situation=SITUATION):
    return SimulationBuilder().build_from_entities(tax_benefit_system, situation)


def _with_salary(tax_benefit_system, salary, period=JANUARY):
    """Build a new simulation given ``salary`` before calculating anything."""
    simulation = _build(tax_benefit_system)
    simulation.set_input("salary", period, np.asarray(salary, dtype=float))
    return simulation


def _stored_keys(simulation, variable):
    return set(simulation.get_holder(variable)._memory_storage._arrays)


def _one_person_system(*variables):
    from policyengine_core.country_template import CountryTaxBenefitSystem

    system = CountryTaxBenefitSystem()
    system.add_variables(*variables)
    return system


def _yearly_variable(name, formula=None):
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    namespace = {
        "value_type": float,
        "entity": entities.Person,
        "definition_period": periods.YEAR,
        "label": name,
    }
    if formula is not None:
        namespace["formula"] = formula
    return type(name, (Variable,), namespace)
