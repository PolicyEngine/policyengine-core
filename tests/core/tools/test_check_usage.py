"""Tests for what ``policyengine-core check-usage`` reports.

``tests/fixtures/usage_check`` holds two small country packages: one that uses core
in each way that core doesn't support, and one that uses only what it supports. The
other tests write the package that they check. The command parses a package's files
and never imports them, so none of these packages can run.
"""

import shutil

import pytest

from tests.fixtures.check_usage_command import (
    EXAMPLES,
    FINDINGS,
    NO_FINDING,
    check_usage,
    write_package,
)


def entries(tmp_path, kind, files):
    """Write a package of the files given, and return what is reported for a kind."""
    result = check_usage(write_package(tmp_path / "country", files))
    assert result.err == ""
    return result.entries[kind]


# --- the two example packages -----------------------------------------------


def test_private_names_are_reported():
    result = check_usage(EXAMPLES / "with_findings")

    assert result.exit_code == FINDINGS
    assert result.entries["private-names"] == [
        (
            "with_findings/saved_values.py :: <module> :: "
            "from policyengine_core.simulations.simulation import _latest_input_key"
        ),
        "with_findings/saved_values.py :: is_saved :: simulation._fast_cache",
    ]


def test_assignments_are_reported():
    result = check_usage(EXAMPLES / "with_findings")

    assert result.exit_code == FINDINGS
    assert result.entries["assignments"] == [
        "with_findings/start_up.py :: install :: Simulation.default_input_period"
    ]


def test_overrides_are_reported():
    result = check_usage(EXAMPLES / "with_findings")

    assert result.exit_code == FINDINGS
    assert result.entries["overrides"] == [
        (
            "with_findings/simulation.py :: CountrySimulation.set_input :: "
            "Simulation.set_input"
        )
    ]


def test_supported_use_is_not_reported():
    result = check_usage(EXAMPLES / "without_findings")

    assert result.exit_code == NO_FINDING
    assert result.out == (
        "private-names: 0 findings\n\nassignments: 0 findings\n\n"
        "overrides: 0 findings\n"
    )


def test_tests_are_reported_only_when_included():
    entry = "with_findings/tests/helpers.py :: stored_values :: simulation._fast_cache"

    without_tests = check_usage(EXAMPLES / "with_findings")
    with_tests = check_usage(EXAMPLES / "with_findings", "--include-tests")

    assert entry not in without_tests.out
    assert entry in with_tests.entries["private-names"]


def test_entries_do_not_change_when_lines_move(tmp_path):
    moved = tmp_path / "with_findings"
    shutil.copytree(EXAMPLES / "with_findings", moved)
    for file in moved.rglob("*.py"):
        text = file.read_text(encoding="utf-8")
        file.write_text(
            "# A new first row.\n\n" + text.replace("\n    ", "\n\n    # New.\n    "),
            encoding="utf-8",
        )

    before = check_usage(EXAMPLES / "with_findings")
    after = check_usage(moved)

    assert before.out.startswith("private-names: 2 findings\n")
    assert after.out == before.out


# --- private names ----------------------------------------------------------

SIMULATION_IMPORT = "from policyengine_core.simulations import Simulation\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "import policyengine_core._public_names",
            ["<module> :: import policyengine_core._public_names"],
            id="import-of-private-module",
        ),
        pytest.param(
            "from policyengine_core._public_names import read_public_names",
            [
                (
                    "<module> :: "
                    "from policyengine_core._public_names import read_public_names"
                )
            ],
            id="import-from-private-module",
        ),
        pytest.param(
            "import policyengine_core.simulations.simulation as core\n"
            "def latest(holder):\n"
            "    return core._latest_input_key(holder)\n",
            ["latest :: core._latest_input_key"],
            id="private-function-of-renamed-module",
        ),
        pytest.param(
            "def saved(simulation):\n"
            "    return getattr(simulation, '_fast_cache', None)\n",
            ["saved :: getattr(simulation, '_fast_cache', None)"],
            id="getattr",
        ),
        pytest.param(
            "def empty(simulation):\n"
            "    setattr(simulation, '_fast_cache', {'a long': 'value'})\n",
            ["empty :: setattr(simulation, '_fast_cache', ...)"],
            id="setattr-without-its-value",
        ),
        pytest.param(
            "def empty(simulation):\n"
            "    for name in ('_fast_cache', 'step_timings'):\n"
            "        delattr(simulation, name)\n",
            ["empty :: delattr(simulation, name)"],
            id="names-from-a-loop",
        ),
        pytest.param(
            "NAMES = ['_fast_cache']\n"
            "def saved(simulation):\n"
            "    return [getattr(simulation, name) for name in NAMES]\n",
            ["saved :: getattr(simulation, name)"],
            id="names-from-a-module-constant",
        ),
        pytest.param(
            "def empty(simulation):\n"
            "    simulation.__dict__['_fast_cache'] = {}\n"
            "    vars(simulation).pop('_fast_cache')\n"
            "    return '_fast_cache' in vars(simulation)\n",
            [
                "empty :: '_fast_cache' in vars(simulation)",
                "empty :: simulation.__dict__['_fast_cache']",
                "empty :: vars(simulation).pop('_fast_cache')",
            ],
            id="attributes-by-name",
        ),
        pytest.param(
            "class Reader:\n"
            "    class Inner:\n"
            "        def read(self, simulation):\n"
            "            return (lambda: simulation._fast_cache)()\n",
            ["Reader.Inner.read :: simulation._fast_cache"],
            id="function-around-a-lambda",
        ),
        pytest.param(
            "import numpy as np\nrows = np._fast_cache\ntext = 'a'._fast_cache\n",
            [],
            id="another-library",
        ),
        pytest.param(
            "class Table:\n"
            "    def __init__(self):\n"
            "        self._fast_cache = {}\n"
            "def saved(table):\n"
            "    return table._fast_cache\n",
            [],
            id="name-the-package-defines",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class Table:\n"
            "    def __init__(self):\n"
            "        self._fast_cache = {}\n"
            "def saved(simulation: Simulation | None):\n"
            "    return simulation._fast_cache\n",
            ["saved :: simulation._fast_cache"],
            id="annotation-tells-it-is-cores",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountrySimulation(Simulation):\n"
            "    def __init__(self):\n"
            "        self._fast_cache = {}\n"
            "        self._country_rows = {}\n",
            ["CountrySimulation.__init__ :: self._fast_cache"],
            id="attribute-that-a-subclass-sets",
        ),
        pytest.param(
            "from typing import Optional\n" + SIMULATION_IMPORT + "class Table:\n"
            "    _fast_cache = {}\n"
            "def saved(simulation: Optional['Simulation']):\n"
            "    return simulation._fast_cache\n",
            ["saved :: simulation._fast_cache"],
            id="quoted-inside-an-annotation",
        ),
        pytest.param(
            "class Table:\n"
            "    def _calculate(self):\n"
            "        return 1\n"
            "class LongTable(Table):\n"
            "    def _calculate(self):\n"
            "        return super()._calculate()\n",
            [],
            id="method-of-the-packages-own-base",
        ),
        pytest.param(
            "def contexts(simulation):\n    return simulation._user_input_contexts\n",
            ["contexts :: simulation._user_input_contexts"],
            id="attribute-that-core-sets-from-another-class",
        ),
        pytest.param(
            "from policyengine_core.model_api import Variable\n"
            "class income(Variable):\n"
            "    def formula(person, period, parameters):\n"
            "        person._holders = {}\n"
            "def saved(population):\n"
            "    return population._holders\n",
            ["income.formula :: person._holders", "saved :: population._holders"],
            id="population-that-a-formula-is-given",
        ),
        pytest.param(
            "def layers(model):\n    return model._modules, model._lookup_orders\n",
            [],
            id="attribute-of-the-commands-own-code",
        ),
        pytest.param(
            "import typing\n" + SIMULATION_IMPORT + "class Table:\n"
            "    _fast_cache = {}\n"
            "def optional(simulation: typing.Optional[Simulation]):\n"
            "    return simulation._fast_cache\n"
            "def union(simulation: 'typing.Union[Simulation, None]'):\n"
            "    return simulation._fast_cache\n"
            "def variable(make):\n"
            "    simulation: Simulation = make()\n"
            "    return simulation._fast_cache\n",
            [
                "optional :: simulation._fast_cache",
                "union :: simulation._fast_cache",
                "variable :: simulation._fast_cache",
            ],
            id="other-annotations",
        ),
        pytest.param(
            "def cached(build):\n"
            "    simulation = None\n"
            "    def load():\n"
            "        nonlocal simulation\n"
            "        simulation = build()\n"
            "    return lambda: simulation._fast_cache\n",
            ["cached :: simulation._fast_cache"],
            id="name-set-by-an-inner-function",
        ),
        pytest.param(
            "NAMES = {'_fast_cache'}\n"
            "def empty(simulation):\n"
            "    for name in (*NAMES, 'trace'):\n"
            "        delattr(simulation, name)\n"
            "def reset(simulation):\n"
            "    for name, value in (('trace', 1), ('_fast_cache', {})):\n"
            "        setattr(simulation, name, value)\n"
            "def fill(simulation):\n"
            "    for name, value in {'_fast_cache': {}}.items():\n"
            "        setattr(simulation, name, value)\n",
            [
                "empty :: delattr(simulation, name)",
                "fill :: setattr(simulation, name, ...)",
                "reset :: setattr(simulation, name, ...)",
            ],
            id="names-from-sets-pairs-and-dictionaries",
        ),
        pytest.param(
            "class Mixin:\n"
            "    def _calculate(self, name):\n"
            "        return super()._calculate(name)\n"
            "def value(simulation):\n"
            "    return simulation._calculate('income')\n",
            [
                "Mixin._calculate :: super()._calculate",
                "value :: simulation._calculate",
            ],
            id="method-that-calls-cores-next",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountrySimulation(Simulation):\n"
            "    @classmethod\n"
            "    def start(cls):\n"
            "        return cls._calculate\n"
            "    @staticmethod\n"
            "    def first(rows):\n"
            "        return rows._first_row\n",
            ["CountrySimulation.start :: cls._calculate"],
            id="class-method",
        ),
        pytest.param(
            "def last(simulations):\n"
            "    simulation = None\n"
            "    for simulation in simulations:\n"
            "        simulation.calculate('income')\n"
            "    return simulation._fast_cache\n"
            "def values(simulation):\n"
            "    return simulation._fast_cache\n"
            "values(None)\n",
            ["last :: simulation._fast_cache", "values :: simulation._fast_cache"],
            id="name-that-is-also-none",
        ),
        pytest.param(
            "EMPTY = {'_fast_cache': {}}\n"
            "def drop(simulation, names=('_fast_cache',)):\n"
            "    for name in names:\n"
            "        delattr(simulation, name)\n"
            "def read(simulation, name):\n"
            "    return getattr(simulation, name)\n"
            "def reset(simulation):\n"
            "    read(simulation, '_fast_cache')\n"
            "    for name, value in EMPTY.items():\n"
            "        setattr(simulation, name, value)\n",
            [
                "drop :: delattr(simulation, name)",
                "read :: getattr(simulation, name)",
                "reset :: setattr(simulation, name, ...)",
            ],
            id="names-from-a-named-dictionary-a-default-and-a-call",
        ),
        pytest.param(
            "class Rule:\n"
            "    def formula(self):\n"
            "        self._files = []\n"
            "        return self._files\n"
            "class Node:\n"
            "    pass\n"
            "def build():\n"
            "    node = Node()\n"
            "    node._children = []\n"
            "    return node\n",
            [],
            id="attributes-of-the-packages-own-objects",
        ),
        pytest.param(
            "simulation = 'income'\n"
            "def cached(build):\n"
            "    def load():\n"
            "        nonlocal simulation\n"
            "        simulation = build()\n"
            "    simulation = 'tax'\n"
            "    load()\n"
            "    return simulation._fast_cache\n",
            ["cached :: simulation._fast_cache"],
            id="inner-function-before-the-name-that-it-sets",
        ),
        pytest.param(
            "from unittest.mock import patch\n"
            "def replace(monkeypatch, simulation):\n"
            "    monkeypatch.setattr(simulation, '_fast_cache', {})\n"
            "    object.__setattr__(simulation, '_fast_cache', {})\n"
            "    patch.object(simulation, '_calculate')\n",
            [
                "replace :: monkeypatch.setattr(simulation, '_fast_cache', ...)",
                "replace :: object.__setattr__(simulation, '_fast_cache', ...)",
                "replace :: patch.object(simulation, '_calculate')",
            ],
            id="other-functions-that-take-a-name",
        ),
        pytest.param(
            "from policyengine_core.simulations import simulation as core\n"
            "def read():\n"
            "    return core._latest_input_key, core._no_such_name\n",
            ["read :: core._latest_input_key"],
            id="name-that-cores-module-lacks",
        ),
    ],
)
def test_private_names(tmp_path, source, expected):
    found = entries(tmp_path, "private-names", {"module.py": source})

    assert found == [f"country/module.py :: {entry}" for entry in expected]


def test_name_that_another_file_sets(tmp_path):
    found = entries(
        tmp_path,
        "private-names",
        {
            "state.py": "simulation = None\n",
            "start.py": "from country import state\n"
            "def start(build):\n"
            "    state.simulation = build()\n",
            "views.py": "from country import state\n"
            "def show():\n"
            "    return state.simulation._fast_cache\n",
        },
    )

    assert found == ["country/views.py :: show :: state.simulation._fast_cache"]


def test_core_class_is_followed_across_files(tmp_path):
    found = entries(
        tmp_path,
        "private-names",
        {
            "base.py": "from policyengine_core.simulations import Simulation as Core\n"
            "class Base(Core):\n    pass\n",
            "__init__.py": "from .base import *\n",
            "table.py": "class Table:\n    _fast_cache = {}\n",
            "model.py": "from country import Base\n"
            "class Model(Base):\n"
            "    def saved(self):\n"
            "        return self._fast_cache\n",
        },
    )

    assert found == ["country/model.py :: Model.saved :: self._fast_cache"]


# --- assignments ------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "from policyengine_core.simulations import Simulation as Core\n"
            "Same = Core\n"
            "Same.trace = True\n",
            ["<module> :: Same.trace"],
            id="renamed-class",
        ),
        pytest.param(
            SIMULATION_IMPORT + "def patch(name, function):\n"
            "    setattr(Simulation, name, function)\n"
            "    del Simulation.clone\n",
            ["patch :: Simulation.clone", "patch :: setattr(Simulation, name, ...)"],
            id="setattr-and-del",
        ),
        pytest.param(
            "from policyengine_core.tools import simulation_dumper\n"
            "def install(restore):\n"
            "    simulation_dumper.restore_simulation = restore\n",
            ["install :: simulation_dumper.restore_simulation"],
            id="function-of-a-core-module",
        ),
        pytest.param(
            SIMULATION_IMPORT + "def install(simulation_class, function):\n"
            "    simulation_class.clone = function\n"
            "def install_all(function):\n"
            "    install(Simulation, function)\n",
            ["install :: simulation_class.clone"],
            id="class-given-to-a-function",
        ),
        pytest.param(
            SIMULATION_IMPORT + "def install_all(function):\n"
            "    def install(simulation_class):\n"
            "        simulation_class.clone = function\n"
            "    install(simulation_class=Simulation)\n",
            ["install_all.install :: simulation_class.clone"],
            id="class-given-to-an-inner-function",
        ),
        pytest.param(
            "from policyengine_core import country_api\n"
            "CLASSES = (country_api.Simulation, country_api.Microsimulation)\n"
            "for simulation_class in CLASSES:\n"
            "    simulation_class.trace = True\n",
            ["<module> :: simulation_class.trace"],
            id="classes-from-a-loop",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountrySimulation(Simulation):\n"
            "    pass\n"
            "def install(simulation_class, function):\n"
            "    simulation_class.clone = function\n"
            "def install_all(function):\n"
            "    install(CountrySimulation, function)\n"
            "    install(Simulation, function)\n"
            "    for each in (CountrySimulation, Simulation):\n"
            "        each.trace = True\n",
            ["install :: simulation_class.clone", "install_all :: each.trace"],
            id="cores-class-after-the-packages",
        ),
        pytest.param(
            SIMULATION_IMPORT
            + "def install(simulation_class: type[Simulation], function):\n"
            "    simulation_class.clone = function\n",
            ["install :: simulation_class.clone"],
            id="class-by-its-annotation",
        ),
        pytest.param(
            "CORE = None\n"
            "def load():\n"
            "    global CORE\n"
            "    from policyengine_core.simulations import Simulation\n"
            "    CORE = Simulation\n"
            "def install(function):\n"
            "    CORE.clone = function\n",
            ["install :: CORE.clone"],
            id="global-name-set-by-a-function",
        ),
        pytest.param(
            "from policyengine_core.tools.simulation_dumper import dump_simulation\n"
            "def install(function):\n"
            "    dump_simulation.__code__ = function.__code__\n",
            ["install :: dump_simulation.__code__"],
            id="code-of-a-core-function",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class Simulation(Simulation):\n"
            "    names = Simulation.names\n"
            "Simulation.trace = True\n"
            "Simulation.names.first = 'income'\n",
            [],
            id="class-with-the-name-of-cores",
        ),
        pytest.param(
            SIMULATION_IMPORT + "def install(target: type['Simulation'], function):\n"
            "    target.clone = function\n"
            "def replace(function, target=Simulation):\n"
            "    target.clone = function\n",
            ["install :: target.clone", "replace :: target.clone"],
            id="class-in-a-signature",
        ),
        pytest.param(
            SIMULATION_IMPORT + "def install(simulation: Simulation, function):\n"
            "    type(simulation).clone = function\n"
            "    simulation.__class__.trace = True\n",
            [
                "install :: simulation.__class__.trace",
                "install :: type(simulation).clone",
            ],
            id="class-of-an-object",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountrySimulation(Simulation):\n"
            "    pass\n"
            "def install(simulation, function):\n"
            "    CountrySimulation.rate = 1\n"
            "    simulation.trace = True\n"
            "    function.calls = 0\n",
            [],
            id="class-of-the-package-and-objects",
        ),
    ],
)
def test_assignments(tmp_path, source, expected):
    found = entries(tmp_path, "assignments", {"module.py": source})

    assert found == [f"country/module.py :: {entry}" for entry in expected]


# --- overrides --------------------------------------------------------------

SYSTEM_IMPORT = "from policyengine_core.taxbenefitsystems import TaxBenefitSystem\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            SIMULATION_IMPORT + "class Clones:\n"
            "    def clone(self):\n"
            "        return super().clone()\n"
            "class CountrySimulation(Clones, Simulation):\n"
            "    pass\n",
            ["Clones.clone :: Simulation.clone"],
            id="class-listed-before-cores",
        ),
        pytest.param(
            "class Loads:\n"
            "    def load_extension(self, extension):\n"
            "        super().load_extension(extension)\n"
            "    def clone(self):\n"
            "        return self\n"
            "def system_class(system):\n"
            "    return type('Loading', (Loads, type(system)), {})\n",
            [
                "Loads.clone :: TaxBenefitSystem.clone",
                "Loads.load_extension :: TaxBenefitSystem.load_extension",
            ],
            id="class-joined-to-cores-when-run",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountrySimulation(Simulation):\n"
            "    @property\n"
            "    def _fast_cache(self):\n"
            "        return {}\n"
            "    @_fast_cache.setter\n"
            "    def _fast_cache(self, value):\n"
            "        pass\n",
            ["CountrySimulation._fast_cache :: Simulation._fast_cache"],
            id="property-for-a-private-attribute",
        ),
        pytest.param(
            SIMULATION_IMPORT + "def slower_clone(self):\n"
            "    return self\n"
            "class CountrySimulation(Simulation):\n"
            "    clone = slower_clone\n",
            ["CountrySimulation.clone :: Simulation.clone"],
            id="method-defined-outside-the-class",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountrySimulation(Simulation):\n"
            "    clone = lambda self: self\n",
            ["CountrySimulation.clone :: Simulation.clone"],
            id="method-that-is-a-lambda",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class Clones:\n"
            "    def slower(self):\n"
            "        return self\n"
            "class CountrySimulation(Simulation):\n"
            "    clone = Clones.slower\n"
            "    calculate = Simulation.calculate_add\n",
            [
                "CountrySimulation.calculate :: Simulation.calculate",
                "CountrySimulation.clone :: Simulation.clone",
            ],
            id="method-of-another-class",
        ),
        pytest.param(
            "from policyengine_core.simulations import Microsimulation\n"
            "from policyengine_core.reforms import Reform\n"
            "class CountryMicrosimulation(Microsimulation):\n"
            "    def calculate(self):\n"
            "        return 1\n"
            "    def clone(self):\n"
            "        return self\n"
            "class CountryReform(Reform):\n"
            "    def modify_parameters(self):\n"
            "        return None\n",
            [
                "CountryMicrosimulation.calculate :: Microsimulation.calculate",
                "CountryMicrosimulation.clone :: Simulation.clone",
                "CountryReform.modify_parameters :: Reform.modify_parameters",
            ],
            id="nearest-of-cores-classes",
        ),
        pytest.param(
            "class Logged:\n"
            "    def update(self, *rows):\n"
            "        super().update(*rows)\n"
            "    def clone(self):\n"
            "        return self\n"
            "class Rows(Logged, dict):\n"
            "    pass\n",
            [],
            id="class-listed-before-another-librarys",
        ),
        pytest.param(
            "class Rates(dict[str, float]):\n"
            "    def update(self, *rates):\n"
            "        super().update(*rates)\n"
            "    def clone(self):\n"
            "        return self\n",
            [],
            id="class-based-on-a-dictionary-of-a-type",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class Outer:\n"
            "    class Simulation(Simulation):\n"
            "        def clone(self):\n"
            "            return self\n",
            ["Outer.Simulation.clone :: Simulation.clone"],
            id="inner-class-with-the-name-of-cores",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountryBase(Simulation):\n"
            "    pass\n"
            "class Rounds:\n"
            "    def clone(self):\n"
            "        return self\n"
            "class CountrySimulation(CountryBase, Rounds):\n"
            "    pass\n",
            [],
            id="class-listed-after-cores",
        ),
        pytest.param(
            SYSTEM_IMPORT + "class CountryTaxBenefitSystem(TaxBenefitSystem):\n"
            "    variables_dir = 'variables'\n"
            "    def preprocess_situation(self, situation):\n"
            "        return situation\n",
            [],
            id="class-attribute-and-allowed-method",
        ),
        pytest.param(
            "class Rows(dict):\n"
            "    def clone(self):\n"
            "        return super().copy()\n"
            "class Named:\n"
            "    def __init__(self):\n"
            "        super().__init__()\n",
            [],
            id="classes-that-are-not-cores",
        ),
    ],
)
def test_overrides(tmp_path, source, expected):
    found = entries(tmp_path, "overrides", {"module.py": source})

    assert found == [f"country/module.py :: {entry}" for entry in expected]


def test_an_override_is_the_same_in_every_order(tmp_path):
    before = (
        "from policyengine_core.simulations import Microsimulation, Simulation\n"
        "class Rounds:\n"
        "    def calculate(self, name):\n"
        "        return super().calculate(name).round()\n"
    )
    classes = [
        "class CountrySimulation(Rounds, Simulation):\n    pass\n",
        "class CountryMicrosimulation(Rounds, Microsimulation):\n    pass\n",
    ]

    found = [
        entries(tmp_path, "overrides", {"module.py": before + "".join(order)})
        for order in (classes, classes[::-1])
    ]

    entry = "country/module.py :: Rounds.calculate :: Simulation.calculate"
    assert found == [[entry], [entry]]
