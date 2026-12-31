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
    SIMULATION_IMPORT,
    check_usage,
    deprecated,
    entries,
    write_package,
    write_record,
)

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


def test_deprecated_imports_are_reported():
    result = check_usage(EXAMPLES / "with_findings")

    assert result.exit_code == FINDINGS
    assert result.entries["deprecated"] == [
        (
            "with_findings/saved_values.py :: <module> :: "
            "from policyengine_core.simulations.simulation import _latest_input_key"
            " :: no public path: it is private to core"
        ),
        (
            "with_findings/simulation.py :: <module> :: "
            "from policyengine_core.simulations import Simulation as CoreSimulation"
            " :: use policyengine_core.Simulation"
        ),
        (
            "with_findings/start_up.py :: <module> :: "
            "from policyengine_core.simulations import Simulation"
            " :: use policyengine_core.Simulation"
        ),
    ]


def test_supported_use_is_not_reported():
    result = check_usage(EXAMPLES / "without_findings")

    assert result.exit_code == NO_FINDING
    assert result.out == (
        "private-names: 0 findings\n\ncore-internal: 0 findings\n\n"
        "assignments: 0 findings\n\noverrides: 0 findings\n\n"
        "deprecated: 0 findings\n"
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


# --- names that are for core's own use --------------------------------------

USES_OF_INTERNAL_NAMES = {
    "system.py": """
from policyengine_core.country_api import TaxBenefitSystem


class CountrySystem(TaxBenefitSystem):
    def get_package_metadata(self):
        return {**super().get_package_metadata(), "country": "Utopia"}


def package_name():
    return CountrySystem().get_package_metadata()["name"]
""",
    "formulas.py": """
from policyengine_core.country_api import Holder, ParameterScaleBracket, Variable


class income(Variable):
    def formula(person, period, parameters):
        person.check_period_validity("income", period)
        return person("salary", period)


def units():
    return ParameterScaleBracket.allowed_unit_keys()


def fits(holder: Holder):
    return getattr(holder, "fits_definition")(None)


def has_values(simulation):
    return simulation.household.has_stored_values()
""",
    "own.py": """
from country.system import CountrySystem


class Table:
    def stored_definition(self, variable):
        return variable


def definition(system: CountrySystem, name):
    return Table().stored_definition(system.get_variable(name))
""",
}


def test_internal_names_are_reported(tmp_path):
    folder = write_package(tmp_path / "country", USES_OF_INTERNAL_NAMES)

    result = check_usage(folder)

    assert result.exit_code == FINDINGS
    # The last function of system.py calls the package's own method, and own.py
    # only has a method with the name of one of core's.
    assert result.entries.get("core-internal") == [
        "country/formulas.py :: fits :: getattr(holder, 'fits_definition')",
        "country/formulas.py :: has_values :: simulation.household.has_stored_values",
        "country/formulas.py :: income.formula :: person.check_period_validity",
        "country/formulas.py :: units :: ParameterScaleBracket.allowed_unit_keys",
        (
            "country/system.py :: CountrySystem.get_package_metadata :: "
            "super().get_package_metadata"
        ),
    ]


# --- deprecated names -------------------------------------------------------


@pytest.mark.parametrize(
    ("entry", "files", "expected"),
    [
        pytest.param(
            ("function", "policyengine_core.model_api.switch"),
            {"module.py": ("from policyengine_core.model_api import switch\n")},
            "<module> :: from policyengine_core.model_api import switch",
            id="function",
        ),
        pytest.param(
            ("class", "policyengine_core.Microsimulation"),
            {
                "module.py": (
                    "import policyengine_core as core\n"
                    "def run():\n"
                    "    return core.Microsimulation()\n"
                )
            },
            "run :: core.Microsimulation",
            id="class",
        ),
        pytest.param(
            ("method", "policyengine_core.Simulation.get_holder"),
            {
                "module.py": (
                    "def read(simulation):\n    return simulation.get_holder('age')\n"
                )
            },
            "read :: simulation.get_holder",
            id="method",
        ),
        pytest.param(
            ("property", "policyengine_core.Simulation.trace"),
            {
                "module.py": (
                    "from policyengine_core import Microsimulation\n"
                    "def run():\n"
                    "    simulation = Microsimulation()\n"
                    "    simulation.trace = True\n"
                )
            },
            "run :: simulation.trace",
            id="property",
        ),
        pytest.param(
            ("attribute", "policyengine_core.ParameterNode.baseline"),
            {
                "module.py": (
                    "def formula(person, period, parameters):\n"
                    "    return parameters(period).baseline.tax\n"
                )
            },
            "formula :: parameters(period).baseline",
            id="attribute",
        ),
        pytest.param(
            ("constant", "policyengine_core.model_api.YEAR"),
            {
                "module.py": (
                    "from policyengine_core import model_api\nperiod = model_api.YEAR\n"
                )
            },
            "<module> :: model_api.YEAR",
            id="constant",
        ),
        pytest.param(
            ("module", "policyengine_core.charts"),
            {
                "module.py": (
                    "from policyengine_core.charts.formatting import format_fig\n"
                )
            },
            "<module> :: from policyengine_core.charts.formatting import format_fig",
            id="module",
        ),
        pytest.param(
            ("call", "policyengine_core.Simulation.calculate.map_to"),
            {
                "module.py": (
                    "def total(simulation):\n"
                    "    simulation.calculate('tax', 2026)\n"
                    "    return simulation.calculate('tax', 2026, map_to='household')\n"
                )
            },
            "total :: simulation.calculate(map_to=...)",
            id="call",
        ),
        pytest.param(
            ("parameter key", "uprating.start_instant"),
            {
                "parameters/rate.yaml": (
                    "values: {2026-01-01: 1}\n"
                    "metadata:\n"
                    "  start_instant: 2020-01-01\n"
                    "  uprating: {parameter: index, start_instant: 2020-01-01}\n"
                )
            },
            "metadata.uprating :: start_instant",
            id="parameter-key",
        ),
    ],
)
def test_deprecated_names_are_reported(tmp_path, monkeypatch, entry, files, expected):
    kind, name = entry
    write_record(tmp_path, monkeypatch, name, kind)

    assert deprecated(tmp_path, files) == [
        f"{file} :: {expected} :: use the new form" for file in files
    ]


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
            "def replace(monkeypatch, function):\n"
            "    monkeypatch.setattr(\n"
            "        'policyengine_core.simulations.Simulation.clone', function\n"
            "    )\n",
            [
                (
                    "replace :: monkeypatch.setattr("
                    "'policyengine_core.simulations.Simulation.clone', ...)"
                )
            ],
            id="dotted-name-as-text",
        ),
        pytest.param(
            SIMULATION_IMPORT + "def outer():\n"
            "    def start():\n"
            "        def load():\n"
            "            nonlocal target\n"
            "            target = Simulation\n"
            "        load()\n"
            "    target = None\n"
            "    start()\n"
            "    target.clone = 3\n",
            ["outer :: target.clone"],
            id="name-set-by-a-function-inside-an-inner-one",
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
            "from forms import make_form\n"
            "class Upload(make_form('upload')):\n"
            "    def save(self):\n"
            "        return super().save()\n",
            [],
            id="class-based-on-what-a-function-returns",
        ),
        pytest.param(
            "def split(simulation):\n"
            "    class Branch(type(simulation)):\n"
            "        def calculate(self, name):\n"
            "            return super().calculate(name)\n"
            "    return Branch\n",
            ["split.Branch.calculate :: Simulation.calculate"],
            id="class-based-on-an-objects-class",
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
