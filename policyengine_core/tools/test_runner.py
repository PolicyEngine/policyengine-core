"""Run YAML tests of a tax-benefit system with pytest.

A YAML test file holds one test or a list of tests: a situation (``input``),
the values expected (``output``), and optionally a period, reforms,
extensions and error margins. ``run_tests`` runs pytest with a plugin that
collects ``.yaml`` and ``.yml`` files and runs each test as a pytest item.
"""

import gc
import logging
import os
import sys
import textwrap
import traceback
import weakref
from collections import OrderedDict
from collections.abc import ItemsView
from contextlib import contextmanager
from typing import TYPE_CHECKING, Dict, List, cast

import numpy as np
import pytest
import yaml as _yaml

from policyengine_core.entities import Entity
from policyengine_core.enums import EnumArray
from policyengine_core.errors import (
    SituationParsingError,
    VariableNotFoundError,
)
from policyengine_core.populations import ADD, DIVIDE
from policyengine_core.reforms import Reform, set_parameter
from policyengine_core.scripts import build_tax_benefit_system
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.tools import (
    assert_datetime_equals,
    assert_enum_equals,
    eval_expression,
)
from policyengine_core.tools._value_margins import _assert_within_margins

if TYPE_CHECKING:
    from collections.abc import Callable

    from policyengine_core.parameters import ParameterNode
    from policyengine_core.simulations import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

log = logging.getLogger(__name__)


def import_yaml():
    """Return the ``yaml`` module and the safe loader to read tests with.

    The C loader (``CSafeLoader``) is used when libyaml is installed;
    otherwise a warning is logged and the slower ``SafeLoader`` is used.
    """
    # PyYAML has CSafeLoader only when it was built with libyaml.
    loader = getattr(_yaml, "CSafeLoader", None)
    if loader is None:
        log.warning(
            " "
            "libyaml is not installed in your environment, this can make your "
            "test suite slower to run. Once you have installed libyaml, run `pip "
            "uninstall pyyaml && pip install pyyaml --no-cache-dir` so "
            "that it is used in your "
            "Python environment."
        )
        loader = _yaml.SafeLoader
    return _yaml, loader


TEST_KEYWORDS = {
    "absolute_error_margin",
    "description",
    "extensions",
    "input",
    "keywords",
    "name",
    "output",
    "period",
    "reforms",
    "relative_error_margin",
}

yaml, Loader = import_yaml()

# Key the cache on the baseline object itself (via ``WeakKeyDictionary``) so
# that when a baseline is garbage-collected its cache entries disappear with
# it. Previously the cache was keyed on ``id(baseline)``, which Python
# reuses after GC — a collected baseline could produce the same id as a
# completely unrelated new baseline and hit a stale cache entry (bug H9).

_tax_benefit_system_cache: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_REFORM_CACHE_SIZE = 3
_REFORM_FREE_KEY = ((), None, frozenset())


def _inline_parameter_modifiers(
    overrides: list[tuple[str, object]],
) -> "list[Callable[[ParameterNode | None], ParameterNode]]":
    """Build modifiers for undated YAML overrides that apply at every period."""
    # set_parameter returns a callable when return_modifier is true.
    make_modifier = cast(
        "Callable[..., Callable[[ParameterNode | None], ParameterNode]]", set_parameter
    )
    return [
        make_modifier(path, value, return_modifier=True) for path, value in overrides
    ]


def run_tests(tax_benefit_system, paths, options=None):
    """Run all the YAML tests contained in a file or a directory.

    If `path` is a directory, subdirectories will be recursively explored.

    :param TaxBenefitSystem tax_benefit_system: the tax-benefit system to use to run the
        tests
    :param (str/list) paths: A path, or a list of paths, towards the files or
        directories containing the tests to run. If a path is a directory,
        subdirectories will be recursively explored.
    :param dict options: See more details below.

    :return: pytest's exit code (a ``pytest.ExitCode``), 0 when every test
        passed. A test that does not pass is reported by pytest, not raised.

    **Testing options**:

    +-------------------------+-----------+-------------------------------------------+
    | Key                     | Type      | Role                                      |
    +=========================+===========+===========================================+
    | verbose                 | ``bool``  |                                           |
    +-------------------------+-----------+ See :any:`openfisca_test` options doc +
    | name_filter             | ``str``   |                                           |
    +-------------------------+-----------+-------------------------------------------+

    """
    # Add PyTest config arguments here. We use the tb (traceback) option of "no"
    # to avoid printing tons of traceback lines. Remove it to use the openfisca default.

    argv = ["--capture", "no", "--maxfail", "0", "--tb", "short"]

    if options is not None and options.get("pdb"):
        argv.append("--pdb")

    if isinstance(paths, str):
        paths = [paths]

    if options is None:
        options = {}

    return pytest.main(
        [*argv, *paths],
        plugins=[OpenFiscaPlugin(tax_benefit_system, options)],
    )


class YamlFile(pytest.File):
    """A YAML file of tests, which pytest collects as one ``YamlItem`` per test."""

    def __init__(self, *, tax_benefit_system, options, **kwargs):
        """Create the collector for one file, passing ``**kwargs`` to ``pytest.File``.

        Its tests run with ``options`` (see ``run_tests``) on clones of
        ``tax_benefit_system``, as ``YamlItem`` describes.
        """
        super().__init__(**kwargs)
        self.tax_benefit_system = tax_benefit_system
        self.options = options

    def collect(self):
        """Read the file and yield a ``YamlItem`` for each test not ignored.

        The file holds one test (a mapping) or a list of them. Raises
        ``ValueError`` if it is not valid YAML or a test is not a mapping.
        """
        try:
            tests = yaml.load(self.path.open(), Loader=Loader)
        except (yaml.YAMLError, TypeError) as error:
            message = os.linesep.join(
                [
                    traceback.format_exc(),
                    (
                        f"'{self.path}' is not a valid YAML file. Check the "
                        "stack trace above for more details."
                    ),
                ]
            )
            raise ValueError(message) from error

        if not isinstance(tests, list):
            tests: list[dict] = [tests]

        for test in tests:
            if not isinstance(test, dict):
                msg = (
                    f"'{self.path}' is not a valid YAML test file. "
                    "Expected a mapping or a list of mappings."
                )
                raise ValueError(msg)  # noqa: TRY004  # TypeError would change what except ValueError clauses catch
            if not self.should_ignore(test):
                yield YamlItem.from_parent(
                    self,
                    name="",
                    baseline_tax_benefit_system=self.tax_benefit_system,
                    test=test,
                    options=self.options,
                )

    def should_ignore(self, test):
        """Return whether the ``name_filter`` option leaves ``test`` out.

        With a ``name_filter``, a test is kept only if the filter's text is in the
        file's name (without its extension) or in the test's ``name``, or is one of its
        ``keywords``. A ``keywords`` entry of ``null`` counts as an empty list; any
        other value that is not a list raises ``ValueError``.
        """
        name_filter = self.options.get("name_filter")
        keywords = test.get("keywords", [])
        if keywords is None:
            keywords = []
        if not isinstance(keywords, list):
            msg = (
                f"'{self.path}' is not a valid YAML test file. "
                "'keywords' must be a list."
            )
            raise ValueError(msg)  # noqa: TRY004  # TypeError would change what except ValueError clauses catch
        return (
            name_filter is not None
            and name_filter not in os.path.splitext(self.fspath.basename)[0]  # noqa: PTH122  # splits names such as '..yaml' as os.path.splitext does, which Path.stem and Path.suffix don't before Python 3.14
            and name_filter not in test.get("name", "")
            and name_filter not in keywords
        )


def _output_items(value: object, context: str) -> ItemsView:
    if not isinstance(value, dict) or not value:
        message = f"{context} must be a non-empty mapping"
        raise ValueError(message)
    return value.items()


def _assert_nonempty_result(value: np.ndarray, message: str) -> None:
    if not value.size:
        detail = f"{message}no actual values to compare"
        raise AssertionError(detail)


class _VariableOwnershipError(ValueError):
    """An entity-scoped YAML assertion uses a variable owned by another entity."""


class YamlItem(pytest.Item):
    """Terminal nodes of the test collection tree."""

    def __init__(self, *, baseline_tax_benefit_system, test, options, **kwargs):
        """Create the item for one YAML ``test`` of ``baseline_tax_benefit_system``.

        ``**kwargs`` are passed to ``pytest.Item``. The test runs on a cached clone of
        the baseline system with the test's reforms, extensions and dotted input keys
        applied, a clone even when the test has none of them. That system and the
        simulation are made when the test runs (see ``_get_tax_benefit_system``).
        """
        super().__init__(**kwargs)
        self.baseline_tax_benefit_system = baseline_tax_benefit_system
        self.options = options
        self.test = test
        self.simulation = None
        self.tax_benefit_system = None

    def runtest(self):
        """Build the test's system and simulation, and check its expected output.

        Raises ``ValueError`` if the test has no ``output`` or has a key not in
        ``TEST_KEYWORDS``. An input key that contains a dot is a parameter path, set to
        its value at every period by an inline reform; the test's ``reforms`` and
        ``extensions`` are applied too (see ``_get_tax_benefit_system``). An error
        building the simulation other than ``VariableNotFoundError`` or
        ``SituationParsingError`` is raised again as a ``ValueError`` that names the
        file. With the ``verbose``, ``performance_graph``, ``performance_tables`` or
        ``visualize`` option, the simulation is traced, and the computation log is
        printed or the graph or tables written afterwards, even if a check fails.
        """
        self.name = self.test.get("name", "")
        self._check_test_keys()
        builder = SimulationBuilder()
        inputs, parametric_reform_items = self._inputs_and_parameter_changes()
        self.tax_benefit_system = _get_tax_benefit_system(
            self.baseline_tax_benefit_system,
            self._reforms(parametric_reform_items),
            self.test.get("extensions", []),
            reform_key="=".join(
                [f"{key}:{value}" for key, value in parametric_reform_items]
            ),
        )
        simulation = self._build_simulation(builder, self.tax_benefit_system, inputs)
        self._check_output_and_write_traces(simulation)

    def _check_test_keys(self) -> None:
        if not self.test.get("output"):
            msg = f"Missing key 'output' in test '{self.name}' in file '{self.fspath}'"
            raise ValueError(msg)

        if not TEST_KEYWORDS.issuperset(self.test.keys()):
            unexpected_keys = set(self.test.keys()).difference(TEST_KEYWORDS)
            msg = (
                f"Unexpected keys {unexpected_keys} in test '{self.name}' "
                f"in file '{self.fspath}'"
            )
            raise ValueError(msg)

    def _inputs_and_parameter_changes(self) -> tuple[dict, list]:
        unsafe_input = self.test.get("input", {})
        if unsafe_input is None:
            unsafe_input = {}
        input = {}
        parametric_reform_items = []
        for key, value in unsafe_input.items():
            if "." in key:
                parametric_reform_items.append((key, value))
            else:
                input[key] = value
        return input, parametric_reform_items

    def _reforms(self, parametric_reform_items: list) -> list:
        inline_reforms = _inline_parameter_modifiers(parametric_reform_items)
        if len(inline_reforms) == 0:
            inline_reform = []
        else:

            class inline_reform_class(Reform):
                def apply(self):
                    for modifier in inline_reforms:
                        self.parameters = modifier(self.parameters)

            inline_reform = [inline_reform_class]

        reforms = self.test.get("reforms", [])
        if isinstance(reforms, str):
            reforms = [reforms]

        if not inline_reforms:
            inline_reform = []

        return reforms + inline_reform

    def _build_simulation(
        self,
        builder: SimulationBuilder,
        system: "TaxBenefitSystem",
        inputs: dict,
    ) -> "Simulation":
        try:
            builder.set_default_period(self.test.get("period"))
            self.simulation = builder.build_from_dict(system, inputs)
            self.simulation.default_calculation_period = builder.default_period
        except (VariableNotFoundError, SituationParsingError):
            raise
        except Exception as e:
            error_message = os.linesep.join(
                [
                    str(e),
                    "",
                    f"Unexpected error raised while parsing '{self.fspath}'",
                ]
            )
            raise ValueError(error_message).with_traceback(
                sys.exc_info()[2]
            ) from e  # Keep the stack trace from the root error
        return self.simulation

    def _check_output_and_write_traces(self, simulation: "Simulation") -> None:
        verbose = self.options.get("verbose")
        performance_graph = self.options.get("performance_graph")
        performance_tables = self.options.get("performance_tables")
        visualize = self.options.get("visualize")
        try:
            simulation.trace = (
                verbose or performance_graph or performance_tables or visualize
            )
            self.check_output()
        finally:
            tracer = simulation.tracer
            if verbose:
                self.print_computation_log(tracer)
            if performance_graph:
                self.generate_performance_graph(tracer)
            if performance_tables:
                self.generate_performance_tables(tracer)
            if visualize:
                self.generate_variable_graph(tracer)

    def teardown(self) -> None:
        """Release the case even while pytest retains the collected item."""
        if self.tax_benefit_system is not None:
            # The builder registers the simulation even if input validation fails.
            self.tax_benefit_system.simulation = None
        self.simulation = None
        self.tax_benefit_system = None

    def print_computation_log(self, tracer):
        """Print ``tracer``'s computation log, after a heading."""
        print("Computation log:")  # noqa: T201  # the YAML test runner prints the log it was asked for
        tracer.print_computation_log()

    def generate_performance_graph(self, tracer):
        """Write ``tracer``'s performance graph to the current folder."""
        tracer.generate_performance_graph(".")

    def generate_performance_tables(self, tracer):
        """Write ``tracer``'s performance tables to the current folder."""
        tracer.generate_performance_tables(".")

    def generate_variable_graph(self, tracer):
        """Write an HTML graph of the calculations behind the test's outputs.

        ``tracer`` writes it, named after the test, to ``_variable_graphs``.
        """
        tracer.generate_variable_graph(self.test.get("name"), self._all_output_vars())

    def _all_output_vars(self):
        return self._get_leaf_keys(self.test["output"])

    def _get_leaf_keys(self, dictionary: dict):
        keys = []
        for key, value in dictionary.items():
            if type(value) is dict:
                keys.extend(self._get_leaf_keys(value))
            else:
                keys.append(key)

        return keys

    def check_output(self):
        """Check each value in the test's ``output`` against the simulation.

        A key of ``output`` is a variable, checked for the whole population; an entity's
        key, mapping its variables to values checked for the whole population; or an
        entity's plural, mapping instance IDs to variables and values checked for that
        instance. Any other key raises ``VariableNotFoundError``.
        """
        output = self.test.get("output")

        if output is None:
            return
        for key, expected_value in _output_items(output, "output"):
            if self.tax_benefit_system.get_variable(key):  # If key is a variable
                self.check_variable(key, expected_value, self.test.get("period"))
            elif (population := self.simulation.populations.get(key)) is not None:
                for variable_name, value in _output_items(expected_value, key):
                    self.check_variable(
                        variable_name,
                        value,
                        self.test.get("period"),
                        scope=(population.entity, f"output.{key}"),
                    )
            else:
                population = self.simulation.get_population(plural=key)
                if population is not None:  # If key is an entity plural
                    for instance_id, instance_values in _output_items(
                        expected_value, key
                    ):
                        for variable_name, value in _output_items(
                            instance_values, instance_id
                        ):
                            entity_index = population.get_index(instance_id)
                            assertion_path = f"output.{key}.{instance_id}"
                            self.check_variable(
                                variable_name,
                                value,
                                self.test.get("period"),
                                entity_index,
                                scope=(population.entity, assertion_path),
                            )
                else:
                    raise VariableNotFoundError(key, self.tax_benefit_system)

    def check_variable(
        self,
        variable_name,
        expected_value,
        period,
        entity_index=None,
        *,
        scope: tuple[Entity, str] | None = None,
    ):
        """Assert that ``variable_name`` at ``period`` has the ``expected_value``.

        A mapping ``expected_value`` holds expected values by period, each checked in
        turn. With ``entity_index``, only that instance's value is compared. ``scope``
        is the entity and assertion path of a check written under an entity: a variable
        defined for another entity raises ``_VariableOwnershipError``. A variable the
        ``only_variables`` or ``ignore_variables`` options leave out is not checked.
        Raises ``AssertionError`` if the result is empty or has the wrong shape for its
        population, or if it is outside the test's error margins (see ``assert_near``).
        """
        if self.should_ignore_variable(variable_name):
            return None
        if scope is not None:
            entity, assertion_path = scope
            try:
                entity.check_variable_defined_for_entity(variable_name)
            except ValueError as error:
                message = f"{assertion_path}.{variable_name}: {error}"
                raise _VariableOwnershipError(message) from error
        if isinstance(expected_value, dict):
            for (
                requested_period,
                expected_value_at_period,
            ) in _output_items(expected_value, variable_name):
                self.check_variable(
                    variable_name,
                    expected_value_at_period,
                    requested_period,
                    entity_index,
                )
            return None

        message = f"{variable_name}@{period}: "
        simulation = self.simulation
        if simulation is None:
            detail = f"{message}cannot check a result before building the simulation"
            raise RuntimeError(detail)
        actual_value = np.atleast_1d(simulation.calculate(variable_name, period))
        _assert_nonempty_result(actual_value, message)
        population = simulation.get_variable_population(variable_name)
        variable = population.get_holder(variable_name).variable
        # A per-member dimension can itself depend on the population size.
        member_shape = variable.default_array(population.count).shape[1:]
        expected_shape = (population.count, *member_shape)
        if actual_value.shape != expected_shape:
            detail = (
                f"{message}expected result shape {expected_shape} for the "
                f"{population.entity.key} population, got {actual_value.shape}"
            )
            raise AssertionError(detail)

        if entity_index is not None:
            actual_value = actual_value[entity_index]
        return assert_near(
            actual_value,
            expected_value,
            absolute_error_margin=self.test.get("absolute_error_margin"),
            message=message,
            relative_error_margin=self.test.get("relative_error_margin"),
        )

    def should_ignore_variable(self, variable_name):
        """Return whether the options leave ``variable_name`` out of the checks.

        It is left out if ``ignore_variables`` lists it, or if
        ``only_variables`` is given and does not list it.
        """
        only_variables = self.options.get("only_variables")
        ignore_variables = self.options.get("ignore_variables")
        variable_ignored = (
            ignore_variables is not None and variable_name in ignore_variables
        )
        variable_not_tested = (
            only_variables is not None and variable_name not in only_variables
        )

        return variable_ignored or variable_not_tested

    def repr_failure(self, excinfo):
        """Return the report pytest shows when this test fails.

        For an assertion, a variable not found, a situation that cannot be parsed or a
        variable checked under the wrong entity, the report is the file, the test's name
        and the error message, indented. Any other exception gets pytest's own report.
        """
        if not isinstance(
            excinfo.value,
            (
                AssertionError,
                VariableNotFoundError,
                SituationParsingError,
                _VariableOwnershipError,
            ),
        ):
            return super().repr_failure(excinfo)

        message = excinfo.value.args[0]
        if isinstance(excinfo.value, SituationParsingError):
            message = f"Could not parse situation described: {message}"

        return os.linesep.join(
            [
                f"{self.fspath!s}:",
                f"  Test '{self.name!s}':",
                textwrap.indent(message, "    "),
            ]
        )


class OpenFiscaPlugin:
    """A pytest plugin that collects YAML test files for one tax-benefit system."""

    def __init__(self, tax_benefit_system, options):
        """Collect tests for ``tax_benefit_system``, run as ``YamlItem`` describes."""
        self.tax_benefit_system = tax_benefit_system
        self.options = options

    def pytest_collect_file(self, parent, file_path):
        """Return a ``YamlFile`` collector for a ``.yaml`` or ``.yml`` file.

        Called by pytest for all plugins, for each file it finds; any other
        file returns ``None``.

        :return: The collector for test methods.
        """
        if file_path.suffix in [".yaml", ".yml"]:
            return YamlFile.from_parent(
                parent,
                path=file_path,
                tax_benefit_system=self.tax_benefit_system,
                options=self.options,
            )
        return None


# A cache miss forces a full collection only while the cache holds fewer than
# this many systems. That collection walks every object in the process, so
# each cached system makes it dearer, while the automatic collector's full
# collections grow rarer as the heap grows. In PR #643's model of
# policyengine-us-sized systems, 3 gave the least collection CPU over 16 and
# 32 misses; limits from 1 to 8 came within 20%, and no limit cost about three
# times as much.
_FULL_COLLECTION_CACHE_LIMIT = 3


@contextmanager
def _automatic_gc_paused(collect=True):
    """Pause automatic garbage collection for a build, then maybe collect once.

    Building a reform system copies the whole baseline. On policyengine-us the copy's
    allocations set off six or seven full collections per build, each walking every
    object in the process and freeing almost nothing. Pausing collection skips them.
    When collection resumes, the copy's objects pass through a young and a middle
    collection, and through a full one only when CPython's growth rule allows it: an
    automatic full collection waits until the objects moved into the oldest generation
    since the last full collection number at least a quarter of those that survived it.

    With ``collect``, a build that returns ends with one ``gc.collect()``. That full
    collection bypasses the growth rule and moves the copy straight into the oldest
    generation, so its objects skip the young and middle collections. It pays only while
    the copy is a large share of the heap, so ``_get_tax_benefit_system`` asks for it
    only while the cache holds fewer than ``_FULL_COLLECTION_CACHE_LIMIT`` systems and
    otherwise leaves the copy to the automatic collector.

    The caller's setting is restored when the build returns or raises. A
    caller that had disabled collection gets no collection and keeps it
    disabled, and a build that raises gets none.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
        if was_enabled and collect:
            gc.collect()
    finally:
        if was_enabled:
            gc.enable()


def _get_tax_benefit_system(
    baseline,
    reforms,
    extensions,
    reform_key=None,
):
    if not isinstance(reforms, list):
        reforms = [reforms]
    if not isinstance(extensions, list):
        extensions = [extensions]

    # Each case creates a fresh inline reform class. Its parameter values in
    # reform_key identify it, and its slot distinguishes it from no reform.
    inner_key = (
        tuple(reform if isinstance(reform, str) else "" for reform in reforms),
        reform_key or None,
        frozenset(extensions),
    )
    baseline_entry = _tax_benefit_system_cache.setdefault(baseline, OrderedDict())
    if inner_key in baseline_entry:
        baseline_entry.move_to_end(inner_key)
        return baseline_entry[inner_key]

    # Count before eviction so a full cache doesn't force a collection on every miss.
    cached_systems = sum(len(entry) for entry in _tax_benefit_system_cache.values())
    reform_keys = [key for key in baseline_entry if key != _REFORM_FREE_KEY]
    if inner_key != _REFORM_FREE_KEY and len(reform_keys) >= _REFORM_CACHE_SIZE:
        del baseline_entry[reform_keys[0]]

    with _automatic_gc_paused(collect=cached_systems < _FULL_COLLECTION_CACHE_LIMIT):
        current_tax_benefit_system = baseline.clone()

        for reform_path in reforms:
            if isinstance(reform_path, str):
                current_tax_benefit_system = current_tax_benefit_system.apply_reform(
                    reform_path
                )
            else:
                current_tax_benefit_system = reform_path(current_tax_benefit_system)
            current_tax_benefit_system._parameters_at_instant_cache = {}

        for extension in extensions:
            current_tax_benefit_system = current_tax_benefit_system.clone()
            current_tax_benefit_system.load_extension(extension)

    baseline_entry[inner_key] = current_tax_benefit_system

    return current_tax_benefit_system


def assert_near(
    value,
    target_value,
    absolute_error_margin=None,
    message="",
    relative_error_margin=None,
):
    """Assert that ``value`` is within the error margins of ``target_value``.

    With neither margin given, the absolute margin is 0.001. An empty
    ``value``, or a non-scalar ``target_value`` of another shape, raises
    ``AssertionError``. An ``EnumArray`` is compared by item name, datetime
    values must also be equal, and a string ``target_value`` is first
    evaluated with ``eval_expression``. Values are compared as float32 when
    ``value`` is float32, and as float64 otherwise. Values whose conversion to
    floating point raises ``ValueError`` are compared as arrays with ``!=``:
    one element must be equal, and two or more raise ``ValueError`` even when
    every element is equal.

    :param value: Value returned by the test
    :param target_value: Value that the test should return to pass
    :param absolute_error_margin: Absolute error margin authorized
    :param message: Error message to be displayed if the test fails
    :param relative_error_margin: Relative error margin authorized

    Limit : This function cannot be used to assert near periods.

    """
    if absolute_error_margin is None and relative_error_margin is None:
        absolute_error_margin = 1e-3
    if not isinstance(value, np.ndarray):
        value = np.array(value)
    _assert_nonempty_result(value, message)
    target_shape = np.shape(target_value)
    actual_shape = np.atleast_1d(value).shape
    if target_shape and target_shape != actual_shape:
        detail = f"{message}expected shape {target_shape}, got {actual_shape}"
        raise AssertionError(detail)
    if isinstance(value, EnumArray):
        return assert_enum_equals(value, target_value, message)
    if np.issubdtype(value.dtype, np.datetime64):
        target_value = np.array(target_value, dtype=value.dtype)
        assert_datetime_equals(value, target_value, message)
    if isinstance(target_value, str):
        target_value = eval_expression(target_value)

    try:
        # Choose comparison dtype:
        # - Default to float64 so we don't silently lose precision on
        #   values above ~16M (float32 only carries ~7 decimal digits).
        #   Under float32, ``25_000_001`` and ``25_000_000`` round to the
        #   same number and a test expecting one would pass on the other
        #   (bug H6).
        # - But if ``value`` is already float32 (because it came out of a
        #   float-typed Variable, which PolicyEngine stores as float32),
        #   promoting to float64 would surface the float32 rounding that's
        #   baked into storage — e.g. ``8.91`` stored as float32 compares
        #   unequal to the Python-literal ``8.91``. That rounding is not a
        #   regression; it's a property of the storage dtype. Compare at
        #   float32 in that case so we keep the H6 fix for real precision
        #   bugs (float64/int operands) without surfacing pre-existing
        #   float32 storage artefacts.
        _value_array = np.asarray(value)
        _compare_dtype = np.float32 if _value_array.dtype == np.float32 else np.float64
        target_value = np.array(target_value).astype(_compare_dtype)
        value = _value_array.astype(_compare_dtype)
    except ValueError as error:
        # Data type not translatable to floating point, assert complete equality
        if np.array(value) != np.array(target_value):
            msg = f"{message}{value} differs from {target_value}"
            raise AssertionError(msg) from error
        return None

    _assert_within_margins(
        value, target_value, message, absolute_error_margin, relative_error_margin
    )
    return None
