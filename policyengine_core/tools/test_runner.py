from __future__ import annotations

import gc
import logging
import os
import sys
import textwrap
import traceback
from contextlib import contextmanager, suppress
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pytest

from policyengine_core.enums import EnumArray
from policyengine_core.errors import (
    SituationParsingError,
    VariableNotFoundError,
)
from policyengine_core.reforms import Reform, set_parameter
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.tools import (
    assert_datetime_equals,
    assert_enum_equals,
    eval_expression,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

log = logging.getLogger(__name__)


def import_yaml():
    import yaml

    try:
        from yaml import CSafeLoader as Loader
    except ImportError:
        log.warning(
            " "
            "libyaml is not installed in your environment, this can make your "
            "test suite slower to run. Once you have installed libyaml, run `pip "
            "uninstall pyyaml && pip install pyyaml --no-cache-dir` so that it is used in your "
            "Python environment."
        )
        from yaml import SafeLoader as Loader
    return yaml, Loader


TEST_KEYWORDS = {
    "absolute_error_margin",
    "description",
    "extensions",
    "ignore_variables",
    "input",
    "keywords",
    "name",
    "only_variables",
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
import weakref

_tax_benefit_system_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def run_tests(tax_benefit_system, paths, options=None):
    """Runs all the YAML tests contained in a file or a directory.

    If `path` is a directory, subdirectories will be recursively explored.

    :param TaxBenefitSystem tax_benefit_system: the tax-benefit system to use to run the tests
    :param (str/list) paths: A path, or a list of paths, towards the files or directories containing the tests to run. If a path is a directory, subdirectories will be recursively explored.
    :param dict options: See more details below.

    :raises AssertionError: if a test does not pass

    :return: the number of sucessful tests excecuted

    **Testing options**:

    +-------------------------------+-----------+-------------------------------------------+
    | Key                           | Type      | Role                                      |
    +===============================+===========+===========================================+
    | verbose                       | ``bool``  |                                           |
    +-------------------------------+-----------+ See :any:`openfisca_test` options doc +
    | name_filter                   | ``str``   |                                           |
    +-------------------------------+-----------+-------------------------------------------+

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
    def __init__(self, *, tax_benefit_system, options, **kwargs):
        super().__init__(**kwargs)
        self.tax_benefit_system = tax_benefit_system
        self.options = options

    def collect(self):
        try:
            tests = yaml.load(self.path.open(), Loader=Loader)
        except (yaml.YAMLError, TypeError):
            message = os.linesep.join(
                [
                    traceback.format_exc(),
                    f"'{self.path}' is not a valid YAML file. Check the stack trace above for more details.",
                ]
            )
            raise ValueError(message)

        if not isinstance(tests, list):
            tests: list[dict] = [tests]

        for test in tests:
            if not isinstance(test, dict):
                raise ValueError(
                    f"'{self.path}' is not a valid YAML test file. "
                    "Expected a mapping or a list of mappings."
                )
            if not self.should_ignore(test):
                yield YamlItem.from_parent(
                    self,
                    name="",
                    baseline_tax_benefit_system=self.tax_benefit_system,
                    test=test,
                    options=self.options,
                )

    def should_ignore(self, test):
        name_filter = self.options.get("name_filter")
        keywords = test.get("keywords", [])
        if keywords is None:
            keywords = []
        if not isinstance(keywords, list):
            raise ValueError(
                f"'{self.path}' is not a valid YAML test file. "
                "'keywords' must be a list."
            )
        return (
            name_filter is not None
            and name_filter not in os.path.splitext(self.fspath.basename)[0]
            and name_filter not in test.get("name", "")
            and name_filter not in keywords
        )


class YamlItem(pytest.Item):
    """Terminal nodes of the test collection tree."""

    def __init__(self, *, baseline_tax_benefit_system, test, options, **kwargs):
        super().__init__(**kwargs)
        self.baseline_tax_benefit_system = baseline_tax_benefit_system
        self.options = options
        self.test = test
        self.simulation = None
        self.tax_benefit_system = None

    def runtest(self):
        self.name = self.test.get("name", "")
        if not self.test.get("output"):
            raise ValueError(
                f"Missing key 'output' in test '{self.name}' in file '{self.fspath}'"
            )

        if not TEST_KEYWORDS.issuperset(self.test.keys()):
            unexpected_keys = set(self.test.keys()).difference(TEST_KEYWORDS)
            raise ValueError(
                f"Unexpected keys {unexpected_keys} in test '{self.name}' in file '{self.fspath}'"
            )

        builder = SimulationBuilder()
        unsafe_input = self.test.get("input", {})
        if unsafe_input is None:
            unsafe_input = {}
        period = self.test.get("period")
        input = {}
        inline_reforms = []
        parametric_reform_items = []
        for key, value in unsafe_input.items():
            if "." in key:
                inline_reforms += [
                    set_parameter(
                        key,
                        value,
                        return_modifier=True,
                        period="year:2000:40",
                    )
                ]
                parametric_reform_items.append((key, value))
            else:
                input[key] = value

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

        self.tax_benefit_system = _get_tax_benefit_system(
            self.baseline_tax_benefit_system,
            reforms + inline_reform,
            self.test.get("extensions", []),
            reform_key="=".join(
                [f"{key}:{value}" for key, value in parametric_reform_items]
            ),
        )
        verbose = self.options.get("verbose")
        performance_graph = self.options.get("performance_graph")
        performance_tables = self.options.get("performance_tables")
        visualize = self.options.get("visualize")

        try:
            builder.set_default_period(period)
            self.simulation = builder.build_from_dict(self.tax_benefit_system, input)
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

        try:
            self.simulation.trace = (
                verbose or performance_graph or performance_tables or visualize
            )
            self.check_output()
        finally:
            tracer = self.simulation.tracer
            if verbose:
                self.print_computation_log(tracer)
            if performance_graph:
                self.generate_performance_graph(tracer)
            if performance_tables:
                self.generate_performance_tables(tracer)
            if visualize:
                self.generate_variable_graph(tracer)

    def print_computation_log(self, tracer):
        print("Computation log:")  # noqa T001
        tracer.print_computation_log()

    def generate_performance_graph(self, tracer):
        tracer.generate_performance_graph(".")

    def generate_performance_tables(self, tracer):
        tracer.generate_performance_tables(".")

    def generate_variable_graph(self, tracer):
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
        output = self.test.get("output")

        if output is None:
            return
        for key, expected_value in output.items():
            if self.tax_benefit_system.get_variable(key):  # If key is a variable
                self.check_variable(key, expected_value, self.test.get("period"))
            elif self.simulation.populations.get(key):  # If key is an entity singular
                for variable_name, value in expected_value.items():
                    self.check_variable(variable_name, value, self.test.get("period"))
            else:
                population = self.simulation.get_population(plural=key)
                if population is not None:  # If key is an entity plural
                    for instance_id, instance_values in expected_value.items():
                        for variable_name, value in instance_values.items():
                            entity_index = population.get_index(instance_id)
                            self.check_variable(
                                variable_name,
                                value,
                                self.test.get("period"),
                                entity_index,
                            )
                else:
                    raise VariableNotFoundError(key, self.tax_benefit_system)

    def check_variable(self, variable_name, expected_value, period, entity_index=None):
        if self.should_ignore_variable(variable_name):
            return None
        if isinstance(expected_value, dict):
            for (
                requested_period,
                expected_value_at_period,
            ) in expected_value.items():
                self.check_variable(
                    variable_name,
                    expected_value_at_period,
                    requested_period,
                    entity_index,
                )
            return None

        result = self.simulation.calculate(variable_name, period)
        actual_value = (
            result if entity_index is None else _NamedOutput(result, entity_index)
        )
        return assert_near(
            actual_value,
            expected_value,
            absolute_error_margin=self.test.get("absolute_error_margin"),
            message=f"{variable_name}@{period}: ",
            relative_error_margin=self.test.get("relative_error_margin"),
        )

    def should_ignore_variable(self, variable_name):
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
        if not isinstance(
            excinfo.value,
            (AssertionError, VariableNotFoundError, SituationParsingError),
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
    def __init__(self, tax_benefit_system, options):
        self.tax_benefit_system = tax_benefit_system
        self.options = options

    def pytest_collect_file(self, parent, file_path):
        """Called by pytest for all plugins.
        :return: The collector for test methods.
        """
        if file_path.suffix in [".yaml", ".yml"]:
            return YamlFile.from_parent(
                parent,
                path=file_path,
                tax_benefit_system=self.tax_benefit_system,
                options=self.options,
            )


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

    Building a reform system copies the whole baseline. On policyengine-us
    the copy's allocations set off six or seven full collections per build,
    each walking every object in the process and freeing almost nothing.
    Pausing collection skips them. When collection resumes, the copy's
    objects pass through a young and a middle collection, and through a full
    one only when CPython's growth rule allows it: an automatic full
    collection waits until the objects moved into the oldest generation since
    the last full collection number at least a quarter of those that survived
    it.

    With ``collect``, a build that returns ends with one ``gc.collect()``. That
    full collection bypasses the growth rule and moves the copy straight into
    the oldest generation, so its objects skip the young and middle
    collections. It pays only while the copy is a large share of the heap, so
    ``_get_tax_benefit_system`` asks for it only while the cache holds fewer
    than ``_FULL_COLLECTION_CACHE_LIMIT`` systems and otherwise leaves the copy
    to the automatic collector.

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

    # Inner key is (reforms in order, reform_key, extensions as a frozenset).
    # The outer cache is keyed on the baseline *object* so its entries are
    # tied to the baseline's lifetime (see bug H9 above).
    inner_key = (
        ":".join([reform if isinstance(reform, str) else "" for reform in reforms]),
        reform_key,
        frozenset(extensions),
    )
    baseline_entry = _tax_benefit_system_cache.get(baseline)
    if baseline_entry is not None:
        cached = baseline_entry.get(inner_key)
        if cached is not None:
            return cached

    # Only a cache miss builds a system, so only a miss touches collection.
    # The count covers every baseline's entries.
    cached_systems = sum(len(entry) for entry in _tax_benefit_system_cache.values())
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

    if baseline_entry is None:
        baseline_entry = {}
        _tax_benefit_system_cache[baseline] = baseline_entry
    baseline_entry[inner_key] = current_tax_benefit_system

    return current_tax_benefit_system


class _NamedOutput(NamedTuple):
    values: ArrayLike
    entity_index: int


def _select_named_output(output: _NamedOutput) -> tuple[ArrayLike, bool | None]:
    values, index = output
    if isinstance(values, EnumArray):
        # Keep the enum type and the index bounds check.
        return values[[index]], None
    # Index the underlying data even when the cell is masked.
    data = np.asarray(values)
    cell = data[index]
    if data.dtype.kind == "O" and not isinstance(cell, np.ndarray):
        # Keep the scalar object and the outer array's comparison rule.
        return data[[index]], _is_text_array(data)
    return cell, None


def _is_text_array(value: np.ndarray) -> bool:
    return value.dtype.kind in "SUT" or (
        value.dtype.kind == "O"
        and all(isinstance(item, (str, bytes)) for item in value.flat)
    )


def _decode_text(values: np.ndarray) -> np.ndarray:
    decoded = values.astype(object)
    for index, item in enumerate(decoded.flat):
        if isinstance(item, bytes):
            # Non-UTF-8 values can still match identical bytes.
            with suppress(UnicodeDecodeError):
                decoded.flat[index] = item.decode("utf-8")
    return decoded


def _assert_error_margin(
    values: tuple[object, object],
    difference: int | float | Fraction | np.ndarray,
    limit: int | float | Fraction | np.ndarray,
    margin_name: str,
    message: str,
) -> None:
    if not np.all(difference <= limit):
        value, target = values
        error = (
            f"{message}{value} differs from {target} with {margin_name} margin "
            f"{difference} > {limit}"
        )
        raise AssertionError(error)


def _numeric_target(target: int | float | str | bytes) -> int | float:
    if isinstance(target, (int, np.integer)):
        return int(target)
    if isinstance(target, (str, bytes)):
        with suppress(ValueError):
            return int(target)
    number = float(target)
    return int(number) if number.is_integer() else number


def _numeric_difference(
    actual: int | float, expected: int | float
) -> int | float | Fraction:
    if not isinstance(expected, int):
        return abs(float(actual) - expected)
    if isinstance(actual, int):
        return abs(actual - expected)
    if not np.isfinite(actual):
        return abs(actual)
    # Use the exact binary ratio even when the actual has a fractional part.
    numerator, denominator = actual.as_integer_ratio()
    difference = abs(numerator - denominator * expected)
    return difference if denominator == 1 else Fraction(difference, denominator)


def _numeric_expectations(target: np.ndarray) -> np.ndarray:
    if target.ndim == 0 and isinstance(target.item(), str):
        expression = target.item()
        try:
            literal = int(expression)
        except ValueError:
            literal = eval_expression(expression)
        return np.asarray(literal, dtype=object)
    return target


def _relative_limit(expected: int | float, margin: float) -> float | Fraction:
    if not isinstance(expected, int):
        return abs(margin * expected)
    # A float threshold can round at large integers.
    if isinstance(margin, int) or np.isfinite(margin):
        return abs(Fraction(margin) * expected)
    return abs(margin * (expected != 0))


def _assert_numeric(
    value: np.ndarray,
    target: np.ndarray,
    absolute_error_margin: float | None,
    relative_error_margin: float | None,
    message: str,
) -> None:
    targets = np.broadcast_to(_numeric_expectations(target), value.shape)
    check_float32_encoding = value.dtype.type is np.float32 and (
        absolute_error_margin == 0 or relative_error_margin == 0
    )
    for observed, literal in zip(value.flat, targets.flat, strict=True):
        actual = observed.item()
        try:
            expected = _numeric_target(literal)
        except (TypeError, ValueError, OverflowError):
            error = f"{message}{actual} differs from {literal}."
            raise AssertionError(error) from None
        difference = _numeric_difference(actual, expected)
        exact_difference = difference
        if (
            check_float32_encoding
            and isinstance(expected, float)
            and np.isfinite(expected)
            and np.float32(expected) == observed
        ):
            # A fractional literal can match its stored float32 encoding at zero margin.
            exact_difference = 0
        if absolute_error_margin is not None:
            _assert_error_margin(
                (actual, expected),
                exact_difference if absolute_error_margin == 0 else difference,
                absolute_error_margin,
                "an absolute",
                message,
            )
        if relative_error_margin is not None:
            _assert_error_margin(
                (actual, expected),
                exact_difference if relative_error_margin == 0 else difference,
                _relative_limit(expected, relative_error_margin),
                "a relative",
                message,
            )


def _assert_enum(
    enum: EnumArray,
    target: np.ndarray,
    target_value: ArrayLike,
    message: str,
    *,
    named: bool,
) -> None:
    if named:
        codes = np.atleast_1d(np.asarray(enum))
        if not (
            enum.possible_values is not None
            and codes.dtype.kind in "iu"
            and ((codes >= 0) & (codes < len(enum.possible_values))).all()
        ):
            error = f"{message}invalid enum code {codes}."
            raise AssertionError(error)
        if np.asarray(target_value).dtype.kind in "iuf":
            # Keep exact numeric YAML literals in named assertions.
            np.testing.assert_array_equal(
                codes, np.broadcast_to(target, codes.shape), err_msg=message
            )
            return
    assert_enum_equals(enum, target, message)


def _assert_boolean(
    value: np.ndarray, target: np.ndarray, target_value: ArrayLike, message: str
) -> None:
    normalized = target.copy()
    for index, item in enumerate(target.flat):
        if isinstance(item, str) and item in ("0", "1"):
            normalized.flat[index] = int(item)
    if not np.all(value == normalized):
        error = f"{message}{value} differs from {target_value}."
        raise AssertionError(error)


def _assert_mixed(
    value: np.ndarray,
    target_value: ArrayLike,
    margins: tuple[float | None, float | None],
    message: str,
    *,
    named_text: bool,
) -> None:
    # A named text cell in a mixed array takes its expectation as data.
    if isinstance(target_value, str) and not named_text:
        target_value = eval_expression(target_value)
    comparison_target = np.array(target_value, dtype=object if named_text else None)
    try:
        numeric_target = comparison_target.astype(np.float64)
        numeric_value = value.astype(np.float64)
    except ValueError as exc:
        # Data that cannot be coerced to a number uses legacy equality.
        if not bool(value == comparison_target):
            error = f"{message}{value} differs from {target_value}"
            raise AssertionError(error) from exc
        return

    absolute_error_margin, relative_error_margin = margins
    diff = abs(numeric_target - numeric_value)
    values = (numeric_value, numeric_target)
    if absolute_error_margin is not None:
        _assert_error_margin(
            values, diff, absolute_error_margin, "an absolute", message
        )
    if relative_error_margin is not None:
        _assert_error_margin(
            values,
            diff,
            abs(relative_error_margin * numeric_target),
            "a relative",
            message,
        )


def assert_near(
    value: ArrayLike | _NamedOutput,
    target_value: ArrayLike,
    absolute_error_margin: float | None = None,
    message: str = "",
    relative_error_margin: float | None = None,
) -> None:
    """Compare a YAML expectation with a simulation result."""
    if absolute_error_margin is None and relative_error_margin is None:
        absolute_error_margin = 1e-3
    if isinstance(value, _NamedOutput):
        actual, text_comparison = _select_named_output(value)
        named = True
    else:
        actual, text_comparison = value, None
        named = False
    data = np.atleast_1d(np.asarray(actual))
    target = np.asarray(target_value, dtype=object)
    if target.ndim != 0 and target.shape != data.shape:
        error = (
            f"{message}expected shape {target.shape} does not match "
            f"actual shape {data.shape}."
        )
        raise AssertionError(error)

    if isinstance(actual, EnumArray):
        _assert_enum(actual, target, target_value, message, named=named)
    elif np.issubdtype(data.dtype, np.datetime64):
        assert_datetime_equals(
            data, np.asarray(target_value, dtype=data.dtype), message
        )
    elif text_comparison is True or (text_comparison is None and _is_text_array(data)):
        np.testing.assert_array_equal(
            _decode_text(data),
            _decode_text(np.broadcast_to(target, data.shape)),
            err_msg=message,
        )
    elif data.dtype == np.bool_:
        _assert_boolean(data, target, target_value, message)
    elif data.dtype.kind in "iuf":
        _assert_numeric(
            data, target, absolute_error_margin, relative_error_margin, message
        )
    else:
        _assert_mixed(
            data,
            target_value,
            (absolute_error_margin, relative_error_margin),
            message,
            named_text=text_comparison is False and _is_text_array(data),
        )
