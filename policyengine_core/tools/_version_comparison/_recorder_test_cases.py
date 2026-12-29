"""The country package's YAML test cases: finding them and calculating them."""

from __future__ import annotations

import contextlib
import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._recorder_simulations import _default_system
from ._recorder_values import canonical, canonical_text, describe_array, describe_error

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator
    from types import ModuleType

    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

# YAML test cases


def _load_yaml_tests(path: Path) -> list:
    try:
        from policyengine_core.tools.test_runner import (  # noqa: PLC0415  # the side's core, loaded on use
            import_yaml,
        )

        yaml, loader = import_yaml()
        tests = yaml.load(path.read_text(), Loader=loader)
    except ImportError:
        import yaml  # noqa: PLC0415  # for cores without import_yaml

        tests = yaml.safe_load(path.read_text())
    if tests is None:
        return []
    return tests if isinstance(tests, list) else [tests]


def _checked_names(output: object, entity_keys: Collection[str]) -> set:
    """Return each name a test's ``output`` block checks.

    That is its keys, and the keys one and two levels inside an entity's key
    (``household: {x: ...}`` and ``households: {home: {x: ...}}``).
    """
    names = set()
    if not isinstance(output, dict):
        return names
    for key, value in output.items():
        if key in entity_keys and isinstance(value, dict):
            for inner_key, inner_value in value.items():
                names.add(inner_key)
                if isinstance(inner_value, dict):
                    names.update(inner_value)
        else:
            names.add(key)
    return names


def find_test_cases(
    tests_root: str | Path, variables: Iterable[str], entity_keys: Iterable[str]
) -> list:
    """Return the YAML test cases under ``tests_root`` that check one of ``variables``.

    A test checks a variable when its output does. Each case is given as
    ``{"file", "index", "name"}``, in file order; a file that cannot be read
    is skipped.
    """
    tests_root = Path(tests_root)
    variables = set(variables)
    entity_keys = set(entity_keys)
    cases = []
    files = sorted(
        (
            path
            for path in tests_root.rglob("*")
            if path.suffix in (".yaml", ".yml") and path.is_file()
        ),
        key=lambda path: path.relative_to(tests_root).as_posix(),
    )
    for path in files:
        # A file that fails to load gives no cases.
        tests = []
        with contextlib.suppress(Exception):
            tests = _load_yaml_tests(path)
        for index, test in enumerate(tests):
            if (
                isinstance(test, dict)
                and _checked_names(test.get("output"), entity_keys) & variables
            ):
                cases.append(
                    {
                        "file": path.relative_to(tests_root).as_posix(),
                        "index": index,
                        "name": str(test.get("name", "")),
                    }
                )
    return cases


def _variable_periods(
    name: str, expected: object, period: object = None
) -> Iterator[tuple[str, Any]]:
    """Yield ``(name, period)`` for each period an expected value is given for."""
    if isinstance(expected, dict):
        for nested_period, nested_expected in expected.items():
            yield from _variable_periods(name, nested_expected, nested_period)
    else:
        yield name, period


def _entity_block_variables(block: dict) -> Iterator[tuple[str, Any]]:
    """Yield ``(variable, period)`` for each variable one entity's block checks."""
    for name, expected in block.items():
        yield from _variable_periods(name, expected)


def _output_variables(
    output: object, system: TaxBenefitSystem
) -> Iterator[tuple[str, Any]]:
    """Yield ``(variable, period or None)`` for each variable a test's output checks.

    The output is read as core's YAML runner reads it.
    """
    singular_keys = {entity.key for entity in system.entities}
    plural_keys = {entity.plural for entity in system.entities}
    if not isinstance(output, dict):
        return
    for key, value in output.items():
        if system.variables.get(key) is not None:
            yield from _variable_periods(key, value)
        elif key in singular_keys and isinstance(value, dict):
            yield from _entity_block_variables(value)
        elif key in plural_keys and isinstance(value, dict):
            for instance in value.values():
                if isinstance(instance, dict):
                    yield from _entity_block_variables(instance)
        else:
            yield key, None


def _test_system(
    baseline: TaxBenefitSystem, test: dict, systems: dict
) -> TaxBenefitSystem:
    """Return the system core's YAML runner builds for a test.

    That is the baseline with the test's named reforms, then its inline
    parameter values (dotted input keys), then its extensions. Each system is
    kept in ``systems`` for later tests with the same reforms, values and
    extensions.
    """
    from policyengine_core.reforms import (  # noqa: PLC0415  # the side's core, loaded on use
        Reform,
        set_parameter,
    )

    inline = [
        (key, value) for key, value in (test.get("input") or {}).items() if "." in key
    ]
    reforms = test.get("reforms") or []
    reforms = [reforms] if isinstance(reforms, str) else list(reforms)
    extensions = test.get("extensions") or []
    extensions = [extensions] if isinstance(extensions, str) else list(extensions)
    key = (tuple(reforms), canonical_text(canonical(inline)), tuple(sorted(extensions)))
    if key in systems:
        return systems[key]
    system = baseline.clone()
    for reform_path in reforms:
        system = system.apply_reform(reform_path)
        system._parameters_at_instant_cache = {}
    if inline:
        try:
            runner = importlib.import_module("policyengine_core.tools.test_runner")
        except ImportError:
            make_modifiers = None
        else:
            make_modifiers = getattr(runner, "_inline_parameter_modifiers", None)

        if make_modifiers is None:
            # Older Core releases restrict inline overrides to 2000 through 2039.
            modifiers = [
                set_parameter(path, value, return_modifier=True, period="year:2000:40")
                for path, value in inline
            ]
        else:
            modifiers = make_modifiers(inline)

        class InlineReform(Reform):
            def apply(self) -> None:
                for modifier in modifiers:
                    self.parameters = modifier(self.parameters)

        system = InlineReform(system)
        system._parameters_at_instant_cache = {}
    for extension in extensions:
        system = system.clone()
        system.load_extension(extension)
    systems[key] = system
    return system


# The country system and the reformed systems test cases run on, kept for the
# process: core's YAML runner also shares one system between test files.
_test_case_systems: dict = {}


def _check_case_exists(tests_root: Path, case: dict, tests: list | None) -> None:
    """Raise if a case's test file, or the case in it, is missing."""
    if tests is None:
        msg = f"{tests_root / case['file']} does not exist"
        raise FileNotFoundError(msg)
    if case["index"] >= len(tests):
        msg = f"{case['file']} has no case {case['index']}"
        raise LookupError(msg)


def run_test_cases(
    package: ModuleType, tests_root: str | Path, cases: Iterable[dict]
) -> dict:
    """Build each case as core's YAML runner does, and calculate each output it checks.

    The values are kept, by case (``file#index``) and by ``variable|period``.
    Expected values are not checked.
    """
    from policyengine_core.simulations import (  # noqa: PLC0415  # the side's core, loaded on use
        SimulationBuilder,
    )

    tests_root = Path(tests_root)
    if package.__name__ not in _test_case_systems:
        _test_case_systems[package.__name__] = (package.CountryTaxBenefitSystem(), {})
    baseline, systems = _test_case_systems[package.__name__]
    loaded: dict = {}
    results = {}
    for case in cases:
        case_id = f"{case['file']}#{case['index']}"
        result = {"name": case.get("name"), "error": None, "outputs": {}}
        results[case_id] = result
        try:
            path = tests_root / case["file"]
            if path not in loaded:
                loaded[path] = _load_yaml_tests(path) if path.exists() else None
            tests = loaded[path]
            _check_case_exists(tests_root, case, tests)
            test = tests[case["index"]]
            system = _test_system(baseline, test, systems)
            period = test.get("period")
            inputs = {
                key: value
                for key, value in (test.get("input") or {}).items()
                if "." not in key
            }
            builder = SimulationBuilder()
            builder.set_default_period(period)
            simulation = builder.build_from_dict(system, inputs)
            simulation.default_calculation_period = builder.default_period
        except Exception as error:  # noqa: BLE001  # records any error the country package raises as the result it compares
            result["error"] = describe_error(error)
            continue
        for variable_name, output_period in _output_variables(
            test.get("output"), system
        ):
            calculation_period = output_period if output_period is not None else period
            key = f"{variable_name}|{calculation_period}"
            try:
                result["outputs"][key] = describe_array(
                    simulation.calculate(variable_name, calculation_period),
                    keep_values=True,
                )
            except Exception as error:  # noqa: BLE001  # records any error the country package raises as the result it compares
                result["outputs"][key] = {"error": describe_error(error)}
    return results


def _tests_root(package) -> Path:
    return Path(package.__file__).resolve().parent / "tests"


def _entity_keys(package: ModuleType) -> set:
    system = _default_system(package)
    return {entity.key for entity in system.entities} | {
        entity.plural for entity in system.entities
    }
