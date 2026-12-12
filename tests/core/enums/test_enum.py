import importlib
import importlib.util
import os
import sys
from enum import IntEnum

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.entities import build_entity
from policyengine_core.enums.enum import Enum
from policyengine_core.enums.enum_array import EnumArray
from policyengine_core.errors import VariableNameConflictError
from policyengine_core.periods import MONTH
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable

SHARED_ENUM_SOURCE = """\
from policyengine_core.enums import Enum

class Shared(Enum):
    A = "a"
    B = "b"
"""

CATEGORY_VARIABLE_SOURCE = """\
from policyengine_core.entities import build_entity
from policyengine_core.periods import MONTH
from policyengine_core.variables import Variable

Person = build_entity("person", "persons", "Person", is_person=True)

class {variable_name}(Variable):
    label = "Enum probe category"
    entity = Person
    definition_period = MONTH
    value_type = Enum
    possible_values = Shared
    default_value = Shared.A
"""

PACKAGE_CATEGORY_MODULE = "_pe_739_enum_package.categories"


@pytest.fixture
def package_category_file(tmp_path, monkeypatch):
    package = tmp_path / "_pe_739_enum_package"
    package.mkdir()
    (package / "__init__.py").touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    yield package / "categories.py"
    sys.modules.pop(PACKAGE_CATEGORY_MODULE, None)
    sys.modules.pop(package.name, None)


@pytest.fixture
def category_system():
    person = build_entity("person", "persons", "Person", is_person=True)
    system = TaxBenefitSystem([person])
    yield system
    for variable in system.variables.values():
        if variable.name.startswith("enum_probe_category"):
            sys.modules.pop(type(variable).__module__, None)


def _assert_scalar_comparison(array, scalar, expected):
    unequal = np.logical_not(expected)
    np.testing.assert_array_equal(array == scalar, expected)
    np.testing.assert_array_equal(scalar == array, expected)
    np.testing.assert_array_equal(array != scalar, unequal)
    np.testing.assert_array_equal(scalar != array, unequal)
    assert (scalar in array) == any(expected)


def _write_category_file(path, enum_source=SHARED_ENUM_SOURCE, *, other=False):
    variable_name = "enum_probe_category_other" if other else "enum_probe_category"
    variable_source = CATEGORY_VARIABLE_SOURCE.format(variable_name=variable_name)
    path.write_text(f"{enum_source}\n{variable_source}", encoding="utf-8")


def test_enum_creation():
    """Test to make sure that various types of numpy arrays
    are correctly encoded to int-typed EnumArray instances;
    check enum_array.py to see why int-typed
    """
    test_simple_array = ["MAXWELL", "DWORKIN", "MAXWELL"]

    class Sample(Enum):
        MAXWELL = "maxwell"
        DWORKIN = "dworkin"

    sample_string_array = np.array(test_simple_array)
    sample_item_array = np.array([Sample.MAXWELL, Sample.DWORKIN, Sample.MAXWELL])
    explicit_s_array = np.array(test_simple_array, "S")

    encoded_array = Sample.encode(sample_string_array)
    assert len(encoded_array) == 3
    assert isinstance(encoded_array, EnumArray)
    assert encoded_array.dtype.kind == "i"

    encoded_array = Sample.encode(sample_item_array)
    assert len(encoded_array) == 3
    assert isinstance(encoded_array, EnumArray)
    assert encoded_array.dtype.kind == "i"

    encoded_array = Sample.encode(explicit_s_array)
    assert len(encoded_array) == 3
    assert isinstance(encoded_array, EnumArray)
    assert encoded_array.dtype.kind == "i"


def test_enum_equality_uses_definition_and_member(tmp_path, monkeypatch):
    source = """\
from policyengine_core.enums import Enum

class Shared(Enum):
    if __name__ == "_enum_original":
        A = 1
        ALIAS = 1
        B = 2
    else:
        B = 2
        ALIAS = 1
        A = 1
"""
    original_path = tmp_path / "categories.py"
    original_path.write_text(source, encoding="utf-8")
    foreign_path = tmp_path / "other.py"
    foreign_path.write_text(source, encoding="utf-8")
    own = _load_shared_enum(original_path, "_enum_original", monkeypatch)
    copied = _load_shared_enum(original_path, "_enum_copy", monkeypatch)
    foreign = _load_shared_enum(foreign_path, "_enum_foreign", monkeypatch)
    array = own.encode(np.array([0, 1]))

    assert own.A is own.ALIAS
    assert copied.A is copied.ALIAS
    assert own.A.name == "A"
    assert copied.A.name == "ALIAS"
    _assert_scalar_comparison(array, own.A, [True, False])
    _assert_scalar_comparison(array, foreign.B, [False, False])
    _assert_scalar_comparison(array, copied.A, [True, False])
    _assert_scalar_comparison(array, copied.B, [False, True])

    array = own.encode(np.array([0, 1, 0, -1, 99], dtype=np.int16))
    view = array[1:]
    assert isinstance(view, EnumArray)
    assert view.dtype == np.dtype(np.int16)
    assert view.possible_values is own
    np.testing.assert_array_equal(view == copied["A"], [False, True, False, False])
    np.testing.assert_array_equal(view == -1, [False, False, True, False])
    np.testing.assert_array_equal(view == 99, [False, False, False, True])
    empty = array[:0]
    mask = empty == copied["A"]
    assert type(mask) is np.ndarray
    assert mask.dtype == np.dtype(bool)
    assert mask.shape == (0,)
    assert copied["A"] not in empty


def _load_shared_enum(path, module_name, monkeypatch):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None
    loader = spec.loader
    assert loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    loader.exec_module(module)
    return module.__dict__["Shared"]


def test_foreign_integer_backed_enum_does_not_compare_as_a_code(tmp_path, monkeypatch):
    original_path = tmp_path / "categories.py"
    original_path.write_text(SHARED_ENUM_SOURCE, encoding="utf-8")
    foreign_path = tmp_path / "other.py"
    foreign_path.write_text(
        """\
from policyengine_core.enums import Enum

class Shared(int, Enum):
    B = 1
    A = 2
""",
        encoding="utf-8",
    )
    own = _load_shared_enum(original_path, "_enum_original", monkeypatch)
    foreign = _load_shared_enum(foreign_path, "_enum_foreign", monkeypatch)
    array = own.encode(np.array([0, 1]))

    np.testing.assert_array_equal(array == foreign.B, [False, False])
    np.testing.assert_array_equal(array != foreign.B, [True, True])
    assert foreign.B not in array
    np.testing.assert_array_equal(array == 1, [False, True])
    np.testing.assert_array_equal(array != np.int16(1), [True, False])
    np.testing.assert_array_equal(array == own.A, [True, False])
    integer_array = foreign.encode(np.array([0, 1]))
    np.testing.assert_array_equal(integer_array == foreign.B, [True, False])

    # The metadata contract is Core's Enum, but comparison also receives
    # standard-library enum members such as this integer-backed one.
    class Shared(IntEnum):
        A = 0
        B = 1

    _assert_scalar_comparison(array, Shared.B, [False, False])


def test_same_enum_matches_after_package_reload(package_category_file, category_system):
    _write_category_file(package_category_file)
    package_module = importlib.import_module(PACKAGE_CATEGORY_MODULE)
    category_system.add_variables_from_file(str(package_category_file))
    dynamic_enum = category_system.variables["enum_probe_category"].possible_values
    retained_member = package_module.Shared.B
    package_array = package_module.Shared.encode(np.array([1, 0]))
    dynamic_array = dynamic_enum.encode(np.array([1, 0]))

    _assert_scalar_comparison(dynamic_array, retained_member, [True, False])
    reloaded = importlib.reload(package_module).Shared
    assert reloaded is not type(retained_member)
    _assert_scalar_comparison(dynamic_array, retained_member, [True, False])
    _assert_scalar_comparison(package_array, reloaded.B, [True, False])
    _assert_scalar_comparison(package_array, 1, [True, False])


def test_same_enum_matches_after_system_rebinds_module(
    package_category_file, category_system
):
    _write_category_file(package_category_file)
    package_enum = importlib.import_module(PACKAGE_CATEGORY_MODULE).Shared
    category_system.add_variables_from_file(str(package_category_file))
    variable = category_system.variables["enum_probe_category"]
    dynamic_enum = variable.possible_values
    dynamic_array = dynamic_enum.encode(np.array([1, 0]))
    previous_module = sys.modules[dynamic_enum.__module__]

    with pytest.raises(VariableNameConflictError, match="enum_probe_category"):
        category_system.add_variables_from_file(str(package_category_file))

    assert category_system.variables["enum_probe_category"] is variable
    rebound_module = sys.modules[dynamic_enum.__module__]
    assert rebound_module is not previous_module
    _assert_scalar_comparison(dynamic_array, package_enum.B, [True, False])
    _assert_scalar_comparison(dynamic_array, rebound_module.Shared.B, [True, False])


def test_fresh_object_value_does_not_change_enum_comparison(
    package_category_file, category_system
):
    _write_category_file(
        package_category_file,
        """\
from policyengine_core.enums import Enum

class Shared(Enum):
    A = 1
    B = object()
""",
    )
    package_enum = importlib.import_module(PACKAGE_CATEGORY_MODULE).Shared
    category_system.add_variables_from_file(str(package_category_file))
    variable = category_system.variables["enum_probe_category"]
    dynamic_enum = variable.possible_values
    assert dynamic_enum.B.value is not package_enum.B.value

    def calculate_benefit(person, period):
        return 100 * (person("enum_probe_category", period) == package_enum.A)

    class EnumProbeBenefit(Variable):
        label = "Enum probe benefit"
        entity = category_system.person_entity
        definition_period = MONTH
        value_type = int
        formula = calculate_benefit

    category_system.add_variable(EnumProbeBenefit)
    period = "2024-01"
    situation = {
        "persons": {
            "a": {"enum_probe_category": {period: "A"}},
            "b": {"enum_probe_category": {period: "B"}},
        }
    }
    simulation = SimulationBuilder().build_from_dict(category_system, situation)
    calculation_period = periods.period(period)
    assert calculation_period is not None
    array = simulation.calculate("enum_probe_category", calculation_period)
    _assert_scalar_comparison(array, 0, [True, False])
    _assert_scalar_comparison(array, package_enum.A, [True, False])
    _assert_scalar_comparison(array, package_enum.B, [False, True])
    np.testing.assert_array_equal(
        simulation.calculate("EnumProbeBenefit", calculation_period), [100, 0]
    )


def test_same_enum_loaded_through_a_symlink_matches(tmp_path, monkeypatch):
    model = tmp_path / "model"
    variables = model / "variables"
    variables.mkdir(parents=True)
    source = variables / "categories.py"
    source.write_text(SHARED_ENUM_SOURCE, encoding="utf-8")
    link = tmp_path / "linked-model"
    try:
        link.symlink_to(model, target_is_directory=True)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"Cannot create directory symlinks: {error}")
    own = _load_shared_enum(source, "_enum_original", monkeypatch)
    alias = _load_shared_enum(
        link / "variables" / source.name, "_enum_alias", monkeypatch
    )
    array = own.encode(np.array([0, 1]))

    assert own is not alias
    _assert_scalar_comparison(array, alias.A, [True, False])

    other = tmp_path / "other-model"
    (other / "variables").mkdir(parents=True)
    (other / "variables" / source.name).write_text(SHARED_ENUM_SOURCE, encoding="utf-8")
    link.unlink()
    link.symlink_to(other, target_is_directory=True)
    _assert_scalar_comparison(array, alias.A, [True, False])
    foreign = _load_shared_enum(
        link / "variables" / source.name, "_enum_retargeted", monkeypatch
    )
    _assert_scalar_comparison(array, foreign.A, [False, False])


@pytest.mark.skipif(os.name != "posix", reason="POSIX resolves symlinks before '..'")
def test_system_enum_uses_loaded_path_when_module_names_collide(
    package_category_file, category_system, tmp_path
):
    _write_category_file(package_category_file)
    package_enum = importlib.import_module(PACKAGE_CATEGORY_MODULE).Shared
    other = tmp_path / "other-model"
    (other / "variables").mkdir(parents=True)
    other_file = other / package_category_file.name
    _write_category_file(other_file, other=True)
    link = package_category_file.parent / "linked-variables"
    try:
        link.symlink_to(other / "variables", target_is_directory=True)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"Cannot create directory symlinks: {error}")

    category_system.add_variables_from_file(str(package_category_file))
    own = category_system.variables["enum_probe_category"].possible_values
    array = own.encode(np.array([0, 1]))
    category_system.add_variables_from_file(str(link / ".." / other_file.name))
    foreign = category_system.variables["enum_probe_category_other"].possible_values

    assert own.__module__ == foreign.__module__
    _assert_scalar_comparison(array, package_enum.A, [True, False])
    _assert_scalar_comparison(array, foreign.A, [False, False])


def test_distinct_enum_definitions_in_one_file_do_not_match(tmp_path, monkeypatch):
    source = tmp_path / "categories.py"
    source.write_text(
        """\
from policyengine_core.enums import Enum

class Shared(Enum):
    if __name__ == "_enum_original":
        A = "original"
        B = "shared"
    else:
        B = "shared"
        A = "unrelated"
""",
        encoding="utf-8",
    )
    own = _load_shared_enum(source, "_enum_original", monkeypatch)
    foreign = _load_shared_enum(source, "_enum_foreign", monkeypatch)
    array = own.encode(np.array([0, 1]))

    np.testing.assert_array_equal(array[:1] == foreign.A, [False])
    np.testing.assert_array_equal(array[:1] != foreign.A, [True])
    assert foreign.A not in array
    np.testing.assert_array_equal(array == foreign.B, [False, False])
    np.testing.assert_array_equal(array == own.A, [True, False])


@pytest.mark.parametrize(
    "definition",
    [
        """\
if __name__ == "_enum_original":
    class Shared(Enum):
        A = 1
        B = 2
else:
    class Shared(int, Enum):
        B = 2
        A = 1
""",
        """\
original = __name__ == "_enum_original"
bases = (Enum,) if original else (int, Enum)
class Shared(*bases):
    if original:
        A = 1
        B = 2
    else:
        B = 2
        A = 1
""",
    ],
    ids=["different_declarations", "same_declaration"],
)
def test_same_file_enum_with_different_bases_does_not_match(
    tmp_path, monkeypatch, definition
):
    source = tmp_path / "categories.py"
    source.write_text(
        "from policyengine_core.enums import Enum\n" + definition, encoding="utf-8"
    )
    own = _load_shared_enum(source, "_enum_original", monkeypatch)
    foreign = _load_shared_enum(source, "_enum_foreign", monkeypatch)
    array = own.encode(np.array([0, 1]))

    _assert_scalar_comparison(array, foreign.A, [False, False])
    _assert_scalar_comparison(array[:1], foreign.A, [False])
    _assert_scalar_comparison(array, 1, [False, True])
    foreign_array = foreign.encode(np.array([0, 1]))
    _assert_scalar_comparison(foreign_array, foreign.A, [False, True])


def test_enum_with_a_split_alias_does_not_match(tmp_path, monkeypatch):
    source = tmp_path / "categories.py"
    source.write_text(
        """\
from policyengine_core.enums import Enum

class Shared(Enum):
    A = 1
    B = object()
    ALIAS = B if __name__ == "_enum_original" else object()
""",
        encoding="utf-8",
    )
    own = _load_shared_enum(source, "_enum_original", monkeypatch)
    foreign = _load_shared_enum(source, "_enum_foreign", monkeypatch)
    assert own.B is own.ALIAS
    assert foreign.B is not foreign.ALIAS
    _assert_scalar_comparison(own.encode(np.array([0, 1])), foreign.A, [False, False])


@pytest.mark.parametrize("has_metadata", [True, False], ids=["none", "absent"])
@pytest.mark.parametrize(
    ("codes", "scalar", "equal", "unequal"),
    [
        ([1, 0, 1], 0, [False, True, False], [True, False, True]),
        ([0, 2], 0, [True, False], [False, True]),
        ([-1, 0, 99], 0, [False, True, False], [True, False, True]),
        ([-1, 0, 99], -1, [True, False, False], [False, True, True]),
        ([-1, 0, 99], 99, [False, False, True], [True, True, False]),
        ([-1, 0, 99], "A", [False, False, False], [True, True, True]),
    ],
)
def test_enum_array_without_metadata_compares_as_codes(
    has_metadata, codes, scalar, equal, unequal
):
    array = np.array(codes, dtype=np.int16).view(EnumArray)
    assert array.possible_values is None
    if not has_metadata:
        del array.possible_values
        assert not hasattr(array, "possible_values")

    np.testing.assert_array_equal(array == scalar, equal)
    np.testing.assert_array_equal(scalar == array, equal)
    np.testing.assert_array_equal(array != scalar, unequal)
    np.testing.assert_array_equal(scalar != array, unequal)


def test_enum_encode_invalid_values_raises_error():
    """Test that encoding invalid enum string values raises ValueError."""

    class Sample(Enum):
        MAXWELL = "maxwell"
        DWORKIN = "dworkin"

    # Array with invalid values mixed in
    array_with_invalid = np.array(["MAXWELL", "INVALID_VALUE", "DWORKIN"])

    with pytest.raises(ValueError) as exc_info:
        Sample.encode(array_with_invalid)

    error_message = str(exc_info.value)
    assert "INVALID_VALUE" in error_message
    assert "Sample" in error_message
    assert "MAXWELL" in error_message  # Valid values listed
    assert "DWORKIN" in error_message  # Valid values listed


def test_enum_encode_all_invalid_raises_error():
    """Test that encoding all invalid values raises ValueError."""

    class Sample(Enum):
        MAXWELL = "maxwell"
        DWORKIN = "dworkin"

    all_invalid = np.array(["FOO", "BAR", "BAZ"])

    with pytest.raises(ValueError) as exc_info:
        Sample.encode(all_invalid)

    error_message = str(exc_info.value)
    # Should mention all unique invalid values
    assert "FOO" in error_message or "BAR" in error_message or "BAZ" in error_message


def test_enum_encode_utf8_byte_string_array():
    """Test that HDF5-style UTF-8 byte strings encode as enum names.

    The ñ mirrors values like DOÑA_ANA_COUNTY_NM. It is a non-ASCII
    character, so NumPy's default byte-string conversion cannot decode it
    as ASCII.
    """

    class Sample(Enum):
        DOÑA_ANA = "Doña Ana"
        DWORKIN = "dworkin"

    byte_string_array = np.array(
        ["DOÑA_ANA".encode(), b"DWORKIN"],
        dtype="S10",
    )

    encoded_array = Sample.encode(byte_string_array)

    assert isinstance(encoded_array, EnumArray)
    assert list(encoded_array) == [0, 1]


def test_enum_encode_empty_string_raises_error():
    """Test that encoding empty strings raises ValueError."""

    class Sample(Enum):
        MAXWELL = "maxwell"
        DWORKIN = "dworkin"

    array_with_empty = np.array(["MAXWELL", "", "DWORKIN"])

    with pytest.raises(ValueError) as exc_info:
        Sample.encode(array_with_empty)

    # Empty string should be in the error message (represented as '')
    assert "''" in str(exc_info.value) or '""' in str(exc_info.value)


def test_enum_encode_pandas_series_with_enum_items():
    """Test that encoding a pandas Series containing Enum items works.

    In pandas 3.0, Series may have StringDtype index. The encode() method
    uses array[0] to check if items are Enum instances, but this fails
    with KeyError when the Series has a non-integer index.

    This test verifies the fix for GitHub issue #427.
    """
    import pandas as pd

    class Sample(Enum):
        MAXWELL = "maxwell"
        DWORKIN = "dworkin"

    # Create a pandas Series with Enum items (simulates what happens in
    # policyengine-us county variable with pandas 3.0)
    enum_items = [Sample.MAXWELL, Sample.DWORKIN, Sample.MAXWELL]
    series = pd.Series(enum_items)

    # This should work but fails with KeyError: 0 before the fix
    encoded_array = Sample.encode(series)

    assert len(encoded_array) == 3
    assert isinstance(encoded_array, EnumArray)
    assert encoded_array.dtype.kind == "i"
    # Verify correct encoding
    assert list(encoded_array) == [0, 1, 0]  # MAXWELL=0, DWORKIN=1


def test_enum_encode_pandas_series_with_string_index():
    """Test that encoding a pandas Series with a string index works.

    This specifically tests the pandas 3.0 case where StringDtype is used
    and array[0] does label-based lookup instead of positional access.
    """
    import pandas as pd

    class Sample(Enum):
        MAXWELL = "maxwell"
        DWORKIN = "dworkin"

    # Create a Series with a string index (like pandas 3.0 StringDtype)
    enum_items = [Sample.MAXWELL, Sample.DWORKIN, Sample.MAXWELL]
    series = pd.Series(enum_items, index=["a", "b", "c"])

    # This fails with KeyError: 0 when using array[0] instead of .iloc[0]
    encoded_array = Sample.encode(series)

    assert len(encoded_array) == 3
    assert isinstance(encoded_array, EnumArray)
    assert list(encoded_array) == [0, 1, 0]
