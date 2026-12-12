import importlib.util
import sys
from types import ModuleType

import numpy as np
import pytest

from policyengine_core.enums.enum import Enum
from policyengine_core.enums.enum_array import EnumArray

SHARED_ENUM_SOURCE = """\
from policyengine_core.enums import Enum

class Shared(Enum):
    A = "a"
    B = "b"
"""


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


def test_enum_equality_uses_definition_and_member(monkeypatch):
    def define_enum(module_name, filename, members):
        module = ModuleType(module_name)
        module.__file__ = filename
        enum = Enum("Shared", members, module=module_name)
        module.__dict__["Shared"] = enum
        monkeypatch.setitem(sys.modules, module_name, module)
        return enum

    own = define_enum("_enum_original", "categories.py", {"A": 1, "B": 2})
    copied = define_enum("_enum_copy", "categories.py", {"B": 2, "A": 1})
    foreign = define_enum("_enum_foreign", "other.py", {"B": 2, "A": 1})
    array = own.encode(np.array([0, 1]))

    np.testing.assert_array_equal(array == own["A"], [True, False])
    np.testing.assert_array_equal(array == foreign["B"], [False, False])
    np.testing.assert_array_equal(array != foreign["B"], [True, True])
    np.testing.assert_array_equal(array == copied["A"], [True, False])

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
    np.testing.assert_array_equal(array == alias.A, [True, False])
    np.testing.assert_array_equal(array != alias.A, [False, True])
    assert alias.A in array


def test_distinct_enum_definitions_in_one_file_do_not_match(tmp_path, monkeypatch):
    source = tmp_path / "categories.py"
    source.write_text(
        """\
from policyengine_core.enums import Enum

if __name__ == "_enum_original":
    class Shared(Enum):
        A = "original"
        B = "shared"
else:
    class Shared(Enum):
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
