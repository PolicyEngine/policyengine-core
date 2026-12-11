import sys
from types import ModuleType

import pytest
import numpy as np
from policyengine_core.enums.enum import Enum
from policyengine_core.enums.enum_array import EnumArray


def test_enum_creation():
    """
    Test to make sure that various types of numpy arrays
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
        module.Shared = Enum("Shared", members, module=module_name)
        monkeypatch.setitem(sys.modules, module_name, module)
        return module.Shared

    own = define_enum("_enum_original", "categories.py", {"A": 1, "B": 2})
    copied = define_enum("_enum_copy", "categories.py", {"B": 2, "A": 1})
    foreign = define_enum("_enum_foreign", "other.py", {"B": 2, "A": 1})
    array = own.encode(np.array([0, 1]))

    assert (array == own.A).tolist() == [True, False]
    assert (array == foreign.B).tolist() == [False, False]
    assert (array != foreign.B).tolist() == [True, True]
    assert (array == copied.A).tolist() == [True, False]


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
    """
    Test that HDF5-style UTF-8 byte strings encode as enum names.

    The ñ mirrors values like DOÑA_ANA_COUNTY_NM. It is a non-ASCII
    character, so NumPy's default byte-string conversion cannot decode it
    as ASCII.
    """

    class Sample(Enum):
        DOÑA_ANA = "Doña Ana"
        DWORKIN = "dworkin"

    byte_string_array = np.array(
        ["DOÑA_ANA".encode("utf-8"), b"DWORKIN"],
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
    """
    Test that encoding a pandas Series containing Enum items works.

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
    """
    Test that encoding a pandas Series with a string index works.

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
