from __future__ import annotations

import runpy
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np
import pytest

from policyengine_core.country_template.variables import housing
from policyengine_core.enums.enum import Enum
from policyengine_core.enums.enum_array import EnumArray

if TYPE_CHECKING:
    from pathlib import Path

    from policyengine_core.country_template import CountryTaxBenefitSystem


def test_enum_creation():
    """Check that numpy arrays of several types encode to int-typed ``EnumArray``.

    The arrays hold strings, enum members and bytes (dtype ``S``). See
    ``enum_array.py`` for why the encoded arrays are int-typed.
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


def test_enum_array_matches_the_package_import(
    tax_benefit_system: CountryTaxBenefitSystem,
) -> None:
    system = tax_benefit_system.variables["housing_occupancy_status"].possible_values
    assert system is not None
    assert system is not housing.HousingOccupancyStatus
    statuses = system.encode(np.array(["owner", "tenant"]))

    np.testing.assert_array_equal(
        statuses == housing.HousingOccupancyStatus.tenant, [False, True]
    )


def test_enum_array_uses_member_names_across_loads(tmp_path: Path) -> None:
    source = tmp_path / "status.py"
    source.write_text(
        """from policyengine_core.enums import Enum

class LocalBase(Enum):
    pass

names = "A B" if __name__ == "package" else "B A"
Status = LocalBase("Status", names)
""",
        encoding="utf-8",
    )
    package = runpy.run_path(str(source), run_name="package")["Status"]
    system = runpy.run_path(str(source))["Status"]
    statuses = system.encode(np.array([0, 1]))
    np.testing.assert_array_equal(statuses == package.B, [True, False])
    np.testing.assert_array_equal(statuses != package.B, [False, True])
    np.testing.assert_array_equal(np.equal(package.B, statuses), [True, False])
    np.testing.assert_array_equal(np.not_equal(statuses, package.B), [False, True])
    np.testing.assert_array_equal(np.equal.outer(statuses, system.B), [True, False])
    np.testing.assert_array_equal(np.not_equal.outer(statuses, system.B), [False, True])
    np.testing.assert_array_equal(np.equal.outer(package.B, statuses), [True, False])
    np.testing.assert_array_equal(
        np.not_equal.outer(statuses, package.B), [False, True]
    )
    assert package.B in statuses


def test_enum_array_rejects_same_name_with_different_members() -> None:
    class HousingOccupancyStatus(Enum):
        owner = "Owner"
        tenant = "Tenant"

    statuses = housing.HousingOccupancyStatus.encode(np.array(["owner", "tenant"]))
    np.testing.assert_array_equal(
        statuses == HousingOccupancyStatus.tenant, [False, False]
    )
    np.testing.assert_array_equal(
        statuses != HousingOccupancyStatus.tenant, [True, True]
    )
    assert HousingOccupancyStatus.tenant not in statuses


def test_enum_array_distinguishes_integer_codes_from_enum_members() -> None:
    class Code(IntEnum):
        FIRST = 0

    statuses = housing.HousingOccupancyStatus.encode(np.array([0, 1]))
    np.testing.assert_array_equal(statuses == 0, [True, False])
    np.testing.assert_array_equal(statuses != np.array([0, 0]), [False, True])
    np.testing.assert_array_equal(statuses == Code.FIRST, [False, False])
    np.testing.assert_array_equal(statuses != Code.FIRST, [True, True])
    np.testing.assert_array_equal(np.equal(statuses, Code.FIRST), [False, False])
    np.testing.assert_array_equal(np.not_equal(Code.FIRST, statuses), [True, True])
    np.testing.assert_array_equal(np.equal.outer(statuses, Code.FIRST), [False, False])
    np.testing.assert_array_equal(
        np.not_equal.outer(statuses, Code.FIRST), [True, True]
    )
    assert Code.FIRST not in statuses


def test_enum_array_outer_comparisons_with_integer_codes() -> None:
    statuses = housing.HousingOccupancyStatus.encode(np.array(["owner", "tenant"]))
    codes = np.asarray(statuses)
    other = np.array([0, 1, 2])
    for comparison in (np.equal, np.not_equal):
        np.testing.assert_array_equal(
            comparison.outer(statuses, other),
            comparison.outer(codes, other),
            strict=True,
        )


def test_enum_encode_invalid_values_raises_error():
    """Test that encoding invalid enum string values raises ValueError."""

    class Sample(Enum):
        MAXWELL = "maxwell"
        DWORKIN = "dworkin"

    # Array with invalid values mixed in
    array_with_invalid = np.array(["MAXWELL", "INVALID_VALUE", "DWORKIN"])

    with pytest.raises(ValueError, match=r"Invalid value\(s\)") as exc_info:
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

    with pytest.raises(ValueError, match=r"Invalid value\(s\)") as exc_info:
        Sample.encode(all_invalid)

    error_message = str(exc_info.value)
    # Should mention all unique invalid values
    assert "FOO" in error_message or "BAR" in error_message or "BAZ" in error_message


def test_enum_encode_utf8_byte_string_array():
    """Test that HDF5-style UTF-8 byte strings encode as enum names.

    The ñ mirrors values like DOÑA_ANA_COUNTY_NM. It is a non-ASCII
    character, so NumPy's default byte-string conversion cannot decode it
    as ASCII. The enum is defined with the functional API, so the non-ASCII
    member name is a string rather than a Python identifier.
    """
    sample_enum = Enum("Sample", {"DOÑA_ANA": "Doña Ana", "DWORKIN": "dworkin"})

    byte_string_array = np.array(
        ["DOÑA_ANA".encode(), b"DWORKIN"],
        dtype="S10",
    )

    encoded_array = sample_enum.encode(byte_string_array)

    assert isinstance(encoded_array, EnumArray)
    assert list(encoded_array) == [0, 1]


def test_enum_encode_empty_string_raises_error():
    """Test that encoding empty strings raises ValueError."""

    class Sample(Enum):
        MAXWELL = "maxwell"
        DWORKIN = "dworkin"

    array_with_empty = np.array(["MAXWELL", "", "DWORKIN"])

    with pytest.raises(ValueError, match=r"Invalid value\(s\)") as exc_info:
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
