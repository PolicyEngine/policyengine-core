"""Round trips through the simulation macro cache."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from policyengine_core.enums import Enum, EnumArray
from policyengine_core.simulations.simulation_macro_cache import SimulationMacroCache


class Color(Enum):
    RED = "Red"
    BLUE = "Blue"


def _cache(tmp_path, value_type, possible_values=None):
    system = MagicMock()
    system.get_package_metadata.return_value = {"version": "1.0.0"}
    variable = MagicMock(value_type=value_type, possible_values=possible_values)
    system.get_variable.side_effect = {"item": variable}.get
    cache = SimulationMacroCache(system)
    cache.set_cache_path(tmp_path, "dataset", "item", "2024", "default")
    path = cache.get_cache_path()
    assert path is not None
    return cache, path


def _assert_enum_round_trip(tmp_path: Path, names: list[str]) -> None:
    writer, write_path = _cache(tmp_path, Enum, Color)
    expected_names = np.array(names, dtype=str)
    original = Color.encode(expected_names)
    writer.set_cache_value(write_path, original)

    reader, read_path = _cache(tmp_path, Enum, Color)
    result = reader.get_cache_value(read_path)

    assert isinstance(result, EnumArray)
    assert result.possible_values is Color
    np.testing.assert_array_equal(np.asarray(result), np.asarray(original))
    np.testing.assert_array_equal(result.decode_to_str(), expected_names)


def test_enum_round_trip(tmp_path):
    _assert_enum_round_trip(tmp_path, ["RED", "BLUE"])


def test_generated_enum_round_trip(tmp_path_factory):
    hypothesis = pytest.importorskip("hypothesis")
    st = hypothesis.strategies

    @hypothesis.given(names=st.lists(st.sampled_from(["RED", "BLUE"]), max_size=12))
    def check(names):
        _assert_enum_round_trip(tmp_path_factory.mktemp("cache"), names)

    check()


def test_float_round_trip(tmp_path: Path) -> None:
    writer, write_path = _cache(tmp_path, float)
    original = np.array([1.25, -2.5], dtype=np.float32)
    writer.set_cache_value(write_path, original)

    reader, read_path = _cache(tmp_path, float)
    result = reader.get_cache_value(read_path)

    assert isinstance(result, np.ndarray)
    assert not isinstance(result, EnumArray)
    assert result.dtype == original.dtype
    np.testing.assert_array_equal(result, original)


def test_read_of_another_path_does_not_apply_the_current_enum(tmp_path):
    cache, _ = _cache(tmp_path, Enum, Color)
    path = tmp_path / "amount.h5"
    original = np.array([1.25], dtype=np.float32)
    cache.set_cache_value(path, original)

    result = cache.get_cache_value(path)

    assert isinstance(result, np.ndarray)
    assert not isinstance(result, EnumArray)
    np.testing.assert_array_equal(result, original)


def test_version_mismatch_clears_cache_before_decoding(tmp_path):
    cache, path = _cache(tmp_path, Enum, Color)
    cache.set_cache_value(path, Color.encode(np.array(["RED"])))
    cache.country_version = "2.0.0"

    assert cache.get_cache_value(path) is None
    assert not path.parent.exists()
