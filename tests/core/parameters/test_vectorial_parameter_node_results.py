"""Results of the indexing and the vectorisation check of vectorial nodes.

These are ``VectorialParameterNodeAtInstant.__getitem__`` and
``check_node_vectorisable``. Each ``__getitem__`` test builds a vectorial
node over an array of one shape and indexes it with one kind of key,
reaching one path: the kinds of key (strings, other values, enumerations,
keys converted to arrays, keys that are not arrays) and the kinds of value
(one number per child, vectors of numbers, records of one row, of no row or
of several rows, with fields that are numbers or records, with the same
fields or not). It records the values returned, the node returned for
records, the errors raised for keys that name no child, and what the node
caches.
"""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from policyengine_core.enums import Enum
from policyengine_core.errors import ParameterNotFoundError
from policyengine_core.parameters import ParameterNode
from policyengine_core.parameters.vectorial_parameter_node_at_instant import (
    VectorialParameterNodeAtInstant,
)

FLOAT = np.float64
PAIR = np.dtype([("a", FLOAT), ("b", FLOAT)])
OTHER_PAIR = np.dtype([("a", FLOAT), ("c", FLOAT)])
ONE_FIELD_RECORD = np.dtype([("p", FLOAT)])
PAIR_OF_RECORDS = np.dtype([("a", ONE_FIELD_RECORD), ("b", ONE_FIELD_RECORD)])


class Zone(Enum):
    zone_1 = "Zone 1"
    zone_2 = "Zone 2"
    zone_3 = "Zone 3"


def _node(array, name="node") -> Any:
    return VectorialParameterNodeAtInstant(name, array.view(np.recarray), "2015-01-01")


def _zones():
    return _node(np.array([(1.0, 2.0)], dtype=[("zone_1", FLOAT), ("zone_2", FLOAT)]))


def _not_found(callable_, *arguments):
    with pytest.raises(ParameterNotFoundError) as error:
        callable_(*arguments)
    return error.value


def _not_found_message(name):
    return (
        f"The parameter '{name}' was not found in the 2015-01-01 tax and "
        "benefit system."
    )


def _assert_node(result, dtype, rows):
    assert type(result) is VectorialParameterNodeAtInstant
    assert result._name == "node"
    assert result._instant_str == "2015-01-01"
    assert isinstance(result.vector, np.recarray)
    assert result.vector.dtype.names == dtype.names
    assert result.vector.tolist() == rows


# --- Keys ---


def test_a_string_key_reads_one_child():
    result = _zones()["zone_2"]
    assert type(result) is np.ndarray
    assert result.tolist() == [2.0]


def test_a_string_key_naming_a_node_gives_a_vectorial_node():
    array = np.array([((1.0, 2.0), (3.0, 4.0))], dtype=[("x", PAIR), ("y", PAIR)])
    _assert_node(_node(array)["x"], PAIR, [(1.0, 2.0)])


def test_an_array_of_strings_selects_a_child_per_row():
    node = _zones()
    result = node[np.array(["zone_2", "zone_1", "zone_2"])]
    assert type(result) is np.ndarray
    assert result.dtype == FLOAT
    assert result.tolist() == [2.0, 1.0, 2.0]
    assert node._name_to_child_idx == {"zone_1": 0, "zone_2": 1}


@pytest.mark.parametrize(
    "key",
    [
        np.array([b"zone_2", b"zone_1"]),
        np.array(["zone_2", "zone_1"], dtype=object),
        pd.array(["zone_2", "zone_1"], dtype="string"),
    ],
    ids=["bytes", "objects", "pandas-strings"],
)
def test_keys_of_other_types_are_compared_as_strings(key):
    assert _zones()[key].tolist() == [2.0, 1.0]


def test_an_array_of_numbers_is_compared_as_strings():
    node = _node(np.array([(1.0, 2.0)], dtype=[("0", FLOAT), ("1", FLOAT)]))
    assert node[np.array([1, 0, 1])].tolist() == [2.0, 1.0, 2.0]


def test_an_enum_array_selects_by_member_name_and_caches_its_table():
    node = _zones()
    result = node[Zone.encode(np.array(["zone_2", "zone_1", "zone_2"]))]
    assert result.tolist() == [2.0, 1.0, 2.0]
    assert list(node._enum_lut_cache) == [id(Zone)]
    assert node._enum_lut_cache[id(Zone)].tolist() == [0, 1, 2]
    # The second read uses the table it cached.
    cached = node._enum_lut_cache[id(Zone)]
    assert node[Zone.encode(np.array(["zone_1"]))].tolist() == [1.0]
    assert node._enum_lut_cache[id(Zone)] is cached


def test_an_array_of_enum_members_selects_by_member_name_and_caches_its_table():
    node = _zones()
    result = node[np.array([Zone.zone_2, Zone.zone_1], dtype=object)]
    assert result.tolist() == [2.0, 1.0]
    assert list(node._enum_lut_cache) == [id(Zone)]
    assert node._enum_lut_cache[id(Zone)].tolist() == [0, 1, 2]


def test_enum_keys_naming_no_child_raise():
    error = _not_found(
        _zones().__getitem__, Zone.encode(np.array(["zone_3", "zone_3"]))
    )
    assert str(error) == _not_found_message("node.2")
    error = _not_found(_zones().__getitem__, np.array([Zone.zone_3], dtype=object))
    assert str(error) == _not_found_message("node.Zone.zone_3")
    assert error.instant_str == "2015-01-01"


def test_an_empty_array_of_objects_selects_nothing():
    result = _zones()[np.array([], dtype=object)]
    assert result.dtype == FLOAT
    assert result.tolist() == []


@pytest.mark.parametrize("key", [["zone_1"], 3, None], ids=["list", "int", "none"])
def test_a_key_that_is_not_an_array_gives_none(key):
    assert _zones()[key] is None


@pytest.mark.parametrize(
    ("key", "missing"),
    [
        (np.array(["zone_1", "zone_4", "zone_4"]), "zone_4"),
        (np.array(["zone_2", "zone_4"], dtype=object), "zone_4"),
    ],
    ids=["strings", "objects"],
)
def test_a_key_naming_no_child_raises(key, missing):
    error = _not_found(_zones().__getitem__, key)
    assert str(error) == _not_found_message(f"node.{missing}")
    assert error.instant_str == "2015-01-01"


def test_a_value_that_is_nan_does_not_raise():
    node = _node(np.array([(np.nan, 2.0)], dtype=PAIR))
    result = node[np.array(["a", "b"])]
    assert np.isnan(result[0])
    assert result[1] == 2.0


# --- Values: numbers ---


def test_numbers_of_a_node_without_rows():
    node = _node(np.array((1.0, 2.0), dtype=PAIR))
    assert node[np.array(["b", "a"])].tolist() == [2.0, 1.0]


def test_vectors_of_numbers_select_one_value_per_row():
    array = np.zeros(3, dtype=PAIR)
    array["a"] = [1.0, 2.0, 3.0]
    array["b"] = [10.0, 20.0, 30.0]
    node = _node(array)
    assert node[np.array(["a", "b", "a"])].tolist() == [1.0, 20.0, 3.0]


def test_empty_vectors_of_numbers():
    node = _node(np.zeros(0, dtype=PAIR))
    assert node[np.array(["a"])].tolist() == []
    with pytest.raises(IndexError, match="shape mismatch"):
        node[np.array(["a", "b"])]


def test_a_node_without_children():
    node = _node(np.zeros(1, dtype=[]))
    assert node[np.array([], dtype=str)].tolist() == []
    error = _not_found(node.__getitem__, np.array(["a", "a"]))
    assert str(error) == _not_found_message("node.a")


# --- Values: records of one row ---


def test_records_of_one_row_with_the_same_fields():
    array = np.array([((1.0, 2.0), (3.0, 4.0))], dtype=[("x", PAIR), ("y", PAIR)])
    result = _node(array)[np.array(["y", "x", "y"])]
    _assert_node(result, PAIR, [(3.0, 4.0), (1.0, 2.0), (3.0, 4.0)])


def test_records_of_one_row_with_other_fields():
    array = np.array([((1.0, 2.0), (3.0, 5.0))], dtype=[("x", PAIR), ("y", OTHER_PAIR)])
    result = _node(array)[np.array(["y", "x"])]
    fields = np.dtype([("a", FLOAT), ("b", FLOAT), ("c", FLOAT)])
    _assert_node(result, fields, [(3.0, 0.0, 5.0), (1.0, 2.0, 0.0)])


def test_records_of_one_row_with_a_key_naming_no_child():
    array = np.array([((1.0, 2.0), (3.0, 4.0))], dtype=[("x", PAIR), ("y", PAIR)])
    error = _not_found(_node(array).__getitem__, np.array(["x", "z"]))
    assert str(error) == _not_found_message("node.z")


# --- Values: records of no row ---


def test_records_of_no_row_with_the_same_fields():
    node = _node(np.zeros(0, dtype=[("x", PAIR), ("y", PAIR)]))
    _assert_node(node[np.array(["x"])], PAIR, [])
    _assert_node(node[np.array([], dtype=str)], PAIR, [])
    with pytest.raises(ValueError, match="shape mismatch"):
        node[np.array(["x", "y"])]
    error = _not_found(node.__getitem__, np.array(["z"]))
    assert str(error) == _not_found_message("node.z")


def test_records_of_no_row_with_other_fields():
    node = _node(np.zeros(0, dtype=[("x", PAIR), ("y", OTHER_PAIR)]))
    fields = np.dtype([("a", FLOAT), ("b", FLOAT), ("c", FLOAT)])
    _assert_node(node[np.array(["y"])], fields, [])


# --- Values: records of several rows ---


def test_records_of_several_rows_of_numbers_with_the_same_fields():
    array = np.array(
        [((1.0, 2.0), (3.0, 4.0)), ((5.0, 6.0), (7.0, 8.0))],
        dtype=[("x", PAIR), ("y", PAIR)],
    )
    _assert_node(_node(array)[np.array(["y", "x"])], PAIR, [(3.0, 4.0), (5.0, 6.0)])


def test_records_of_several_rows_of_numbers_with_other_fields():
    array = np.array(
        [((1.0, 2.0), (3.0, 5.0)), ((5.0, 6.0), (7.0, 9.0))],
        dtype=[("x", PAIR), ("y", OTHER_PAIR)],
    )
    fields = np.dtype([("a", FLOAT), ("b", FLOAT), ("c", FLOAT)])
    _assert_node(
        _node(array)[np.array(["y", "x"])],
        fields,
        [(3.0, 0.0, 5.0), (5.0, 6.0, 0.0)],
    )


def test_records_of_several_rows_of_numbers_with_a_key_naming_no_child():
    array = np.array(
        [((1.0, 2.0), (3.0, 4.0)), ((5.0, 6.0), (7.0, 8.0))],
        dtype=[("x", PAIR), ("y", PAIR)],
    )
    error = _not_found(_node(array).__getitem__, np.array(["y", "z"]))
    assert str(error) == _not_found_message("node.z")


def test_records_of_several_rows_of_records_with_the_same_fields():
    array = np.array(
        [
            (((1.0,), (2.0,)), ((3.0,), (4.0,))),
            (((5.0,), (6.0,)), ((7.0,), (8.0,))),
        ],
        dtype=[("x", PAIR_OF_RECORDS), ("y", PAIR_OF_RECORDS)],
    )
    result = _node(array)[np.array(["y", "x"])]
    _assert_node(result, PAIR_OF_RECORDS, [((3.0,), (4.0,)), ((5.0,), (6.0,))])
    assert result.vector.dtype == PAIR_OF_RECORDS


def test_records_of_several_rows_of_records_with_other_fields():
    array = np.array(
        [(((1.0,),), ((2.0,),)), (((3.0,),), ((4.0,),))],
        dtype=[
            ("x", np.dtype([("a", ONE_FIELD_RECORD)])),
            ("y", np.dtype([("b", ONE_FIELD_RECORD)])),
        ],
    )
    result = _node(array)[np.array(["y", "x"])]
    _assert_node(result, PAIR, [(0.0, 2.0), (3.0, 0.0)])
    assert result.vector.dtype.fields["a"][0] == FLOAT


# --- Through a parameter tree ---


def test_fancy_indexing_through_a_parameter_tree():
    tree: Any = ParameterNode(
        "",
        data={
            "rate": {
                "single": {
                    "owner": {"2015-01-01": 1},
                    "tenant": {"2015-01-01": 2},
                },
                "couple": {
                    "owner": {"2015-01-01": 3},
                    "tenant": {"2015-01-01": 4},
                },
            }
        },
    )
    rate = tree("2015-01-01").rate
    family = np.array(["single", "couple", "couple"])
    housing = np.array(["tenant", "owner", "tenant"])

    by_family = rate[family]
    by_family_and_housing = by_family[housing]

    assert by_family.owner.tolist() == [1.0, 3.0, 3.0]
    assert by_family_and_housing.tolist() == [2.0, 3.0, 4.0]
    assert type(by_family) is VectorialParameterNodeAtInstant
    assert by_family._name == "rate"
    error = _not_found(rate.__getitem__, np.array(["single", "widowed"]))
    assert str(error) == _not_found_message("rate.widowed")


# --- check_node_vectorisable ---


def test_check_node_vectorisable_accepts_any_node_at_instant():
    tree: Any = ParameterNode(
        "",
        data={
            "rate": {
                "single": {"owner": {"2015-01-01": 1}},
                "couple": {"2015-01-01": 3},
            }
        },
    )
    node = tree("2015-01-01").rate
    assert VectorialParameterNodeAtInstant.check_node_vectorisable(node) is None


def test_check_node_vectorisable_reads_the_node_children():
    not_a_node: Any = object()
    with pytest.raises(AttributeError, match="_children"):
        VectorialParameterNodeAtInstant.check_node_vectorisable(not_a_node)
