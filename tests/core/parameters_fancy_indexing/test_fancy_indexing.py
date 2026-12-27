import os
from pathlib import Path

import numpy as np
import pytest

from policyengine_core.model_api import Enum
from policyengine_core.parameters import (
    ParameterNode,
    ParameterNotFoundError,
)
from policyengine_core.tools import assert_near

LOCAL_DIR = str(Path(os.path.abspath(__file__)).parent)  # noqa: PTH100  # abspath keeps links, which Path.resolve() follows, and drops '..', which Path.absolute() keeps

parameters = ParameterNode(directory_path=LOCAL_DIR)

P = parameters.rate("2015-01-01")


def get_message(error):
    return error.args[0]


def test_on_leaf():
    zone = np.asarray(["z1", "z2", "z2", "z1"])
    assert_near(P.single.owner[zone], [100, 200, 200, 100])


def test_on_node():
    housing_occupancy_status = np.asarray(["owner", "owner", "tenant", "tenant"])
    node = P.single[housing_occupancy_status]
    assert_near(node.z1, [100, 100, 300, 300])
    assert_near(node["z1"], [100, 100, 300, 300])


def test_double_fancy_indexing():
    zone = np.asarray(["z1", "z2", "z2", "z1"])
    housing_occupancy_status = np.asarray(["owner", "owner", "tenant", "tenant"])
    assert_near(P.single[housing_occupancy_status][zone], [100, 200, 400, 300])


def test_double_fancy_indexing_on_node():
    family_status = np.asarray(["single", "couple", "single", "couple"])
    housing_occupancy_status = np.asarray(["owner", "owner", "tenant", "tenant"])
    node = P[family_status][housing_occupancy_status]
    assert_near(node.z1, [100, 500, 300, 700])
    assert_near(node["z1"], [100, 500, 300, 700])
    assert_near(node.z2, [200, 600, 400, 800])
    assert_near(node["z2"], [200, 600, 400, 800])


def test_triple_fancy_indexing():
    family_status = np.asarray(
        [
            "single",
            "single",
            "single",
            "single",
            "couple",
            "couple",
            "couple",
            "couple",
        ]
    )
    housing_occupancy_status = np.asarray(
        [
            "owner",
            "owner",
            "tenant",
            "tenant",
            "owner",
            "owner",
            "tenant",
            "tenant",
        ]
    )
    zone = np.asarray(["z1", "z2", "z1", "z2", "z1", "z2", "z1", "z2"])
    assert_near(
        P[family_status][housing_occupancy_status][zone],
        [100, 200, 300, 400, 500, 600, 700, 800],
    )


def test_empty_fancy_indexing_at_every_level():
    # Selecting no rows used to raise IndexError at the third level: the
    # numeric leaf held zero values and the lookup read its first one.
    none = np.asarray([], dtype=str)
    for result in [
        P.single.owner[none],
        P.single[none][none],
        P[none][none][none],
    ]:
        assert result.shape == (0,)
        assert result.dtype == np.float64


def test_empty_fancy_indexing_on_a_single_path():
    # The audit witness: one leaf a.b.c and three empty key arrays.
    node = ParameterNode(data={"a": {"b": {"c": {"2020-01-01": 0}}}})("2020-01-01")
    none = np.asarray([], dtype=str)
    assert node[none][none][none].shape == (0,)


def test_one_key_after_an_empty_selection():
    # A one-element key broadcasts over the zero rows an empty selection
    # leaves. A key naming a child gives no rows, at a node or a leaf; one
    # naming no child raises, as it does for rows that exist. (At a node, a
    # valid key used to return one row of NaN.)
    node = ParameterNode(
        data={"a": {"b": {"c": {"2020-01-01": 7}}, "d": {"c": {"2020-01-01": 8}}}}
    )("2020-01-01")
    none = np.asarray([], dtype=str)

    at_node = node[none][np.asarray(["b"])]
    assert len(at_node.vector) == 0
    assert at_node[np.asarray(["c"])].shape == (0,)
    assert node[none][none][np.asarray(["c"])].shape == (0,)
    for lookup in (
        lambda: node[none][np.asarray(["missing"])],
        lambda: node[none][none][np.asarray(["missing"])],
    ):
        with pytest.raises(ParameterNotFoundError) as e:
            lookup()
        assert "missing' was not found" in get_message(e.value)


def test_wrong_key():
    zone = np.asarray(["z1", "z2", "z2", "toto"])
    with pytest.raises(ParameterNotFoundError) as e:
        P.single.owner[zone]
    assert "'rate.single.owner.toto' was not found" in get_message(e.value)


P_2 = parameters.local_tax("2015-01-01")


def test_with_properties_starting_by_number():
    city_code = np.asarray(["75012", "75007", "75015"])
    assert_near(P_2[city_code], [100, 300, 200])


P_3 = parameters.bareme("2015-01-01")


def test_with_enum():
    class TypesZone(Enum):
        z1 = "Zone 1"
        z2 = "Zone 2"

    zone = np.asarray(
        [z.name for z in [TypesZone.z1, TypesZone.z2, TypesZone.z2, TypesZone.z1]]
    )
    assert_near(P.single.owner[zone], [100, 200, 200, 100])
