"""Callbacks during a guarded operation must respect each file's own policy."""

import pickle
from pathlib import Path

import pandas as pd
import pytest
import tables

from policyengine_core.data import Dataset
from policyengine_core.data.hdf_store import open_hdf_store

STAMP = pd.Timestamp("2024-01-01")
PEOPLE = pd.DataFrame({"id": [1, 2]})


@pytest.fixture
def readable(tmp_path: Path) -> Path:
    path = tmp_path / "readable.h5"
    PEOPLE.to_hdf(path, key="person", format="fixed")
    return path


@pytest.fixture
def stamped_index(tmp_path: Path) -> Path:
    path = tmp_path / "index.h5"
    with pd.HDFStore(path, "w") as plain:
        plain.put("person", PEOPLE, format="table", index=False, track_times=False)
        # Setting autoindex creates an empty index container. PyTables
        # consults it even when no column has an index.
        plain.root.person.table.autoindex = False
        plain.root.person._i_table._v_attrs.when = STAMP
    return path


def test_nested_plain_attribute_read_preserves_replacement(
    readable: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        open_hdf_store(readable, "r") as store,
        pd.HDFStore(tmp_path / "plain.h5", "w") as plain,
    ):
        plain.put(
            "person", pd.Series([1], name=STAMP), format="fixed", track_times=False
        )
        plain.put("person/history", PEOPLE, format="fixed", track_times=False)
        attrs = plain.root.person._v_attrs
        monkeypatch.setattr(store, "_read_group", lambda _group: attrs["name"])
        assert store.get("person") == STAMP
        # Rereading the name here would repair an incorrectly evicted cache.
        replacement = pd.Series([2], name="new")
        plain.put("person", replacement, format="fixed", track_times=False)
        pd.testing.assert_series_equal(plain.get("person"), replacement)


def test_nested_plain_table_lookup_preserves_bounded_removal(
    readable: Path, stamped_index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        open_hdf_store(readable, "r") as store,
        pd.HDFStore(stamped_index, "a", pytables_sys_attrs=False) as plain,
    ):
        monkeypatch.setattr(
            store, "_read_group", lambda _group: plain.get_node("person/table")
        )
        assert isinstance(store.get("person"), tables.Table)
        assert plain.keys(include="native") == ["/person/table"]
        assert plain.remove("person", start=0, stop=1) == 1
        pd.testing.assert_frame_equal(plain.get("person"), PEOPLE.iloc[1:])


def test_close_preserves_another_stores_refusal(
    readable: Path, stamped_index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Other(Dataset):
        name = label = "other"
        data_format = Dataset.TABLES
        file_path = readable

    refused = open_hdf_store(stamped_index, "r")
    refused.close()
    refused.open("r", pytables_sys_attrs=False)
    with refused:
        with pytest.raises(pickle.UnpicklingError, match="timestamp"):
            refused.get_node("person/table")

        close = pd.HDFStore.close
        modes = set()

        def close_with_callback(other: pd.HDFStore) -> None:
            try:
                # If the earlier refusal is ignored, PyTables reports an
                # empty inventory because it cached an UnImplemented node.
                with pytest.raises(
                    pickle.UnpicklingError, match="until it is reopened"
                ):
                    refused.keys(include="native")
                modes.add(other._mode)
            finally:
                close(other)

        with monkeypatch.context() as patch, open_hdf_store(readable, "r"):
            patch.setattr(pd.HDFStore, "close", close_with_callback)
        assert modes == {"r"}
        # Only the private writer needs to finish index lookups on close.
        # Check that exception also stays local to the closing file.
        with monkeypatch.context() as patch:
            patch.setattr(pd.HDFStore, "close", close_with_callback)
            Other().save_dataset({"person": PEOPLE})
        assert modes == {"r", "w"}
