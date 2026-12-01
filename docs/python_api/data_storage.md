# Data storage

The `policyengine_core.data_storage` module contains the classes that are used to handle the storage of data in simulations.

Both storage classes provide `delete_exact(period, branch_name, derived_only)`
to remove a single stored period, leaving contained periods in place.
The scheduler uses `derived_only=True` to remove cut-derived results and keep
inputs. `Holder.delete_array` also clears the matching fast-cache entry and
storage sequence metadata. Removing a stored input clears the simulation's
fast cache and invalidates deferred results. Deleting an absent period leaves
the input state unchanged.

Each simulation keeps its own explicit invalidations. A parent can clear a
descendant's cut-derived values while the descendant's explicit invalidation
stays pending, even when both refer to the same key.

The period-recursion scheduler's temporary results are discarded after input
writes or computed-value invalidation. Retried calculations retain foreign
input dependencies, and repeated input changes use the existing calculation
retry limit; stable anchored chains have no scheduling count limit. ADD and
DIVIDE aggregates derived from a recursion cut are returned without being
cached, while inputs supplied during the calculation still take precedence.

## InMemoryStorage

```{eval-rst}
.. autoclass:: policyengine_core.data_storage.in_memory_storage.InMemoryStorage
    :members:
    :undoc-members:
    :show-inheritance:
```

## OnDiskStorage

Each independently created temporary holder storage gets its own subdirectory,
so replacing a holder leaves files read by existing clones intact. Cloned
storages retain their source's directory and use new files for later writes.
Explicit `Holder.create_disk_storage(directory=...)` calls and preserved
storages keep the `directory/variable` layout used by simulation dumps.

`OnDiskStorage.restore()` reads direct key files in its directory. It does not
read files in the `replaced` subdirectory or select the latest write across
independently constructed storages. Clone or copy a restored storage before
writing when its existing values must remain isolated.

```{eval-rst}
.. autoclass:: policyengine_core.data_storage.on_disk_storage.OnDiskStorage
    :members:
    :undoc-members:
    :show-inheritance:
```

## Storage keys

Both storage backends reject branch names containing `:` and month or year
periods anchored after the first day of a month. They also reject periods whose
string form cannot be parsed back, such as the year `0999`, before storing a
value. Existing aliases, including twelve-month periods serialized as one year,
remain supported. Disk restoration warns and skips filenames without a branch
separator and a canonical period string.

```{eval-rst}
.. automodule:: policyengine_core.data_storage.storage_keys
    :members:
```

## TemporaryStorageDirectory

A caller-supplied `simulation._data_storage_dir` is created on first use if it
does not exist. It keeps the caller-owned lifetime described below.
Exits that skip finalizers (such as `os._exit` in multiprocessing workers) can leave uniquely named holder subdirectories in a caller-owned directory to accumulate across runs; the caller must remove them.

```{eval-rst}
.. automodule:: policyengine_core.data_storage.storage_directory
    :no-members:

.. autoclass:: policyengine_core.data_storage.storage_directory.TemporaryStorageDirectory
    :members:
    :undoc-members:
    :show-inheritance:
```
