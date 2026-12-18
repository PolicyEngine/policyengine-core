"""Open pandas table stores without running code that a file carries.

PyTables unpickles attributes and object arrays as it reads them, and a pickle
can run code (GHSA-3r7g-mq96-7hhc). pandas keeps column lists and index names
in pickles, so turning them off can lose metadata. Core's tables need only
plain values, NumPy arrays and NumPy scalars in those pickles.
"""

import contextlib
import importlib
import io
import pickle
import warnings
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from threading import Lock
from types import ModuleType, SimpleNamespace
from typing import Any, NoReturn

import pandas as pd

_ARRAY_NAMES = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    # Written by NumPy 1.
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
}
_probe_runs: list[str] = []
_guard_lock = Lock()
_guarded = False
_refusals: ContextVar[list[str] | None] = ContextVar("hdf_refusals", default=None)


def _refuse(message: str) -> NoReturn:
    # Record only policy decisions. PyTables also tries loads() on ordinary
    # byte strings ending in a period, and retries some legacy encodings.
    refusals = _refusals.get()
    if refusals is not None:
        refusals.append(message)
    raise pickle.UnpicklingError(message)


@contextlib.contextmanager
def _check_refusals() -> Iterator[None]:
    """Surface a refusal even if PyTables or pandas caught the exception."""
    refusals: list[str] = []
    token = _refusals.set(refusals)
    try:
        yield
    finally:
        _refusals.reset(token)
        if refusals:
            _refuse(refusals[0])


def _guard_nodes(get_node: Callable[[str], Any]) -> Callable[[str], Any]:
    # AttributeSet reads and caches all attributes when PyTables loads a
    # node. A retry can reuse that node without ever calling loads() again.
    refused: dict[str, str] = {}

    @wraps(get_node)
    def checked(nodepath: str) -> Any:
        if nodepath in refused:
            _refuse(refused[nodepath])
        try:
            # Raising during leaf construction would make PyTables substitute
            # an UnImplemented node. Check just outside that operation.
            with _check_refusals():
                return get_node(nodepath)
        except pickle.UnpicklingError as exc:
            refused[nodepath] = str(exc)
            raise

    return checked


def _to_bytes(text: str, encoding: str) -> bytes:
    """Stand in for ``_codecs.encode``, which old pickles use to store bytes."""
    if encoding != "latin1":
        message = f"An HDF5 file stores bytes as {encoding}, not latin1."
        _refuse(message)
    return text.encode("latin1")


class _DataUnpickler(pickle.Unpickler):
    def find_class(self, module_name: str, global_name: str, /) -> object:
        if (module_name, global_name) == ("_codecs", "encode"):
            return _to_bytes
        if (module_name, global_name) not in _ARRAY_NAMES:
            message = (
                f"An HDF5 file asks to load {module_name}.{global_name}. Only "
                "plain values and NumPy arrays are loaded from HDF5 files."
            )
            # A raw PyTables caller can still get bytes for an attribute.
            if _refusals.get() is None:
                with contextlib.suppress(RuntimeWarning):
                    warnings.warn(message, RuntimeWarning, stacklevel=2)
            _refuse(message)
        return super().find_class(module_name, global_name)


def _load_data(
    data: bytes, /, *, encoding: str = "ASCII", allow_pickle: bool = True
) -> object:
    """Stand in for the ``pickle.loads`` that PyTables calls."""
    if not allow_pickle:
        message = "This HDF5 file was opened with allow_pickle=False."
        _refuse(message)
    return _DataUnpickler(io.BytesIO(data), encoding=encoding).load()


def _record_probe(source: str) -> None:
    _probe_runs.append(source)


class _Probe:
    """An object whose pickle records that it ran."""

    def __init__(self, source: str) -> None:
        self.source = source

    def __reduce__(self) -> tuple:
        return _record_probe, (self.source,)


def _check_guard(tables: ModuleType) -> None:
    """Read a file in memory that holds both kinds of pickle; neither may run."""
    options = {"driver": "H5FD_CORE", "driver_core_backing_store": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tables.open_file("probe.h5", "w", **options) as file:
            file.set_node_attr("/", "probe", _Probe("attribute"))
            array = file.create_vlarray("/", "probe", tables.ObjectAtom())
            array.append(_Probe("array"))
            image = file.get_file_image()
        _probe_runs.clear()
        with tables.open_file(
            "probe.h5", "r", driver_core_image=image, **options
        ) as file:
            file.get_node_attr("/", "probe")
            with contextlib.suppress(pickle.UnpicklingError):
                file.get_node("/probe").read()
    if _probe_runs:
        message = (
            f"PyTables {tables.__version__} would run code from an HDF5 file "
            f"({' and '.join(_probe_runs)}), so Core won't open one."
        )
        raise RuntimeError(message)


def _guard_pickles() -> None:
    """Make PyTables load only plain values and arrays, for the whole process.

    Hold the lock through the probe. A failed attempt leaves no hooks behind.
    """
    global _guarded
    with _guard_lock:
        if _guarded:
            return
        tables = importlib.import_module("tables")
        with contextlib.ExitStack() as rollback:
            for name in ("tables.attributeset", "tables.atom"):
                module = importlib.import_module(name)
                original = module.pickle
                rollback.callback(setattr, module, "pickle", original)
                guarded = SimpleNamespace(**vars(original))
                guarded.loads = _load_data
                module.pickle = guarded
            _check_guard(tables)
            rollback.pop_all()
        _guarded = True


class _GuardedHDFStore(pd.HDFStore):
    def open(self, mode: str = "a", **kwargs: Any) -> None:
        # Opening can already read root attributes. Once open, attach the
        # check to this file so it follows lazy reads and cached nodes too.
        try:
            with _check_refusals():
                super().open(mode=mode, **kwargs)
                handle = vars(self)["_handle"]
                if not handle.params.get("ALLOW_PICKLE", True):
                    _refuse(
                        "PyTables cannot decode HDF5 metadata with allow_pickle=False."
                    )
                handle._get_node = _guard_nodes(handle._get_node)
        except pickle.UnpicklingError:
            self.close()
            raise

    def info(self) -> str:
        # pandas formats storer exceptions as text.
        with _check_refusals():
            return super().info()


def open_hdf_store(path: str | Path, mode: str = "a") -> pd.HDFStore:
    """Open a guarded pandas table store.

    The first successful guard check restricts PyTables unpickling process-wide
    to plain values and NumPy arrays and scalars. Core's own tables need no
    other classes. pandas can write richer objects, but reading a pickled
    Timestamp name, index frequency or unsupported object cell through this
    store raises ``pickle.UnpicklingError`` naming the refused global. Other
    PyTables handles may still return raw bytes for refused attributes.
    """
    _guard_pickles()
    return _GuardedHDFStore(str(path), mode=mode)
