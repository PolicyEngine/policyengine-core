"""Open pandas table stores without running code that a file carries.

PyTables unpickles attributes and object arrays as it reads them, and a pickle
can run code (GHSA-3r7g-mq96-7hhc). pandas keeps column lists and index names
in pickles, so turning them off can lose metadata. Core's tables need only
plain values, NumPy arrays and NumPy scalars in those pickles.
"""

import contextlib
import importlib
import io
import operator
import pickle
import uuid
import warnings
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from threading import Lock
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, NoReturn, TypedDict, Unpack
from weakref import WeakKeyDictionary, WeakSet

import pandas as pd

if TYPE_CHECKING:
    from tables import File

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
_guarded_files: WeakSet[Any] = WeakSet()
# The first refusal in each file. PyTables may have cached a placeholder or
# raw bytes, so no later guarded read of that file is trusted.
_refused_files: WeakKeyDictionary[Any, str] = WeakKeyDictionary()
_mode: ContextVar[Literal["guarded", "plain"] | None] = ContextVar(
    "hdf_mode", default=None
)
_refusal: ContextVar[str | None] = ContextVar("hdf_refusal", default=None)
_closing: ContextVar[bool] = ContextVar("hdf_closing", default=False)


class _Hooks:
    """Whether Core's PyTables hooks are in place in this process."""

    installed = False


def _refuse(message: str) -> NoReturn:
    # Record only policy decisions. PyTables also tries loads() on ordinary
    # byte strings ending in a period, and retries some legacy encodings.
    if _mode.get() == "guarded" and _refusal.get() is None:
        _refusal.set(message)
    raise pickle.UnpicklingError(message)


@contextlib.contextmanager
def _guarded_call() -> Iterator[None]:
    """Surface a refusal even if PyTables or pandas caught the exception."""
    mode = _mode.set("guarded")
    token = _refusal.set(None)
    try:
        yield
    finally:
        message = _refusal.get()
        _refusal.reset(token)
        _mode.reset(mode)
        if message is not None:
            # Also report to any enclosing guarded call.
            _refuse(message)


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


class _LoadOptions(TypedDict, total=False):
    """The options PyTables passes to ``loads``."""

    encoding: str
    allow_pickle: bool


def _pickle_namespace(original: ModuleType) -> SimpleNamespace:
    def loads(data: bytes, /, **kwargs: Unpack[_LoadOptions]) -> object:
        # Unknown call sites have no permission to use the ordinary loader.
        if _mode.get() == "plain":
            # Look this up at call time for pandas' patch_pickle() and
            # preserve ptpickle's allow_pickle argument on newer PyTables.
            return original.loads(data, **kwargs)
        return _load_data(data, **kwargs)

    namespace = SimpleNamespace(**vars(original))
    namespace.loads = loads
    return namespace


def _require_pickle(options: Mapping[str, object]) -> None:
    # Match PyTables' case-insensitive file options and global default.
    # Disabled unpickling can return bytes without ever calling loads().
    params = importlib.import_module("tables.parameters")
    allowed = getattr(params, "ALLOW_PICKLE", True)
    for name, value in options.items():
        if name.upper() == "ALLOW_PICKLE":
            allowed = value
    if not allowed:
        _refuse("PyTables cannot decode HDF5 metadata with allow_pickle=False.")


def _earlier_refusal(file: object) -> str | None:
    try:
        return _refused_files.get(file)
    except TypeError:
        # A file object that can't be tracked has no earlier refusal.
        return None


@contextlib.contextmanager
def _guarded_read(file: object) -> Iterator[None]:
    """Refuse every read of a file after Core refuses its metadata once."""
    try:
        with _guarded_call():
            earlier = _earlier_refusal(file)
            if earlier is not None and not _closing.get():
                _refuse(
                    "Core refused this HDF5 file's metadata earlier and won't "
                    f"read the file again until it is reopened. {earlier}"
                )
            yield
    except pickle.UnpicklingError as exc:
        with contextlib.suppress(TypeError):
            _refused_files.setdefault(file, str(exc))
        raise


def _is_guarded(file: object, file_type: type) -> bool:
    return (
        _mode.get() == "guarded"
        or not isinstance(file, file_type)
        or file in _guarded_files
    )


@contextlib.contextmanager
def _reading(file: object, file_type: type) -> Iterator[None]:
    # Only the two read hooks below can grant plain access.
    if _is_guarded(file, file_type):
        with _guarded_read(file):
            yield
    else:
        token = _mode.set("plain")
        try:
            yield
        finally:
            _mode.reset(token)


def _open_file_hook(init: Callable[..., None]) -> Callable[..., None]:
    @wraps(init)
    def open_file(file: "File", *args: object, **kwargs: object) -> None:
        if _mode.get() != "guarded":
            return init(file, *args, **kwargs)
        # Includes files opened by ExternalLink. Root attributes are read
        # inside __init__, before pandas can assign or close the handle.
        _require_pickle(kwargs)
        _guarded_files.add(file)
        try:
            init(file, *args, **kwargs)
        except pickle.UnpicklingError:
            if getattr(file, "isopen", False):
                file.close()
            raise

    return open_file


def _get_node_hook(
    get_node: Callable[[object, str], object], file_type: type
) -> Callable[[object, str], object]:
    @wraps(get_node)
    def node(file: object, nodepath: str) -> object:
        if not _is_guarded(file, file_type):
            return get_node(file, nodepath)
        # PyTables catches leaf construction errors, warns and caches an
        # UnImplemented node. Preserve the refusal, and refuse every later
        # lookup, which would otherwise find the placeholder.
        with _guarded_read(file):
            return get_node(file, nodepath)

    return node


def _follow_hook(
    dereference: Callable[..., object], file_type: type
) -> Callable[..., object]:
    @wraps(dereference)
    def follow(link: object, **kwargs: object) -> object:
        file = getattr(link, "_v_file", None)
        if not _is_guarded(file, file_type):
            return dereference(link, **kwargs)
        with _guarded_read(file):
            return dereference(link, **kwargs)

    return follow


def _attribute_hook(
    get_attr: Callable[[object, str], object], file_type: type
) -> Callable[[object, str], object]:
    @wraps(get_attr)
    def attribute(attrs: object, name: str) -> object:
        # Avoid recursing into __getattr__ on an incomplete AttributeSet.
        file = vars(attrs).get("_v__nodefile")
        try:
            with _reading(file, file_type):
                return get_attr(attrs, name)
        except pickle.UnpicklingError:
            # PyTables can swallow a refusal and cache the raw value.
            if _is_guarded(file, file_type):
                vars(attrs).pop(name, None)
            raise

    return attribute


def _read_hook(read: Callable[..., object], file_type: type) -> Callable[..., object]:
    @wraps(read)
    def array(leaf: object, *args: object, **kwargs: object) -> object:
        with _reading(getattr(leaf, "_v_file", None), file_type):
            return read(leaf, *args, **kwargs)

    return array


def _install_hooks(tables: ModuleType, rollback: contextlib.ExitStack) -> None:
    def replace(owner: object, name: str, value: object) -> None:
        rollback.callback(setattr, owner, name, getattr(owner, name))
        setattr(owner, name, value)

    file_type = tables.File
    attributes = tables.attributeset.AttributeSet
    external_link = tables.link.ExternalLink
    replace(file_type, "__init__", _open_file_hook(file_type.__init__))
    replace(
        file_type, "_get_node", _get_node_hook(vars(file_type)["_get_node"], file_type)
    )
    replace(external_link, "__call__", _follow_hook(external_link.__call__, file_type))
    replace(
        attributes, "__getattr__", _attribute_hook(attributes.__getattr__, file_type)
    )
    replace(tables.VLArray, "read", _read_hook(tables.VLArray.read, file_type))
    for module in (tables.attributeset, tables.atom):
        replace(module, "pickle", _pickle_namespace(module.pickle))


def _record_probe(source: str) -> None:
    _probe_runs.append(source)


class _Probe:
    """An object whose pickle records that it ran."""

    def __init__(self, source: str) -> None:
        self.source = source

    def __reduce__(self) -> tuple:
        return _record_probe, (self.source,)


_PROBE_OPTIONS = {
    "driver": "H5FD_CORE",
    "driver_core_backing_store": 0,
    "pytables_sys_attrs": True,
    "allow_pickle": True,
}
_PROBE_STAMP = pd.Timestamp("2024-01-01")


def _probe_image(tables: ModuleType, route: str) -> bytes:
    with tables.open_file("probe.h5", "w", **_PROBE_OPTIONS) as file:
        if route == "root":
            file.set_node_attr("/", "probe", _Probe(route))
        elif route == "attribute":
            file.create_group("/", "node")
            file.set_node_attr("/node", "probe", _Probe(route))
        else:
            array = file.create_vlarray("/", "objects", tables.ObjectAtom())
            if route == "plain":
                file.set_node_attr("/", "probe", _PROBE_STAMP)
                array.append(_PROBE_STAMP)
            else:
                array.append(_Probe(route))
        return file.get_file_image()


def _guarded_route_refuses(tables: ModuleType, route: str) -> bool:
    # Use the real pandas open path without re-entering the installation
    # lock. The root probe must fail during open.
    data = _probe_image(tables, route)
    try:
        with _GuardedHDFStore(
            "probe.h5", "r", driver_core_image=data, **_PROBE_OPTIONS
        ) as store:
            if route == "attribute":
                store.get_node("node")
            elif route == "array":
                store.root.objects.read()
    except pickle.UnpicklingError as exc:
        return "_record_probe" in str(exc) and route not in _probe_runs
    return False


def _plain_route_reads(tables: ModuleType) -> bool:
    data = _probe_image(tables, "plain")
    try:
        with tables.open_file(
            "probe.h5", "r", driver_core_image=data, **_PROBE_OPTIONS
        ) as file:
            name = file.get_node_attr("/", "probe")
            objects = file.root.objects.read()
    except pickle.UnpicklingError:
        return False
    return name == _PROBE_STAMP and objects == [_PROBE_STAMP]


def _check_guard(tables: ModuleType) -> None:
    """Require a refusal at each guarded read and intact plain reads."""
    _probe_runs.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        failed = [
            route
            for route in ("root", "attribute", "array")
            if not _guarded_route_refuses(tables, route)
        ]
        if not _plain_route_reads(tables):
            failed.append("plain")
    if failed or _probe_runs:
        message = (
            f"PyTables {tables.__version__} failed the HDF5 pickle check "
            f"({' and '.join(failed)}), so Core won't open one."
        )
        raise RuntimeError(message)


def _guard_pickles() -> None:
    """Install file-aware PyTables hooks once.

    Hold the lock through the probe. A failed attempt leaves no hooks behind.
    """
    with _guard_lock:
        if _Hooks.installed:
            return
        tables = importlib.import_module("tables")
        with contextlib.ExitStack() as rollback:
            _install_hooks(tables, rollback)
            _check_guard(tables)
            rollback.pop_all()
        _Hooks.installed = True


# PyTables names its node API with _v_ and _f_ prefixes, and loads some of
# these lazily, so they are read as attributes rather than from vars().
_node_attributes = operator.attrgetter("_v_attrs")
_node_children = operator.attrgetter("_v_children", "_v_hidden")
_attribute_names = operator.attrgetter("_v_attrnames")


def _read_all_metadata(file: "File") -> None:
    """Read every attribute of every node, hidden index nodes included."""
    group_type = importlib.import_module("tables").Group
    groups = [file.root]
    while groups:
        group = groups.pop()
        children, hidden = _node_children(group)
        for node in (group, *children.values(), *hidden.values()):
            attributes = _node_attributes(node)
            for name in list(_attribute_names(attributes)):
                getattr(attributes, name)
            if node is not group and isinstance(node, group_type):
                groups.append(node)


_SCRATCH_OPTIONS = {"driver": "H5FD_CORE", "driver_core_backing_store": 0}


class _GuardedHDFStore(pd.HDFStore):
    _scratch = False

    def open(self, mode: str = "a", **kwargs: object) -> None:
        # A write-mode open would truncate the destination.
        _require_pickle(kwargs)
        with _guarded_call():
            super().open(mode=mode, **kwargs)
            if mode in {"a", "r+"}:
                # pandas reads metadata partway through writes, after it has
                # deleted data. Refuse a file it could stop in, before any write.
                try:
                    _read_all_metadata(vars(self)["_handle"])
                except pickle.UnpicklingError:
                    self.close()
                    raise

    def close(self) -> None:
        # Closing flushes tables, which looks up their index nodes. Let that
        # finish after a refusal: the loader still refuses every pickle.
        token = _closing.set(True)
        try:
            super().close()
        finally:
            _closing.reset(token)

    def _write_checked(
        self,
        write: Callable[..., None],
        key: str,
        value: object,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        # pandas checks these arguments when `write` runs; Core passes them on
        # unchanged, so the forwarding calls take any arguments.
        self._check_readable(write, key, value, args, kwargs)
        write(self, key, value, *args, **kwargs)

    def _check_readable(
        self,
        write: Callable[..., None],
        key: str,
        value: object,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        """Write a sample to memory first, so a refusal can't cut a write short."""
        if self._scratch:
            return
        sample = (
            value.iloc[:1] if isinstance(value, pd.DataFrame | pd.Series) else value
        )
        name = f"check-{uuid.uuid4().hex}.h5"
        with _ScratchStore(name, "w", **_SCRATCH_OPTIONS) as scratch:
            write(scratch, key, sample, *args, **kwargs)
            image = vars(scratch)["_handle"].get_file_image()
        try:
            with _ScratchStore(
                name, "r", driver_core_image=image, **_SCRATCH_OPTIONS
            ) as check:
                _read_all_metadata(vars(check)["_handle"])
        except pickle.UnpicklingError as exc:
            message = f"Core's HDF5 stores write only metadata they can read. {exc}"
            raise pickle.UnpicklingError(message) from exc

    def put(
        self,
        key: str,
        value: pd.DataFrame | pd.Series,
        *args: object,
        **kwargs: object,
    ) -> None:
        self._write_checked(pd.HDFStore.put, key, value, args, kwargs)

    def append(
        self,
        key: str,
        value: pd.DataFrame | pd.Series,
        *args: object,
        **kwargs: object,
    ) -> None:
        self._write_checked(pd.HDFStore.append, key, value, args, kwargs)

    def get(self, key: str) -> pd.DataFrame | pd.Series:
        with _guarded_call():
            return super().get(key)

    def info(self) -> str:
        # pandas formats storer exceptions as text.
        with _guarded_call():
            return super().info()

    def remove(
        self,
        key: str,
        where: object = None,
        start: object = None,
        stop: object = None,
    ) -> None:
        # When pandas can't read the key's metadata and no where clause is
        # left after it normalizes one, it removes the whole key, including
        # rows outside start and stop. Writes through the PyTables handle can
        # still add metadata that Core refuses.
        if where is not None or start is not None or stop is not None:
            message = (
                "Core's HDF5 stores remove whole keys only. Removing some rows "
                "could remove the whole key if its metadata is refused."
            )
            raise NotImplementedError(message)
        super().remove(key)

    def copy(self, *args: object, **kwargs: object) -> NoReturn:
        # pandas removes a destination key before it reads the source key.
        message = (
            "Core's HDF5 stores can't copy. A refused source key would leave "
            "the destination without its old data or the new."
        )
        raise NotImplementedError(message)


class _ScratchStore(_GuardedHDFStore):
    """An in-memory store for checking what a write would leave behind."""

    _scratch = True


def open_hdf_store(path: str | Path, mode: str = "a") -> pd.HDFStore:
    """Open a guarded pandas table store.

    Core files and their external links load only plain values and NumPy
    arrays and scalars. Reading anything richer, such as a pickled Timestamp
    name, index frequency or object cell, raises ``pickle.UnpicklingError``
    naming the refused global. After a refusal the store reads nothing more
    from that file, since PyTables may have cached a placeholder or raw bytes;
    open it again to read other keys.

    pandas reads metadata partway through some writes, after it has deleted
    data, so a writable store checks metadata before it writes. Opening an
    existing file in mode "a" or "r+" first reads all of its metadata and
    raises if any is refused. Each ``put`` and ``append`` first writes the
    value's first row to memory and raises, without touching the file, if
    the metadata it leaves can't be read. Metadata set through the PyTables
    handle isn't checked. It reads back from PyTables' cache until the node
    reloads, and if a later write reloads it after pandas has deleted data,
    the refusal can cost the key being replaced. The store removes whole
    keys only, with any keys nested under them, and can't copy.

    Any file read during a guarded call, and any file that a guarded call
    opens, such as an external link's target, uses Core's loader; a file
    opened that way stays guarded until it closes. Other pandas and PyTables
    files use their normal loader, with two exceptions. A PyTables attribute
    getter saved before Core first opens a file uses Core's loader afterwards,
    so a pickled attribute it reads comes back as raw bytes. The same happens
    to a read already under way in another thread while Core installs its
    hooks. Either way, PyTables keeps returning those bytes for that node
    until the file closes (PolicyEngine/policyengine-core#832).
    """
    _guard_pickles()
    return _GuardedHDFStore(str(path), mode=mode)
