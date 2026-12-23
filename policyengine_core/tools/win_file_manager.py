"""Atomic file writes for Windows: a temporary file replaces the target file."""

import os
import tempfile
from pathlib import Path
from threading import Lock


class WindowsAtomicFileManager:
    """Write and read one file atomically, through a temporary file and a lock.

    Based on https://stackoverflow.com/a/2368286.

    - Each instance manages a specific logical file by name.
    - Files are written atomically using temporary files.
    - Thread-safe operations are ensured using a ``Lock``. The lock belongs to
      the instance, so it orders only the calls made on that instance.
    - Temporary files are created in the target file's folder.
    - The temporary file replaces the target file.
    - If the replacement fails, the temporary file is removed.
    """

    def __init__(self, file: Path) -> None:
        """Manage the file at the path ``file``, with a new lock of its own."""
        self.logical_name = file.name
        self.target_path = file
        self.lock = Lock()

    def write(self, content: bytes) -> None:
        """Replace the target file's contents with ``content``, atomically.

        While holding the lock, write ``content`` to a temporary file in the
        target's folder, flush it to disk, and move it over the target with
        ``Path.replace``. If the move fails, the temporary file is removed and
        the error raised again.
        """
        with self.lock:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.target_path.parent.absolute().as_posix(),
                delete=False,
            ) as temp_file:
                temp_file.write(content)
                temp_file.flush()
                os.fsync(temp_file.fileno())
                temp_file_path = Path(temp_file.name)

            try:
                temp_file_path.replace(self.target_path)
            except Exception:
                temp_file_path.unlink(missing_ok=True)
                raise

    def read(self) -> str:
        """Return the target file's contents as bytes, while holding the lock.

        Raises ``FileNotFoundError`` if the file does not exist.
        """
        with self.lock:
            if not self.target_path.exists():
                msg = f"{self.target_path} does not exist."
                raise FileNotFoundError(msg)
            with self.target_path.open("rb") as file:
                return file.read()
