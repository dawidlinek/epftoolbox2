"""Writing a file whole or not at all: for the files a later call reads back (a cache's metadata, a run's manifest, a zone index),
which a process killed in the middle of a plain write would leave cut short. Imports nothing of the package."""

import os
import uuid
from pathlib import Path
from typing import Callable


def atomic_write(path: Path, write: Callable[[Path], None]) -> None:
    """Call ``write(tmp_path)`` and rename the result onto ``path``; readers see the old or the new file, never a
    partial one. The temporary file is removed if ``write`` fails."""
    path = Path(path)
    # The name is cut (40 characters are at most 160 bytes), so a file whose name fits the file system has a temporary that does.
    tmp = path.with_name(f".{path.name[:40]}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


__all__ = ["atomic_write"]
