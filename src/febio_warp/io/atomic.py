# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Writing a file whole or not at all.

A run with `--dump` rewrites its plot file, log data and State while it
runs, and may be killed at any moment (docs/design/restart.md, section 12).
Each file is written to a temporary name in the same folder and renamed
over the target: the rename is atomic on one file system (`os.replace`), so
a reader, or the run that continues, finds the file as it was before or as
it is after, never a part of one. The content and the permissions are those
a plain write would give. Text is UTF-8 on every platform, with the
platform's line endings (CRLF on Windows), as FEBio opens its log and data
files (`fopen` with "wt"). Standard library only.
"""

from __future__ import annotations

import contextlib
import os
import stat
import tempfile
from pathlib import Path


def _mode(path: Path) -> int:
    """The permissions a plain write would leave: those of the file there,
    or those of a new file under the process's umask."""
    try:
        return stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        umask = os.umask(0)
        os.umask(umask)
        return 0o666 & ~umask


@contextlib.contextmanager
def replacing(path, mode: str = "wb"):
    """Open a temporary file beside `path` for writing ("wb", or "w" for
    UTF-8 text), and on a normal exit rename it over `path`; on any
    error, or an interrupt, remove it and leave `path` as it was. A `path` that
    is there and is not a regular file (/dev/null, a pipe) is written itself:
    a rename would put a file in its place."""
    path = Path(path)
    encoding = None if "b" in mode else "utf-8"
    if path.exists() and not path.is_file():
        with path.open(mode, encoding=encoding) as file:
            yield file
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, mode, encoding=encoding) as file:
            yield file
            file.flush()
            os.fsync(file.fileno())
        os.chmod(temporary, _mode(path))
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def replace_file(path, data: bytes | str) -> None:
    """Write `data` (bytes, or text, written as UTF-8) to `path`
    whole or not at all."""
    with replacing(path, "wb" if isinstance(data, bytes) else "w") as file:
        file.write(data)
