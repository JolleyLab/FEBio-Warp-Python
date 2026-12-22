# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The files a run writes against those it reads, settled before the run."""

import os
import re
from pathlib import Path

#: What `run` adds to the stem of its plot file in the name of a state file:
#: `--dump`, the last State of a run that stopped, a time of `keep`.
STATE_NAME = re.compile(r"(\.dump|\.failed|_state_t[-+.0-9e]+)$")


class FileInTheWay(ValueError):
    """A file cannot be written, or would be written over one that is read."""


def run_before(state_file) -> dict:
    """The files of the run that wrote a state file, that are there: its plot
    file, log and record, by the names `run` gives them (`<stem>.dump.npz`,
    `<stem>.failed.npz`, `<stem>_state_t<time>.npz`). Empty for another name."""
    path = Path(state_file)
    stem, found = STATE_NAME.subn("", path.name.removesuffix(".npz"))
    if not found:
        return {}
    kinds = {"the plot file": ".xplt", "the log": ".log", "the record": ".run.json"}
    files = {f"{kind} of the run before": path.with_name(stem + suffix) for kind, suffix in kinds.items()}
    return {what: file for what, file in files.items() if file.is_file()}


def check_files(written: dict, read: dict) -> None:
    """Raise FileInTheWay for a run that would write over a file it reads or
    continues, or two of its files into one, and where a file cannot be
    written. written, read: {what the file is: its path}. Opens nothing.

    FEBio does not check: a plot file with the name of the input empties it."""

    def same(a, b):
        if a.resolve() == b.resolve():
            return True
        return a.exists() and b.exists() and a.samefile(b)  # a hard link

    earlier = {what: Path(path) for what, path in read.items()}
    for what, path in ((what, Path(path)) for what, path in written.items()):
        for other, there in earlier.items():
            if same(path, there):
                raise FileInTheWay(f"{what} would be written over {other}: {path}. Give it another name")
        earlier[what] = path
        if path.is_dir():
            raise FileInTheWay(f"{what} is a folder: {path}")
        folder = path.absolute().parent
        while not folder.exists():
            folder = folder.parent
        if not folder.is_dir() or not os.access(folder, os.W_OK):
            raise FileInTheWay(f"{what} cannot be written: {path}")
