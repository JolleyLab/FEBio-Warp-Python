# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The files of the run before a restart, so that a restart keeps them.

`run` holds what it writes against these before it opens anything
(febio_command.py, `check_files`, the one check of file names of both commands).
"""

import re
from pathlib import Path

from .output.logdata import log_file_targets
from .output.truss_force import axial_force_path

#: What `run` adds to the stem of its plot file in the name of a state file:
#: `--dump`, the last State of a run that stopped, a time of `keep`.
STATE_NAME = re.compile(r"(\.dump|\.failed|_state_t[-+.0-9e]+)$")


def plot_file_before(state_file) -> Path | None:
    """The plot file of the run that wrote a state file, there or not, by the
    names `run` gives them (`<stem>.dump.npz`, `<stem>.failed.npz`,
    `<stem>_state_t<time>.npz`), of the file a link leads to first; None for
    another name."""
    for path in (Path(state_file).resolve(), Path(state_file)):
        stem, found = STATE_NAME.subn("", path.name.removesuffix(".npz"))
        if found:
            return path.with_name(stem + ".xplt")
    return None


def own_name(path, plot) -> Path:
    """The name of a data file of the run with the plot file `plot`, where the
    name the input gives it is taken by the run before."""
    return Path(path).with_name(f"{Path(plot).stem}_{Path(path).name}")


def axial_force_files(model, plot) -> dict:
    """{what: path} of the files of `--axial-force` beside a plot file."""
    parts = [block.name for block in model.mesh.blocks if block.febio_type == "line2"]
    return {f"the axial force of {part!r}": axial_force_path(Path(plot).with_suffix(""), part) for part in parts}


def files_of(model, plot) -> dict:
    """{what: path} of the files a run of `model` with this plot file left,
    those that are there. Its VTKHDF file is not among them: the caller chose
    its name, and nothing kept it."""
    plot = Path(plot)
    data = [path for number, path in log_file_targets(model, plot.with_suffix(".log")).items() if number != "log"]
    states = [path for path in plot.parent.glob("*_state_t*.npz") if plot_file_before(path) == plot.resolve()]
    files = {
        "the plot file": plot,
        "the log": plot.with_suffix(".log"),
        "the record": plot.with_suffix(".run.json"),
        "the dump": plot.with_suffix(".dump.npz"),
        "the last State": plot.with_suffix(".failed.npz"),
        **{f"the data file {path.name}": path for path in [*data, *(own_name(path, plot) for path in data)]},
        **{f"the State {path.name}": path for path in states},
        **axial_force_files(model, plot),
    }
    return {f"{what} of the run before": path for what, path in files.items() if path.is_file()}
