# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""One State with its restart record in a file, so a later process can
continue a run.

TEMPLATE (restart draft, November 2026). Structure for discussion, not final.
Design note: docs/design/restart.md.

FEBio counterpart
    The dump file (FEBioModel::DumpData, written with `-dump`; read with
    `-r`): a binary stream of FEBio's own objects, which holds the whole
    model with its state.

Different, and why
    The file is this package's own: a NumPy .npz archive with a format name
    and version, the arrays of the State, and its restart record. It does
    not hold the model, which stays in the input file: a later process reads
    the input, builds the system and reads the State. FEBio's dump is not
    read or written; its layout follows FEBio's classes and is not, to our
    knowledge, documented apart from the source (decision RS6).
"""

from __future__ import annotations

import json

import numpy as np
import warp as wp

from ..assembly.system import RestartRecord, State, System

vec3d = wp.vec3d

#: Name and version of the state file. A reader refuses any other.
FORMAT = "febio-warp state"
VERSION = 1


def write_state(path, state: State) -> None:
    """Write one State with its restart record to `path`, a NumPy .npz
    archive of this package's own layout (not FEBio's dump file).

    The file holds the solution and what a run needs to continue from it,
    not the model: a later process reads the input, builds the system and
    calls `read_state`.
    """
    arrays = {"u": state.u.numpy()}
    for name in ("v", "a", "a_mass", "rotation_total", "rotation_increment", "v_material", "a_material"):
        if getattr(state, name) is not None:
            arrays[name] = getattr(state, name).numpy()
    meta = {"format": FORMAT, "version": VERSION, "time": state.time, "dt": state.dt, "step": state.step}
    record = state.restart
    if record is not None:
        meta["restart"] = {
            "completed": record.completed,
            "iterations": record.iterations,
            "step_end": record.step_end,
            "controller": record.controller,
            # Term names can hold any character; the arrays are numbered.
            "terms": [[name, sorted(data)] for name, data in record.terms.items()],
            # Positions of the `relative` conditions whose offsets follow.
            "offsets": sorted(record.offsets),
        }
        for k, values in record.offsets.items():
            arrays[f"offset{k}"] = np.asarray(values)
        for k, (_, data) in enumerate(record.terms.items()):
            for key, values in data.items():
                arrays[f"term{k}.{key}"] = np.asarray(values)
    # allow_pickle stays off on both sides: numbers and one JSON string.
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)


def read_state(path, system: System) -> State:
    """Read a State written by `write_state`, onto the device of `system`.

    Raises ValueError if the file is not a state file of this version, or
    does not fit the system (number of entries, step index, terms with
    history).
    """
    with np.load(path, allow_pickle=False) as file:
        if "meta" not in file:
            raise ValueError(f"{path}: not a {FORMAT} file")
        meta = json.loads(str(file["meta"]))
        if meta.get("format") != FORMAT or meta.get("version") != VERSION:
            raise ValueError(f"{path}: not a {FORMAT} file of version {VERSION}")
        arrays = {name: file[name] for name in file.files if name != "meta"}
    if arrays["u"].shape != (system.n, 3):
        raise ValueError(f"{path}: the state has {arrays['u'].shape[0]} entries and the system {system.n}")
    if not 0 <= meta["step"] < len(system.model.steps):
        raise ValueError(f"{path}: the state is of step index {meta['step']}; the model has {len(system.model.steps)}")
    on_device = lambda name: wp.array(arrays[name], dtype=vec3d, device=system.device) if name in arrays else None
    state = State(
        float(meta["time"]),
        on_device("u"),
        v=on_device("v"),
        a=on_device("a"),
        a_mass=on_device("a_mass"),
        dt=float(meta["dt"]),
        step=int(meta["step"]),
        rotation_total=on_device("rotation_total"),
        rotation_increment=on_device("rotation_increment"),
        v_material=on_device("v_material"),
        a_material=on_device("a_material"),
    )
    saved = meta.get("restart")
    if saved is not None:
        known = {term.name for term in system.all_terms}
        terms = {}
        for k, (name, keys) in enumerate(saved["terms"]):
            if name not in known:
                raise ValueError(f"{path}: the state has history of {name!r}, which is not a term of the system")
            terms[name] = {key: arrays[f"term{k}.{key}"] for key in keys}
        state.restart = RestartRecord(
            int(saved["completed"]), int(saved["iterations"]), float(saved["step_end"]), saved["controller"], terms
        )
        state.restart.offsets = {int(k): arrays[f"offset{k}"] for k in saved.get("offsets", [])}
    return state
