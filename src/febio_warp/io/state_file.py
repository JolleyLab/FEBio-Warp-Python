# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""One State with its restart record in a file, so a later process can
continue a run.

Design note: docs/design/restart.md, section 12.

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

Version 2 (December 2026; restart.md, RS6 and D8)
    The file knows the structure it was written for: `structure`, a sha256
    over what a State must fit, with the parts it was taken from, so that
    `read_state` refuses a State of another mesh by naming the first thing
    that differs. In it: the number and order of the nodes, the variables
    at each node (the field table), the element connectivity of every part,
    the names and kinds of the terms with history with the keys and shapes
    of their arrays, and what each such term's history is indexed by: the
    facets, in order, of its surfaces, and its node sets (`_layout`). Not in
    it: controls, load curves, material constants, the reference coordinates
    of the nodes and the number of steps, so that a State can be continued
    with changed controls, solved again after a parameter change
    (`equilibrate`, of a material constant or of the shape), or read onto the
    same model with steps added after its own. The reference coordinates
    are left out because a change of shape is such a parameter change, and
    the history is indexed by numbers (of a node, a facet, an integration
    point), which the connectivity and the layouts fix. Also three facts of
    provenance: the package version and commit, the input's sha256, and
    whether the run that wrote it had ended in an error. Version 1 files are
    read, without those checks.
"""

from __future__ import annotations

import functools
import hashlib
import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
import warp as wp

from ..assembly.system import RestartRecord, State, System
from .atomic import replacing

vec3d = wp.vec3d

#: Name and version of the state file. A reader refuses any other name, and
#: a version it does not know.
FORMAT = "febio-warp state"
VERSION = 2
READ_VERSIONS = (1, 2)

#: The arrays of a State, beside `u`.
STATE_ARRAYS = ("v", "a", "a_mass", "rotation_total", "rotation_increment", "v_material", "a_material")


def _digest(array) -> str:
    """The sha256 of an integer array, as int64 in C order."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(array, dtype=np.int64)).tobytes()).hexdigest()


def _facets_digest(facets) -> str:
    """The sha256 of a list of facets of any number of nodes, in order."""
    lengths = [len(f) for f in facets]
    flat = np.concatenate([np.asarray(f, dtype=np.int64) for f in facets]) if facets else np.zeros(0)
    return _digest(np.concatenate([[len(facets)], lengths, flat]))


#: Integer arrays of a term, fixed when it is built, that its history is
#: indexed by where it has no surface of the model (a node set), or beside
#: one (the nodes of an edge).
_NODE_SETS = ("nodes", "edge_nodes", "primary_nodes", "secondary_nodes")


def _layout(term, model) -> dict:
    """What the history of `term` is indexed by, as {label: sha256}: the
    facets of each surface of the model it names, in their order, and its
    node sets. An anchor holds the number of a facet and a multiplier the
    number of a node or an integration point, so the same surface with its
    facets in another order is another layout (the review of BG3)."""
    out = {}
    names = getattr(term, "surface_names", None)
    if names is None and getattr(term, "surface_name", None) is not None:
        names = [term.surface_name]
    for name in names or ():
        surface = model.mesh.surfaces.get(name)
        if surface is not None:
            out[f"surface {name}"] = _facets_digest(surface.facets)
    for attr in _NODE_SETS:
        values = getattr(term, attr, None)
        if isinstance(values, wp.array):
            values = values.numpy()
        if isinstance(values, np.ndarray) and np.issubdtype(values.dtype, np.integer):
            out[attr] = _digest(values)
    return out


def _shapes(shapes: dict | None) -> dict:
    return {key: list(shape) for key, shape in (shapes or {}).items()}


def history_terms(system: System) -> list:
    """The terms of `system` that keep history, as [name, kind, {key: shape}]
    in the order of the system: the keys and shapes a State read onto the
    term must hold (`Term.history_shapes`). A term is named by its key in a
    restart record (`System.restart_keys`)."""
    keys = system.restart_keys()
    return [
        [keys[id(term)], type(term).__name__, _shapes(term.history_shapes())]
        for term in system.history_holders()
        if term.has_history()
    ]


def structure(system: System, record: RestartRecord | None = None) -> dict:
    """What a State of `system` must fit (the module docstring), as a
    dictionary of plain values, with its sha256 under "sha256".

    The terms are those of the State's record when one is given (the terms
    whose history the file holds, with the shapes of its arrays), else the
    terms of the system that keep history."""
    model, fields = system.model, system.fields
    if record is not None:
        keys = system.restart_keys()
        kinds = {keys[id(term)]: type(term).__name__ for term in system.history_holders()}
        terms = [
            [name, kinds.get(name, "?"), {key: list(np.shape(v)) for key, v in data.items()}]
            for name, data in record.terms.items()
        ]
    else:
        terms = history_terms(system)
    keys = system.restart_keys()
    by_name = {keys[id(term)]: term for term in system.history_holders()}
    layouts = {name: _layout(by_name[name], model) for name, _, _ in terms if name in by_name}
    parts = {
        "nodes": {"count": int(len(model.mesh.node_ids)), "ids": _digest(model.mesh.node_ids)},
        "variables": {
            "names": list(fields.variables),
            "entries": int(fields.count),
            "at nodes": _digest(fields.entry),
        },
        "parts": [
            [block.name, block.febio_type, int(block.count), _digest(block.connectivity)] for block in model.mesh.blocks
        ],
        "terms": terms,
        "layouts": layouts,
    }
    text = json.dumps(parts, sort_keys=True)
    return {**parts, "sha256": hashlib.sha256(text.encode()).hexdigest()}


#: The package's source folder: `src/febio_warp` of a checkout of this
#: repository, or a folder of an installation.
_PACKAGE = Path(__file__).resolve().parents[1]


@functools.cache
def _commit(package: Path = _PACKAGE) -> str | None:
    """The commit of the package's own source: that of the git checkout whose
    `src/febio_warp` is the package, or None. An installed package has none,
    even where it sits inside a checkout of another repository (a virtual
    environment in a project), whose commit is not the package's."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel", "HEAD"],
            cwd=package,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = out.stdout.split()
    if out.returncode != 0 or len(lines) != 2:
        return None
    top, commit = lines
    return commit if (Path(top).resolve() / "src" / package.name) == package else None


def provenance(source=None, failed: bool = False) -> dict:
    """The three facts of provenance a state file holds: the package version
    and commit, the input's sha256 (of the file `source`, or None), and
    whether the run that wrote it had ended in an error."""
    from .. import __version__

    digest = None
    if source is not None:
        with open(source, "rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"package": __version__, "commit": _commit(), "input_sha256": digest, "failed": bool(failed)}


def state_path(path) -> Path:
    """The name a State is written to: `path` as given, with ".npz" added
    only when it has no suffix."""
    path = Path(path)
    return path if path.suffix else path.with_name(path.name + ".npz")


def write_state(path, state: State, system: System | None = None, *, source=None, failed: bool = False) -> Path:
    """Write one State with its restart record to `path`, a NumPy .npz
    archive of this package's own layout (not FEBio's dump file), and
    return the path written.

    The name is used as given, with ".npz" added only when it has no suffix.
    The file is written to a temporary name in the same folder and renamed,
    so a write that is killed leaves the file that was there before, whole.

    The file holds the solution and what a run needs to continue from it,
    not the model: a later process reads the input, builds the system and
    calls `read_state`.

    Args:
        path: The file to write.
        state: A converged State.
        system: The system the State is of: its `structure` goes into the
            file, for `read_state` to check. Without it the file has none,
            and is read as a version 1 file is.
        source: The input file the system was built from, whose sha256 goes
            into the file; None if there is none.
        failed: Whether the run that wrote it had ended in an error.
    """
    path = state_path(path)
    arrays = {"u": state.u.numpy()}
    for name in STATE_ARRAYS:
        if getattr(state, name) is not None:
            arrays[name] = getattr(state, name).numpy()
    meta = {"format": FORMAT, "version": VERSION, "time": state.time, "dt": state.dt, "step": state.step}
    meta["provenance"] = provenance(source, failed)
    record = state.restart
    if system is not None:
        meta["structure"] = structure(system, record)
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
            "equilibrated": record.equilibrated,
            # The rigid outputs, their arrays numbered as those of the terms.
            "rigid_outputs": list(record.rigid_outputs),
        }
        for k, values in enumerate(record.rigid_outputs.values()):
            arrays[f"rigid_output{k}"] = np.asarray(values)
        for k, values in record.offsets.items():
            arrays[f"offset{k}"] = np.asarray(values)
        for k, (_, data) in enumerate(record.terms.items()):
            for key, values in data.items():
                arrays[f"term{k}.{key}"] = np.asarray(values)
    # A temporary file in the same folder, renamed over the target: the
    # rename is atomic on one file system (os.replace), so a reader sees the
    # old file or the new one, never a part of one.
    with replacing(path) as file:
        # allow_pickle stays off on both sides: numbers and one JSON string.
        np.savez(file, meta=np.array(json.dumps(meta)), **arrays)
    return path


def _first_difference(path, saved: dict, here: dict) -> str | None:
    """The first part of `structure` in which a file and a system differ,
    said for a reader, or None. The terms are checked apart (`_check_terms`)."""
    if saved["nodes"] != here["nodes"]:
        a, b = saved["nodes"]["count"], here["nodes"]["count"]
        if a != b:
            return f"{path}: the state is of a mesh of {a} nodes; the model has {b}"
        return f"{path}: the state is of a mesh whose node ids or their order differ from the model's"
    if saved["variables"] != here["variables"]:
        a, b = saved["variables"], here["variables"]
        if a["names"] != b["names"]:
            return f"{path}: the state has the variables {a['names']} at the nodes; the model has {b['names']}"
        return (
            f"{path}: the variables at the nodes differ: {a['entries']} entries in the state and {b['entries']} "
            "in the model (a step of the model brings a variable to a node the state does not have, "
            "a beam's rotation or a shell's back face)"
        )
    names = lambda parts: [p[0] for p in parts]
    if names(saved["parts"]) != names(here["parts"]):
        return f"{path}: the state is of the parts {names(saved['parts'])}; the model has {names(here['parts'])}"
    for a, b in zip(saved["parts"], here["parts"], strict=True):
        if a != b:
            if a[2] != b[2]:
                return f"{path}: part {a[0]!r} has {a[2]} elements in the state and {b[2]} in the model"
            if a[1] != b[1]:
                return f"{path}: part {a[0]!r} is of {a[1]} in the state and of {b[1]} in the model"
            return f"{path}: part {a[0]!r} has another connectivity in the state than in the model"
    # What the history of each term is indexed by (files written before the
    # layouts were fingerprinted have none).
    for name, saved_layout in saved.get("layouts", {}).items():
        layout = here.get("layouts", {}).get(name)
        if layout is None:
            continue
        for label, digest in saved_layout.items():
            if layout.get(label, digest) != digest:
                what = f"the {label}" if not label.startswith("surface ") else f"the surface {label[8:]!r}"
                return (
                    f"{path}: {what} of {name!r} has other facets, or its facets or nodes in another order, "
                    "in the state than in the model: its history would point at others"
                )
    return None


def _check_terms(path, system: System, step: int, terms: dict, kinds: dict | None) -> None:
    """The terms with history of the file against those of the system.

    Each term of the file is a term of the system, of the same kind, whose
    arrays have the shapes the system's term gives now (where it gives any).
    A term of the system with history that the file lacks is an error if it
    acts both at or before the State's step and at or after it, which is
    when a run from the State needs its history (`restart_record`); a term
    that first acts in a step after the State's starts afresh there.
    """
    keys = system.restart_keys()
    by_name = {keys[id(term)]: term for term in system.history_holders()}
    for name, data in terms.items():
        term = by_name.get(name)
        if term is None:
            raise ValueError(f"{path}: the state has history of {name!r}, which is not a term of the system")
        if kinds is not None and kinds.get(name) not in (None, "?", type(term).__name__):
            raise ValueError(f"{path}: {name!r} is a {kinds[name]} in the state and a {type(term).__name__} here")
        now = term.history_shapes()
        if now is None:
            continue
        # The keys both ways: a key the file lacks would leave the term's
        # array as built (a multiplier at zero), without a word.
        lacking, unknown = sorted(set(now) - set(data)), sorted(set(data) - set(now))
        if lacking or unknown:
            raise ValueError(
                f"{path}: the history of {name!r} has the arrays {sorted(data)} in the state and {sorted(now)} in "
                f"the model (lacking {lacking}, not of the model {unknown})"
            )
        for key, values in data.items():
            if tuple(np.shape(values)) != tuple(now[key]):
                raise ValueError(
                    f"{path}: the history {key!r} of {name!r} has the shape {list(np.shape(values))} in the state "
                    f"and {list(now[key])} in the model"
                )
    for term in system.history_holders():
        if keys[id(term)] in terms or not term.has_history():
            continue
        steps = term.steps
        needed = steps is None or (min(steps) <= step <= max(steps))
        if needed:
            why = getattr(term, "restart_lacking", None)  # what a term adds for its reader
            raise ValueError(
                f"{path}: {keys[id(term)]!r} keeps history and acts at the state's step ({step}) or before and after "
                "it, but the state has none of it" + (f" ({why})" if why else "")
            )


def read_state(path, system: System) -> State:
    """Read a State written by `write_state`, onto the device of `system`.

    Raises ValueError if the file is not a state file of a version this code
    reads, or does not fit the system: its `structure` (the first thing that
    differs is named), its step index, the terms with history and the shapes
    of their arrays. A file of version 1 has no structure: it is read with a
    warning that says so, and with every check but that of the structure.
    """
    with np.load(path, allow_pickle=False) as file:
        if "meta" not in file:
            raise ValueError(f"{path}: not a {FORMAT} file")
        meta = json.loads(str(file["meta"]))
        if meta.get("format") != FORMAT or meta.get("version") not in READ_VERSIONS:
            raise ValueError(f"{path}: not a {FORMAT} file of version {' or '.join(map(str, READ_VERSIONS))}")
        arrays = {name: file[name] for name in file.files if name != "meta"}
    saved_structure = meta.get("structure")
    if saved_structure is None:
        warnings.warn(
            f"{path}: a state file of version {meta['version']} without a structure fingerprint: "
            "the mesh it was written for is not checked",
            stacklevel=2,
        )
    else:
        difference = _first_difference(path, saved_structure, structure(system))
        if difference is not None:
            raise ValueError(difference)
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
        terms = {}
        for k, (name, keys) in enumerate(saved["terms"]):
            terms[name] = {key: arrays[f"term{k}.{key}"] for key in keys}
        kinds = None if saved_structure is None else {name: kind for name, kind, _ in saved_structure["terms"]}
        _check_terms(path, system, state.step, terms, kinds)
        state.restart = RestartRecord(
            int(saved["completed"]), int(saved["iterations"]), float(saved["step_end"]), saved["controller"], terms
        )
        state.restart.offsets = {int(k): arrays[f"offset{k}"] for k in saved.get("offsets", [])}
        state.restart.equilibrated = bool(saved.get("equilibrated", False))
        # A file written before they were kept has none (`rigid_data.restore` warns).
        names = saved.get("rigid_outputs", [])
        state.restart.rigid_outputs = {name: arrays[f"rigid_output{k}"] for k, name in enumerate(names)}
    return state


def read_provenance(path) -> dict | None:
    """The provenance a state file holds (`provenance`), or None for a file
    of version 1."""
    with np.load(path, allow_pickle=False) as file:
        return json.loads(str(file["meta"])).get("provenance")
