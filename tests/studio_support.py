"""Loading plot files with FEBio Studio's own reader, for the tests.

FEBio Studio has a Python module, ``fbs`` (its ``PyLib`` folder). Its
``post.ReadPlotFile`` uses the same ``xpltFileReader`` as the FEBio Studio
window, so what it returns is what FEBio Studio makes of a plot file. The
module is not on PyPI or conda. It is built from FEBio Studio's source with
``tools/build_fbs.sh``, kept outside this repository, and found through one
environment variable:

    FEBIO_WARP_FBS_MODULE   the folder that holds ``fbs.*.so`` (or the file)

Without it, an ``fbs`` that is installed in the environment is used: the
FEBio team has said it will look into publishing the module as a package, and
when it does these tests run wherever it is installed, with nothing to build
or set. With neither, the tests that need it are skipped with
``FBS_SKIP_REASON``.

What follows is our reading of FEBio Studio's source at the commit named
below, not a statement of how the FEBio team intends the module to be used.

- ``ReadPlotFile`` does not look at what the reader's ``Load`` returns
  (``PyLib/PyFBSPost.cpp``), so a file that fails part way still gives a
  model. ``studio_view`` therefore never trusts a load on its own:
  ``assert_same_in_studio`` compares counts with a reference, and
  ``assert_loads_in_studio`` compares them with this repository's reader.
- The module does not expose a field's class, type and format, nor the
  header's software name and units. Those are compared through this
  repository's reader (``febio_warp.io.read_xplt``).
- The load runs in a child process. A reader fault on a damaged file then
  fails one test with a message and does not end the test run.
- At this commit the reader touches its file after closing it. In
  ``xpltFileReader::Load`` (``XPLTLib/xpltFileReader.cpp``, lines 75 and 117)
  the local ``FileStream fs(m_fp, false)`` is still alive when ``Close()``
  calls ``fclose`` on the same ``FILE``, and its destructor then calls
  ``fflush`` on it (seen with valgrind: reads and writes inside the
  freed block, all from that one call, on every file). Whether that ends the
  process depends on what the allocator did with the block. With NumPy
  imported first it ended it on all four FEBio files of
  ``references/small_meshes``, so it is a property of the reader and not of
  a file written here. Until FEBio Studio changes, the child process runs
  with glibc's per-thread cache made large (``_STOPGAP_ENV``), which keeps
  the freed block out of the bins whose bookkeeping the stray writes damage;
  all thirteen FEBio plot files in ``references`` then load, three times
  out of three. This is a stopgap measured on glibc 2.34, not a fix.

This file is not a test module: unittest discovery looks for test*.py.
"""

import importlib.util
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np

FBS_ENV = "FEBIO_WARP_FBS_MODULE"

# The sources the module was built from when these tests were written and
# last run (November 29, 2026). FEBio Studio's master branch builds
# against FEBio's master branch, not against the develop commit the FEBio
# references of this repository are made with (tools/build_febio.sh).
FEBIO_STUDIO_COMMIT = "68380947421350c9a7dcb592f282a882fcbad02b"  # master, 3.2.0, August 11, 2026
FEBIO_COMMIT_FOR_FBS = "32ae206ff4881dfb54f62296cd1558e58ed9fcc6"  # master, 4.13.0, August 3, 2026


def fbs_folder():
    """The folder that holds the ``fbs`` module, or None when it is not set up."""
    path = os.environ.get(FBS_ENV, "")
    if not path:
        # An installed package, once the FEBio team publishes one: nothing to
        # set, and the tests run wherever it is installed.
        spec = importlib.util.find_spec("fbs")
        if spec is None or not spec.origin:
            return None
        path = spec.origin
    if os.path.isfile(path):
        path = os.path.dirname(path)
    if not os.path.isdir(path):
        return None
    if not any(name.startswith("fbs.") for name in os.listdir(path)):
        return None
    return os.path.abspath(path)


HAVE_FBS = fbs_folder() is not None
FBS_SKIP_REASON = (
    f"FEBio Studio's fbs module is not set up: build it with tools/build_fbs.sh and set {FBS_ENV} "
    f"to its folder, or install it once it is published as a package (written against FEBio Studio {FEBIO_STUDIO_COMMIT[:7]} with FEBio {FEBIO_COMMIT_FOR_FBS[:7]})"
)


# ---------------------------------------------------------------------------
# the child process: load one file with fbs and write what it sees


def _dump(fbs_dir, plot_path, out_path):
    sys.path.insert(0, fbs_dir)
    import fbs

    scalar = fbs.post.DataTensorType.DATA_SCALAR
    model = fbs.post.ReadPlotFile(plot_path)
    view = {"states": model.States(), "times": [model.State(i).time for i in range(model.States())]}
    mesh = model.GetFEMesh(0) if model.States() > 0 else None
    if mesh is None:
        with open(out_path, "wb") as f:
            pickle.dump(view, f)
        return

    nodes = [mesh.Node(i) for i in range(mesh.Nodes())]
    view["node_ids"] = [n.GetID() for n in nodes]
    view["node_positions"] = [(n.pos.x, n.pos.y, n.pos.z) for n in nodes]
    elements = [mesh.Element(i) for i in range(mesh.Elements())]
    view["element_ids"] = [e.GetID() for e in elements]
    view["element_parts"] = [e.gid for e in elements]
    view["element_nodes"] = [tuple(e.Node(k) for k in range(e.Nodes())) for e in elements]
    faces = [mesh.Face(i) for i in range(mesh.Faces())]
    view["face_nodes"] = [tuple(f.Node(k) for k in range(f.Nodes())) for f in faces]
    view["edges"] = mesh.Edges()
    view["materials"] = [model.Material(i).name for i in range(model.Materials())]
    parts = [mesh.MeshPartition(i) for i in range(mesh.MeshPartitions())]
    view["parts"] = [(p.name, p.GetMatID(), tuple(p.ElementList())) for p in parts]
    view["surfaces"] = [(s.name, tuple(s.CopyItems())) for s in (mesh.Surface(i) for i in range(mesh.Surfaces()))]
    view["node_sets"] = [(s.name, tuple(s.CopyItems())) for s in (mesh.NodeSet(i) for i in range(mesh.NodeSets()))]
    view["element_sets"] = [(s.name, tuple(s.CopyItems())) for s in (mesh.ElemSet(i) for i in range(mesh.ElemSets()))]

    fields = []
    values = {}
    for i in range(model.DataFields()):
        field = model.DataField(i)
        count = field.Components(scalar)
        names = [field.ComponentName(c, scalar) for c in range(count)]
        fields.append((field.name, names))
        # (states, components, items) for each of the three places FEBio Studio
        # keeps an evaluated value: nodes, elements, faces.
        per_place = {"node": [], "element": [], "face": []}
        for s in range(model.States()):
            rows = {"node": [], "element": [], "face": []}
            for c in range(count):
                try:
                    state = model.Evaluate(field, c, s)
                except Exception as exc:
                    raise RuntimeError(
                        f"FEBio Studio could not evaluate {names[c]!r} of field {field.name!r} at state {s}: {exc}"
                    ) from None
                rows["node"].append([d.val for d in state.nodeData])
                rows["element"].append([d.val for d in state.elemData])
                rows["face"].append([d.val for d in state.faceData])
            for place, collected in per_place.items():
                collected.append(rows[place])
        values[field.name] = {place: np.array(v, dtype=np.float64) for place, v in per_place.items()}
    view["fields"] = fields
    view["values"] = values
    with open(out_path, "wb") as f:
        pickle.dump(view, f)


# See the module docstring: keeps the reader's write to a closed file from
# ending the child process. glibc only; ignored by other C libraries.
_STOPGAP_ENV = {"GLIBC_TUNABLES": "glibc.malloc.tcache_count=65535"}

# One OpenMP thread for the reader. The libraries built into fbs start
# OpenMP threads that spin while they wait, so on a machine whose cores are
# busy (the CPU and GPU rounds side by side, testing.md section 8) each load
# crawled: one load of hex8_neo_hookean.xplt with 20 busy cores took 10.0 s
# and 91.6 s of CPU time, and 0.9 s with one thread (0.27 s on an idle
# machine). Reading a plot file has nothing to share between threads.
_THREADS_ENV = {"OMP_NUM_THREADS": "1"}


def studio_view(path) -> dict:
    """What FEBio Studio's reader sees in the plot file at ``path``.

    Returns a dictionary: ``states``, ``times``, the mesh (``node_ids``,
    ``node_positions``, ``element_ids``, ``element_parts``, ``element_nodes``,
    ``face_nodes``, ``edges``), ``materials``, ``parts``, ``surfaces``,
    ``node_sets``, ``element_sets``, ``fields`` (name and scalar component
    names, in FEBio Studio's order) and ``values`` (field name to arrays of
    shape (states, components, items) at nodes, elements and faces, as
    ``Evaluate`` fills them). A file the reader could not open has ``states``
    0 and no mesh keys.

    Raises:
        AssertionError: If the reader ended the child process.
        RuntimeError: If the fbs module is not set up.
    """
    folder = fbs_folder()
    if folder is None:
        raise RuntimeError(FBS_SKIP_REASON)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "view.pickle")
        done = subprocess.run(
            [sys.executable, os.path.abspath(__file__), folder, os.fspath(path), out],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, **_STOPGAP_ENV, **_THREADS_ENV},
        )
        if done.returncode != 0 or not os.path.exists(out):
            tail = (done.stderr or done.stdout).strip().splitlines()[-3:]
            raise AssertionError(
                f"FEBio Studio's reader did not finish on {path} (exit code {done.returncode}): " + " | ".join(tail)
            )
        with open(out, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# comparing


def _require_loaded(view, path):
    if view["states"] == 0:
        raise AssertionError(f"FEBio Studio's reader found no states in {path} (a failed load does not raise)")
    if not view.get("node_ids"):
        raise AssertionError(f"FEBio Studio's reader found no nodes in {path}")
    if not view.get("fields"):
        raise AssertionError(f"FEBio Studio's reader found no data fields in {path}")


def _own_summary(path):
    """States, nodes, elements and dictionary of a file by this repository's reader."""
    from febio_warp.io import read_xplt

    plot = read_xplt(path)
    dictionary = {
        (category, item.name): (item.type, item.fmt, item.array_size)
        for category, items in plot.dictionary.items()
        for item in items
    }
    return {
        "states": len(plot.states),
        "nodes": len(plot.node_ids),
        "elements": sum(len(d.elem_ids) for d in plot.domains),
        "dictionary": dictionary,
        "names": [item.name for items in plot.dictionary.values() for item in items],
    }


def assert_loads_in_studio(path) -> dict:
    """Check that FEBio Studio's reader reads all of the file at ``path``.

    "All" is measured against this repository's reader: the same number of
    states, nodes and elements, and every variable of the dictionary present
    as a data field. This is the check for a file with no FEBio counterpart.

    Returns:
        The view of ``studio_view``, for further checks.
    """
    view = studio_view(path)
    _require_loaded(view, path)
    own = _own_summary(path)
    for what, seen in (
        ("states", view["states"]),
        ("nodes", len(view["node_ids"])),
        ("elements", len(view["element_ids"])),
    ):
        if seen != own[what]:
            raise AssertionError(
                f"{path}: FEBio Studio's reader sees {seen} {what}, the file holds {own[what]} (load stopped early?)"
            )
    seen_names = [name for name, _ in view["fields"]]
    for name in own["names"]:
        if name not in seen_names:
            raise AssertionError(f"{path}: variable {name!r} of the dictionary is not a data field in FEBio Studio")
    return view


def _first_difference(a, b):
    """Index of the first place two sequences differ, or None."""
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return k
    return None if len(a) == len(b) else min(len(a), len(b))


def _same_list(what, a, b, reference, candidate):
    if a == b:
        return
    if len(a) != len(b):
        raise AssertionError(f"{what}: {len(a)} in {reference}, {len(b)} in {candidate}")
    k = _first_difference(a, b)
    raise AssertionError(f"{what} differ first at index {k}: {a[k]!r} in {reference}, {b[k]!r} in {candidate}")


def assert_same_in_studio(reference, candidate, rtol, atol, time_rtol=1e-6, allow_missing_fields=False) -> list:
    """Check that FEBio Studio's reader sees the same in two plot files.

    ``reference`` is usually FEBio's file and ``candidate`` the one written
    here from the same input. Structure must match exactly: nodes, elements
    with their part and connectivity, faces, materials and parts with their
    names, surfaces and sets, the number of states and the data fields. Times
    and values are compared at a tolerance, since a plot file holds single
    precision and the two codes converge to a solver tolerance:
    ``|candidate - reference| <= atol + rtol * |reference|``.

    The first difference found ends the check, with a message that names it.

    Args:
        reference: Path of the plot file taken as correct.
        candidate: Path of the plot file under test.
        rtol: Relative tolerance on values.
        atol: Absolute tolerance on values.
        time_rtol: Relative tolerance on state times (single precision).
        allow_missing_fields: Accept data fields that ``reference`` has and
            ``candidate`` lacks, and return them. A field that ``candidate``
            has and ``reference`` lacks is always a difference.

    Returns:
        Names of the fields of ``reference`` that ``candidate`` lacks (empty
        unless ``allow_missing_fields``).
    """
    a, b = studio_view(reference), studio_view(candidate)
    _require_loaded(a, reference)
    _require_loaded(b, candidate)

    for key, what in (
        ("node_ids", "node IDs"),
        ("element_ids", "element IDs"),
        ("element_parts", "part of each element"),
        ("element_nodes", "element connectivity"),
        ("face_nodes", "faces"),
        ("materials", "material names"),
        ("parts", "parts (name, material, elements)"),
        ("surfaces", "surfaces"),
        ("node_sets", "node sets"),
        ("element_sets", "element sets"),
    ):
        _same_list(what, a[key], b[key], reference, candidate)
    if a["edges"] != b["edges"]:
        raise AssertionError(f"edges: {a['edges']} in {reference}, {b['edges']} in {candidate}")
    # Reference coordinates are stored as single precision in both files.
    pa, pb = np.array(a["node_positions"]), np.array(b["node_positions"])
    if not np.array_equal(pa, pb):
        k = int(np.argwhere((pa != pb).any(axis=1))[0, 0])
        raise AssertionError(f"node positions differ first at node index {k}: {pa[k]} in {reference}, {pb[k]}")

    if a["states"] != b["states"]:
        raise AssertionError(
            f"states: {a['states']} in {reference} (last time {a['times'][-1]:g}), "
            f"{b['states']} in {candidate} (last time {b['times'][-1]:g})"
        )
    ta, tb = np.array(a["times"]), np.array(b["times"])
    wrong = np.abs(tb - ta) > time_rtol * np.maximum(np.abs(ta), 1e-30)
    if wrong.any():
        k = int(np.argmax(wrong))
        raise AssertionError(f"state {k} is at time {ta[k]!r} in {reference} and {tb[k]!r} in {candidate}")

    fields_a, fields_b = dict(a["fields"]), dict(b["fields"])
    extra = [name for name in fields_b if name not in fields_a]
    if extra:
        raise AssertionError(f"data fields {extra} are in {candidate} and not in {reference}")
    missing = [name for name in fields_a if name not in fields_b]
    if missing and not allow_missing_fields:
        raise AssertionError(f"data fields {missing} are in {reference} and missing from {candidate}")
    shared = [name for name, _ in a["fields"] if name in fields_b]
    if [name for name, _ in b["fields"]] != shared:
        raise AssertionError(
            f"data fields are in another order: {shared} in {reference}, {[n for n, _ in b['fields']]} in {candidate}"
        )

    # Class, type and format of each variable, which fbs does not expose,
    # through this repository's reader.
    own_a, own_b = _own_summary(reference)["dictionary"], _own_summary(candidate)["dictionary"]
    for key, entry in own_b.items():
        if key in own_a and own_a[key] != entry:
            raise AssertionError(
                f"variable {key[1]!r} ({key[0]}) has (type, format, array size) {own_a[key]} in {reference} "
                f"and {entry} in {candidate}"
            )
        if key not in own_a and key[1] in [k[1] for k in own_a]:
            raise AssertionError(f"variable {key[1]!r} is in another class in {candidate}: {key[0]}")

    for name in shared:
        if fields_a[name] != fields_b[name]:
            raise AssertionError(f"components of {name!r}: {fields_a[name]} in {reference}, {fields_b[name]}")
        for place in ("node", "element", "face"):
            va, vb = a["values"][name][place], b["values"][name][place]
            if va.shape != vb.shape:
                raise AssertionError(f"{name!r} at {place}s has shape {va.shape} in {reference}, {vb.shape}")
            wrong = ~(np.abs(vb - va) <= atol + rtol * np.abs(va))  # a NaN on either side is a difference
            if wrong.any():
                s, c, k = (int(i) for i in np.argwhere(wrong)[0])
                raise AssertionError(
                    f"{fields_a[name][c]!r} at {place} index {k}, state {s} (time {ta[s]:g}): "
                    f"{va[s, c, k]!r} in {reference}, {vb[s, c, k]!r} in {candidate} "
                    f"(largest difference of the field at {place}s {np.nanmax(np.abs(vb - va)):.3g}; "
                    f"rtol {rtol:g}, atol {atol:g})"
                )
    return missing


if __name__ == "__main__":
    _dump(*sys.argv[1:4])
