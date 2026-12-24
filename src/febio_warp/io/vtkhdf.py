"""Write results as VTKHDF: one HDF5 file with all time steps, in double precision.

Format: https://docs.vtk.org/en/latest/design_documents/VTKFileFormats.html#vtkhdf-file-format
(UnstructuredGrid with a Steps group, format version 2.0).

Why this exists beside .xplt: FEBio's plot file stores single precision, and
3D Slicer, SlicerHeart and ParaView read VTKHDF directly. The mesh is written
once and shared by every step. FEBio node and element IDs are written as
"node_id" and "element_id" so items can be matched with FEBio's.

Which variables: those of the plot file. The writer takes the plot variables
the input requests from the output registry (output/registry.py), under
FEBio's names, so what reaches 3D Slicer is what the plot file holds, in
double precision. A VTK grid has points and cells and no surfaces, and a
cell array has a value for every cell, so three things are arranged here:

    nodal variables     point data, one tuple per node
    element variables   cell data, one tuple per cell. A part that does not
                        have the variable (a rigid part has no stress; a
                        spring has no strain) holds zeros there. A variable
                        FEBio stores per element and node (`shell
                        thickness`) is written as the mean over the nodes
                        of the element
    surface variables   cell data on the element each facet belongs to (the
                        shell element that is the facet, or the solid
                        element the facet is a face of), zeros elsewhere;
                        where several facets of one variable belong to one
                        element, their mean
    springs             when the model has discrete sets, each spring is a
                        line cell after the cells of the parts, numbered as
                        FEBio numbers the elements of its discrete domains,
                        so that `discrete element force` has cells to be on
    one number per      not written: a variable of FEBio's format
    surface or body     FMT_REGION (`contact area`, `contact force`,
                        `surface reaction force`, the rigid body
                        variables) has no cell to sit on. It is in the
                        plot file
    no data             a requested variable the results do not hold (see
                        `produced` in output/registry.py) is not written

One array is this package's own and not a plot variable of FEBio: the axial
force of trusses (the chord tension), "axial force", zero on every other cell
(output/truss_force.py). FEBio has no name for it, so it is in this file and
not in the plot file, and only when asked for (`axial_force=True`,
`--axial-force` on the command line): without that the file holds what the
input requests and nothing else.

Written with h5py, so the solver side does not need VTK. Checked by reading
the file back with VTK's vtkHDFReader.
"""

from __future__ import annotations

import numpy as np

from ..model import Model
from ..output.registry import FMT_MULT, FMT_REGION, produced
from ..output.truss_force import AXIAL_FORCE, truss_parts
from ..results import Results
from .vtk_adapter import flat_cells


def _cell_layout(model: Model):
    """Cells in file order: {part or discrete set name: (first cell, count)},
    and for each surface the cell of each of its facets, (facets,) with -1
    where a facet belongs to no cell."""
    owners, start = {}, 0
    cells = []  # node sets of the cells, for the facets
    for block in model.mesh.blocks:
        owners[block.name] = (start, block.count)
        cells += [frozenset(int(n) for n in row) for row in block.connectivity]
        start += block.count
    for name, pairs, *_ in model.discrete_sets():
        owners[name] = (start, len(pairs))
        cells += [frozenset(int(n) for n in row) for row in pairs]
        start += len(pairs)
    around = {}  # node -> cells that have it
    for c, nodes in enumerate(cells):
        for n in nodes:
            around.setdefault(n, []).append(c)
    facets = {}
    for name, surface in model.mesh.surfaces.items():
        cell = np.full(len(surface.facets), -1, dtype=np.int64)
        for k, facet in enumerate(surface.facets):
            nodes = [int(n) for n in facet]
            candidates = [c for c in around.get(nodes[0], []) if all(n in cells[c] for n in nodes)]
            if candidates:
                cell[k] = candidates[0]
        facets[name] = cell
    return owners, facets, start


def _cell_values(variable, values, owners, facets, ncells) -> np.ndarray:
    """One state of a domain or surface variable as (cells, components)."""
    out = np.zeros((ncells, variable.size))
    if values is None:
        return out
    if variable.category == "domain":
        for name, kept in values.items():
            if name not in owners:
                continue
            first, count = owners[name]
            v = np.asarray(kept, dtype=np.float64)
            if variable.fmt == FMT_MULT:
                v = v.reshape(count, -1, variable.size).mean(axis=1)
            out[first : first + count] = v.reshape(count, variable.size)
        return out
    hits = np.zeros(ncells)
    for name, kept in values.items():
        cell = facets.get(name)
        if cell is None:
            continue
        v = np.asarray(kept, dtype=np.float64).reshape(len(cell), variable.size)
        on = cell >= 0
        np.add.at(out, cell[on], v[on])
        np.add.at(hits, cell[on], 1.0)
    return out / np.maximum(hits, 1.0)[:, None]


def write_vtkhdf(model: Model, results: Results, path, axial_force: bool = False) -> None:
    """Write the results as one transient VTKHDF file: the mesh once, in the
    reference configuration, and the plot variables state after state, which
    the offsets under Steps address."""
    import h5py

    types, offsets, conn, elem_ids, part = flat_cells(model, springs=True)
    owners, facets, _ = _cell_layout(model)
    # A variable the results hold no data for is not written, and neither is
    # one with a single number per surface or body (FMT_REGION): it has no
    # cell to sit on. That number is in the plot file.
    variables = [(v, per_state) for v, per_state in produced(model, results) if v.fmt != FMT_REGION]
    points = np.ascontiguousarray(model.mesh.nodes, dtype=np.float64)
    nsteps, npts, ncells = len(results.states), len(points), len(types)

    with h5py.File(str(path), "w") as f:
        root = f.create_group("VTKHDF")
        root.attrs["Version"] = np.array([2, 0], dtype=np.int64)
        # The reader requires a fixed-length ASCII string here.
        root.attrs.create(
            "Type",
            b"UnstructuredGrid",
            dtype=h5py.string_dtype("ascii", len("UnstructuredGrid")),
        )

        # Geometry and topology, written once (one part).
        root["NumberOfPoints"] = np.array([npts], dtype=np.int64)
        root["NumberOfCells"] = np.array([ncells], dtype=np.int64)
        root["NumberOfConnectivityIds"] = np.array([len(conn)], dtype=np.int64)
        root["Points"] = points
        root["Connectivity"] = conn
        root["Offsets"] = offsets
        root["Types"] = types

        point_data = root.create_group("PointData")
        cell_data = root.create_group("CellData")
        # Static arrays are stored once; every step points at offset 0.
        point_data["node_id"] = model.mesh.node_ids.astype(np.int32)
        cell_data["element_id"] = elem_ids
        cell_data["part"] = part
        # The requested plot variables, per step one after the other.
        on_points = []
        for variable, per_state in variables:
            if variable.category == "nodal":
                empty = np.zeros((npts, variable.size))
                point_data[variable.name] = np.concatenate([empty if v is None else v for v in per_state]).astype(
                    np.float64
                )
                on_points.append(variable.name)
            else:
                cell_data[variable.name] = np.concatenate(
                    [_cell_values(variable, v, owners, facets, ncells) for v in per_state]
                )
        # Not a FEBio variable, so only on request: the axial force of the
        # trusses.
        trusses = truss_parts(model, results) if axial_force else []
        if trusses:
            force = np.zeros((nsteps, ncells, 1))
            for k, s in enumerate(results.states):
                for name in trusses:
                    first, count = owners[name]
                    force[k, first : first + count, 0] = s.axial_force[name]
            cell_data[AXIAL_FORCE] = force.reshape(nsteps * ncells, 1)

        steps = root.create_group("Steps")
        steps.attrs["NSteps"] = np.int64(nsteps)
        steps["Values"] = results.times.astype(np.float64)
        zeros = np.zeros(nsteps, dtype=np.int64)
        steps["PartOffsets"] = zeros
        steps["NumberOfParts"] = np.ones(nsteps, dtype=np.int64)
        steps["PointOffsets"] = zeros
        steps["CellOffsets"] = zeros.reshape(nsteps, 1)
        steps["ConnectivityIdOffsets"] = zeros.reshape(nsteps, 1)
        pdo = steps.create_group("PointDataOffsets")
        cdo = steps.create_group("CellDataOffsets")
        pdo["node_id"] = zeros
        cdo["element_id"] = zeros
        cdo["part"] = zeros
        for variable, _ in variables:
            if variable.name in on_points:
                pdo[variable.name] = np.arange(nsteps, dtype=np.int64) * npts
            else:
                cdo[variable.name] = np.arange(nsteps, dtype=np.int64) * ncells
        if trusses:
            cdo[AXIAL_FORCE] = np.arange(nsteps, dtype=np.int64) * ncells
