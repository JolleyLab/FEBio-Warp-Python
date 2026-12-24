"""The central model: what a FEBio input file means, held on the host.

FEBio counterpart: FEModel and FEMesh
(https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEModel.h,
 https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEMesh.h).

Three objects carry a simulation (see docs/design/model.md):

    Model          host, NumPy only. Populated by the .feb reader or by code.
                   Not changed by a run. This file.
    System         device, Warp. Built once from a Model (build_system,
                   analysis/steps.py).
    State          device, Warp. One per time point (assembly/system.py).

What stays true to FEBio
------------------------
Section structure, type strings and parameter names are FEBio's own, as
written in a spec 4.0 input file. Node and element IDs from the file are kept
and written back, so results line up item for item with FEBio's.

What differs, for Warp
----------------------
The mesh is stored as flat arrays with zero-based indices in place of
per-element objects, and the solution state is held apart from the model
(as Newton's Model and State are), which is also what differentiation needs.

Everything that is not mesh data is kept as a `Record`: a small tree with
the tag, attributes, value and children exactly as in the file. A Record is
lossless, so a feature this code does not yet interpret is still carried,
reported by the coverage report, and written back unchanged.

This module imports only NumPy and the standard library, so it loads in
3D Slicer's Python and in tests without Warp.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Nodes per element for the FEBio element type strings read so far.
# FEBio's list: FEModelBuilder::ElementSpec in
# https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioXML/FEModelBuilder.cpp
ELEMENT_NODES = {
    "hex8": 8,
    "penta6": 6,
    "tet4": 4,
    "quad4": 4,
    "tri3": 3,
    "line2": 2,
    "line3": 3,
}

# Facet type strings used inside <Surface>.
FACET_NODES = {"quad4": 4, "tri3": 3, "quad8": 8, "quad9": 9, "tri6": 6, "tri7": 7}

# The faces of an element as FEBio numbers them: local node numbers of each
# face, in FEBio's order of faces and of the nodes of a face
# (FEElement::GetFace, FECore/FEElement.cpp). A shell has one face, itself
# (FEShellElementTraits: m_faces = 1); a truss has none. Used for the boundary
# of a list of parts (Mesh.part_list_boundary).
ELEMENT_FACES = {
    "hex8": ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (0, 3, 2, 1), (4, 5, 6, 7)),
    "penta6": ((0, 1, 4, 3), (1, 2, 5, 4), (0, 3, 5, 2), (0, 2, 1), (3, 4, 5)),
    "tet4": ((0, 1, 3), (1, 2, 3), (2, 0, 3), (2, 1, 0)),
    "quad4": ((0, 1, 2, 3),),
    "tri3": ((0, 1, 2),),
    "line2": (),
}

# The prefix by which an input names a part list where an element set, a node
# set or a surface of a surface pair is expected (see Mesh.add_part_list).
PART_LIST = "@part_list:"


@dataclass
class Record:
    """One XML element of a FEBio input, kept as written.

    tag       the XML tag, for example "material", "bc", "E", "solver"
    attrs     its attributes, for example {"type": "neo-Hookean", "id": "1"}
    value     its text, parsed: None, bool is never inferred, int, float, str,
              or a 1-D float array for comma-separated numbers
    children  nested Records, in file order
    """

    tag: str
    attrs: dict = field(default_factory=dict)
    value: Any = None
    children: list = field(default_factory=list)
    # The text as it stood in the file. The writer emits it again while
    # `value` is unchanged, so formatting such as "0.10" or "007" survives.
    # Not part of equality.
    text: str | None = None

    @property
    def type(self) -> str | None:
        return self.attrs.get("type")

    @property
    def name(self) -> str | None:
        return self.attrs.get("name")

    def child(self, tag: str) -> Record | None:
        """The child with this tag. Given twice, the last: FEBio reads the
        parameters in order, so a later value replaces an earlier one.

        Two cases of FEBio's reader are not followed. A component given
        twice (`solver`, the `elastic` of a material) is merged there into
        the first; here only the last is read. A load curve on an earlier
        entry stays in force there when the last has none; here it is
        dropped with its entry."""
        for c in reversed(self.children):
            if c.tag == tag:
                return c
        return None

    def all(self, tag: str) -> list:
        return [c for c in self.children if c.tag == tag]

    def get(self, tag: str, default=None):
        """Value of the child with this tag (`child`), or `default` if absent."""
        c = self.child(tag)
        return default if c is None or c.value is None else c.value

    def set(self, tag: str, value, **attrs) -> Record:
        c = self.child(tag)
        if c is None:
            c = Record(tag)
            self.children.append(c)
        c.value = value
        c.text = None
        c.attrs.update({k: str(v) for k, v in attrs.items()})
        return c

    def equals(self, other: Record) -> bool:
        """Deep equality, with arrays compared by value."""
        if self.tag != other.tag or self.attrs != other.attrs or len(self.children) != len(other.children):
            return False
        a, b = self.value, other.value
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            if not (
                isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b)
            ):
                return False
        elif a != b:
            return False
        return all(x.equals(y) for x, y in zip(self.children, other.children))


@dataclass
class ElementBlock:
    """One <Elements> block: a part, with one element type.

    connectivity holds zero-based node indices (rows of Mesh.nodes), in FEBio's
    node order for the element type. ids holds the element IDs from the file.
    """

    name: str
    febio_type: str
    connectivity: np.ndarray  # (E, k) int32
    ids: np.ndarray  # (E,) int32
    # Attributes of <Elements> other than type and name, kept as written.
    attrs: dict = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self.ids)


@dataclass
class Surface:
    """One <Surface>: facets as zero-based node indices.

    Facets may mix types, so each facet has a type string and its own node
    list. `ids` are the facet IDs from the file.
    """

    name: str
    facet_types: list  # str per facet
    facets: list  # int32 array per facet
    ids: np.ndarray  # (F,) int32
    # Name of the part list this surface was made from, for a surface that
    # is the boundary of the parts of a list (Mesh.add_part_list_surfaces).
    # None for a <Surface> of the input. The writer leaves such a surface
    # out: the input has the list, not the facets.
    part_list: str | None = None


@dataclass
class Mesh:
    """Nodes, element blocks and named sets. FEBio counterpart: FEMesh."""

    nodes: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # (N, 3) float64
    node_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))  # (N,)
    # The <Nodes name="..."> blocks, as (name, first index, count), so the
    # writer can reproduce them.
    node_blocks: list = field(default_factory=list)
    blocks: list = field(default_factory=list)  # ElementBlock
    node_sets: dict = field(default_factory=dict)  # name -> (n,) int32 node indices
    element_sets: dict = field(default_factory=dict)  # name -> (n,) int32 element IDs
    surfaces: dict = field(default_factory=dict)  # name -> Surface
    # The <PartList> items: name -> the part names as written, in the order
    # written (FEBio: FEBModel::PartList). Filled by `add_part_list`, which
    # also makes the element set "@part_list:name" of each.
    part_lists: dict = field(default_factory=dict)
    # Other mesh items (SurfacePair, DiscreteSet, Edge, ...),
    # carried as Records.
    other: list = field(default_factory=list)

    def block(self, name: str) -> ElementBlock:
        for b in self.blocks:
            if b.name == name:
                return b
        raise KeyError(f"no element block named {name!r}")

    def node_index(self, node_ids) -> np.ndarray:
        """Zero-based indices for FEBio node IDs."""
        # The sorted order is cached; it is rebuilt if the ID array is replaced.
        cache = self.__dict__.get("_id_order")
        if cache is None or cache[0] is not self.node_ids:
            order = np.argsort(self.node_ids, kind="stable")
            cache = (self.node_ids, order, self.node_ids[order])
            self.__dict__["_id_order"] = cache
        _, order, sorted_ids = cache
        node_ids = np.asarray(node_ids)
        if len(order) == 0:
            if node_ids.size:
                raise KeyError("node ID not present in the mesh")
            return np.zeros(node_ids.shape, np.int32)
        pos = np.clip(np.searchsorted(sorted_ids, node_ids), 0, len(order) - 1)
        idx = order[pos]
        if not np.array_equal(self.node_ids[idx], node_ids):
            raise KeyError("node ID not present in the mesh")
        return idx.astype(np.int32)

    def edge_names(self) -> list:
        """Names of the <Edge> items of the mesh, in file order."""
        return [r.attrs.get("name") for r in self.other if r.tag == "Edge"]

    def edge(self, name: str) -> np.ndarray:
        """Segments of a named <Edge>: (m, 2) int32 node indices, in file order.

        FEBio counterpart: FEBModel::EdgeSet, read by
        FEBioMeshSection4::ParseEdgeSection, which becomes an FEEdge of
        FELineElements. The order of the segments and of the two nodes of
        each is the order of the file. Nothing is assumed about the segments
        forming one chain: a line constraint such as "slide-line" projects
        onto every segment (FESlideLine::ClosestProjection).

        Only two-node segments (line2) are returned. FEBio also reads line3;
        an edge that has any is refused here.
        """
        for r in self.other:
            if r.tag == "Edge" and r.attrs.get("name") == name:
                if any(c.tag != "line2" or np.size(c.value) != 2 for c in r.children):
                    raise ValueError(f"edge {name!r}: only line2 segments are read")
                if not r.children:
                    return np.zeros((0, 2), np.int32)
                ids = np.array([c.value for c in r.children], dtype=np.int64)
                return self.node_index(ids).astype(np.int32)
        raise KeyError(f"no edge named {name!r}")

    @staticmethod
    def split_part_list(text) -> list:
        """The names of a <PartList> from its text, as FEBio cuts it.

        FEBio counterpart: XMLTag::value(std::vector<std::string>&)
        (FECore/XMLReader.cpp), which FEBioMeshSection4::ParsePartListSection
        reads the list with: the text is cut at every comma and each piece
        loses the spaces, tabs and line ends around it. Nothing follows a
        comma that ends the text, so "A,B," is two names; "A,,B" and
        "A,B, " hold an empty name.
        """
        text = "" if text is None else str(text)
        if text == "":
            return []
        pieces = text.split(",")
        if pieces[-1] == "":
            pieces.pop()
        return [piece.strip(" \t\r\n") for piece in pieces]

    def add_part_list(self, name: str, parts) -> None:
        """Add a part list, and the element set FEBio makes of it.

        FEBio counterparts, by our reading at e4df3f8:

        FEBioMeshSection4::ParsePartListSection keeps the list as a
        FEBModel::PartList (a name and the part names as written) and
        refuses a name already used (FEBioImport::RepeatedPartList) and a
        list without a name in it (XMLReader::InvalidTag). Both raise
        ValueError here; the .feb reader turns them into issues of the
        model, which the coverage report refuses.

        FEBModel::BuildPart ("create domain lists") then makes of every
        list a FEDomainList called `name` (here `domain_list(name)`) and an
        element set called "@part_list:" + name, filled by
        FEElementSet::Create(FEDomainList&) with the elements of the parts
        in the order of the list. That set is one of the mesh like any
        other, here an entry of `element_sets` under that full name: an
        `elem_set` attribute finds it by plain lookup
        (FEMesh::FindElementSet), and FEBio writes it to the plot file.
        The prefix is part of the name, not an operator.

        A part named twice is held once (FEDomainList::AddDomain). A name
        that is not a part is left out of both: BuildPart asserts on it
        (`assert(dom)`), and a build without assertions goes on without a
        message. The mesh holds what FEBio would hold, and
        `unknown_parts` lists the names left out; the coverage report
        refuses a model that has any, so the silent case does not reach a
        run (docs/design/deviations.md, row 8g). The parts are those of
        the mesh at the time of the call, as in FEBio, where the parts are
        built first.

        Args:
            name: Name of the list, without the prefix.
            parts: The part names, a list or the text of a <PartList>.
        """
        names = self.split_part_list(parts) if isinstance(parts, str) or parts is None else [str(n) for n in parts]
        if name in self.part_lists:
            raise ValueError(f"a part list with name {name!r} was already defined")
        if not names:
            raise ValueError(f"part list {name!r} names no part")
        self.part_lists[name] = names
        blocks = self.domain_list(name)
        ids = np.concatenate([b.ids for b in blocks]) if blocks else np.zeros(0, np.int32)
        self.element_sets[PART_LIST + name] = ids.astype(np.int32)

    def domain_list(self, name: str) -> list:
        """The parts (ElementBlock) of a part list that the mesh has, in the
        order of the list, each once. FEBio counterpart: the FEDomainList
        that FEBModel::BuildPart makes of the list (`add_part_list`).
        KeyError if there is no list of that name."""
        if name not in self.part_lists:
            raise KeyError(f"part list {name!r} is not in the model")
        blocks = []
        for part in self.part_lists[name]:
            block = next((b for b in self.blocks if b.name == part), None)
            if block is not None and not any(block is b for b in blocks):
                blocks.append(block)
        return blocks

    def unknown_parts(self, name: str) -> list:
        """The names of a part list that are not parts of the mesh, which
        FEBio leaves out of its domain list and element set (`add_part_list`)."""
        have = {b.name for b in self.blocks}
        return [part for part in self.part_lists[name] if part not in have]

    def find_element_set(self, name: str) -> np.ndarray:
        """Element IDs of what an input names as `elem_set`.

        FEBio counterpart: FEMesh::FindElementSet, a lookup by name among
        the element sets of the mesh, which are: one per part, under the
        part's name; the <ElementSet> items; and one per part list, under
        "@part_list:Name" (`add_part_list`). KeyError if there is none.
        """
        for b in self.blocks:
            if b.name == name:
                return np.asarray(b.ids, dtype=np.int32)
        if name in self.element_sets:
            return np.asarray(self.element_sets[name], dtype=np.int32)
        raise KeyError(f"element set {name!r} is not in the model")

    def part_list_boundary(self, name: str) -> Surface:
        """The surface FEBio makes of a part list: the boundary of its parts.

        FEBio counterpart: FEMesh::DomainBoundary(domains) with its default
        arguments (outside faces only), called by FEBModel::BuildPart for a
        surface that a <SurfacePair> names as "@part_list:Name"
        (FECore/FEMesh.cpp, FEBioXML/FEBModel.cpp). Part by part in the
        order of the list, element by element, face by face in FEBio's
        numbering (ELEMENT_FACES), a face is taken when

            no other element of the mesh has a face with the same nodes, or
            the element that has one is in a part that is not in the list.

        The other element is looked for over the whole mesh
        (FEElemElemList::Create), among faces with the same number of nodes.
        The nodes of a facet are those of the face, in FEBio's order, so
        the facets of a solid part point outward.

        For a shell part that means: every element is a facet, with the
        nodes and the order of the elements, unless a solid or another
        shell of the list lies on the same nodes. A truss part gives
        nothing. Not followed in one detail: where three or more elements
        share a face, FEBio decides by the first it finds at the first node
        of the face; here by the first in the order of the mesh.

        `name` is the name of the list, without the prefix, and is the name
        of the surface, as in FEBio. Facet IDs count from 1.
        """
        listed = self.domain_list(name)
        unknown = self.unknown_parts(name)
        if unknown:
            # BuildPart: `if (dom == nullptr) return false`, and FEBio stops
            # with "Failed building parts".
            raise KeyError(f"part list {name!r} names part {unknown[0]!r}, which is not in the model")
        # Every face of the mesh by its nodes: (number of nodes, sorted nodes)
        # -> the (block, element) pairs that have it, in mesh order.
        owners = {}
        for k, block in enumerate(self.blocks):
            for face in ELEMENT_FACES.get(block.febio_type, ()):
                nodes = np.sort(block.connectivity[:, list(face)], axis=1)
                for e, row in enumerate(nodes):
                    owners.setdefault((len(face), *row.tolist()), []).append((k, e))
        index = {id(b): k for k, b in enumerate(self.blocks)}
        inside = {index[id(b)] for b in listed}
        facets, types = [], []
        for block in listed:
            if block.febio_type not in ELEMENT_FACES:
                raise KeyError(f"part list {name!r} as a surface: faces of {block.febio_type} are not known")
            k = index[id(block)]
            faces = ELEMENT_FACES[block.febio_type]
            sorted_faces = [np.sort(block.connectivity[:, list(face)], axis=1) for face in faces]
            for e in range(block.count):
                for face, nodes in zip(faces, sorted_faces):
                    others = [o for o in owners[(len(face), *nodes[e].tolist())] if o != (k, e)]
                    if not others or others[0][0] not in inside:
                        facets.append(block.connectivity[e, list(face)].astype(np.int32))
                        types.append("quad4" if len(face) == 4 else "tri3")
        return Surface(
            name=name,
            facet_types=types,
            facets=facets,
            ids=np.arange(1, len(facets) + 1, dtype=np.int32),
            part_list=name,
        )

    def surface_pair(self, name: str) -> tuple | None:
        """Names of the (primary, secondary) surfaces of a <SurfacePair>, or
        None if there is no pair of that name.

        An entry written as "@part_list:Name" is the surface named Name:
        FEBio's reader makes a surface of that name from the list and keeps
        its name in the pair (FEBModel::Part::FindSurface, called by
        FEBioMeshSection4::ParseSurfacePairSection). The names returned are
        keys of `surfaces` once `add_part_list_surfaces` has run, which the
        .feb reader does; a name that is not a key is a surface or a list
        the model does not have.
        """
        pair = next((r for r in self.other if r.tag == "SurfacePair" and r.attrs.get("name") == name), None)
        if pair is None:
            return None
        names = []
        for key in ("primary", "secondary"):
            entry = str(pair.get(key))
            names.append(entry[len(PART_LIST) :] if entry.startswith(PART_LIST) else entry)
        return tuple(names)

    def surface_pair_problem(self, name: str) -> str:
        """Why the surfaces of a <SurfacePair> cannot be found, in words for
        the coverage report: the pair, the surface or the part list that the
        model does not have. Empty if both surfaces are there."""
        pair = next((r for r in self.other if r.tag == "SurfacePair" and r.attrs.get("name") == name), None)
        if pair is None:
            return f"surface pair {name!r} is not in the model"
        for key in ("primary", "secondary"):
            entry = str(pair.get(key))
            if entry.startswith(PART_LIST):
                if entry[len(PART_LIST) :] in self.surfaces:
                    continue
                try:
                    self.part_list_boundary(entry[len(PART_LIST) :])
                except KeyError as err:
                    return f"surface pair {name!r}: {err.args[0]}"
                return f"surface pair {name!r}: the surface of part list {entry[len(PART_LIST) :]!r} has not been made"
            if entry not in self.surfaces:
                return f"surface pair {name!r}: surface {entry!r} is not in the model"
        return ""

    def add_part_list_surfaces(self) -> None:
        """Make the surfaces that the surface pairs name as "@part_list:Name".

        FEBio counterpart: FEBModel::Part::FindSurface. When a <SurfacePair>
        names "@part_list:Name", FEBio's reader looks for a surface called
        Name and, finding none, adds one that BuildPart fills with the
        boundary of the parts of the list (`part_list_boundary`). The
        surface belongs to the mesh from then on: a log or plot request can
        name it. A surface of the input that already has the name of the
        list is used as it is, and the list is not looked at; that is
        FEBio's behavior and is kept.

        The surfaces are added after those of the input (FEBio adds each
        where the pair stands in the file). A list that is not in the
        model, or names a part that is not, adds nothing: the pair then
        names a surface the model does not have, which the coverage report
        says. Called by the .feb reader; call it again after adding a part
        list or a surface pair in code.
        """
        for pair in self.other:
            if pair.tag != "SurfacePair":
                continue
            for key in ("primary", "secondary"):
                entry = str(pair.get(key))
                if not entry.startswith(PART_LIST) or entry[len(PART_LIST) :] in self.surfaces:
                    continue
                try:
                    self.surfaces[entry[len(PART_LIST) :]] = self.part_list_boundary(entry[len(PART_LIST) :])
                except KeyError:
                    pass

    def node_set_indices(self, name: str) -> np.ndarray:
        """Node indices of a node set.

        FEBio counterpart: FEModelBuilder::FindNodeSet, which also takes
        "@surface:Name", "@edge:Name", "@elem_set:Name" and
        "@part_list:Name" where a node set is expected; all four are
        resolved here, and each gives the nodes of the item, once each. For
        "@elem_set:Name" FEBio looks up the element set Name, and for
        "@part_list:Name" the element set of that full name, prefix
        included (`add_part_list`); both with FEMesh::FindElementSet.
        """
        if name.startswith("@surface:"):
            s = self.surfaces[name[len("@surface:") :]]
            return np.unique(np.concatenate(s.facets)).astype(np.int32)
        if name.startswith(PART_LIST):
            return self._nodes_of_elements(self.find_element_set(name))
        if name.startswith("@elem_set:"):
            return self._nodes_of_elements(self.find_element_set(name[len("@elem_set:") :]))
        if name.startswith("@edge:"):
            key = name[len("@edge:") :]
            for r in self.other:
                if r.tag == "Edge" and r.attrs.get("name") == key:
                    ids = np.concatenate([np.atleast_1d(c.value) for c in r.children])
                    return np.unique(self.node_index(ids)).astype(np.int32)
            raise KeyError(f"no edge named {key!r}")
        return self.node_sets[name]

    def _nodes_of_elements(self, element_ids) -> np.ndarray:
        """Node indices, once each, of the elements with these IDs.
        KeyError if an ID is not an element of the mesh."""
        element_ids = np.asarray(element_ids)
        nodes, found = [], 0
        for b in self.blocks:
            inside = np.isin(b.ids, element_ids)
            found += int(inside.sum())
            nodes.append(b.connectivity[inside].ravel())
        if found != len(np.unique(element_ids)):
            raise KeyError("element ID not present in the mesh")
        return np.unique(np.concatenate(nodes)).astype(np.int32) if nodes else np.zeros(0, np.int32)


@dataclass
class Material:
    """One <material>. `params` holds every child as written."""

    id: int
    name: str
    type: str
    params: Record

    def value(self, tag: str, default=None):
        return self.params.get(tag, default)


@dataclass
class Domain:
    """One entry of <MeshDomains>: assigns a material to a part.

    kind is the XML tag ("SolidDomain", "ShellDomain", "BeamDomain"), and
    `params` holds its attributes and children (shell_thickness, type, ...).
    """

    kind: str
    name: str  # the part (ElementBlock) name
    material: str  # material name
    params: Record


@dataclass
class LoadController:
    """One <load_controller>. For type "loadcurve", `points` is (n, 2).

    FEBio counterpart: FELoadCurve
    (https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FELoadCurve.h).
    """

    id: int
    type: str
    params: Record
    points: np.ndarray | None = None

    @property
    def interpolate(self) -> str:
        """FEBio's `interpolate`, by name (the input may give the number)."""
        return _enum(self.params.get("interpolate", "LINEAR"), INTERPOLATE_MODES)

    @property
    def extend(self) -> str:
        """FEBio's `extend`, by name (the input may give the number)."""
        return _enum(self.params.get("extend", "CONSTANT"), EXTEND_MODES)

    @property
    def points_in_order(self) -> bool:
        """Whether the times of the points do not decrease. FEBio does not
        sort the points and searches them as if they were sorted, so a curve
        out of order has the value FEBio's search gives, which `value`
        reproduces, and not that of the sorted points."""
        return self.points is None or bool(np.all(np.diff(self.points[:, 0]) >= 0.0))

    def math_function(self):
        """The function of time of a controller of type "math"
        (FEMathController): its <math> expression in the variable `t`
        (model/math_expression.py). Raises MathExpressionError for an
        expression that is not read, and for one with `var` entries, which
        bring model parameters into the expression."""
        cached = self.__dict__.get("_math")
        if cached is None:
            from .math_expression import MathExpressionError, compile_time_function

            if self.params.child("var") is not None:
                raise MathExpressionError("a math controller with var entries (model parameters) is not read")
            math = self.params.child("math")
            if math is None or math.value is None:
                raise MathExpressionError("a math controller without <math>")
            cached = compile_time_function(math.text if math.text is not None else str(math.value))
            self.__dict__["_math"] = cached
        return cached

    def value(self, time: float) -> float:
        """Value at `time`, as PointCurve::value
        (https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/PointCurve.cpp).

        Interpolation LINEAR, STEP, SMOOTH and SMOOTH STEP. Outside the times
        of the first and the last point, FEBio's four extend modes
        (PointCurve::ExtendValue; `_extend_value`). Other interpolations are
        reported by the coverage report as not yet supported.

        The points are taken in the order of the file. "First" and "last"
        are the first and the last point of the file, and the search between
        them is FEBio's binary search, also where the points are not in time
        order (`points_in_order`).
        """
        if self.type == "math":
            return self.math_function()(time)
        if self.type != "loadcurve" or self.points is None:
            raise NotImplementedError(f"load controller type {self.type!r}")
        t, v = self.points[:, 0], self.points[:, 1]
        n = len(t)
        if n == 0:
            return 0.0
        if n == 1 or time == t[0]:
            return float(v[0])
        if time == t[-1]:
            return float(v[-1])
        if time < t[0] or time > t[-1]:
            return self._extend_value(float(time))
        interp = self.interpolate
        k = _binary_search(t, time)
        if interp == "LINEAR":
            return _lerp(time, t[k - 1], v[k - 1], t[k], v[k])
        if interp == "STEP":
            return float(v[k])
        if interp == "SMOOTH":
            if n == 2:
                return _lerp(time, t[0], v[0], t[1], v[1])
            if n == 3 or k == 1:
                return _qerp(time, t[0:3], v[0:3])
            if k == n - 1:
                return _qerp(time, t[k - 2 : k + 1], v[k - 2 : k + 1])
            q1 = _qerp(time, t[k - 2 : k + 1], v[k - 2 : k + 1])
            q2 = _qerp(time, t[k - 1 : k + 2], v[k - 1 : k + 2])
            return _lerp(time, t[k - 1], q1, t[k], q2)
        if interp == "SMOOTH STEP":
            # PointCurve::value, SMOOTH_STEP: a quintic step between two
            # points, with zero first and second derivative at both.
            w = (time - t[k - 1]) / (t[k] - t[k - 1])
            return float(v[k - 1] + (v[k] - v[k - 1]) * w**3 * (10.0 - 15.0 * w + 6.0 * w * w))
        raise NotImplementedError(f"load curve interpolation {interp!r}")

    def _extend_value(self, time: float) -> float:
        """Value before the first point or after the last, as
        PointCurve::ExtendValue (FECore/PointCurve.cpp), with its arithmetic.

        CONSTANT        the value of the first or of the last point.
        EXTRAPOLATE     LINEAR: along the first or the last segment. SMOOTH:
                        along the line through the end point and the curve
                        value 0.001 of the curve's time span inside it.
                        STEP and SMOOTH STEP: constant.
        REPEAT          the curve repeated with its time span as the period.
        REPEAT OFFSET   the same, each period raised by the rise of the curve
                        over its span.
        """
        t, v = self.points[:, 0], self.points[:, 1]
        last = len(t) - 1
        span = t[last] - t[0]
        dt = 0.001 * span
        if dt == 0:
            return float(v[0])
        before = time < t[0]
        extend, interp = self.extend, self.interpolate
        if extend == "CONSTANT" or (extend == "EXTRAPOLATE" and interp in ("STEP", "SMOOTH STEP")):
            return float(v[0] if before else v[last])
        if extend == "EXTRAPOLATE":
            if interp == "LINEAR":
                if before:
                    return _lerp(time, t[0], v[0], t[1], v[1])
                return _lerp(time, t[last - 1], v[last - 1], t[last], v[last])
            if interp == "SMOOTH":
                if before:
                    return _lerp(time, t[0], v[0], t[0] + dt, self.value(t[0] + dt))
                return _lerp(time, t[last] - dt, self.value(t[last] - dt), t[last], v[last])
            raise NotImplementedError(f"load curve interpolation {interp!r}")
        if extend in ("REPEAT", "REPEAT OFFSET"):
            if span < 0:
                # FEBio's loops below would not end.
                raise ValueError(f"load controller {self.id}: {extend} needs the last point later than the first")
            # FEBio shifts the time one span at a time; the same sums here,
            # so the shifted time is FEBio's to the last digit.
            periods = 0
            if before:
                while time < t[0]:
                    time += span
                    periods -= 1
            else:
                while time > t[last]:
                    time -= span
                    periods += 1
            offset = periods * (v[last] - v[0]) if extend == "REPEAT OFFSET" else 0.0
            return float(self.value(time) + offset)
        raise NotImplementedError(f"load curve extend mode {extend!r}")


#: FEBio's names of the interpolation and extend modes of a load curve, in
#: the order of its enums (FECore/FELoadCurve.cpp, PointCurve.h), so that a
#: number in the input can be read too.
INTERPOLATE_MODES = (
    "LINEAR",
    "STEP",
    "SMOOTH",
    "CUBIC SPLINE",
    "CONTROL POINTS",
    "APPROXIMATION",
    "SMOOTH STEP",
    "C2-SMOOTH",
)
EXTEND_MODES = ("CONSTANT", "EXTRAPOLATE", "REPEAT", "REPEAT OFFSET")


def _enum(value, names) -> str:
    """The name of an enum value given by name or by number."""
    text = str(value).strip().upper()
    if text.isdigit() and int(text) < len(names):
        return names[int(text)]
    return text


def _binary_search(t, x) -> int:
    """FEBio's binarySearch (FECore/PointCurve.cpp): for times in order, the
    index of the first point later than x. Written out as FEBio has it, so
    that points out of order give what FEBio gives."""
    low, high = 0, len(t) - 1
    while low <= high:
        mid = low + (high - low) // 2
        if t[mid] <= x:
            low = mid + 1
        else:
            high = mid - 1
    return low


def _lerp(t, t0, f0, t1, f1):
    return float(f0 + (f1 - f0) * (t - t0) / (t1 - t0))


def _qerp(t, tt, ff):
    """Quadratic through three points (FEBio's qerp)."""
    t0, t1, t2 = tt
    f0, f1, f2 = ff
    return float(
        f0 * (t - t1) * (t - t2) / ((t0 - t1) * (t0 - t2))
        + f1 * (t - t0) * (t - t2) / ((t1 - t0) * (t1 - t2))
        + f2 * (t - t0) * (t - t1) / ((t2 - t0) * (t2 - t1))
    )


@dataclass
class Step:
    """One analysis step: its Control settings and the features it adds.

    A file with a top-level <Control> and no <Step> has one Step. Features
    defined at the top level of the file live on the Model and stay active in
    every step, as in FEBio.
    """

    id: int
    name: str
    control: Record
    boundary: list = field(default_factory=list)  # Records (tag "bc")
    loads: list = field(default_factory=list)
    contact: list = field(default_factory=list)
    other: list = field(default_factory=list)  # sections not interpreted yet
    # Attributes of <step> other than id and name, kept as written.
    attrs: dict = field(default_factory=dict)


@dataclass
class Issue:
    """Something the reader could not place. Never dropped silently."""

    where: str  # path in the file, for example "Mesh/Edge"
    message: str


@dataclass
class Model:
    """A FEBio model. FEBio counterpart: FEModel."""

    spec_version: str = "4.0"
    module: str = "solid"
    # The <Module> element as written (it may carry units), for the writer.
    module_record: Record | None = None
    globals: Record | None = None
    materials: list = field(default_factory=list)  # Material
    mesh: Mesh = field(default_factory=Mesh)
    domains: list = field(default_factory=list)  # Domain
    mesh_data: list = field(default_factory=list)  # Records (ElementData, NodeData, ...)
    boundary: list = field(default_factory=list)  # Records (tag "bc"), all steps
    loads: list = field(default_factory=list)  # Records, all steps
    contact: list = field(default_factory=list)  # Records, all steps
    load_controllers: list = field(default_factory=list)  # LoadController
    steps: list = field(default_factory=list)  # Step
    output: Record | None = None
    # True when the file had a top-level <Control> (one implicit step) rather
    # than a <Step> section. Kept so the writer reproduces the layout.
    single_step_layout: bool = True
    # Top-level sections carried but not interpreted (Initial, Rigid,
    # Constraints, Discrete, ...), in file order.
    other_sections: list = field(default_factory=list)
    issues: list = field(default_factory=list)  # Issue

    # ---- queries used by compile and by the writers -------------------------

    def material(self, name: str) -> Material:
        for m in self.materials:
            if m.name == name:
                return m
        raise KeyError(f"no material named {name!r}")

    def domain_of(self, block_name: str) -> Domain:
        for d in self.domains:
            if d.name == block_name:
                return d
        raise KeyError(f"part {block_name!r} has no entry in MeshDomains")

    def load_controller(self, lc_id: int) -> LoadController:
        for lc in self.load_controllers:
            if lc.id == lc_id:
                return lc
        raise KeyError(f"no load controller with id {lc_id}")

    def discrete_sets(self) -> list:
        """The springs of the model as FEBio makes domains of them: one
        (discrete set name, (n, 2) node indices, discrete material record,
        position of that material in the file, from 1) per <discrete> entry
        of the Discrete section, in file order.

        FEBio counterpart: FEBioDiscreteSection25::Parse, which makes one
        discrete domain per <discrete> entry, named after its discrete set.
        An entry whose set or material is not found is left out here; the
        coverage report says so (elements/line_builders.py).
        """
        section = next((s for s in self.other_sections if s.tag == "Discrete"), None)
        if section is None:
            return []
        materials = section.all("discrete_material")
        sets = {r.attrs.get("name"): r for r in self.mesh.other if r.tag == "DiscreteSet"}
        out = []
        for link in section.all("discrete"):
            name = link.attrs.get("discrete_set")
            index = int(link.attrs.get("dmat", 0))
            if name not in sets or not 1 <= index <= len(materials):
                continue
            ids = np.array([np.atleast_1d(c.value) for c in sets[name].all("delem")], dtype=np.int64).reshape(-1, 2)
            out.append((name, self.mesh.node_index(ids), materials[index - 1], index))
        return out

    def plot_variables(self) -> list:
        """Plot variable names the file requests, in order.

        With no <plotfile>, FEBio writes displacement and stress
        (FEBioPlotFile::Dictionary::Defaults).
        """
        names = []
        if self.output is not None:
            for pf in self.output.all("plotfile"):
                names += [v.attrs.get("type") for v in pf.all("var")]
        return names or ["displacement", "stress"]

    def element_data(self, data_type: str, block_name: str) -> Record | None:
        for r in self.mesh_data:
            if r.tag == "ElementData" and r.attrs.get("type") == data_type and r.attrs.get("elem_set") == block_name:
                return r
        return None

    def node_data(self, name: str) -> Record | None:
        """The <NodeData name="..."> map with this name, or None.

        FEBio counterpart: FEMesh::FindDataMap for an FENodeDataMap. When the
        rows were read in order, `value` is an (n, k) array with one row per
        node of the map's node set, in the order of that set.
        """
        for r in self.mesh_data:
            if r.tag == "NodeData" and r.attrs.get("name") == name:
                return r
        return None

    def equals(self, other: Model) -> bool:
        """Deep equality of everything the reader stores. Used by round-trip tests.

        Carried top-level sections are compared tag by tag, in file order
        within a tag. Their order relative to each other is not compared,
        because the writer places sections where FEBio Studio writes them
        and not where the input had them.
        """
        a, b = self.mesh, other.mesh
        if not (
            np.array_equal(a.nodes, b.nodes)
            and np.array_equal(a.node_ids, b.node_ids)
            and a.node_blocks == b.node_blocks
            and len(a.blocks) == len(b.blocks)
            and a.node_sets.keys() == b.node_sets.keys()
            and a.element_sets.keys() == b.element_sets.keys()
            and a.surfaces.keys() == b.surfaces.keys()
            and a.part_lists == b.part_lists
        ):
            return False
        for x, y in zip(a.blocks, b.blocks):
            if not (
                x.name == y.name
                and x.febio_type == y.febio_type
                and x.attrs == y.attrs
                and np.array_equal(x.connectivity, y.connectivity)
                and np.array_equal(x.ids, y.ids)
            ):
                return False
        for k in a.node_sets:
            if not np.array_equal(a.node_sets[k], b.node_sets[k]):
                return False
        for k in a.element_sets:
            if not np.array_equal(a.element_sets[k], b.element_sets[k]):
                return False
        for k in a.surfaces:
            s, t = a.surfaces[k], b.surfaces[k]
            if s.facet_types != t.facet_types or not all(np.array_equal(p, q) for p, q in zip(s.facets, t.facets)):
                return False

        def recs(p, q):
            return len(p) == len(q) and all(x.equals(y) for x, y in zip(p, q))

        def by_tag(p, q):
            tags = [r.tag for r in p]
            return sorted(tags) == sorted(r.tag for r in q) and all(
                recs([r for r in p if r.tag == t], [r for r in q if r.tag == t]) for t in set(tags)
            )

        def opt(p, q):
            return (p is None and q is None) or (p is not None and q is not None and p.equals(q))

        if not (
            self.spec_version == other.spec_version
            and self.module == other.module
            and (
                self.module_record is None
                or other.module_record is None
                or self.module_record.equals(other.module_record)
            )
            and opt(self.globals, other.globals)
            and opt(self.output, other.output)
            and recs(a.other, b.other)
            and recs(self.mesh_data, other.mesh_data)
            and recs(self.boundary, other.boundary)
            and recs(self.loads, other.loads)
            and recs(self.contact, other.contact)
            and by_tag(self.other_sections, other.other_sections)
            and len(self.materials) == len(other.materials)
            and len(self.domains) == len(other.domains)
            and len(self.load_controllers) == len(other.load_controllers)
            and len(self.steps) == len(other.steps)
        ):
            return False
        for x, y in zip(self.materials, other.materials):
            if (x.id, x.name, x.type) != (y.id, y.name, y.type) or not x.params.equals(y.params):
                return False
        for x, y in zip(self.domains, other.domains):
            if (x.kind, x.name, x.material) != (
                y.kind,
                y.name,
                y.material,
            ) or not x.params.equals(y.params):
                return False
        for x, y in zip(self.load_controllers, other.load_controllers):
            if (x.id, x.type) != (y.id, y.type) or not x.params.equals(y.params):
                return False
        for x, y in zip(self.steps, other.steps):
            if not (
                (x.id, x.name, x.attrs) == (y.id, y.name, y.attrs)
                and x.control.equals(y.control)
                and recs(x.boundary, y.boundary)
                and recs(x.loads, y.loads)
                and recs(x.contact, y.contact)
                and recs(x.other, y.other)
            ):
                return False
        return True
