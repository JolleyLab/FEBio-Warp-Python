# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A constant body force, as a term: FEBio's `const` and `body force`.

DRAFT (loads, November 2026). Structure for discussion, not final.

FEBio counterpart
    FEConstBodyForceOld (body_load type "const": `x`, `y`, `z`, each with a
    load curve of its own) and FEGenericBodyForce (type "body force": the
    vector `force`), integrated by the BodyForce routine of each domain.
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FEGenericBodyForce.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FEElasticSolidDomain.cpp

Same as FEBio
    The names and the sign. With f the vector of the input (a force per unit
    mass), rho the reference density and H_a the shape functions, the domains
    add to the residual, at node a,

        R_a -= integral of H_a rho f dV0

    (FEElasticSolidDomain::BodyForce: fa = -H[a] * density * f * J0;
    FEElasticShellDomain::ElementBodyForce and FELinearTrussDomain::BodyForce
    likewise). So the load acts along MINUS f: `z = 1` on a free body gives
    the acceleration (0, 0, -1), which suite problem dy01 confirms with
    FEBio 4.13.0 (every node at uz = -0.5 at time 1). The load acts in a
    static and in a dynamic analysis, on every part when the input names no
    element set, and has no stiffness (it does not depend on the solution).

Different, and why
    No element code of its own. Since the shape functions sum to one at every
    point, the integral above is the row sum of the consistent mass of the
    part times f:

        R_a -= (sum over b of M_ab) f

    with M the mass the domains already give for dynamics, at the same
    integration points FEBio's body force uses (`Term.mass_coefficients`).
    The row sums are taken once, on the host, when the system is built; a
    residual is one launch over the loaded entries. A part whose mass follows
    a parameter array (a truss: its area, `Term.add_lumped_mass`) has its row
    sums taken again at every update by a kernel, so the load follows that
    parameter and passes a gradient to it, as the mass does
    (docs/design/deviations.md, row 23). For the shell this covers
    FEBio's split between the two faces, (1 + eta)/2 and (1 - eta)/2, because
    the shell is run as the brick whose shape functions those are.
    The vector is a device array, so it can carry a gradient; the load curve
    values enter as a factor per component at each time.

    With an element set the load acts on the whole of every part the set
    touches, as in FEBio (loads/body_load.py has the source and the check).

Not implemented
    A force that varies in space (`force` given as a math expression or a
    map; FEBio's "non-const"); a part whose mass is not built (tet4, and
    hex8 through warp.fem).
    FEElasticTrussDomain ("elastic-truss", which this code does not run)
    integrates a body force differently from FEBio's other domains (no
    density, the opposite sign; its source marks it as to be implemented).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import State, Term
from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from .body_load import element_set_note, parts_of

vec3d = wp.vec3d

TYPE = "const"
GENERIC_TYPE = "body force"
_COMPONENTS = ("x", "y", "z")


@wp.kernel
def _add_body_force(
    entries: wp.array(dtype=wp.int32),
    lumped_mass: wp.array(dtype=wp.float64),  # per loaded entry, fixed at build
    following: wp.array(dtype=wp.float64),  # per entry of the field table, from parameter arrays
    force: wp.array(dtype=vec3d),  # (1,) the parameter
    factor: vec3d,  # load curve value of each component
    residual: wp.array(dtype=vec3d),
):
    """residual -= m_i (factor * force) at each loaded entry: FEBio's sign.
    Reads the parameters and adds to the residual only, so a tape passes."""
    i = wp.tid()
    m = lumped_mass[i] + following[entries[i]]
    wp.atomic_sub(residual, entries[i], m * wp.cw_mul(factor, force[0]))


def inspect_load(record, model):
    """Coverage of one `const` or `body force` record: (status, note)."""
    if record.type == TYPE:
        unknown = [c.tag for c in record.children if c.tag not in _COMPONENTS]
    else:
        unknown = [c.tag for c in record.children if c.tag != "force"]
        force = record.child("force")
        if force is not None and force.attrs.get("type") not in (None, "vec3", "const"):
            return NOT_SUPPORTED, f"force of type {force.attrs.get('type')!r}: only a constant vector"
        if force is not None and np.size(force.value) != 3:
            return NOT_SUPPORTED, "force is not a vector of three numbers"
    if unknown:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(unknown)}"
    parts = parts_of(record, model)
    if parts is None:
        return NOT_SUPPORTED, f"element set {record.attrs.get('elem_set')!r} is not in the model"
    for block in model.mesh.blocks:
        if block.name in parts and block.febio_type == "tet4":
            return NOT_SUPPORTED, f"part {block.name}: mass of tet4"
    note = "through the mass of the part" + ("" if record.attrs.get("elem_set") else "s (all parts)")
    partial = element_set_note(record, model)
    return IMPLEMENTED, note + ("; " + partial if partial else "")


def lumped_mass(term) -> tuple:
    """(entries, row sums of the consistent mass) of one domain term, on the
    host. The blocks of a domain are ordered (element, node a, node b), so
    the row sum of node a of an element is the sum over b of its blocks."""
    emap = term.emap.numpy()
    count, nodes = emap.shape
    blocks = np.asarray(term.mass_coefficients(), dtype=np.float64).reshape(count, nodes, nodes)
    return emap.reshape(-1), blocks.sum(axis=2).reshape(-1)


class BodyForce(Term):
    """FEBio's `const` or constant `body force` on the parts it names.

    Args:
        record: The body_load record.
        model: The model, for its parts and load controllers.
        fields: The field table.
        domains: The domain term of each part that can move, by part name.
            Their densities must be set: the mass is read here, once.
        device: The Warp device.
    """

    internal = False
    #: FEBio assembles a body force element by element, so at a prescribed
    #: component it counts in the reaction force (FEResidualVector::Assemble,
    #: m_Fr[-I - 2] -= fe[i]), as the inertial force does. `collect` of
    #: analysis/steps.py reads this.
    counts_in_reaction = True

    def __init__(self, record, model, fields, domains: dict, device):
        self.name = record.name or record.type
        self.model = model
        self.device = device
        if record.type == TYPE:
            # FEConstBodyForceOld: m_f = (0, 0, 0) unless the input gives it.
            children = [record.child(c) for c in _COMPONENTS]
            value = [float(c.value) if c is not None and c.value is not None else 0.0 for c in children]
            curves = [c.attrs.get("lc") if c is not None else None for c in children]
        else:
            force = record.child("force")
            value = np.asarray(force.value, dtype=np.float64).reshape(3) if force is not None else np.zeros(3)
            curves = [force.attrs.get("lc") if force is not None else None] * 3
        self.load_controllers = [int(lc) if lc else None for lc in curves]
        total = np.zeros(fields.count)
        touched = np.zeros(fields.count, dtype=bool)
        # Parts whose mass follows a parameter array: their row sums are
        # taken at every update, by the term's kernel.
        self.followers = []
        probe = wp.zeros(fields.count, dtype=wp.float64, device=device)
        for name in parts_of(record, model):
            term = domains.get(name)
            if term is None:
                continue  # a fixed rigid part: no equations, so no load
            if term.mass_coefficients() is None:
                # hex8 through warp.fem (solids="warp.fem"); tet4 is refused
                # by the coverage report.
                raise NotImplementedError(
                    f"part {name!r}: the mass of this domain is not built, so it cannot carry a body force"
                )
            entries, mass = lumped_mass(term)
            touched[entries[mass != 0.0]] = True
            if term.add_lumped_mass(probe):
                self.followers.append(term)
            else:
                np.add.at(total, entries, mass)
        loaded = np.flatnonzero(touched)
        self.entries = wp.array(loaded.astype(np.int32), dtype=wp.int32, device=device)
        self.lumped_mass = wp.array(total[loaded], dtype=wp.float64, device=device)
        self.force = wp.array([vec3d(*value)], dtype=vec3d, device=device, requires_grad=True)
        self.factor = vec3d(1.0, 1.0, 1.0)
        self._count = fields.count
        self.following = wp.zeros(fields.count, dtype=wp.float64, device=device)
        self._follow()

    def _follow(self) -> None:
        # A new array each time, so that a tape which holds this update
        # reads what it wrote.
        if self.followers:
            self.following = wp.zeros(self._count, dtype=wp.float64, device=self.device, requires_grad=True)
            for term in self.followers:
                term.add_lumped_mass(self.following)

    def update(self, state: State) -> int:
        self._follow()
        value = lambda lc: 1.0 if lc is None else float(self.model.load_controller(lc).value(state.time))
        self.factor = vec3d(*(value(lc) for lc in self.load_controllers))
        return 0

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        wp.launch(
            _add_body_force,
            dim=len(self.entries),
            inputs=[self.entries, self.lumped_mass, self.following, self.force, self.factor],
            outputs=[out],
            device=self.device,
        )

    def parameters(self) -> dict:
        return {"force": self.force}
