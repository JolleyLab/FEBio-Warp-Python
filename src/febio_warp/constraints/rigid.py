"""The term that stands for a rigid part kept as geometry: fixed, or moved by
the input. See rigid_parts.py for the formulation, what is read and what is
reserved.

FEBio counterpart
    FERigidSolidDomain, whose InternalForces, StiffnessMatrix and MassMatrix
    are empty; its BodyForce is not (RigidBodyPart).
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FERigidSolidDomain.cpp
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import State, Term
from .rigid_parts import (  # noqa: F401  (one place to import from)
    fixed_rigid_materials,
    fixed_rigid_nodes,
    geometry_rigid_materials,
    is_fixed_rigid_part,
    is_geometry_rigid_part,
    moving_rigid_nodes,
    rigid_materials,
    rigid_motions,
    rigid_records,
    tied_nodes,
)


class RigidGeometryPart(Term):
    """The place of a rigid part kept as geometry in the term list: it adds nothing.

    `build_system` keeps one term per element block. A rigid part that is
    fixed, or moved by the input, contributes no force, no stiffness and no
    mass; its nodes are fixed or prescribed in the field table. The term
    holds the part's name so that other terms and the results can refer to
    it.
    """

    internal = False
    block_count = 0
    element_type = "rigid"

    def __init__(self, name: str):
        self.name = name

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        return None

    def mass_coefficients(self) -> np.ndarray:
        # An empty array, not None: "has no blocks", as opposed to "mass not built".
        return np.zeros(0)


# The name this term had when only fixed bodies were read.
FixedRigidPart = RigidGeometryPart


class RigidBodyPart(RigidGeometryPart):
    """A part of a rigid body with unknowns (constraints/rigid_system.py).

    Like a part kept as geometry it has no stiffness, no internal force and
    no element mass (FERigidSolidDomain): the mass and the inertia of the
    body are those of the rigid system. It does carry a body force, as
    FERigidSolidDomain::BodyForce does: minus the density times the force
    per unit mass, integrated with the shape functions, on its nodes, from
    where the system carries it to the body. `lumped_mass` gives those
    integrals to loads/body_force.py.

    Args:
        name: The part.
        entries: (n,) displacement entries of the nodes of the part.
        nodal_mass: (n,) the integral of the density times the shape
            function of each node.
    """

    def __init__(self, name: str, entries: np.ndarray, nodal_mass: np.ndarray):
        super().__init__(name)
        self._entries, self._nodal_mass = entries, nodal_mass

    def lumped_mass(self) -> tuple:
        return self._entries, self._nodal_mass
