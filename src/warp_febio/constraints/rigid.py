"""The term that stands for a rigid part kept as geometry: fixed, or moved by
the input. See rigid_parts.py for the formulation, what is read and what is
reserved."""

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
