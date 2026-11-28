"""The term that stands for a fixed rigid part. See rigid_parts.py for the
formulation, what is read and what is reserved."""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import State, Term
from .rigid_parts import (  # noqa: F401  (one place to import from)
    fixed_rigid_materials,
    fixed_rigid_nodes,
    is_fixed_rigid_part,
    rigid_materials,
    rigid_records,
)


class FixedRigidPart(Term):
    """The place of a fixed rigid part in the term list: it adds nothing.

    `build_system` keeps one term per element block. A fixed rigid part
    contributes no force, no stiffness and no mass; its nodes are fixed in
    the field table. The term holds the part's name so that other terms and
    the results can refer to it.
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
