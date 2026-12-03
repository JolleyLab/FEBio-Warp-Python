"""Prescribed and multipoint constraints.

FEBio counterpart: FEBioMech boundary conditions and constraints.
Status (December 2026): fixed and prescribed displacements, also one value
per node from a map (prescribed.py); the slide-line constraint
(slide_line.py); normal displacement and prescribed deformation; a rigid
body that is fixed or moved by the input, as geometry (rigid.py,
rigid_parts.py); the rigid wall in its penalty form (rigid_wall.py,
December 2026); a rigid cylinder whose radius follows a load curve, a
crimping tool (rigid_cylinder.py, FEBio-Warp only, December 2026); linear
constraints and the node distance
(linear_constraints.py, linear_constraint_set.py, node_distance.py); rigid
bodies that respond to load (rigid_system.py, docs/design/rigid_bodies.md).
Not started: connectors under load. See docs/design/constraints.md and the
area table in the README.
"""
