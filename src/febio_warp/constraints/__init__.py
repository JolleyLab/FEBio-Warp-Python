"""Prescribed and multipoint constraints.

FEBio counterpart: FEBioMech boundary conditions and constraints.
Fixed and prescribed displacements, also one value per node from a map
(prescribed.py); the slide-line constraint (slide_line.py); normal
displacement and prescribed deformation; a rigid body that is fixed or moved
by the input, as geometry (rigid.py, rigid_parts.py); the rigid wall in its
penalty form (rigid_wall.py); a rigid cylinder whose radius follows a load
curve, a crimping tool (rigid_cylinder.py, FEBio-Warp only); springs to a
displacement per node that may fade (nodal_tether.py, FEBio-Warp only); linear
constraints and the node distance (linear_constraints.py,
linear_constraint_set.py, node_distance.py); the prestrain constraints
(prestrain.py); rigid bodies that respond to load and the rigid lock and
revolute joint (rigid_system.py, rigid_lock.py, rigid_revolute.py,
docs/design/rigid_bodies.md). See docs/design/constraints.md and the area
table in the README.
"""
