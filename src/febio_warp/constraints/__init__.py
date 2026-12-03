"""Prescribed and multipoint constraints.

FEBio counterpart: FEBioMech boundary conditions and constraints.
Status (November 2026): fixed and prescribed displacements, also one value
per node from a map (prescribed.py); the slide-line constraint
(slide_line.py); normal displacement and prescribed deformation; a rigid
body that is fixed or moved by the input, as geometry (rigid.py,
rigid_parts.py); the rigid wall in its penalty form (rigid_wall.py,
December 2026). Not started: multipoint constraints, rigid bodies that
respond to load (docs/design/rigid_bodies.md). See docs/design/constraints.md and the area table in the README.
"""
