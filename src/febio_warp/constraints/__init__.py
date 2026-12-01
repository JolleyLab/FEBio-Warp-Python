"""Prescribed and multipoint constraints.

FEBio counterpart: FEBioMech boundary conditions and constraints.
Status (November 2026): fixed and prescribed displacements, also one value
per node from a map (prescribed.py); the slide-line constraint
(slide_line.py); a fixed rigid body as geometry (rigid.py, rigid_parts.py).
Not started: normal displacement, multipoint constraints, rigid bodies that
move. See docs/design/constraints.md and the area table in the README.
"""
