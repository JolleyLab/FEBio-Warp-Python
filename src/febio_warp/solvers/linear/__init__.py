"""Iterative and direct linear solvers.

FEBio counterpart: NumCore linear solvers.
Status (November 2026): first templates: Warp's iterative solvers, a sparse LU on the host, cuDSS on the device (the "gpu" extra); "auto" chooses between the two by device. See the development areas table in the README.
"""
