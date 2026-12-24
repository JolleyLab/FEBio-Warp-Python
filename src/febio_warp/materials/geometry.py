"""Building the geometry vector from FEBio-style input.

Material axes and fiber directions are reference-configuration data. FEBio
evaluates them through "valuators" each time a material is called. Here they
are evaluated once, at setup, into per-point arrays that the kernels read.
"""

import numpy as np


def axes_from_vectors(a, d):
    """Material axes from FEBio's <mat_axis type="vector"> with vectors a and d.

    Follows FEMat3dVectorMap::Init
    (https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/FEMat3dValuator.cpp):
    the first axis is a; the third is a x d; the second is (a x d) x a. If a and
    d are nearly parallel, d is replaced by the x axis, or by the y axis if a is
    along x. Returns Q (3x3) whose columns are the three axes.
    """
    a = np.asarray(a, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    if not np.any(a) or not np.any(d):
        raise ValueError("mat_axis vectors must be non-zero")
    a = a / np.linalg.norm(a)
    d = d / np.linalg.norm(d)
    if abs(a @ d) > 0.999:
        d = np.array([1.0, 0.0, 0.0])
        if abs(a @ d) > 0.999:
            d = np.array([0.0, 1.0, 0.0])
    c = np.cross(a, d)
    b = np.cross(c, a)
    return np.column_stack([a / np.linalg.norm(a), b / np.linalg.norm(b), c / np.linalg.norm(c)])


def axes_from_element_vectors(a, d):
    """Material axes of many elements from the vectors a and d that
    <ElementData type="mat_axis"> gives for each.

    Follows the constructor mat3d(a, d) that FEBio's reader calls
    (FEBioMeshDataSection4::ParseMaterialAxes;
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/mat3d.hpp):
    e1 = a, e3 = a x d, e2 = e3 x e1, each normalized. Unlike the material's
    own <mat_axis type="vector"> (axes_from_vectors), FEBio has no
    replacement for a d that is parallel to a: the frame is then not a
    number. It is an error here.

    Args:
        a: (n, 3) first vectors.
        d: (n, 3) second vectors.

    Returns:
        (n, 3, 3), Q of each element with the three axes as its columns.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1, 3)
    d = np.asarray(d, dtype=np.float64).reshape(-1, 3)
    e3 = np.cross(a, d)
    e2 = np.cross(e3, a)
    frames = np.stack([a, e2, e3], axis=2)  # columns e1, e2, e3
    lengths = np.linalg.norm(frames, axis=1)  # (n, 3)
    if not np.all(lengths > 0.0):
        bad = np.flatnonzero(~(lengths > 0.0).all(axis=1)) + 1
        raise ValueError(f"mat_axis: a is zero or parallel to d at element (lid) {bad[:5].tolist()}")
    return frames / lengths[:, None, :]


def check_axes(Q, tolerance=1.0e-8):
    """Raise if Q (..., 3, 3) is not a right-handed orthonormal frame.

    Models assume it. Axes read from a mapped field or produced by an
    optimization are not guaranteed to be orthonormal, so this is the check to
    run before packing them into the geometry vector.
    """
    Q = np.asarray(Q, dtype=np.float64).reshape(-1, 3, 3)
    error = np.abs(Q.transpose(0, 2, 1) @ Q - np.eye(3)).max()
    if error > tolerance:
        raise ValueError(f"material axes are not orthonormal (error {error:.2e})")
    if np.any(np.linalg.det(Q) < 0.0):
        raise ValueError("material axes are left-handed")
