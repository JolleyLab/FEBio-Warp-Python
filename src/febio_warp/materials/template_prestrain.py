# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A prestrain gradient per element from a flat template of a tri3 surface.

Used for : a patch cut from a flat sheet (the template, 2D) and sewn onto a
           planned 3D surface. Instead of sewing the flat mesh onto the
           surface, the surface itself is meshed, and each element is given
           the prestrain gradient F0 that takes the template's triangle to
           the surface's (docs/design/patch_planning.md, section 5, P1 (b),
           and section 6, X3). With "prestrain elastic" (materials/prestrain.py)
           the material then sees F F0, so the stress-free state of every
           element is its template triangle.

What is computed
    For a tri3 element with nodes 0, 1, 2 at x_a on the surface and t_a in
    the template (2D coordinates in the template's own plane, taken as the
    global x-y plane of the stress-free state):

        s1 = x_1 - x_0,  s2 = x_2 - x_0,  n = s1 x s2 / |s1 x s2|
        t1 = t_1 - t_0,  t2 = t_2 - t_0   (as (t, 0) in 3D)

        F0 = [s1 s2 n] [t1 t2 e3]^-1

    So F0 t1 = s1 and F0 t2 = s2: in the element's plane F0 is the gradient
    of the affine map from the template's triangle to the surface's, and
    F0 e3 = n, a unit stretch along the normal (the shell keeps the
    thickness of the input). F0 is the deformation gradient from the
    template, laid in the x-y plane, to the surface; it is a rotation where
    the surface's triangle is the template's moved rigidly.

    F0 is not symmetric: its rotation part takes the template's frame to
    the surface. An isotropic child material sees only F0 F0^T (through
    b = F F0 F0^T F^T); a child with material axes takes them in the frame
    of F0's domain, the template's, which is where a sheet's fibers are
    known. That claim about the axes is read from FEBio's formula, not yet
    tested with a fibered child.

    The template's triangle must have the orientation of the surface's
    (t1 x t2 along +e3 for nodes in the order of the surface's
    connectivity); otherwise det F0 < 0. `template_prestrain` refuses that
    and a degenerate triangle on either side (`check_triangles`), but only
    for NumPy inputs: with a Warp array for either point set (the path a
    gradient takes, X5) the check is skipped and the caller keeps the
    triangles sound.

Use it with `ramp` = 1
    FEBio's generator gives Fp = (1 - ramp) I + ramp F0. F0 here holds a
    rotation, F0 = R U, so a ramp between 0 and 1 mixes I with a rotation
    and adds a stretch of its own: for a pure rotation by theta, Fp at
    ramp = 1/2 stretches by cos(theta / 2) in the plane of the rotation,
    and is singular at 180 degrees. So give the helper's F0 with `ramp`
    constant at 1 (no load curve). If a ramped path is wanted, the
    alternative is the rotation-free V = F0 R^T: the same F0 F0^T (so the
    same stress at ramp = 1 for an isotropic child), symmetric, with a
    closed-form, differentiable 2 x 2 square root in the element's plane,
    and with any fibers then given in the surface's frame. V is not built
    here. tp_tri3_held (references/small_problems) ramps F0 and so checks
    FEBio's formula, not a physical loading path.

FEBio counterpart
    None for the computation: FEBio takes F0 as input data, a "mat3"
    <ElementData> record read by a mapped "F0" of the generator
    "prestrain gradient" (FEConstPrestrainGradient, `F0`, row by row; read
    in materials/febio.py, `element_maps`). This module writes that data;
    `element_data_xml` writes it as FEBio reads it. In FEBio F0 is a matrix
    of the global frame: the material sees F Fp with Fp = (1 - ramp) I +
    ramp F0 (FEConstPrestrainGradient::Prestrain, FEPrestrainElastic::Stress).

Normal
    n is the element's facet normal, constant over the element. A shell's
    directors are nodal (averaged over the elements at a node, FEBio's
    default `shell_normal_nodal`), so on a curved mesh they differ from n by
    the angle between neighbouring facets. Only the third column of F0
    reads n.

Gradient
    The helper has an exact gradient with respect to both the template
    coordinates t and the surface coordinates x: F0 is a closed form in
    them, smooth while neither triangle degenerates. With respect to the
    template, per element, dF0 = -F0 dT T^-1, with T = [t1 t2 e3] and dT
    its change; it grows like 1 / (area of the template triangle). With
    respect to the surface it goes through s1, s2 and the normalized n. The
    Warp kernel takes both point sets as input arrays and writes F0 as the
    output array of `wp.launch`, in float64, so a `wp.Tape` carries dF0/dt
    and dF0/dx to whatever reads F0 (checked against central differences in
    t, tests/test_template_prestrain.py). F0 is not yet a parameter of a
    solve; that is X5 (docs/design/patch_planning.md).
"""

import numpy as np
import warp as wp

vec2d = wp.vec2d
vec3d = wp.vec3d
mat33d = wp.mat33d


@wp.kernel
def template_prestrain_kernel(
    surface: wp.array(dtype=vec3d),  # (N,) node positions of the 3D mesh
    flat_nodes: wp.array(dtype=vec2d),  # (N,) node positions in the template (a C++ keyword is avoided)
    triangles: wp.array2d(dtype=wp.int32),  # (E, 3) tri3 connectivity
    F0: wp.array(dtype=mat33d),  # (E,) out: the prestrain gradient
):
    """F0 = [s1 s2 n] [t1 t2 e3]^-1 per element (see the module docstring)."""
    e = wp.tid()
    a = triangles[e, 0]
    b = triangles[e, 1]
    c = triangles[e, 2]
    s1 = surface[b] - surface[a]
    s2 = surface[c] - surface[a]
    n = wp.normalize(wp.cross(s1, s2))
    t1 = flat_nodes[b] - flat_nodes[a]
    t2 = flat_nodes[c] - flat_nodes[a]
    zero = wp.float64(0.0)
    S = wp.matrix_from_cols(s1, s2, n)
    T = wp.matrix_from_cols(
        vec3d(t1[0], t1[1], zero),
        vec3d(t2[0], t2[1], zero),
        vec3d(zero, zero, wp.float64(1.0)),
    )
    F0[e] = S * wp.inverse(T)


def template_prestrain_numpy(surface, template, triangles) -> np.ndarray:
    """The same F0 in NumPy, for checking: (E, 3, 3)."""
    surface = np.asarray(surface, dtype=float)
    template = np.asarray(template, dtype=float)
    tri = np.asarray(triangles, dtype=int)
    s1 = surface[tri[:, 1]] - surface[tri[:, 0]]
    s2 = surface[tri[:, 2]] - surface[tri[:, 0]]
    n = np.cross(s1, s2)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    t1 = template[tri[:, 1]] - template[tri[:, 0]]
    t2 = template[tri[:, 2]] - template[tri[:, 0]]
    E = len(tri)
    S = np.stack([s1, s2, n], axis=2)
    T = np.zeros((E, 3, 3))
    T[:, :2, 0] = t1
    T[:, :2, 1] = t2
    T[:, 2, 2] = 1.0
    return S @ np.linalg.inv(T)


def check_triangles(surface, template, triangles, rel_area: float = 1e-12) -> None:
    """Refuse a degenerate triangle on either side, or a template triangle
    turned the other way from the surface's (det F0 < 0)."""
    surface = np.asarray(surface, dtype=float)
    template = np.asarray(template, dtype=float)
    tri = np.asarray(triangles, dtype=int)
    s1 = surface[tri[:, 1]] - surface[tri[:, 0]]
    s2 = surface[tri[:, 2]] - surface[tri[:, 0]]
    area_s = 0.5 * np.linalg.norm(np.cross(s1, s2), axis=1)
    t1 = template[tri[:, 1]] - template[tri[:, 0]]
    t2 = template[tri[:, 2]] - template[tri[:, 0]]
    area_t = 0.5 * (t1[:, 0] * t2[:, 1] - t1[:, 1] * t2[:, 0])  # signed, +e3
    scale_s = np.maximum(np.einsum("ij,ij->i", s1, s1), np.einsum("ij,ij->i", s2, s2))
    scale_t = np.maximum(np.einsum("ij,ij->i", t1, t1), np.einsum("ij,ij->i", t2, t2))
    bad = np.flatnonzero(area_s <= rel_area * scale_s)
    if bad.size:
        raise ValueError(f"degenerate surface triangle(s) at element(s) {bad.tolist()} (zero-based)")
    bad = np.flatnonzero(np.abs(area_t) <= rel_area * scale_t)
    if bad.size:
        raise ValueError(f"degenerate template triangle(s) at element(s) {bad.tolist()} (zero-based)")
    bad = np.flatnonzero(area_t < 0)
    if bad.size:
        raise ValueError(
            f"template triangle(s) at element(s) {bad.tolist()} (zero-based) are turned the other way from the "
            "surface's: list the template's nodes counterclockwise in the order of the surface's connectivity"
        )


def template_prestrain(surface, template, triangles, device=None, check: bool = True) -> wp.array:
    """F0 per element from the Warp kernel, as a (E,) array of mat33d.

    Args:
        surface: (N, 3) node positions of the 3D tri3 mesh, a NumPy array or
            a Warp array of vec3d (which may require a gradient).
        template: (N, 2) node positions in the flat template, a NumPy array
            or a Warp array of vec2d (which may require a gradient).
        triangles: (E, 3) zero-based connectivity, as the surface's.
        device: Warp device; that of a Warp input otherwise.
        check: refuse degenerate or flipped triangles (`check_triangles`);
            only for NumPy inputs.

    The launch passes all three arrays as inputs and F0 as its output, so
    it can sit on a `wp.Tape`: F0 has `requires_grad` when either point
    array has.
    """
    arrays = [a for a in (surface, template) if isinstance(a, wp.array)]
    if device is None and arrays:
        device = arrays[0].device
    if check and not arrays:
        check_triangles(surface, template, triangles)
    if not isinstance(surface, wp.array):
        surface = wp.array(np.asarray(surface, dtype=float), dtype=vec3d, device=device)
    if not isinstance(template, wp.array):
        template = wp.array(np.asarray(template, dtype=float), dtype=vec2d, device=device)
    if not isinstance(triangles, wp.array):
        triangles = wp.array(np.asarray(triangles, dtype=np.int32), dtype=wp.int32, device=device)
    grad = surface.requires_grad or template.requires_grad
    F0 = wp.zeros(triangles.shape[0], dtype=mat33d, device=device, requires_grad=grad)
    wp.launch(
        template_prestrain_kernel,
        dim=triangles.shape[0],
        inputs=[surface, template, triangles],
        outputs=[F0],
        device=device,
    )
    return F0


def element_data_xml(F0, name: str, elem_set: str, indent: str = "\t\t") -> str:
    """F0 as FEBio reads it: <ElementData name elem_set data_type="mat3">,
    one <e lid> per element, nine numbers row by row (FEParamMat3d)."""
    F0 = np.asarray(F0.numpy() if isinstance(F0, wp.array) else F0, dtype=float).reshape(-1, 3, 3)
    rows = [
        f'{indent}\t<e lid="{i + 1}">' + ",".join(f"{v:.17g}" for v in F.ravel()) + "</e>" for i, F in enumerate(F0)
    ]
    return (
        f'{indent}<ElementData name="{name}" elem_set="{elem_set}" data_type="mat3">\n'
        + "\n".join(rows)
        + f"\n{indent}</ElementData>"
    )
