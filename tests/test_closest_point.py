# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's closest point projection on tri3 surfaces (contact/closest_point.py).

`search` is compared with a NumPy port of FEClosestPointProjection::Project
and ProjectSpecial (FECore/FEClosestPointProjection.cpp at `e4df3f8`, with
`project2tri` of FESurface.cpp), written from the C++. Two tri3 surfaces of
9 x 9 nodes, jittered: one wavy, one with a ridge, so that the special cases
(neighbor facets, an interior edge, the nearest node) are reached. Each
surface is placed by a reference position and a displacement, and its nodes
are mapped to scattered entries of the model, as a surface of a model is.

Both forms of the search: a point (`exclude` -1), with radius 0 as `sticky`
and `tied` call it; and a node of the surface itself (`exclude` that node's
entry), which skips the node and the nodes of its facets, with a radius 0,
0.4 and 0.15. With the special cases on and off. The facet must be FEBio's,
or another facet that gives the same point (a point on an edge or a node
shared by two facets, where the order of the loops chooses), and the point
and (r, s) agree to 1e-12. The port does not cover quad4, whose projection
`anchored.py` has used against FEBio since the sticky and tied cases.
"""

import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.contact.closest_point import facet_table, search, surface_tables

vec3d = wp.vec3d
TOL = 0.01


@wp.kernel
def _search(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    points: wp.array(dtype=vec3d),
    exclude: wp.array(dtype=wp.int32),
    radius: wp.float64,
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    star_start: wp.array(dtype=wp.int32),
    star_facet: wp.array(dtype=wp.int32),
    interior_edge: wp.array(dtype=wp.vec4i),
    on_boundary: wp.array(dtype=wp.int32),
    tol: wp.float64,
    special: int,
    facet: wp.array(dtype=wp.int32),
    q: wp.array(dtype=vec3d),
    r: wp.array(dtype=wp.float64),
    s: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    f, qi, ri, si = search(
        X, u, points[i], exclude[i], radius, nodes, facets, star_start, star_facet, interior_edge, on_boundary, tol,
        special,
    )  # fmt: skip
    facet[i] = f
    q[i] = qi
    r[i] = ri
    s[i] = si


def _project_tri(y, x):
    """project2tri: x dropped on the facet's plane, and its (r, s)."""
    e1, e2 = y[1] - y[0], y[2] - y[0]
    n = np.cross(e1, e2)
    n = n / np.linalg.norm(n)
    q = x - n * np.dot(x - y[0], n)
    g00, g01, g11 = e1 @ e1, e1 @ e2, e2 @ e2
    d = g00 * g11 - g01 * g01
    t = q - y[0]
    return q, t @ (e1 * (g11 / d) - e2 * (g01 / d)), t @ (e2 * (g00 / d) - e1 * (g01 / d))


def _inside(r, s, tol):
    return r >= -tol and s >= -tol and r + s <= 1 + tol


class _Port:
    """FEClosestPointProjection::Project(nodeIndex) and ProjectSpecial for
    tri3, special cases as given, the boundary not projected on."""

    def __init__(self, points, tris):
        self.P, self.T = points, tris
        self.star = [[] for _ in points]
        for f, t in enumerate(tris):
            for n in t:
                self.star[n].append(f)

    def _shared(self, f, k):
        a, b = self.T[f][k], self.T[f][(k + 1) % 3]
        return any(g != f and a in self.T[g] and b in self.T[g] for g in self.star[a])

    def _patch(self, m, x, tol):
        best, d2min = None, 0.0
        for f in self.star[m]:
            q, r, s = _project_tri(self.P[self.T[f]], x)
            d2 = (q - x) @ (q - x)
            if _inside(r, s, tol) and (best is None or d2 < d2min):
                best, d2min = (f, q, r, s), d2
        return best

    def project(self, x, node, radius, tol, special):
        m, d2min = -1, 0.0
        for i in range(len(self.P)):
            if node is not None and i == node:
                continue
            d2 = (self.P[i] - x) @ (self.P[i] - x)
            if radius == 0 or d2 <= radius * radius:
                if node is not None and any(node in self.T[f] for f in self.star[i]):
                    continue
                if m == -1 or d2 < d2min:
                    m, d2min = i, d2
        if m == -1:
            return None
        best = self._patch(m, x, tol)
        if best is not None or not special:
            return best
        rm = self.P[m]
        D2, found = (x - rm) @ (x - rm), None
        for f in self.star[m]:  # the facets at the nodes of the facets at m
            for mj in self.T[f]:
                for g in self.star[mj]:
                    q, r, s = _project_tri(self.P[self.T[g]], x)
                    if _inside(r, s, tol) and (x - q) @ (x - q) < D2:
                        found, D2 = (g, q, r, s), (x - q) @ (x - q)
        if found:
            return found
        for f in self.star[m]:  # an interior edge at m, met between its ends
            for k in range(3):
                n1, n2 = self.T[f][k], self.T[f][(k + 1) % 3]
                if self._shared(f, k) and m in (n1, n2):
                    p0, e = self.P[n1], self.P[n2] - self.P[n1]
                    if e @ e == 0:
                        continue
                    lam = (e @ (x - p0)) / (e @ e)
                    if 0 <= lam <= 1:
                        q, r, s = _project_tri(self.P[self.T[f]], p0 + e * lam)
                        if _inside(r, s, tol) and (x - q) @ (x - q) < D2:
                            found, D2 = (f, q, r, s), (x - q) @ (x - q)
        if found:
            return found
        for f in self.star[m]:  # the nearest node, unless it is on the boundary
            for k in range(3):
                if not self._shared(f, k) and m in (self.T[f][k], self.T[f][(k + 1) % 3]):
                    return None
        return (self.star[m][0], rm, 0.0, 0.0) if self.star[m] else None


def _surface(kind, n, rng):
    g = np.linspace(0, 1, n)
    xx, yy = np.meshgrid(g, g, indexing="ij")
    xx = xx + rng.uniform(-0.2, 0.2, xx.shape) / n
    yy = yy + rng.uniform(-0.2, 0.2, yy.shape) / n
    if kind == "wavy":
        z = 0.15 * np.sin(5 * xx) * np.cos(4 * yy)
    else:
        z = 1.5 * np.abs(xx - 0.5) + 0.3 * np.abs(yy - 0.45)
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            tris += [[a, b, c], [a, c, d]] if (i + j) % 2 else [[a, b, d], [b, c, d]]
    return np.stack([xx, yy, z], -1).reshape(-1, 3), np.array(tris)


class TestSearchTri3(unittest.TestCase):
    def check(self, kind):
        rng = np.random.default_rng(7 if kind == "wavy" else 8)
        P, T = _surface(kind, 9, rng)
        N = len(P)
        entry = rng.permutation(N + 5)[:N].astype(np.int32)  # surface node k is entry[k] of the model
        X = np.zeros((N + 5, 3))
        U = rng.normal(0, 0.05, (N + 5, 3))
        X[entry] = P - U[entry]
        table = facet_table([list(t) for t in T], np.arange(N, dtype=np.int32))
        tables = surface_tables(table, N)
        port = _Port(P, T)
        free = np.column_stack(
            [rng.uniform(-0.25, 1.25, 300), rng.uniform(-0.25, 1.25, 300), rng.uniform(-0.4, 1.2, 300)]
        )
        on = dict(device=DEVICE)
        model = [wp.array(X, dtype=vec3d, **on), wp.array(U, dtype=vec3d, **on)]
        surface = [wp.array(entry, dtype=wp.int32, **on), wp.array(table, dtype=wp.vec4i, **on)]
        surface += [wp.array(a, dtype=d, **on) for a, d in zip(tables, (wp.int32, wp.int32, wp.vec4i, wp.int32))]
        found = 0
        for label, points, node, radius in (
            ("point", free, np.full(len(free), -1), 0.0),
            ("node", P, np.arange(N), 0.0),
            ("node, radius 0.4", P, np.arange(N), 0.4),
            ("node, radius 0.15", P, np.arange(N), 0.15),
        ):
            for special in (1, 0):
                exclude = np.where(node >= 0, entry[np.clip(node, 0, N - 1)], -1).astype(np.int32)
                n = len(points)
                out = [wp.zeros(n, dtype=d, **on) for d in (wp.int32, vec3d, wp.float64, wp.float64)]
                inputs = [model[0], model[1], wp.array(points, dtype=vec3d, **on), wp.array(exclude, **on)]
                inputs += [wp.float64(radius), *surface, wp.float64(TOL), special]
                wp.launch(_search, dim=n, inputs=inputs, outputs=out, **on)
                F, Q, R, S = (a.numpy() for a in out)
                for i in range(n):
                    with self.subTest(form=label, special=special, point=i):
                        ref = port.project(points[i], int(node[i]) if node[i] >= 0 else None, radius, TOL, special)
                        if ref is None:
                            self.assertEqual(F[i], -1)
                            continue
                        found += 1
                        self.assertGreaterEqual(F[i], 0)
                        np.testing.assert_allclose(Q[i], ref[1], rtol=0, atol=1e-12)
                        if F[i] == ref[0]:
                            np.testing.assert_allclose([R[i], S[i]], ref[2:], rtol=0, atol=1e-12)
        self.assertGreater(found, 300)  # 358 and 504 of the 2400

    def test_wavy(self):
        self.check("wavy")

    def test_ridge(self):
        self.check("ridge")


if __name__ == "__main__":
    unittest.main()
