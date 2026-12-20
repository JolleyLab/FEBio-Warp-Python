# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The run choice contact_pattern (contact/pattern.py): the block pattern of
an edge-to-surface sliding contact matrix, in both forms.

    values     "pairs" by default, in every preset; another value is refused
    exact      on a converged state of case E3 (a wire pressed onto a plate),
               the matrix on the "neighbours" pattern times random vectors
               equals that on the pairs' pattern, for FEBio's form and the
               closest-point form, with points dropped as far and without
    contains   every block of the pairs' pattern is in the "neighbours" one,
               and a pressing point's facet neighbours are there too
    guard      a point taken as far that has a nonzero block keeps its
               blocks: the matrix is unchanged, the count and a warning say so
    run        the same run with either value (steps, iterations, states)
    gradients  the same adjoint gradient with either value, every parameter
"""

import pathlib
import unittest
import warnings

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401

from febio_warp.analysis.choices import DEFAULTS, FEBIO, FEBIO_WARP
from febio_warp.analysis.steps import build_system, run
from febio_warp.contact import pattern
from febio_warp.contact.edge_sliding import EdgeSliding
from febio_warp.contact.edge_to_surface_sliding import EdgeToSurfaceSliding
from febio_warp.io import read_feb
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.solvers.linear.warp_linear import cudss_installed

INPUTS = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"
CASE = INPUTS / "es_e3_beam_on_tri3_plate.feb"


def converged(edge_contact):
    """A system of E3 after its run, and its edge contact term."""
    system = build_system(read_feb(CASE), device=DEVICE, beams="invariant", edge_contact=edge_contact)
    results = run(system)
    (term,) = [t for t in system.terms if isinstance(t, (EdgeSliding, EdgeToSurfaceSliding))]
    return system, term, results


def dense_product(K, x):
    y = wp.zeros(K.nrow, dtype=wp.vec3d, device=DEVICE)
    wp.sparse.bsr_mv(K, wp.array(x, dtype=wp.vec3d, device=DEVICE), y, beta=0.0)
    return y.numpy()


def blocks(K):
    nnz = K.nnz_sync()
    rows = K.uncompress_rows().numpy()[:nnz]
    cols = K.columns.numpy()[:nnz]
    vals = K.values.numpy()[:nnz]
    return {(int(r), int(c)): v for r, c, v in zip(rows, cols, vals)}


class Values(unittest.TestCase):
    def test_pairs_everywhere(self):
        self.assertEqual((DEFAULTS["contact_pattern"], FEBIO["contact_pattern"]), ("pairs", "pairs"))
        self.assertEqual(FEBIO_WARP["contact_pattern"], "pairs")
        with self.assertRaises(ValueError):
            build_system(read_feb(CASE), device=DEVICE, contact_pattern="union")

    def test_the_terms_get_it(self):
        for edge_contact in ("febio", "closest"):
            system = build_system(
                read_feb(CASE), device=DEVICE, edge_contact=edge_contact, contact_pattern="neighbours"
            )
            (term,) = [t for t in system.terms if isinstance(t, (EdgeSliding, EdgeToSurfaceSliding))]
            self.assertEqual(term.pattern, "neighbours")


class Exact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {form: converged(form) for form in ("febio", "closest")}

    def matrices(self, term, distance=None):
        free = wp.ones(term.n, dtype=wp.vec3d, device=DEVICE)
        term.pattern = "pairs"
        stock = term.contact_matrix(free)
        term.pattern = "neighbours"
        term.contact_matrix(free)  # builds the neighbour table
        if not hasattr(term, "mean_edge"):
            term.mean_edge = term._neighbours.distance
        term._neighbours.distance = term.mean_edge if distance is None else distance
        pattern.STATS["kept_nonzero_far"] = 0  # counted from here on
        wide = term.contact_matrix(free)
        term.pattern = "pairs"
        return stock, wide

    def check_same_matrix(self, stock, wide):
        rng = np.random.default_rng(0)
        for _ in range(3):
            x = rng.standard_normal((stock.nrow, 3))
            a, b = dense_product(stock, x), dense_product(wide, x)
            self.assertLessEqual(abs(a - b).max(), 1e-13 * abs(a).max())

    def test_same_matrix_and_a_wider_pattern(self):
        for form, (_, term, _) in self.cases.items():
            for distance in (None, 0.0):  # a mean facet edge; every point not pressing as far
                with self.subTest(form=form, distance=distance):
                    pattern.STATS.update(added_blocks_last=0, dropped_points_last=0, kept_nonzero_far=0)
                    stock, wide = self.matrices(term, distance)
                    self.assertGreater(pattern.STATS["added_blocks_last"], 0)
                    if distance == 0.0:
                        self.assertGreater(pattern.STATS["dropped_points_last"], 0)
                    self.assertEqual(pattern.STATS["kept_nonzero_far"], 0)
                    self.check_same_matrix(stock, wide)
                    nonzero = {k for k, v in blocks(stock).items() if abs(v).max() > 0.0}
                    self.assertTrue(nonzero <= set(blocks(wide)))
                    self.assertGreater(len(blocks(wide)), len(nonzero))

    def test_a_far_point_with_a_nonzero_block_keeps_it(self):
        """The guard: a distance below every gap takes the pressing points as
        far too; their blocks are not zero, so they are kept, counted and
        warned about once. The matrix is the same."""
        for form, (_, term, _) in self.cases.items():
            with self.subTest(form=form):
                pattern.STATS["kept_nonzero_far"] = 0
                if term._neighbours is not None:
                    term._neighbours.warned = False
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    # Far: gap < -distance (FEBio's form), gap > distance (closest): all points.
                    stock, wide = self.matrices(term, -1e9)
                self.assertGreater(pattern.STATS["kept_nonzero_far"], 0)
                self.assertTrue(any("nonzero block" in str(w.message) for w in caught))
                self.check_same_matrix(stock, wide)


class Table(unittest.TestCase):
    def test_neighbour_table(self):
        # Four triangles in a strip: 0-1-2, 1-2-3, 2-3-4, 3-4-5.
        facets = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]])
        offsets, nodes = pattern.neighbour_table(facets)
        near = [list(nodes[offsets[f] : offsets[f + 1]]) for f in range(4)]
        self.assertEqual(near[0], [0, 1, 2, 3, 4])  # facets 0, 1, 2 share a node with 0
        self.assertEqual(near[3], [1, 2, 3, 4, 5])
        quads = np.array([[0, 1, 2, -1]])
        offsets, nodes = pattern.neighbour_table(quads)
        self.assertEqual(list(nodes), [0, 1, 2])


class Run(unittest.TestCase):
    def test_same_run(self):
        for edge_contact in ("febio", "closest"):
            with self.subTest(edge_contact=edge_contact):
                want = run(build_system(read_feb(CASE), device=DEVICE, beams="invariant", edge_contact=edge_contact))
                got = run(
                    build_system(
                        read_feb(CASE),
                        device=DEVICE,
                        beams="invariant",
                        edge_contact=edge_contact,
                        contact_pattern="neighbours",
                    )
                )
                self.assertEqual(len(got.states), len(want.states))
                u = np.stack([s.displacement for s in got.states])
                u_want = np.stack([s.displacement for s in want.states])
                self.assertLessEqual(abs(u - u_want).max(), 1e-10 * abs(u_want).max())


class Gradients(unittest.TestCase):
    """The adjoint gradient (sensitivity/adjoint.py, parameter_gradient) of a
    fixed random weighting of the end displacement of E3 is the same with
    either pattern: the adjoint solves with the transpose of the same matrix,
    only stored on a wider pattern. Every parameter array of the system, for
    FEBio's form and the closest-point form. That the gradient of the pairs'
    pattern is right is checked against differences elsewhere
    (test_edge_to_surface_sliding.py, TestGradients; test_edge_contact_choice.py).
    With cuDSS on a CUDA device also with the linear solver "cudss-lazy", the
    one the wider pattern is for (the linear preset fp64-lazy)."""

    def gradients(self, edge_contact, contact_pattern, linear_solver):
        system = build_system(
            read_feb(CASE), device=DEVICE, beams="invariant", edge_contact=edge_contact, contact_pattern=contact_pattern
        )
        _, states = run(system, keep_states=True, linear_solver=linear_solver)
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        gradients, _ = parameter_gradient(system, states[-1], weights, linear_solver=linear_solver)
        return {key: np.asarray(value) for key, value in gradients.items()}

    def test_neighbours_gives_the_gradient_of_pairs(self):
        solvers = ["auto"]
        if wp.get_device(DEVICE).is_cuda and cudss_installed():
            solvers.append("cudss-lazy")
        for linear_solver in solvers:
            for edge_contact in ("febio", "closest"):
                with self.subTest(edge_contact=edge_contact, linear_solver=linear_solver):
                    want = self.gradients(edge_contact, "pairs", linear_solver)
                    got = self.gradients(edge_contact, "neighbours", linear_solver)
                    self.assertEqual(set(got), set(want))
                    self.assertTrue(any(abs(v).max() > 0.0 for v in want.values()), "a gradient that is not zero")
                    for key in want:
                        scale = max(abs(want[key]).max(), 1e-300)
                        np.testing.assert_allclose(got[key], want[key], rtol=0.0, atol=1e-9 * scale, err_msg=key)


if __name__ == "__main__":
    unittest.main()
