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
    left out   the zero blocks of a far point and of a point without a facet
               are in no matrix: under every value it is the matrix with
               them at (0, 0), block for block, but for that zero block;
               None where no block is left (no facet found, all points far)
    guard      a point taken as far that has a nonzero block keeps its
               blocks: the matrix is unchanged, the count and a warning say so
    tangent    the closest-point form's two ways to evaluate its tangent
               (edge_sliding.TANGENTS) give the same matrix, bit for bit,
               under every value, and leave the gradients of the positions,
               the radius and the penalty alone
    run        the same run with either value (steps, iterations, states)
    gradients  the same adjoint gradient with either value, every parameter
    near       "near": the same matrix as "pairs", with no block added to it;
               the zero blocks it carries are U x U of every point with a
               facet that is not far, so they hold those of "neighbours";
               the solver "cudss-lazy" analyses them, asks for them only at
               a new analysis, and re-analyses less than with "neighbours";
               the system and the transpose hand them on; under a reduction
               the interface uses "neighbours"
"""

import pathlib
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401

from febio_warp.analysis.choices import DEFAULTS, FEBIO, FEBIO_WARP
from febio_warp.analysis.steps import build_system, chosen_linear_solver, run
from febio_warp.contact import pattern
from febio_warp.contact.edge_sliding import TANGENTS, EdgeSliding
from febio_warp.contact.edge_to_surface_sliding import EdgeToSurfaceSliding
from febio_warp.io import read_feb
from febio_warp.sensitivity import adjoint
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.solvers.linear import cudss_reuse
from febio_warp.solvers.linear.warp_linear import cudss_installed

INPUTS = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"
CASE = INPUTS / "es_e3_beam_on_tri3_plate.feb"
RING = INPUTS / "es_e8_ring_released_in_tube.feb"
SLIDE = INPUTS / "es_e5_beam_slid_tol_0p01.feb"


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
            for value in ("neighbours", "near"):
                with self.subTest(edge_contact=edge_contact, value=value):
                    system = build_system(
                        read_feb(CASE), device=DEVICE, edge_contact=edge_contact, contact_pattern=value
                    )
                    (term,) = [t for t in system.terms if isinstance(t, (EdgeSliding, EdgeToSurfaceSliding))]
                    self.assertEqual(term.pattern, value)

    def test_near_under_a_reduction_is_neighbours(self):
        self.assertEqual(pattern.effective("near", True), "neighbours")
        self.assertEqual(pattern.effective("near", False), "near")
        self.assertEqual(pattern.effective("pairs", True), "pairs")
        # E3 with a linear constraint boundary condition, which eliminates an unknown.
        condition = (
            '<bc type="linear constraint"><node>32</node><dof>z</dof><offset>0</offset>'
            "<child_dof><node>31</node><dof>z</dof><value>1</value></child_dof></bc></Boundary>"
        )
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "constrained.feb"
            path.write_text(CASE.read_text().replace("</Boundary>", condition, 1))
            model = read_feb(path)
        for edge_contact in ("febio", "closest"):
            with self.subTest(edge_contact=edge_contact):
                system = build_system(model, device=DEVICE, edge_contact=edge_contact, contact_pattern="near")
                self.assertIsNotNone(system.reduction)
                (term,) = [t for t in system.terms if isinstance(t, (EdgeSliding, EdgeToSurfaceSliding))]
                self.assertEqual(term.pattern, "neighbours")
                lines = []
                chosen_linear_solver(system, "direct", lines.append)
                self.assertTrue(any("adds fill" in line for line in lines), lines)
                self.assertTrue(any('use "neighbours"' in line for line in lines), lines)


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


class LeftOut(unittest.TestCase):
    """The placeholder entries of points that give no blocks: row and column
    -1, which warp.sparse leaves out."""

    @classmethod
    def setUpClass(cls):
        cls.cases = {form: converged(form) for form in ("febio", "closest")}
        # The way of the closest-point form that has entries for every point.
        cls.cases["closest"][1].tangent = "fifteen-pass"

    def matrix(self, term, value, distance=None):
        """The matrix under `value`, that with the placeholders at (0, 0), and their number."""
        free = wp.ones(term.n, dtype=wp.vec3d, device=DEVICE)
        term.pattern = "near"
        term.contact_matrix(free)  # builds the neighbour table
        kept = term._neighbours.distance
        build, at_zero, left_out = wp.sparse.bsr_from_triplets, [], []

        def both(nrow, ncol, rows, cols, vals, **options):
            r, c = rows.numpy(), cols.numpy()
            np.testing.assert_array_equal(r < 0, c < 0)
            self.assertFalse(vals.numpy()[r < 0].any())
            left_out.append(int((r < 0).sum()))
            moved = [wp.array(np.maximum(a, 0), dtype=wp.int32, device=DEVICE) for a in (r, c)]
            at_zero.append(build(nrow, ncol, *moved, vals, **options))
            return build(nrow, ncol, rows, cols, vals, **options)

        try:
            term.pattern = value
            if distance is not None:
                term._neighbours.distance = distance
            with mock.patch.object(wp.sparse, "bsr_from_triplets", both):
                K = term.contact_matrix(free)
        finally:
            term.pattern, term._neighbours.distance = "pairs", kept
        return K, (at_zero or [None])[0], sum(left_out)

    def test_the_matrix_with_them_at_zero_block_for_block(self):
        for form, (_, term, _) in self.cases.items():
            for value in pattern.VALUES:
                with self.subTest(form=form, value=value):
                    # distance 0: every point that does not press is far.
                    K, reference, left_out = self.matrix(term, value, 0.0)
                    if value != "pairs":
                        self.assertGreater(left_out, 0)
                    new, old = blocks(K), blocks(reference)
                    self.assertLessEqual(set(new), set(old))
                    self.assertLessEqual(set(old) - set(new), {(0, 0)})
                    self.assertFalse(old.get((0, 0), np.zeros(1)).any() and (0, 0) not in new)
                    scale = max(abs(v).max() for v in old.values())
                    for key, block in new.items():
                        np.testing.assert_allclose(block, old[key], rtol=0, atol=1e-14 * scale)

    def test_no_facet_found(self):
        """No point has a facet: no matrix, also where the closest-point form
        still reads gaps that press and so builds the entries."""
        for form, (_, term, _) in self.cases.items():
            if form == "febio":
                hold, name, none = term, "found", 0
            else:
                hold, name, none = term, "_face", wp.full(term.points, -1, dtype=wp.int32, device=DEVICE)
            for value in pattern.VALUES:
                with self.subTest(form=form, value=value), mock.patch.object(hold, name, none):
                    self.assertIsNone(self.matrix(term, value)[0] if form == "closest" else self.plain(term, value))
                    y = wp.zeros(term.n, dtype=wp.vec3d, device=DEVICE)
                    term.apply_own_tangent(wp.ones(term.n, dtype=wp.vec3d, device=DEVICE), y)
                    self.assertFalse(y.numpy().any())

    def plain(self, term, value):
        term.pattern = value
        try:
            return term.contact_matrix(wp.ones(term.n, dtype=wp.vec3d, device=DEVICE))
        finally:
            term.pattern = "pairs"

    def test_every_point_far(self):
        """FEBio's form with every node clear of the surface and far: "pairs"
        has its zero blocks, the other two no block, so no matrix, and the
        system's matrix is that without contact."""
        system, term, _ = self.cases["febio"]
        self.plain(term, "near")  # builds the neighbour table
        gap = wp.full(term.gap.shape[0], -10.0 * term._neighbours.distance, dtype=wp.float64, device=DEVICE)
        with mock.patch.object(term, "gap", gap):
            K = self.plain(term, "pairs")
            self.assertGreater(K.nnz_sync(), 0)
            self.assertFalse(K.values.numpy()[: K.nnz_sync()].any())
            for value in ("neighbours", "near"):
                with self.subTest(value=value):
                    self.assertIsNone(self.plain(term, value))
                    term.pattern = value
                    try:
                        A = system.constrained_matrix()
                    finally:
                        term.pattern = "pairs"
                    self.assertEqual(set(blocks(A)), set(blocks(system.constrained_matrix(with_contact=False))))


class Tangent(unittest.TestCase):
    """The ways to evaluate the closest-point form's tangent
    (edge_sliding.TANGENTS), on E3 and on a ring in a tube (E8)."""

    @classmethod
    def setUpClass(cls):
        cls.terms = {}
        for name, case in (("E3", CASE), ("E8", RING)):
            system = build_system(read_feb(case), device=DEVICE, beams="invariant", edge_contact="closest")
            run(system)
            (term,) = [t for t in system.terms if isinstance(t, EdgeSliding)]
            term.contact_matrix(wp.ones(term.n, dtype=wp.vec3d, device=DEVICE))
            cls.terms[name] = term

    def test_the_same_matrix_bit_for_bit(self):
        for name, term in self.terms.items():
            free = wp.ones(term.n, dtype=wp.vec3d, device=DEVICE)
            for value in pattern.VALUES:
                for distance in (None, 0.0):  # 0: every point that does not press is far
                    seen = {}
                    for tangent in TANGENTS:
                        term.pattern, term.tangent = "near", tangent
                        term.contact_matrix(free)  # builds the neighbour table
                        kept = term._neighbours.distance
                        term.pattern = value
                        if distance is not None:
                            term._neighbours.distance = distance
                        try:
                            K = term.contact_matrix(free)
                            dropped = pattern.STATS["dropped_points_last"] if value != "pairs" else 0
                            zeros = [np.stack([a.numpy() for a in f()]) for f in pattern.zero_blocks(K)]
                        finally:
                            term._neighbours.distance, term.pattern, term.tangent = kept, "pairs", TANGENTS[0]
                        seen[tangent] = (blocks(K), dropped, zeros)
                    want, dropped, zeros = seen["fifteen-pass"]
                    self.assertTrue(any(v.any() for v in want.values()))
                    for tangent in TANGENTS[:1]:
                        with self.subTest(case=name, value=value, distance=distance, tangent=tangent):
                            got, d, z = seen[tangent]
                            self.assertEqual(set(got), set(want))
                            for key in want:
                                np.testing.assert_array_equal(got[key], want[key])
                            self.assertEqual(d, dropped)
                            self.assertEqual(len(z), len(zeros))
                            for a, b in zip(z, zeros):
                                np.testing.assert_array_equal(a, b)

    def test_another_name_is_refused(self):
        term = self.terms["E3"]
        with mock.patch.object(term, "tangent", "fifteen"), self.assertRaisesRegex(ValueError, "tangent must be"):
            term.contact_matrix(wp.ones(term.n, dtype=wp.vec3d, device=DEVICE))

    def test_it_adds_to_no_gradient(self):
        term = self.terms["E3"]
        held = {"x": term.x, "radius": term.radius, "penalty": term.penalty}
        for tangent in TANGENTS:
            with self.subTest(tangent=tangent):
                term.tangent = tangent
                try:
                    for a in held.values():
                        a.grad.fill_(1.0)
                    term.contact_matrix(wp.ones(term.n, dtype=wp.vec3d, device=DEVICE))
                    for name, a in held.items():
                        np.testing.assert_array_equal(a.grad.numpy(), 1.0, err_msg=name)
                finally:
                    term.tangent = TANGENTS[0]
                    for a in held.values():
                        a.grad.zero_()


class Near(unittest.TestCase):
    """contact_pattern="near" on the matrices of a converged state of E3."""

    @classmethod
    def setUpClass(cls):
        cls.cases = {form: converged(form) for form in ("febio", "closest")}

    def matrices(self, term, *values):
        free = wp.ones(term.n, dtype=wp.vec3d, device=DEVICE)
        out = []
        for value in values:
            term.pattern = value
            out.append(term.contact_matrix(free))
        term.pattern = "pairs"
        return out

    def carried(self, K):
        """The set of blocks a matrix carries for a new analysis."""
        out = set()
        for blocks_of in pattern.zero_blocks(K):
            rows, cols = blocks_of()
            out |= set(zip(rows.numpy().tolist(), cols.numpy().tolist()))
        return out

    def test_same_matrix_and_the_blocks_it_carries(self):
        for form, (_, term, _) in self.cases.items():
            with self.subTest(form=form):
                pairs, wide, near = self.matrices(term, "pairs", "neighbours", "near")
                x = np.random.default_rng(1).standard_normal((pairs.nrow, 3))
                a, b = dense_product(pairs, x), dense_product(near, x)
                self.assertLessEqual(abs(a - b).max(), 1e-13 * abs(a).max())
                # Nothing is added to the matrix itself.
                self.assertLessEqual(set(blocks(near)), set(blocks(pairs)))
                self.assertEqual(pattern.zero_blocks(pairs), ())
                self.assertEqual(pattern.zero_blocks(wide), ())
                carried = self.carried(near)
                self.assertEqual(carried, {(c, r) for r, c in carried})  # what lets a transpose carry them
                self.assertLessEqual(set(blocks(wide)), carried | set(blocks(near)))

    def test_a_point_that_does_not_press_is_in_it(self):
        """With one point flagged as pressing and none as far, "neighbours"
        has the blocks of that point only, "near" those of every point with
        a facet."""
        _, term, _ = self.cases["closest"]
        self.matrices(term, "near")  # builds the neighbour table
        gap = term.data["gap"].numpy()
        face = term._face.numpy()
        flags = [
            wp.array(v.astype(np.int32), dtype=wp.int32, device=DEVICE)
            for v in ((gap < 0.0) & (np.arange(len(gap)) == np.flatnonzero(gap < 0.0)[0]), np.zeros(len(gap)))
        ]
        size = term._neighbours.nb_off.numpy()
        m = 2 + size[face + 1] - size[face]
        own_count = wp.full(len(face), 2, dtype=wp.int32, device=DEVICE)
        some, _ = term._neighbours._around(flags[0], term._face, term._pt_nodes, own_count)
        triplets = [wp.zeros(0, dtype=t, device=DEVICE) for t in (wp.int32, wp.int32, wp.mat33d)]
        _, zeros = term._neighbours.apply_near(*triplets, 225, flags[1], term._face, term._pt_nodes, own_count)
        every, _ = zeros()
        self.assertEqual(some.shape[0], int((m**2)[np.flatnonzero(gap < 0.0)[0]]))
        self.assertEqual(every.shape[0], int((m**2)[face >= 0].sum()))
        self.assertGreater(every.shape[0], some.shape[0])

    def test_a_later_update_does_not_change_them(self):
        """The interface refills its arrays at an update; a matrix made before keeps its own blocks."""
        _, term, _ = self.cases["closest"]
        (near,) = self.matrices(term, "near")
        before = self.carried(near)
        self.assertTrue(before)
        face = wp.clone(term._face)
        try:
            term._face.fill_(-1)
            self.assertEqual(self.carried(near), before)
        finally:
            wp.copy(term._face, face)

    def test_the_adjoint_solve_gets_them(self):
        system = build_system(read_feb(CASE), device=DEVICE, beams="invariant", contact_pattern="near")
        _, states = run(system, keep_states=True)
        with mock.patch.object(adjoint, "solve", wraps=adjoint.solve) as solve:
            adjoint.adjoint_solve(system, states[-1], np.ones((system.n, 3)))
        self.assertEqual(len(pattern.zero_blocks(solve.call_args.args[0])), 1)

    def test_the_system_and_the_transpose_hand_them_on(self):
        for form, (system, term, _) in self.cases.items():
            with self.subTest(form=form):
                term.pattern = "near"
                A = system.constrained_matrix()
                term.pattern = "pairs"
                self.assertEqual(len(pattern.zero_blocks(A)), 1)
                self.assertEqual(pattern.zero_blocks(system.constrained_matrix()), ())
                T = pattern.carry_zero_blocks([A], wp.sparse.bsr_transposed(A))
                self.assertEqual(self.carried(T), self.carried(A))

    @unittest.skipUnless(wp.get_device(DEVICE).is_cuda and cudss_installed(), "needs cuDSS on a CUDA device")
    def test_the_lazy_solver_analyses_them_and_only_then(self):
        for symmetric in (False, True):
            for form, (system, term, _) in self.cases.items():
                with self.subTest(form=form, symmetric=symmetric):
                    term.pattern = "near"
                    A = system.constrained_matrix()
                    term.pattern = "pairs"
                    calls = []
                    (zeros,) = A.zero_blocks
                    pattern.with_zero_blocks(A, (lambda f=zeros: calls.append(1) or f(),))
                    solver = cudss_reuse.LazyCudssSolver(A.nrow, A.values.device, symmetric=symmetric)
                    try:
                        solver._load(A)
                        solver._load(A)
                        self.assertEqual(len(calls), 1)
                        keys = {(int(k) // A.nrow, int(k) % A.nrow) for k in solver.keys.get()}
                        self.assertEqual(keys, set(blocks(A)) | self.carried(A))
                    finally:
                        solver.close()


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
                u_want = np.stack([s.displacement for s in want.states])
                for value in ("neighbours", "near"):
                    got = run(
                        build_system(
                            read_feb(CASE),
                            device=DEVICE,
                            beams="invariant",
                            edge_contact=edge_contact,
                            contact_pattern=value,
                        )
                    )
                    self.assertEqual(len(got.states), len(want.states))
                    u = np.stack([s.displacement for s in got.states])
                    self.assertLessEqual(abs(u - u_want).max(), 1e-10 * abs(u_want).max())

    @unittest.skipUnless(wp.get_device(DEVICE).is_cuda and cudss_installed(), "needs cuDSS on a CUDA device")
    def test_near_analyses_less(self):
        """ "cudss-lazy" on a beam slid along a plate (E5), closest-point
        form: points come into contact on the way, so "neighbours" needs a
        new analysis and "near" does not; the same states and iterations."""
        for dtype in ("float64", "float32"):
            with self.subTest(factor_dtype=dtype):
                seen = {}
                for value in ("neighbours", "near"):
                    system = build_system(
                        read_feb(SLIDE),
                        device=DEVICE,
                        beams="invariant",
                        edge_contact="closest",
                        contact_pattern=value,
                    )
                    cudss_reuse.reset()
                    extra = {} if dtype == "float64" else dict(factor_dtype=dtype, refine=1)
                    results = run(system, linear_solver="cudss-lazy", **extra)
                    u = np.stack([s.displacement for s in results.states])
                    seen[value] = (u, [s.iterations for s in results.states], cudss_reuse.STATS["analyses"])
                (u, iterations, few), (want, same, many) = seen["near"], seen["neighbours"]
                self.assertEqual(iterations, same)
                self.assertLessEqual(abs(u - want).max(), 1e-8 * abs(want).max())
                self.assertLess(few, many)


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

    def test_the_gradient_of_pairs(self):
        solvers = ["auto"]
        if wp.get_device(DEVICE).is_cuda and cudss_installed():
            solvers.append("cudss-lazy")
        for linear_solver in solvers:
            for edge_contact in ("febio", "closest"):
                with self.subTest(edge_contact=edge_contact, linear_solver=linear_solver):
                    want = self.gradients(edge_contact, "pairs", linear_solver)
                    self.assertTrue(any(abs(v).max() > 0.0 for v in want.values()), "a gradient that is not zero")
                    for value in ("neighbours", "near"):
                        got = self.gradients(edge_contact, value, linear_solver)
                        self.assertEqual(set(got), set(want))
                        for key in want:
                            scale = max(abs(want[key]).max(), 1e-300)
                            np.testing.assert_allclose(got[key], want[key], rtol=0.0, atol=1e-9 * scale, err_msg=key)


if __name__ == "__main__":
    unittest.main()
