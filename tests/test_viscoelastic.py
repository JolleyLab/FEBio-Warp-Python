# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""History at the integration points, with FEBio's "viscoelastic" material
(materials/history.py, materials/viscoelastic.py, elements/brick_domain.py).

FEBio counterpart: FEViscoElasticMaterial and FEViscoElasticMaterialPoint.

Against FEBio (4.13.0 at e4df3f8) on four inputs of references/small_problems:

    ve_neo_hookean_point   one hex8 under a prescribed deformation that is
                           ramped on and then held, two relaxation terms:
                           stress and tangent at ten states
    ve_three_terms_point   around "isotropic elastic", the deformation taken
                           most of the way back, terms 1 and 3 in use
    ve_block_relax         12 hex8, one end fixed, the other moved and held
    ve_block_creep         the same block under a force that is held
    ve_block_creep_cut     four times the force with FEBio's time stepper
                           and six reformations allowed: FEBio fails two
                           time steps and cuts them

Of the suite's inputs with this material, ma06 runs and is compared in
tests/test_febio_suite.py.

Without FEBio: the update against a NumPy transcription of FEBio's
recurrence; a time step of size zero; the limits in which the material is
its child; a hold that is exact for any step size; tape gradients of the
update with respect to the parameters, the deformation and the committed
history; the tangent of a run against differences of its residual; an
attempt that is dropped; a converged State evaluated again; a restart; what
the binding reads and refuses; and that the adjoint of one state and
`equilibrate` refuse a part with history. Gradients through the history of
a run are in tests/test_history_adjoint.py.
"""

import hashlib
import itertools
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.restart import equilibrate
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.coloring import check_tangent
from febio_warp.assembly.system import SolveError, State
from febio_warp.io import read_feb
from febio_warp.materials import model as api
from febio_warp.materials.conformance import sample_states
from febio_warp.materials.febio import NOT_SUPPORTED, bind_material
from febio_warp.materials.history import has_history, integrate, make_point_kernel
from febio_warp.materials.viscoelastic import viscoelastic
from febio_warp.model import Record
from febio_warp.sensitivity.adjoint import parameter_gradient

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))
POINT_CASES = ("ve_neo_hookean_point", "ve_three_terms_point")

CHILD = dict(E=10.0, v=0.3)
#: g0, and (g, t) of three terms, all in use.
TERMS = dict(g0=0.4, g1=0.3, g2=0.2, g3=0.1, t1=0.05, t2=0.4, t3=3.0)


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def record_of(ref, first):
    rec = next(r for r in ref["records"] if r["data"][0] == first)
    return np.array(rec["times"]), np.array(rec["values"])


def material(children, type_="viscoelastic"):
    return Record("material", attrs={"id": "1", "name": "m", "type": type_}, children=children)


def neo_hookean(E=10.0, v=0.3):
    return Record("elastic", attrs={"type": "neo-Hookean"}, children=[Record("E", value=E), Record("v", value=v)])


def build(terms=3, **own):
    child = api.get("neo_hookean")
    model = viscoelastic(child, terms)
    values = {k: v for k, v in TERMS.items() if k in model.param_names} | own
    return child, model, {**values, **{f"elastic.{k}": v for k, v in CHILD.items()}}


def child_tangent(model, params, F):
    """The 6x6 spatial tangent of the child at each F: the model with g0 = 1
    and no relaxation term is its child."""
    plain = {**params, "g0": 1.0, **{k: 0.0 for k in params if k[0] == "g" and k != "g0"}}
    return np.array([integrate(model, f[None], [1.0], plain, device=DEVICE)[1][0] for f in np.asarray(F)])


def voigt(sigma):
    return np.array([[s[i, j] for i, j in VOIGT] for s in sigma])


def path(steps=12, seed=3):
    """A deformation history that goes out, turns and comes part of the way
    back, at uneven time steps."""
    rng = np.random.default_rng(seed)
    A, B = 0.25 * rng.standard_normal((2, 3, 3))
    s = np.linspace(0.0, 1.0, steps + 1)[1:]
    F = np.eye(3) + np.sin(2.2 * s)[:, None, None] * A + (s**2)[:, None, None] * B
    times = np.cumsum(rng.uniform(0.02, 0.2, steps))
    return F, times


def febio_recurrence(child, child_params, own, terms, F_path, times):
    """FEViscoElasticMaterial::Stress, transcribed in NumPy: the stress, the
    factor of the tangent, and the point data after each time step."""
    se = api.evaluate(child, F_path, child_params, device=DEVICE)["cauchy"]
    Sep, Hp = np.zeros((3, 3)), np.zeros((terms, 3, 3))
    before, out, factors, states = 0.0, [], [], []
    for F, s, time in zip(F_path, se, times, strict=True):
        dt = time - before
        J, Fi = np.linalg.det(F), np.linalg.inv(F)
        Se = J * Fi @ s @ Fi.T
        S, f, H = own["g0"] * Se, own["g0"], np.zeros_like(Hp)
        for i in range(terms):
            g, t = own[f"g{i + 1}"], own[f"t{i + 1}"]
            a = np.exp(-dt / t)
            h = (1 - a) / (dt / t)
            H[i] = Hp[i] * a + (Se - Sep) * h
            S, f = S + g * H[i], f + g * h
        out.append(F @ S @ F.T / J)
        factors.append(f)
        Sep, Hp, before = Se, H, time
        states.append(np.concatenate([[m[i, j] for i, j in VOIGT] for m in (Se, *H)]))
    return np.array(out), np.array(factors), np.array(states)


class UpdateTests(unittest.TestCase):
    """The update function of the model, at one material point."""

    def test_it_is_febios_recurrence(self):
        child, model, params = build()
        F, times = path()
        sigma, c, state = integrate(model, F, times, params, device=DEVICE)
        expected, factor, expected_state = febio_recurrence(child, CHILD, params, 3, F, times)
        np.testing.assert_allclose(sigma, expected, rtol=0, atol=1e-13 * abs(expected).max())
        np.testing.assert_allclose(state, expected_state, rtol=0, atol=1e-13 * abs(expected_state).max())
        # The tangent is the child's times g0 + sum g_i h_i.
        child_c = child_tangent(model, params, F)
        np.testing.assert_allclose(c, factor[:, None, None] * child_c, rtol=0, atol=1e-12 * abs(child_c).max())
        self.assertTrue(has_history(model))
        self.assertIs(viscoelastic(child, 3), model)  # one model per child and number of terms

    def test_a_time_step_of_size_zero(self):
        """FEBio returns zero stress and the child's tangent, and leaves the
        point data alone."""
        child, model, params = build()
        F, times = path(steps=3)
        _, _, state = integrate(model, F, times, params, device=DEVICE)
        sigma, c, after = integrate(model, [F[0], F[1], F[2], F[2]], [*times, times[-1]], params, device=DEVICE)
        np.testing.assert_array_equal(sigma[-1], 0.0)
        np.testing.assert_array_equal(after[-1], state[-1])
        np.testing.assert_allclose(c[-1], child_tangent(model, params, F[2:3])[0], rtol=1e-14, atol=1e-14)

    def test_where_it_is_its_child(self):
        child, model, params = build()
        F, times = path()
        elastic = api.evaluate(child, F, CHILD, device=DEVICE)["cauchy"]
        # No relaxation term: g0 times the child.
        sigma, _, _ = integrate(model, F, times, {**params, "g1": 0.0, "g2": 0.0, "g3": 0.0}, device=DEVICE)
        np.testing.assert_allclose(sigma, 0.4 * elastic, rtol=0, atol=1e-14 * abs(elastic).max())
        # Relaxation times far beyond the path: next to nothing relaxes, and
        # the stress is (g0 + sum g_i) times the child, to the ratio of the
        # length of the path to the times.
        slow = {**params, "t1": 1e6, "t2": 1e6, "t3": 1e6}
        sigma, _, _ = integrate(model, F, times, slow, device=DEVICE)
        np.testing.assert_allclose(sigma, 1.0 * elastic, rtol=0, atol=1e-5 * abs(elastic).max())
        # Relaxation times far below the time steps: the terms have relaxed.
        fast = {**params, "t1": 1e-9, "t2": 1e-9, "t3": 1e-9}
        sigma, _, _ = integrate(model, F, times, fast, device=DEVICE)
        np.testing.assert_allclose(sigma, 0.4 * elastic, rtol=0, atol=1e-7 * abs(elastic).max())

    def test_a_hold_does_not_depend_on_the_step_size(self):
        """While the deformation stands still the recurrence is
        H <- exp(-dt / t) H, which is exact for any dt: a hold taken in one
        time step ends where the same hold in 200 does."""
        _, model, params = build()
        F, times = path(steps=4)
        end = times[-1] + 1.5
        one = integrate(model, [*F, F[-1]], [*times, end], params, device=DEVICE)
        fine = np.linspace(times[-1], end, 201)[1:]
        many = integrate(model, [*F, *([F[-1]] * 200)], [*times, *fine], params, device=DEVICE)
        np.testing.assert_allclose(one[0][-1], many[0][-1], rtol=0, atol=1e-13 * abs(one[0]).max())
        # The internal variables agree; the stored elastic stress is the same by construction.
        np.testing.assert_allclose(one[2][-1], many[2][-1], rtol=0, atol=1e-13 * abs(one[2]).max())
        self.assertLess(abs(one[0][-1]).max(), 0.9 * abs(one[0][-2]).max())  # and it did relax

    def test_three_terms_are_the_first_three_of_six(self):
        """The model keeps the terms up to the last in use; the others add
        nothing in FEBio either."""
        _, three, params = build()
        _, six, _ = build(terms=6)
        F, times = path()
        a = integrate(three, F, times, params, device=DEVICE)
        padded = {**params, "g4": 0.0, "g5": 0.0, "g6": 0.0, "t4": 1.0, "t5": 1.0, "t6": 1.0}
        b = integrate(six, F, times, padded, device=DEVICE)
        np.testing.assert_allclose(a[0], b[0], rtol=0, atol=1e-14 * abs(a[0]).max())
        np.testing.assert_allclose(a[1], b[1], rtol=0, atol=1e-14 * abs(a[1]).max())
        np.testing.assert_array_equal(a[2], b[2][:, :24])

    def test_tape_gradients_of_the_update(self):
        """One update on a tape: a weighted sum of the stress and of the
        trial history, differentiated with respect to the parameters, the
        deformation gradient and the committed history, against central
        differences. These are the derivatives a reverse sweep over the
        steps of a run will carry (docs/design/nitinol.md, section 5)."""
        _, model, params = build()
        F_path, times = path(steps=3)
        _, _, states = integrate(model, F_path, times, params, device=DEVICE)
        rng = np.random.default_rng(5)
        ws, wq = rng.standard_normal((3, 3)), rng.standard_normal(model.state_size)
        kernel = make_point_kernel(model)
        pvec, svec = model.param_vector(wp.float64), model.state_vector()
        mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float64)
        names = model.param_names
        dt = 0.07

        def arrays(p, F, q, grad):
            make = lambda values, dtype: wp.array(values, dtype=dtype, device=DEVICE, requires_grad=grad)
            return (
                make(np.asarray(F)[None], wp.mat33d),
                wp.array(model.pack_geometry(1), dtype=model.geometry_vector(wp.float64), device=DEVICE),
                make([pvec(*p)], pvec),
                make(np.asarray(q)[None], svec),
            )

        def evaluate(p, F, q, grad=False):
            Fa, g, pa, qa = arrays(p, F, q, grad)
            out = dict(device=DEVICE, requires_grad=grad)
            sigma, c, trial = wp.zeros(1, dtype=wp.mat33d, **out), wp.zeros(1, dtype=mat66, **out), None
            trial = wp.zeros(1, dtype=svec, **out)
            wp.launch(kernel, dim=1, inputs=[Fa, g, pa, qa, dt], outputs=[sigma, c, trial], device=DEVICE)
            return (Fa, pa, qa), (sigma, trial)

        def value(p, F, q):
            _, (sigma, trial) = evaluate(p, F, q)
            return float((ws * sigma.numpy()[0]).sum() + wq @ trial.numpy()[0])

        p0 = np.array([params[n] for n in names])
        F0, q0 = F_path[-1], states[-2]
        tape = wp.Tape()
        with tape:
            (Fa, pa, qa), (sigma, trial) = evaluate(p0, F0, q0, grad=True)
        seeds = {
            sigma: wp.array(ws[None], dtype=wp.mat33d, device=DEVICE),
            trial: wp.array(wq[None], dtype=svec, device=DEVICE),
        }
        tape.backward(grads=seeds)
        got = {"p": pa.grad.numpy()[0], "F": Fa.grad.numpy()[0], "q": qa.grad.numpy()[0]}

        def difference(x0, rebuild):
            out = np.zeros(x0.size)
            for k in range(x0.size):
                h = 1e-6 * max(abs(x0.flat[k]), 1e-2)
                up, down = x0.copy(), x0.copy()
                up.flat[k] += h
                down.flat[k] -= h
                out[k] = (value(*rebuild(up)) - value(*rebuild(down))) / (2 * h)
            return out.reshape(x0.shape)

        want = {
            "p": difference(p0, lambda x: (x, F0, q0)),
            "F": difference(F0, lambda x: (p0, x, q0)),
            "q": difference(q0, lambda x: (p0, F0, x)),
        }
        for key, gradient in got.items():
            with self.subTest(key):
                self.assertGreater(abs(want[key]).max(), 0.0)
                np.testing.assert_allclose(gradient, want[key], rtol=0, atol=1e-6 * abs(want[key]).max())


class BindingTests(unittest.TestCase):
    def test_what_is_read(self):
        children = [
            Record("density", value=2.0),
            Record("g0", value=0.5),
            Record("g1", value=0.3),
            Record("t1", value=0.2),
            Record("g2", value=0.0),
            Record("g3", value=0.2),
            Record("t3", value=4.0),
            Record("g4", value=0.0),
            Record("t4", value=7.0),
            neo_hookean(),
        ]
        bound, issues = bind_material(material(children))
        self.assertIsNotNone(bound, issues)
        self.assertTrue(bound.has_history)
        # Three terms: up to the last whose coefficient is not zero. t2 has
        # FEBio's default; the fourth term adds nothing and is not kept.
        self.assertEqual(bound.model.param_names, ("g0", "g1", "g2", "g3", "t1", "t2", "t3", "elastic.E", "elastic.v"))
        self.assertEqual(bound.param_values(), [0.5, 0.3, 0.0, 0.2, 0.2, 1.0, 4.0, 10.0, 0.3])
        self.assertEqual(bound.model.state_size, 24)
        self.assertEqual(bound.density, 2.0)

    def test_febio_defaults(self):
        """g0 = 1, g_i = 0, t_i = 1 (FEViscoElasticMaterial's constructor):
        with nothing given, the child."""
        bound, issues = bind_material(material([neo_hookean()]))
        self.assertIsNotNone(bound, issues)
        self.assertEqual(bound.param_values()[:3], [1.0, 0.0, 1.0])

    def test_what_is_refused(self):
        ogden = Record("elastic", attrs={"type": "Ogden"}, children=[Record("k", value=1.0), Record("c1", value=3.0)])
        inner = Record("elastic", attrs={"type": "viscoelastic"}, children=[neo_hookean()])
        cases = (
            ([Record("g1", value=0.5)], "viscoelastic"),  # no <elastic>
            ([ogden], "viscoelastic"),  # an uncoupled child
            ([inner], "viscoelastic"),  # a child with history
            ([neo_hookean(), Record("extra", value=1.0)], "viscoelastic.extra"),
            ([neo_hookean(), Record("g1", value=0.5), Record("t1", value=0.0)], "viscoelastic"),  # t1 <= 0
        )
        for children, expected in cases:
            with self.subTest(expected=expected):
                bound, issues = bind_material(material(children))
                self.assertIsNone(bound)
                self.assertIn(expected, {i.febio_name for i in issues if i.status == NOT_SUPPORTED})

    def test_a_part_of_tet4_is_refused(self):
        """History is compared with FEBio on hex8, penta6 and shell parts;
        tet4 is refused until it has a comparison of its own."""
        _, model = load("ve_block_relax")
        self.assertTrue(inspect_model(model).runnable)
        model.mesh.blocks[0].febio_type = "tet4"
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertTrue(any("with history" in e.note for e in report.missing()))


class AgainstFEBio(unittest.TestCase):
    def point(self, case):
        ref, model = load(case)
        bound, issues = bind_material(model.materials[0], model)
        self.assertIsNotNone(bound, issues)
        bc = next(r for r in model.boundary if r.type == "prescribed deformation")
        target = np.asarray(bc.get("F"), dtype=float).reshape(3, 3)
        times, F_febio = record_of(ref, "Fxx")
        _, s_febio = record_of(ref, "sx")
        _, c_febio = record_of(ref, "cxxxx")
        # The first state is skipped: FEBio writes it before it evaluates the material.
        scale = np.array([model.load_controller(1).value(t) for t in times[1:]])
        F = np.eye(3) + scale[:, None, None] * (target - np.eye(3))
        # FEBio's log has twelve digits.
        np.testing.assert_allclose(F.reshape(-1, 9), F_febio[1:, 0], rtol=0, atol=1e-11)
        params = dict(zip(bound.model.param_names, bound.param_values(), strict=True))
        sigma, c, _ = integrate(bound.model, F, times[1:], params, device=DEVICE)
        mine = voigt(sigma)
        self.assertLess(abs(mine - s_febio[1:, 0]).max() / abs(s_febio).max(), 1e-10)
        mine_c = np.array([[m[n % 6, n // 6] for n in range(21)] for m in c])
        self.assertLess(abs(mine_c - c_febio[1:, 0]).max() / abs(c_febio).max(), 1e-10)
        return times, s_febio

    def test_material_points_against_febio(self):
        for case in POINT_CASES:
            with self.subTest(case):
                self.point(case)

    def test_the_reference_shows_relaxation(self):
        """In `ve_neo_hookean_point` the deformation stands still from the
        fourth time step on, and FEBio's stress falls at every one after:
        those states are history alone."""
        ref, _ = load("ve_neo_hookean_point")
        _, F = record_of(ref, "Fxx")
        _, s = record_of(ref, "sx")
        np.testing.assert_allclose(F[5:, 0] - F[4, 0], 0.0, rtol=0, atol=1e-14)
        size = np.linalg.norm(s[4:, 0], axis=1)
        self.assertTrue((np.diff(size) < 0).all())
        self.assertLess(size[-1], 0.7 * size[0])

    def through_the_run_path(self, case):
        ref, model = load(case)
        results = run(build_system(model, device=DEVICE))
        times, s_ref = record_of(ref, "sx")
        self.assertEqual(len(results.states), len(times))
        part = model.mesh.blocks[0].name
        s = np.stack([state.stress[part] for state in results.states])[1:].reshape(s_ref[1:].shape)
        np.testing.assert_allclose(s, s_ref[1:], rtol=0, atol=1e-9 * abs(s_ref).max())

    def test_a_material_point_input_through_the_run_path(self):
        self.through_the_run_path("ve_neo_hookean_point")

    @comprehensive_tier("the second viscoelastic material point input through the run path; a few seconds")
    def test_the_other_material_point_input_through_the_run_path(self):
        self.through_the_run_path("ve_three_terms_point")

    def block(self, case):
        ref, model = load(case)
        results = run(build_system(model, device=DEVICE, **FEBIO_4_13))
        _, u_ref = record_of(ref, "ux")
        _, s_ref = record_of(ref, "sx")
        u = np.stack([state.displacement for state in results.states])
        s = np.stack([state.stress["Part1"] for state in results.states]).reshape(s_ref.shape)
        # Converged to dtol 1e-7 by both codes, so compared at 1e-9 of the
        # largest value, as the other blocks of this folder are.
        np.testing.assert_allclose(u, u_ref, rtol=0, atol=1e-9 * abs(u_ref).max())
        np.testing.assert_allclose(s[1:], s_ref[1:], rtol=0, atol=1e-9 * abs(s_ref).max())
        return u_ref, s_ref

    def test_block_stretched_and_held(self):
        """`ve_block_relax`: displacements and stresses at every state. The
        end face stands still from the fourth time step on while the stress
        falls and the free sides keep moving."""
        u, s = self.block("ve_block_relax")
        size = abs(s).reshape(len(s), -1).max(axis=1)
        self.assertLess(size[-1], 0.6 * size[4])
        self.assertGreater(abs(u[-1] - u[4]).max(), 1e-4)

    @comprehensive_tier("the viscoelastic block under a held force (creep); a few seconds")
    def test_block_under_a_held_force(self):
        """`ve_block_creep`: the force is on after one time step, and the
        block goes on stretching."""
        u, _ = self.block("ve_block_creep")
        self.assertGreater(abs(u[-1]).max(), 1.3 * abs(u[1]).max())


class CutTimeSteps(unittest.TestCase):
    def test_time_steps_that_fail_leave_no_trace(self):
        """`ve_block_creep_cut`: with six reformations allowed FEBio fails
        the first two attempts at the load, cuts the time step each time
        and goes on with its time stepper, 16 time steps in all. The
        material was evaluated in the failed attempts; had any of it been
        kept, the history and every state after would differ. Here: the
        same two failures, FEBio's times, and its displacements and
        stresses at every state."""
        ref, model = load("ve_block_creep_cut")
        lines = []
        results = run(build_system(model, device=DEVICE, **FEBIO_4_13), log=lines.append)
        times, u_ref = record_of(ref, "ux")
        _, s_ref = record_of(ref, "sx")
        self.assertEqual(sum("failed" in line and "retrying" in line for line in lines), 2)
        self.assertEqual(len(results.states), len(times))
        # FEBio's log has six digits of the time.
        np.testing.assert_allclose([state.time for state in results.states], times, rtol=2e-6, atol=0)
        u = np.stack([state.displacement for state in results.states])
        s = np.stack([state.stress["Part1"] for state in results.states]).reshape(s_ref.shape)
        # Both codes converge each time step to dtol 1e-7.
        np.testing.assert_allclose(u, u_ref, rtol=0, atol=1e-8 * abs(u_ref).max())
        np.testing.assert_allclose(s[1:], s_ref[1:], rtol=0, atol=1e-8 * abs(s_ref).max())


class HistoryInARun(unittest.TestCase):
    """What the element and the run do with the committed and trial arrays."""

    @classmethod
    def setUpClass(cls):
        _, cls.model = load("ve_block_relax")
        cls.system = build_system(cls.model, device=DEVICE, **FEBIO_4_13)
        cls.results, cls.states = run(cls.system, keep_states=True)
        cls.domain = next(t for t in cls.system.terms if getattr(t, "history", False))

    def test_states_hold_their_history(self):
        states, name = self.states, self.domain.name
        self.assertEqual(states[0].history, {})  # the state at time zero
        for before, after in itertools.pairwise(states[1:]):
            # The history a time step ends with is the one the next starts from.
            self.assertIs(before.history[name][1], after.history[name][0])
        self.assertIs(states[-1].history[name][1], self.domain.committed)
        # The first time step started from virgin material.
        np.testing.assert_array_equal(states[1].history[name][0].numpy(), 0.0)

    def test_a_converged_state_can_be_evaluated_again(self):
        """After the run the domain holds the history of the last state. An
        update with an earlier State reads the history that State started
        from, and gives its stress again."""
        k = 5
        self.system.update(self.states[k])
        again = voigt(self.domain.sigma.numpy().mean(axis=1))
        stored = np.asarray(self.results.states[k].stress["Part1"]).reshape(again.shape)
        np.testing.assert_allclose(again, stored, rtol=0, atol=1e-13 * abs(stored).max())
        # And the committed history of the domain is still that of the end.
        self.assertIs(self.states[-1].history[self.domain.name][1], self.domain.committed)

    def test_an_attempt_that_is_dropped_changes_nothing(self):
        """A time step that is cut: the material is evaluated at some
        displacements and the result is thrown away. The committed array is
        the same object with the same values, and the step taken afterwards
        is the one a run without the attempt takes."""
        system = build_system(self.model, device=DEVICE, **FEBIO_4_13)
        _, states = run(system, keep_states=True)
        domain = next(t for t in system.terms if getattr(t, "history", False))
        committed, values = domain.committed, domain.committed.numpy().copy()
        last = states[-1]
        rng = np.random.default_rng(2)
        wild = last.u.numpy() + 0.05 * rng.standard_normal(last.u.numpy().shape)
        attempt = State(last.time + 0.05, wp.array(wild, dtype=wp.vec3d, device=DEVICE), dt=0.05, step=last.step)
        system.update(attempt)
        for term in system.terms:
            term.rollback()
        self.assertIs(domain.committed, committed)
        np.testing.assert_array_equal(domain.committed.numpy(), values)
        self.assertEqual(attempt.history, {})
        # A point that fails (an inverted element) keeps its committed history.
        inverted = last.u.numpy().copy()
        inverted[:, 0] = -3.0 * self.model.mesh.nodes[:, 0][: len(inverted)]
        bad = State(last.time + 0.05, wp.array(inverted, dtype=wp.vec3d, device=DEVICE), dt=0.05, step=last.step)
        with self.assertRaises(SolveError):
            system.update(bad)
        failed = domain.status.numpy().reshape(-1) != 0
        self.assertTrue(failed.any())
        np.testing.assert_array_equal(domain.trial.numpy()[failed], values[failed])

    def test_a_restart_continues_with_the_history(self):
        """The run again from the State after the fifth time step: the
        restart record carries the committed history, and the end state is
        that of the run from the start."""
        system = build_system(self.model, device=DEVICE, **FEBIO_4_13)
        _, states = run(system, keep_states=True)
        end = states[-1].u.numpy()
        # Run past the state first, so that the domain is elsewhere.
        results, again = run(system, keep_states=True, start=states[5])
        np.testing.assert_allclose(again[-1].u.numpy(), end, rtol=0, atol=1e-12 * abs(end).max())
        stress = self.results.states[-1].stress["Part1"]
        np.testing.assert_allclose(results.states[-1].stress["Part1"], stress, rtol=0, atol=1e-11 * abs(stress).max())

    def test_the_tangent_is_the_derivative_of_the_residual(self):
        """At a state of the relaxation, with the history of the State
        before it: the assembled tangent against central differences of the
        residual, block by block (assembly/coloring.py)."""
        found = check_tangent(self.system, self.states[6], self.states[5])
        self.assertLess(found.difference, 1e-7 * found.scale)

    def test_the_adjoint_refuses_a_part_with_history(self):
        """The adjoint of one state would hold the history that state
        started from fixed, which is not the gradient of the run, so it is
        refused; the sweep over the steps carries the history
        (tests/test_history_adjoint.py)."""
        state = self.states[-1]
        with self.assertRaises(NotImplementedError):
            parameter_gradient(self.system, state, np.ones((self.system.n, 3)))

    def test_equilibrate_refuses_a_part_with_history(self):
        """Solving again at a State after a parameter change would be one
        more time step of the history, of a size the State does not give."""
        with self.assertRaisesRegex(NotImplementedError, "history"):
            equilibrate(self.system, self.states[-1])

    def test_a_copy_of_a_state_keeps_its_history(self):
        """`State.at`, which the tangent check and the sweeps use for a
        perturbed or taped copy: the copy is evaluated from the history the
        State's time step started from."""
        state = self.states[4]
        copy = state.at(wp.clone(state.u))
        self.assertIs(copy.history, state.history)
        self.assertEqual((copy.time, copy.dt, copy.step), (state.time, state.dt, state.step))


class Sampled(unittest.TestCase):
    def test_no_state_fails(self):
        """The update at a spread of deformations, from virgin material:
        finite stress and tangent, and a symmetric stress."""
        _, model, params = build()
        for F in sample_states()[:20]:
            sigma, c, _ = integrate(model, F[None], [0.1], params, device=DEVICE)
            self.assertTrue(np.isfinite(sigma).all() and np.isfinite(c).all())
            np.testing.assert_allclose(sigma[0], sigma[0].T, rtol=0, atol=1e-13 * max(abs(sigma).max(), 1.0))


if __name__ == "__main__":
    unittest.main()
