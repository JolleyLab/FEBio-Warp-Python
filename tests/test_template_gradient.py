# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Gradients with respect to a patch's template on the prestrain route (X5).

docs/design/patch_planning.md, section 6, X5, and docs/design/sensitivity.md,
section 16: F0 of a tri3 "prestrain elastic" shell part as a parameter
(`BrickDomain.prestrain_as_parameter`), the template as the parameter of F0
(sensitivity/template.py), and outputs of displacement and of stress
(`stress_measure`). FEBio has no such gradient (beyond_febio.md, A26), so the
checks are central differences of whole runs of this code, on CPU in
float64, with F0 written into the input from the perturbed template
(`template_prestrain_numpy`, `element_data_xml`): the differences do not go
through the code they check.

    stage a  tp_fold_scaled: the stress of each element against central
             differences in the entries of F0 (both elements held, so the
             gradient is the direct part alone), 1e-7 relative
    stage b  tp_fold_free: three fixed random combinations of the
             displacements against the stored du/dT of
             tests/data/tp_fold_free_template_cd.json, 1e-6 of the largest
    stage c  tp_cyl_strip_30mmHg: the mean hoop stress and the sum of the
             displacement magnitudes, against stored central differences
             along smooth directions of T, 1e-5 relative
    stage d  tp_cap_mid_excess_penalty (the cap, template x 1.02, rim by
             penalty): the apex's midsurface displacement and the rim's
             meridional force N at 30 mmHg (1e-5 relative) and at 0 mmHg
             (reported against 1e-4), against stored central differences

In every stage the template's two translations and its rotation in its plane
give zero (`rigid_directions`). The targets of stages c and d are made by
tools/template_gradient_targets.py, which also prints the table of all four
stages; the tests here recompute two directions of each.

The state differentiated is the last one (30 mmHg) or the one at 0 mmHg: the
cases are static and hyperelastic without history, so the adjoint at a
converged state is the gradient of the ramp to it (X5, item 4).
"""

import json
import pathlib
import re
import sys
import unittest

import numpy as np
import test_template_prestrain_shapes as shapes
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb_string
from febio_warp.materials.template_prestrain import element_data_xml, template_prestrain_numpy
from febio_warp.sensitivity.adjoint import parameter_gradient, solve_on_tape
from febio_warp.sensitivity.template import (
    attach_template,
    part_triangles,
    rigid_directions,
    stress_measure,
    stress_measure_gradient,
    template_gradient,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
DATA = pathlib.Path(__file__).resolve().parent / "data"
PART = "Part1"
#: (E, Q) element stress in FEBio's log order sx, sy, sz, sxy, syz, sxz.
VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))
#: The stored targets of stages c and d (tools/template_gradient_targets.py).
TARGETS = {
    "tp_cyl_strip_30mmHg": DATA / "tp_cyl_strip_30mmHg_template_cd.json",
    "tp_cap_mid_excess_penalty": DATA / "tp_cap_mid_excess_penalty_template_cd.json",
}
#: The seed of the smooth directions and of stage b's combinations.
SEED = 20261216


def generator():
    """references/small_problems/generate_template_prestrain.py."""
    sys.path.insert(0, str(CASES))
    try:
        import generate_template_prestrain
    finally:
        sys.path.remove(str(CASES))
    return generate_template_prestrain


# -- the cases ---------------------------------------------------------------

_F0_MAP = re.compile(r'[ \t]*<ElementData name="F0_map".*?</ElementData>', re.S)


def case_geometry(case):
    """(surface F0 is measured on, template, tri3) of a case, as its
    generator made its F0 map."""
    g = generator()
    if case.startswith("tp_fold"):
        scale = g.FOLD_SCALE if case == "tp_fold_scaled" else 1.0
        return g.fold_surface(), scale * g.FOLD_TEMPLATE, g.FOLD_TRIANGLES
    if case.startswith("tp_cyl_strip"):
        surface, template, triangles, _ = g.strip_mesh()
        return surface, template, triangles
    if case == "tp_cap_mid_excess_penalty":
        P, triangles, _, _, _, sphere = g.cap_geometry()
        return P, g.cap_template(P, sphere, g.CAP_EXCESS), triangles
    raise KeyError(case)


def input_text(case):
    return (CASES / "inputs" / f"{case}.feb").read_text()


def with_f0(text, F0):
    """The input with its F0 map replaced (written as FEBio reads it)."""
    return _F0_MAP.sub(lambda m: element_data_xml(F0, "F0_map", PART), text, count=1)


def with_template(case, template, text=None):
    """The input of `case` with F0 from another template."""
    surface, _, triangles = case_geometry(case)
    return with_f0(text or input_text(case), template_prestrain_numpy(surface, template, triangles))


def solve(text, device=DEVICE):
    """(system, kept states) of a run of the input text."""
    system = build_system(read_feb_string(text), device=device)
    _, states = run(system, keep_states=True)
    return system, states


def smooth_directions(template, count, seed=SEED):
    """(count, N, 2) smooth directions in T: each component a polynomial of
    degree 1 and 2 in the template's coordinates (centred, scaled to [-1,
    1]) with coefficients from a fixed seed, scaled so the largest entry is
    1."""
    T = np.asarray(template, dtype=np.float64)
    c = T - T.mean(axis=0)
    c /= np.abs(c).max()
    x, y = c[:, 0], c[:, 1]
    basis = np.column_stack([x, y, x * x, x * y, y * y])
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        V = basis @ rng.standard_normal((basis.shape[1], 2))
        out.append(V / np.abs(V).max())
    return np.array(out)


# -- outputs, as the logs give them (for the differences) and as measures (for the adjoint)


def stress_tensors(s6):
    """(E, 3, 3) from FEBio's (E, 6) element stress."""
    s = np.asarray(s6).reshape(-1, 6)
    return np.stack([s[:, [0, 3, 5]], s[:, [3, 1, 4]], s[:, [5, 4, 2]]], axis=1)


def entries(system):
    """(front, back) entry of every node: displacement, shell displacement."""
    return system.fields.entries_of("displacement"), system.fields.entries_of("shell displacement")


def strip_weights():
    """A_e of the mean hoop stress of the strip: t t^T / E, t along the
    circle at the element's centroid."""
    surface, _, triangles = case_geometry("tp_cyl_strip_30mmHg")
    c = surface[triangles].mean(axis=1)
    t = np.column_stack([-c[:, 1], c[:, 0], np.zeros(len(c))])
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return np.einsum("ei,ej->eij", t, t) / len(c)


def cap_weights():
    """A_e of the rim's meridional force N = h sigma_mm, the mean over the
    elements that touch the rim (test_template_prestrain_shapes.py,
    CapMidsurfaceTests.quantities): h m m^T / n_rim on those, 0 elsewhere."""
    g = generator()
    P, T, rim, _, _, R = g.cap_geometry()
    rim0 = {n - 1 for n in rim}
    on_rim = np.array([bool(rim0.intersection(t)) for t in T])
    c = P[T].mean(axis=1)
    r = np.hypot(c[:, 0], c[:, 1])
    z = np.sqrt(R**2 - r**2)
    m = np.column_stack([z * c[:, 0] / r, z * c[:, 1] / r, -r]) / R
    A = g.CAP_THICKNESS * np.einsum("ei,ej->eij", m, m) / on_rim.sum()
    A[~on_rim] = 0.0
    return A


def cap_apex():
    P, *_ = generator().cap_geometry()
    return int(np.argmin(np.hypot(P[:, 0], P[:, 1])))


def outputs(case, system, state):
    """{name: J} of a state, read as the logs give them: element stress and
    nodal displacements of both faces (not through the measures)."""
    u = state.u.numpy()
    front, back = entries(system)
    if case == "tp_cyl_strip_30mmHg":
        S = stress_tensors(element_stress(system, state))
        return {
            "hoop": float(np.einsum("eij,eij->", strip_weights(), S)),
            "sum_u": float(np.linalg.norm(u[front], axis=1).sum()),
        }
    if case == "tp_cap_mid_excess_penalty":
        S = stress_tensors(element_stress(system, state))
        a = cap_apex()
        return {
            "apex": float(0.5 * (u[front[a], 2] + u[back[a], 2])),
            "N": float(np.einsum("eij,eij->", cap_weights(), S)),
        }
    raise KeyError(case)


def element_stress(system, state):
    """(E, 6) FEBio's element stress of the part at `state`: the mean over
    the integration points, as the log writes it."""
    domain = next(t for t in system.all_terms if t.name == PART)
    domain.update(state)
    s = domain.sigma.numpy().mean(axis=1)
    return np.stack([s[:, i, j] for i, j in VOIGT], axis=1)


def output_gradient(case, system, parameter, state, name):
    """dJ/dT of one named output at `state`, by the adjoint."""
    front, back = entries(system)
    n = system.fields.free.shape[0]
    if name == "hoop":
        return template_gradient(system, parameter, state, stress_weights=strip_weights())
    if name == "N":
        return template_gradient(system, parameter, state, stress_weights=cap_weights())
    dJ = np.zeros((n, 3))
    u = state.u.numpy()
    if name == "sum_u":
        norm = np.linalg.norm(u[front], axis=1)
        dJ[front] = u[front] / norm[:, None]
    elif name == "apex":
        a = cap_apex()
        dJ[front[a], 2] = 0.5
        dJ[back[a], 2] += 0.5
    else:
        raise KeyError(name)
    return template_gradient(system, parameter, state, dJ_du=dJ)


def state_at(states, time):
    return next(s for s in states if abs(s.time - time) < 1e-9)


#: The states of stage d: 30 mmHg at time 31, 0 mmHg at time 1.
CAP_STATES = {"30mmHg": 31.0, "0mmHg": 1.0}


# -- the tests -------------------------------------------------------------------


class FParameterTests(unittest.TestCase):
    """Item 1: F0 as a parameter of the part; stage a."""

    def test_stage_a_stress_against_differences_in_F0(self):
        """tp_fold_scaled, every node held on both faces: the six stress
        components of each element with respect to the nine entries of F0
        of each element, adjoint (here the direct part alone, the solution
        being held) against central differences of whole runs with the F0
        map changed, step 1e-6: within 1e-7 of the largest entry of each
        output's row (seen: 1.0e-10). The template's rigid motions in its
        plane give zero through the kernel from T to F0."""
        case = "tp_fold_scaled"
        text = input_text(case)
        system, states = solve(text)
        state = states[-1]
        surface, template, triangles = case_geometry(case)
        parameter = attach_template(system, PART, template, surface)
        F0 = parameter.domain.prestrain.numpy().copy()
        E = len(F0)
        adjoint = np.zeros((E, 6, E, 3, 3))
        for e in range(E):
            for k, (i, j) in enumerate(VOIGT):
                A = np.zeros((E, 3, 3))
                A[e, i, j] += 0.5
                A[e, j, i] += 0.5
                _, dJ_du, direct = stress_measure_gradient(system, state, PART, A)
                through_u, _ = parameter_gradient(system, state, dJ_du)
                adjoint[e, k] = through_u[parameter.key] + direct[parameter.key]
                # Through T, the template's rigid motions in its plane are free.
                dT = parameter.gradient(adjoint[e, k])
                for v in rigid_directions(template):
                    self.assertLess(abs(np.sum(dT * v)), 1e-12 * abs(dT).max() + 1e-14)
        h = 1e-6
        fd = np.zeros_like(adjoint)
        for f in range(E):
            for a in range(3):
                for b in range(3):
                    plus, minus = F0.copy(), F0.copy()
                    plus[f, a, b] += h
                    minus[f, a, b] -= h
                    s_plus = element_stress(*_last(solve(with_f0(text, plus))))
                    s_minus = element_stress(*_last(solve(with_f0(text, minus))))
                    fd[:, :, f, a, b] = (s_plus - s_minus) / (2 * h)
        rows = abs(fd).reshape(E * 6, -1).max(axis=1)
        self.assertGreater(rows.min(), 0.01)
        error = abs(adjoint - fd).reshape(E * 6, -1).max(axis=1) / rows
        self.assertLess(error.max(), 1e-7)

    def test_parameter_names_and_refusals(self):
        """The part gets `<part>.prestrain` only when asked; a template and
        a surface that do not give the input's F0 are refused, and so is a
        child with material axes."""
        case = "tp_fold_free"
        system, _ = solve(input_text(case))
        self.assertEqual(set(system.parameters()), {f"{PART}.material"})
        surface, template, triangles = case_geometry(case)
        np.testing.assert_array_equal(part_triangles(system, PART), triangles)
        with self.assertRaises(ValueError):
            attach_template(system, PART, 1.01 * template, surface)
        # The refusal leaves the input's F0 in place.
        np.testing.assert_allclose(
            system.parameters()[f"{PART}.prestrain"].numpy(),
            template_prestrain_numpy(surface, template, triangles),
            rtol=0,
            atol=1e-14,
        )
        attach_template(system, PART, template, surface)
        self.assertEqual(set(system.parameters()), {f"{PART}.material", f"{PART}.prestrain"})
        # A child with material axes: the template's rotation would turn the
        # fibers, and carrying them with the template is not built.
        child = (
            '<elastic type="coupled trans-iso Mooney-Rivlin"><c1>1</c1><c2>0</c2><c3>0.1</c3><c4>10</c4>'
            '<c5>1</c5><lam_max>1.1</lam_max><k>10</k><fiber type="vector">1,0,0</fiber></elastic>'
        )
        fibered = re.sub(r'<elastic type="neo-Hookean">.*?</elastic>', child, input_text(case), count=1, flags=re.S)
        system = build_system(read_feb_string(fibered), device=DEVICE)
        with self.assertRaisesRegex(NotImplementedError, "material axes"):
            attach_template(system, PART, template, surface)


def _last(pair):
    system, states = pair
    return system, states[-1]


class TemplateParameterTests(unittest.TestCase):
    """Item 2: the template as the parameter of F0; stage b."""

    @classmethod
    def setUpClass(cls):
        data = json.loads((DATA / "tp_fold_free_template_cd.json").read_text())
        cls.stored = np.array(data["du_dT"])  # (24, 8)
        cls.combinations = np.random.default_rng(SEED).standard_normal((3, 24))

    def adjoint(self, system, parameter, state, c):
        """dJ/dT, (8,), for J = c . (front face of nodes 1 to 4, then back face)."""
        front, back = entries(system)
        dJ = np.zeros((system.fields.free.shape[0], 3))
        dJ[front] += c[:12].reshape(4, 3)
        dJ[back] += c[12:].reshape(4, 3)
        return template_gradient(system, parameter, state, dJ_du=dJ).ravel()

    def test_stage_b_against_stored_differences(self):
        """tp_fold_free: three fixed random combinations of the 24 stored
        displacement components, adjoint against the stored central
        differences in all eight template coordinates: within 1e-6 of the
        largest entry (seen: 1.4e-8, the spread of the stored
        differences themselves, 1.1e-8 between steps). The rigid directions give zero to
        round-off of the largest entry. With dJ/dF0 transposed before the
        kernel from T to F0 it misses by 3.4 to 4.2 percent of the
        largest entry: a standing assertion that this check can fail. The break
        check with F0 itself transposed in the copy kernel was done by hand
        (docs/design/sensitivity.md, section 16)."""
        case = "tp_fold_free"
        system, states = solve(input_text(case))
        surface, template, _ = case_geometry(case)
        parameter = attach_template(system, PART, template, surface)
        for c in self.combinations:
            adjoint = self.adjoint(system, parameter, states[-1], c)
            target = c @ self.stored
            scale = abs(target).max()
            self.assertGreater(scale, 0.5)
            self.assertLess(abs(adjoint - target).max(), 1e-6 * scale)
            for v in rigid_directions(template):
                self.assertLess(abs(adjoint @ v.ravel()), 1e-12 * scale)
        # The break check: the same with dJ/dF0 transposed.
        c = self.combinations[0]
        front, back = entries(system)
        dJ = np.zeros((system.fields.free.shape[0], 3))
        dJ[front] += c[:12].reshape(4, 3)
        dJ[back] += c[12:].reshape(4, 3)
        gradients, _ = parameter_gradient(system, states[-1], dJ)
        broken = parameter.gradient(np.swapaxes(gradients[parameter.key], 1, 2)).ravel()
        self.assertGreater(abs(broken - c @ self.stored).max(), 1e-3 * abs(c @ self.stored).max())

    def test_on_a_tape(self):
        """The kernel from T to F0 recorded before `solve_on_tape`, an
        output kernel after it: `tape.backward` gives the same dJ/dT as
        `template_gradient` (to 1e-12 of the largest entry)."""
        case = "tp_fold_free"
        system = build_system(read_feb_string(input_text(case)), device=DEVICE)
        surface, template, _ = case_geometry(case)
        parameter = attach_template(system, PART, template, surface)
        c = self.combinations[1]
        front, back = entries(system)
        weights = np.zeros((system.fields.free.shape[0], 3))
        weights[front] += c[:12].reshape(4, 3)
        weights[back] += c[12:].reshape(4, 3)
        w = wp.array(weights, dtype=wp.vec3d, device=DEVICE)
        loss = wp.zeros(1, dtype=wp.float64, device=DEVICE, requires_grad=True)
        tape = wp.Tape()
        with tape:
            parameter.apply()
        state = solve_on_tape(system, tape)
        with tape:
            wp.launch(_dot, dim=len(weights), inputs=[state.u, w], outputs=[loss], device=DEVICE)
        tape.backward(loss)
        on_tape = parameter.template.grad.numpy().ravel().copy()
        tape.zero()
        direct = self.adjoint(system, parameter, state, c)
        self.assertLess(abs(on_tape - direct).max(), 1e-12 * abs(direct).max())
        self.assertLess(abs(direct - c @ self.stored).max(), 1e-6 * abs(direct).max())


@wp.kernel
def _dot(u: wp.array(dtype=wp.vec3d), w: wp.array(dtype=wp.vec3d), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    wp.atomic_add(out, 0, wp.dot(u[i], w[i]))


class StoredTargetTests(unittest.TestCase):
    """Stages c and d: two directions of each, and the rigid ones,
    recomputed by the adjoint against the stored central differences.

    The tolerance is relative to the output's largest directional
    derivative among the stored directions, as stage b's is to the largest
    entry: a direction along which the derivative is small (N along smooth1,
    2.9e-4 against 0.36 along the scale) is held to the same absolute
    accuracy as the others, not to a fraction of its own size."""

    def check(self, case, at, tolerance, directions=(0, 1), targets="targets"):
        data = json.loads(TARGETS[case].read_text())
        system, states = solve(input_text(case))
        surface, template, _ = case_geometry(case)
        parameter = attach_template(system, PART, template, surface)
        state = state_at(states, data["states"][at])
        V = np.array(data["directions"])
        stored = data["targets"][at] if targets == "targets" else data[targets][str(data["from_state_moves"][0])][at]
        rigid = rigid_directions(template)
        for name in data["outputs"]:
            dT = output_gradient(case, system, parameter, state, name)
            largest = max(abs(x) for x in stored[name])
            for k in directions:
                target = stored[name][k]
                with self.subTest(case=case, state=at, output=name, direction=data["names"][k], targets=targets):
                    self.assertLess(abs(np.sum(dT * V[k]) - target), tolerance * largest)
            for v in rigid:
                # Seen: 1e-14 of the largest directional derivative.
                with self.subTest(case=case, state=at, output=name, direction="rigid"):
                    self.assertLess(abs(np.sum(dT * v)), 1e-11 * largest)

    def test_stage_c_strip(self):
        """tp_cyl_strip_30mmHg: the mean hoop stress and the sum of the
        displacement magnitudes along two smooth directions, within 1e-5 of
        the largest stored difference of each output (seen: 3e-8)."""
        self.check("tp_cyl_strip_30mmHg", "30mmHg", 1e-5)

    def test_stage_d_cap(self):
        """tp_cap_mid_excess_penalty at 30 mmHg: the apex displacement and
        the rim force N along the uniform scale of T and smooth1 and
        smooth2, within 1e-5 of the largest stored difference of each output
        (seen: 2e-9); and against the differences taken from the converged
        state (`equilibrate`) within 1e-6 (seen: 5e-8)."""
        self.check("tp_cap_mid_excess_penalty", "30mmHg", 1e-5, directions=(0, 1, 2))
        self.check("tp_cap_mid_excess_penalty", "30mmHg", 1e-6, directions=(0, 1, 2), targets="targets_from_state")

    def test_stage_d_cap_at_0_mmHg(self):
        """The same at 0 mmHg (the state at time 1). Differences of whole
        runs there carry the noise of the first solve from the flat template
        (about 1e-11 mm in the apex), up to 2.3e-5 relative and irregular in
        the step: held against 1e-4 of the largest (seen: 6.2e-6). The differences from the
        converged state are free of it: held against 1e-6 of the largest
        (seen: 3e-9)."""
        self.check("tp_cap_mid_excess_penalty", "0mmHg", 1e-4)
        self.check("tp_cap_mid_excess_penalty", "0mmHg", 1e-6, directions=(0, 1, 4), targets="targets_from_state")

    def test_stress_measure_is_the_element_stress(self):
        """`stress_measure` is the weighted element stress of the run's
        results, the values the log's `element_data` writes (to 1e-13); and
        N from `cap_weights` is the rim force of
        test_template_prestrain_shapes.py (CapMidsurfaceTests.quantities),
        at 30 mmHg."""
        case = "tp_cyl_strip_30mmHg"
        system = build_system(read_feb_string(input_text(case)), device=DEVICE)
        results, states = run(system, keep_states=True)
        logged = stress_tensors(results.states[-1].stress[PART])
        J = stress_measure(system, states[-1], PART, strip_weights())
        np.testing.assert_allclose(J, np.einsum("eij,eij->", strip_weights(), logged), rtol=1e-13)
        case = "tp_cap_mid_excess_penalty"
        system = build_system(read_feb_string(input_text(case)), device=DEVICE)
        results, states = run(system, keep_states=True)
        last = results.states[-1]
        self.assertAlmostEqual(last.time, 31.0)
        u6 = np.hstack([last.displacement, last.shell_displacement])
        s6 = np.asarray(last.stress[PART]).reshape(-1, 6)
        expected = shapes.CapMidsurfaceTests().quantities(case, u6, s6)["N"]
        np.testing.assert_allclose(stress_measure(system, states[-1], PART, cap_weights()), expected, rtol=1e-13)
        np.testing.assert_allclose(expected, 0.0207795, rtol=2e-5)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
