"""Solid domain built on warp.fem: hex8 and tet4.

Why this exists
    warp.fem already provides what a displacement-based solid element needs:
    the geometry (Hexmesh, Tetmesh), the trilinear and linear spaces, Gauss
    quadrature, integration of a linear form to a nodal vector and of a
    bilinear form to a block sparse matrix, in double precision, and it is
    differentiable under wp.Tape. This domain uses those pieces and adds only
    the two integrands. For hex8 and for tet4 it is an independent second
    implementation next to BrickDomain, which is the default for both. This
    domain is asked for with build_system(model, solids="warp.fem") and is
    the cross-check of the dedicated kernels in tests/test_run_path_fem.py and
    tests/test_tet4_dedicated.py.

FEBio counterpart
    FEElasticSolidDomain. FEBio's node order for hex8 and tet4 is the order
    warp.fem expects. Integration: hex8 2x2x2 Gauss (FE_HEX8G8); tet4 one
    point (FE_TET4G1, FEBio's default).

Same as FEBio
    What is computed: internal force and stiffness of an updated Lagrangian
    solid, from the Cauchy stress and spatial tangent of the material layer.

Different, and why
    The integrals are written over the reference configuration (first
    Piola-Kirchhoff stress against the reference gradient of the test
    function), which is the form warp.fem integrates. It is the same
    integral as FEBio's over the current configuration.
    The material is called inside the integrands, so it is evaluated in the
    force pass and again in the stiffness pass. BrickDomain stores point
    data and evaluates once; doing the same here (warp.fem can read stored
    data by quadrature point index) is the known next step for speed.

Mass
    The consistent mass of FEElasticSolidDomain::MassMatrix,
    m_ab = density * sum over points of H_a H_b J0 w, at the points of the
    element's integration rule. For tet4 that rule is FEBio's default of one
    point (FE_TET4G1, set in FEBioXML/FEModelBuilder.cpp), where every H_a is
    1/4 and J0 w is the element volume V, so every entry of an element's
    mass is density V / 16. This is FEBio's mass and not the textbook
    consistent mass of a linear tetrahedron (density V / 10 on the diagonal,
    density V / 20 off it), which needs a rule exact for quadratics.
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEElasticSolidDomain.cpp

Limits
    One element type per domain. No per-point history, no `tangent_scale`,
    no material geometry per integration point and no strain output: the
    dedicated kernels have those. Shells are not
    covered: warp.fem has no thick shell element. tet4 with FEBio's
    four-point rule (`tet_integration` GAUSS4) is not built, in the
    stiffness or in the mass.
"""

import re
from typing import Any

import numpy as np
import warp as wp
import warp.fem as fem

from ..assembly.system import BlockTangent, State, Term, scale_blocks
from ..materials.status import NEGATIVE_JACOBIAN, NON_FINITE, OK
from .brick8 import consistent_mass
from .material_curves import apply_material_curves, curved_parameters

vec3d = wp.vec3d
mat33d = wp.mat33d

# FEBio element type -> (warp.fem geometry, quadrature order, points per element)
ELEMENTS = {"hex8": (fem.Hexmesh, 2, 8), "tet4": (fem.Tetmesh, 0, 1)}

_FORMS = {}


def _make_forms(bound):
    """Integrands for one material tree."""
    key = bound.model.name
    if key in _FORMS:
        return _FORMS[key]
    stress_and_tangent = bound.stress_and_tangent()
    pvec = bound.model.param_vector(wp.float64)
    gvec = bound.model.geometry_vector(wp.float64)

    @wp.func
    def deformation_gradient(grad_u: mat33d):
        return grad_u + wp.identity(n=3, dtype=wp.float64)

    def internal_force(
        s: fem.Sample,
        u: fem.Field,
        v: fem.Field,
        params: wp.array(dtype=pvec),
        geom: wp.array(dtype=gvec),
    ):
        """P : Grad v, with P = J sigma F^-T."""
        F = deformation_gradient(fem.grad(u, s))
        sigma, c = stress_and_tangent(F, geom[s.element_index], params[0])
        P = wp.determinant(F) * sigma * wp.transpose(wp.inverse(F))
        return wp.ddot(P, fem.grad(v, s))

    def stiffness(
        s: fem.Sample,
        u: fem.Field,
        du: fem.Field,
        v: fem.Field,
        params: wp.array(dtype=pvec),
        geom: wp.array(dtype=gvec),
    ):
        """(grad v : c : grad du + sigma : (grad du^T grad v)) J, with spatial
        gradients grad w = Grad w F^-1: material and geometric parts."""
        F = deformation_gradient(fem.grad(u, s))
        Fi = wp.inverse(F)
        sigma, c = stress_and_tangent(F, geom[s.element_index], params[0])
        gv = fem.grad(v, s) * Fi
        gu = fem.grad(du, s) * Fi
        two = wp.float64(2.0)  # noqa: F841 (unused; left as written in the draft)
        # symmetric parts in FEBio's tens4ds order xx, yy, zz, xy, yz, xz
        a = wp.vector(
            gv[0, 0],
            gv[1, 1],
            gv[2, 2],
            gv[0, 1] + gv[1, 0],
            gv[1, 2] + gv[2, 1],
            gv[0, 2] + gv[2, 0],
        )
        b = wp.vector(
            gu[0, 0],
            gu[1, 1],
            gu[2, 2],
            gu[0, 1] + gu[1, 0],
            gu[1, 2] + gu[2, 1],
            gu[0, 2] + gu[2, 0],
        )
        return (wp.dot(a, c * b) + wp.ddot(sigma, wp.transpose(gu) * gv)) * wp.determinant(F)

    def point_jacobian(s: fem.Sample, u: fem.Field):
        return wp.determinant(deformation_gradient(fem.grad(u, s)))

    def point_stress(
        s: fem.Sample,
        u: fem.Field,
        params: wp.array(dtype=pvec),
        geom: wp.array(dtype=gvec),
    ):
        F = deformation_gradient(fem.grad(u, s))
        sigma, c = stress_and_tangent(F, geom[s.element_index], params[0])
        return sigma

    # warp.fem caches the kernel it generates for an integrand under the
    # integrand's name. Two materials would otherwise both define
    # "internal_force", and the later definition would silently replace the
    # earlier one, so a domain would integrate another domain's material.
    # Each material tree therefore gets integrands with its own names.
    tag = re.sub(r"\W", "_", key)
    forms = []
    for function in (internal_force, stiffness, point_jacobian, point_stress):
        function.__name__ = function.__qualname__ = f"{function.__name__}__{tag}"
        forms.append(fem.integrand(function))
    _FORMS[key] = tuple(forms)
    return _FORMS[key]


@wp.kernel
def _gather(
    u: wp.array(dtype=vec3d),
    entry: wp.array(dtype=wp.int32),
    out: wp.array(dtype=vec3d),
):
    """Nodal displacements from the entries of the field table."""
    i = wp.tid()
    out[i] = u[entry[i]]


@wp.kernel
def _scatter_subtract(
    f: wp.array(dtype=vec3d),
    entry: wp.array(dtype=wp.int32),
    residual: wp.array(dtype=vec3d),
):
    """residual -= internal force (FEBio's sign)."""
    i = wp.tid()
    wp.atomic_sub(residual, entry[i], f[i])


@fem.integrand
def _point_measure(s: fem.Sample, domain: fem.Domain):
    """Weight of a quadrature point times the measure of its element: what
    the point adds to the integral of 1."""
    return s.qp_weight * fem.measure(domain, s)


class FemSolidDomain(Term):
    """FEBio "elastic-solid" on hex8 or tet4, integrated by warp.fem."""

    febio_type = "elastic-solid"

    internal = True

    def __init__(self, name, element_type, bound, nodes, connectivity, entry, n_entries, device):
        geometry, order, points = ELEMENTS[element_type]
        if getattr(bound, "has_history", False):
            # No per-point history in the warp.fem forms yet (docs/design/nitinol.md, stage 7).
            raise NotImplementedError(
                f"{name}: a material with history ({bound.febio_type}) runs on the hex8, penta6 and shell kernels "
                "only, not through warp.fem"
            )
        self.name = name
        self.element_type = element_type
        self.material = bound
        self.device = device
        self.n = n_entries
        self.count = E = len(connectivity)
        self.points = points
        self._force, self._stiffness, self._jacobian, self._stress = _make_forms(bound)
        self.pvec = bound.model.param_vector(wp.float64)
        gvec = bound.model.geometry_vector(wp.float64)
        dev = dict(device=device)

        # warp.fem objects: geometry over the model's nodes, a vector space
        # with one node per vertex, the cells and their Gauss rule.
        self.geometry = geometry(
            wp.array(connectivity.astype(np.int32), dtype=int, **dev),
            wp.array(nodes, dtype=vec3d, **dev),
        )
        self.space = fem.make_polynomial_space(self.geometry, degree=1, dtype=vec3d)
        self.cells = fem.Cells(self.geometry)
        if element_type == "tet4":
            # FE_TET4G1 (FECore/FEElementTraits.cpp): one point at the
            # centroid, r = s = t = 1/4, whose weight is the volume of the
            # reference tetrahedron, so that it integrates a constant to
            # the element volume. Given explicitly: the rule of order 0
            # that warp.fem builds for a tetrahedron in Warp 1.19 and 1.20
            # is the one-point Gauss rule of the cube collapsed onto it, a
            # point at (1/2, 1/4, 1/8) with 3/4 of the volume as its weight,
            # which does not integrate a constant (NVIDIA/warp#2459; fixed
            # on Warp's main branch, not in 1.20.1). With it the internal
            # force and the stiffness of every tet4 were 3/4 of FEBio's. The
            # explicit rule stays until the pinned Warp has the fix. Weights
            # here are fractions of the element's measure, as warp.fem
            # takes them.
            self.quadrature = fem.ExplicitQuadrature(
                self.cells,
                wp.array(np.full((E, 1, 3), 0.25), dtype=vec3d, **dev),
                wp.array(np.ones((E, 1)), dtype=wp.float64, **dev),
            )
        else:
            self.quadrature = fem.RegularQuadrature(self.cells, order=order, family=fem.Polynomial.GAUSS_LEGENDRE)
        assert self.quadrature.total_point_count() == E * points
        self.test = fem.make_test(self.space, domain=self.cells)
        self.trial = fem.make_trial(self.space, domain=self.cells)
        self.u = self.space.make_field()
        self.u.dof_values = wp.zeros(len(nodes), dtype=vec3d, requires_grad=True, **dev)

        self.entry = wp.array(entry.astype(np.int32), dtype=wp.int32, **dev)  # node -> entry
        self.geom = wp.array(bound.geometry_array(E), dtype=gvec, **dev)
        # `params` holds the values of the input, with their gradient; the
        # kernels read `live`, those values times the load curves
        # (material_curves.py). Without a curve the two are one array.
        self.params, self.live = curved_parameters(bound, self.pvec, self.device)
        self.f = wp.zeros(len(nodes), dtype=vec3d, requires_grad=True, **dev)
        # Reference density, for the mass in a dynamic step and for a body
        # force. FEBio's default for an elastic material is 1;
        # analysis/steps.py sets the input's.
        self.density = 1.0
        self._nodes_host = np.asarray(nodes, dtype=np.float64)
        self._connectivity = np.asarray(connectivity, dtype=np.int64)
        self.detF = wp.zeros(E * points, dtype=wp.float64, **dev)

        # The stiffness pattern is fixed by the mesh. Integrate once to learn
        # it; later passes refill the same matrix.
        self.K = self._integrate_stiffness(None)
        self.block_count = self.K.nnz_sync()

    # -- warp.fem calls ------------------------------------------------------

    def _values(self):
        return {"params": self.live, "geom": self.geom}

    def _integrate_stiffness(self, output):
        return fem.integrate(
            self._stiffness,
            quadrature=self.quadrature,
            fields={"u": self.u, "du": self.trial, "v": self.test},
            values=self._values(),
            output_dtype=wp.float64,
            output=output,
            bsr_options={"prune_numerical_zeros": False},
            device=self.device,
        )

    # -- Term ----------------------------------------------------------------

    def bind_blocks(self, rows, cols, vals) -> None:
        super().bind_blocks(rows, cols, vals)
        # (row, column) of every block, once: matrix rows and columns are
        # nodes, the system's are entries.
        nnz = self.block_count
        offsets = self.K.offsets.numpy()[: self.K.nrow + 1]
        node_rows = np.repeat(np.arange(self.K.nrow), np.diff(offsets))
        entry = self.entry.numpy()
        rows.assign(entry[node_rows])
        cols.assign(entry[self.K.columns.numpy()[:nnz]])

    def update(self, state: State) -> int:
        self.apply_curves(state.time)
        if state.alpha_f == 0.5 and state.dt > 0.0:
            # Not in the coverage report: this path is chosen by the caller.
            raise NotImplementedError(
                f"part {self.name!r}: FEBio's energy-conserving stress of the midpoint rule (alpha_f = 1/2, rhoi = 1) "
                'is not built for a solid through warp.fem; the dedicated kernels (solids="dedicated") have it'
            )
        wp.launch(
            _gather,
            dim=self.entry.shape[0],
            # Where FEBio evaluates the domain (State.domain_u).
            inputs=[state.domain_u, self.entry],
            outputs=[self.u.dof_values],
            device=self.device,
        )
        # A kernel cannot throw; the worst Jacobian is read on the host.
        fem.interpolate(self._jacobian, at=self.quadrature, fields={"u": self.u}, dest=self.detF, device=self.device)
        det = self.detF.numpy()
        if not np.isfinite(det).all():
            return NON_FINITE
        return OK if (det > 0.0).all() else NEGATIVE_JACOBIAN

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        fem.integrate(
            self._force,
            quadrature=self.quadrature,
            fields={"u": self.u, "v": self.test},
            values=self._values(),
            output=self.f,
            device=self.device,
        )
        wp.launch(
            _scatter_subtract,
            dim=self.f.shape[0],
            inputs=[self.f, self.entry],
            outputs=[out],
            device=self.device,
        )

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        # Always the exact derivative of the internal force.
        self._integrate_stiffness(self.K)
        wp.copy(self.vals, self.K.values, count=self.block_count)
        scale_blocks(self.vals, state.alpha_f)  # FEBio's alpha_f on the stiffness
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def parameters(self) -> dict:
        return {"material": self.params}

    # -- mass ----------------------------------------------------------------

    def element_mass(self) -> np.ndarray:
        """Consistent mass of each element as (E, nodes, nodes) numbers,
        m_ab = density * sum over points of H_a H_b J0 w, on the host
        (FEElasticSolidDomain::MassMatrix at the element's integration rule).
        """
        X = self._nodes_host[self._connectivity]
        if self.element_type == "hex8":
            return consistent_mass(X, self.density)
        # tet4 with FE_TET4G1: one point at the centroid with H_a = 1/4 and
        # J0 w = V, the element volume: (X1 - X0) . ((X2 - X0) x (X3 - X0)) / 6,
        # positive in FEBio's node order.
        volume = np.linalg.det(X[:, 1:] - X[:, :1]) / 6.0
        return self.density * volume[:, None, None] * np.full((1, 4, 4), 1.0 / 16.0)

    def mass_coefficients(self) -> np.ndarray:
        """Consistent mass, one number per stiffness block, in the order of
        the blocks. The blocks here are those of the matrix warp.fem
        assembles, one per pair of nodes that share an element, so the
        element masses are summed into the block of their node pair.
        Computed on the host."""
        nnz = self.block_count
        node_count = self.K.nrow
        offsets = self.K.offsets.numpy()[: node_count + 1]
        node_rows = np.repeat(np.arange(node_count, dtype=np.int64), np.diff(offsets))
        key = node_rows * node_count + self.K.columns.numpy()[:nnz]
        order = np.argsort(key)
        conn = self._connectivity
        wanted = (conn[:, :, None] * node_count + conn[:, None, :]).reshape(-1)
        block = order[np.searchsorted(key[order], wanted)]
        mass = np.zeros(nnz)
        np.add.at(mass, block, self.element_mass().reshape(-1))
        return mass

    def lumped_mass(self) -> tuple:
        """(entries, row sums of the consistent mass), one pair per node of
        every element, on the host: what a constant body force acts through
        (loads/body_force.py)."""
        entries = self.entry.numpy()[self._connectivity]
        return entries.reshape(-1), self.element_mass().sum(axis=2).reshape(-1)

    # -- beyond Term ---------------------------------------------------------

    def element_volume(self) -> np.ndarray:
        """Reference volume of each element as the integration rule gives
        it: the integral of 1 over the element, (E,), on the host."""
        measure = wp.zeros(self.count * self.points, dtype=wp.float64, device=self.device)
        fem.interpolate(_point_measure, at=self.quadrature, dest=measure, device=self.device)
        return measure.numpy().reshape(self.count, self.points).sum(axis=1)

    @property
    def parameter_names(self) -> tuple:
        return tuple(self.material.model.param_names)

    def apply_curves(self, time: float) -> None:
        """Write `live` for `time`: `params` times the load curves."""
        apply_material_curves(self.material, self.params, self.live, time)

    def set_parameters(self, values) -> None:
        """Set `params`, in the order of `parameter_names`: the values of the
        input, before the load curves. Not `material.param_values(time)`,
        which has the curve in it. The kernels read them, times the curves,
        from the next `update`."""
        self.params.assign([self.pvec(*[float(v) for v in values])])

    def plot(self, variable: str) -> np.ndarray:
        """Host copy of a plot variable at the last update, FEBio's name:
        "stress", (E, Q, 3, 3), or "relative volume", (E, Q), which is the
        det F the update already interpolates."""
        if variable == "relative volume":
            return self.detF.numpy().reshape(self.count, self.points).copy()
        if variable != "stress":
            raise KeyError(variable)
        sigma = wp.zeros(self.count * self.points, dtype=mat33d, device=self.device)
        fem.interpolate(
            self._stress,
            at=self.quadrature,
            fields={"u": self.u},
            values=self._values(),
            dest=sigma,
            device=self.device,
        )
        return sigma.numpy().reshape(self.count, self.points, 3, 3)
