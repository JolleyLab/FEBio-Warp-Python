"""Discrete domain: two-node springs as a term.

FEBio counterpart
    FEDiscreteElasticDomain ("discrete") with a discrete elastic material
    ("linear spring", "tension-only linear spring", "nonlinear spring"):
    Update, InternalForces, StiffnessMatrix.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEDiscreteElasticDomain.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FESpringMaterial.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FENonlinearSpring.cpp

Same as FEBio
    The force is along the current axis of the spring, F e, with F the
    material's function of the elongation dl = L - L0 (or of the strain or
    the stretch, for a nonlinear spring with that `measure`). The stiffness
    block is (E - F / L) e (x) e + (F / L) I with E = dF/dL, and a spring of
    zero current length gets FEBio's guard (F = 0, L = 1, e = (1, 1, 1)) in
    the force and the stiffness, and not in the outputs, as in FEBio.
    Springs add no mass. Outputs: "discrete element force" (the vector F e),
    "discrete element signed force" (F), "discrete element stretch",
    "discrete element elongation", "discrete element percent elongation"
    (the fraction), "discrete element length", "discrete element direction".

Different, and why
    FEBio makes one domain per <discrete> entry. Here one domain is a batch
    of all springs that share a kernel, that is, a law with the same code:
    the eight chord groups of the open mitral input are one launch. Each
    spring has the index of its discrete set, and the material parameters are
    one row per set. A set is still addressed as FEBio addresses it, by its
    name: `parameters()` lists the parameter row and the rest lengths of each
    set under "<set name>.material" and "<set name>.rest_length", as views of
    the domain's arrays, and `plot` can return the springs of one set. A
    gradient with respect to a set's row is the gradient for that chord
    group.

    FEBio takes the rest length L0 from the reference node positions. Here it
    is an array per spring that defaults to that length, so a chord or
    neochord length can be a design variable without moving nodes. It carries
    gradients, as the parameter rows do.

A load curve on E or scale
    As FEBio: the input's value times the curve's, set at the time of each
    time step; parameter rows and curve factors are kept apart
    (line2.ParameterCurves). E of the two linear springs must stay positive:
    FEBio validates the scaled value at each time step and ends the run
    where it is not, and so does `update` (InvalidParameterError).

Not implemented
    Springs attached to rigid bodies (FEBio's domain carries the rigid
    rotation degrees of freedom), "discrete composite", "Hill", "torsion
    spring", "experimental spring", deformable springs.
"""

# No `from __future__ import annotations` here: the kernels below are built in a
# closure and Warp evaluates their annotations (pvec) when they are made.
from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import BlockTangent, State, Term
from ..materials.status import NON_FINITE, OK
from ..materials.uniaxial import UniaxialModel
from .line2 import (
    AxialOutputs,
    ParameterCurves,
    axial_internal_force,
    axial_stiffness,
    geometric_length,
    require_no_history,
)

vec3d = wp.vec3d
mat33d = wp.mat33d

_KERNELS = {}


class InvalidParameterError(ValueError):
    """A material parameter out of FEBio's range at a time step, where FEBio
    ends the run with an error (no retry of the time step)."""


def _make_update(model: UniaxialModel):
    """The update kernel of a discrete domain for one spring law."""
    if model in _KERNELS:
        return _KERNELS[model]
    require_no_history(model)
    law = model.update
    pvec = model.param_vector(wp.float64)
    measure = model.option("measure", "elongation")
    is_strain = measure == "strain"
    is_stretch = measure == "stretch"

    def update(
        X: wp.array2d(dtype=vec3d),  # (E, 2) reference positions
        emap: wp.array2d(dtype=wp.int32),  # (E, 2) entry of each node
        u: wp.array(dtype=vec3d),  # solution, one 3-vector per entry
        rest_length: wp.array(dtype=wp.float64),  # (E,) L0
        region: wp.array(dtype=wp.int32),  # (E,) discrete set of each spring
        params: wp.array(dtype=pvec),  # one parameter row per discrete set
        factor: wp.array(dtype=pvec),  # load curve values on them, 1 without a curve
        length: wp.array(dtype=wp.float64),  # (E,) L, or 1 for a collapsed spring
        axis: wp.array(dtype=vec3d),  # (E,) e, or (1, 1, 1) for a collapsed spring
        distance: wp.array(dtype=wp.float64),  # (E,) L as it is, for the outputs
        measure: wp.array(dtype=wp.float64),  # (E,) FEBio's deformation measure s
        axial_force: wp.array(dtype=wp.float64),  # (E,) F, tension positive
        axial_tangent: wp.array(dtype=wp.float64),  # (E,) dF/dL
        status: wp.array(dtype=wp.int32),
    ):
        """Kinematics, law and force of one spring: FEDiscreteElasticDomain::Update
        with FENonlinearSpringMaterial::Force and ::Stiffness."""
        i = wp.tid()
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        r = (X[i, 1] + u[emap[i, 1]]) - (X[i, 0] + u[emap[i, 0]])
        L = wp.length(r)
        L0 = rest_length[i]
        s = L - L0
        ds = one
        if wp.static(is_strain):
            s = (L - L0) / L0
            ds = one / L0
        if wp.static(is_stretch):
            s = L / L0
            ds = one / L0
        F, dF, unused = law(s, wp.cw_mul(params[region[i]], factor[region[i]]), wp.vector(zero, length=1))
        # FEBio, in FESpringMaterial::Stiffness and FENonlinearSpringMaterial:
        # if (Lt == 0) { F = 0; Lt = 1; e = vec3d(1, 1, 1); }
        # The guard is for the force and the stiffness block only. FEBio's
        # outputs are computed from the node positions without it, so the
        # distance between the nodes is kept as it is for them (`plot`).
        collapsed = L == zero
        Lg = wp.where(collapsed, one, L)
        e = wp.where(collapsed, vec3d(one, one, one), r / Lg)
        F = wp.where(collapsed, zero, F)
        if wp.isfinite(F) and wp.isfinite(dF):
            length[i] = Lg
            axis[i] = e
            distance[i] = L
            measure[i] = s
            axial_force[i] = F
            axial_tangent[i] = dF * ds
            status[i] = wp.static(OK)
        else:
            status[i] = wp.static(NON_FINITE)

    kernel = wp.kernel(update, module="unique")
    _KERNELS[model] = kernel
    return kernel


class DiscreteDomain(ParameterCurves, AxialOutputs, Term):
    """All springs of a model that share one law: FEBio "discrete" domains, batched.

    Args:
        name: Name of the term.
        model: The spring law (a uniaxial model whose strain is FEBio's
            deformation measure and whose stress is the spring force).
        X: Reference positions of the two nodes of each spring, shape (E, 2, 3).
        emap: Entry of the `displacement` variable at each node, shape (E, 2).
        params: One parameter row per discrete set, in the order of
            `model.param_names`, shape (S, P).
        region: Discrete set of each spring, shape (E,). All zero unless given.
        set_names: FEBio names of the discrete sets, in row order.
        n_entries: Number of entries of the field table.
        device: Warp device.
        rest_length: Rest length per spring. The distance between the
            reference node positions unless given, as in FEBio.
        curves: Load curves on material parameters, one {parameter index:
            function of time} per discrete set (line2.ParameterCurves): the
            value used at a time is the set's times the curve's.
        positive: Indices of the parameters FEBio requires to be positive
            (E of the linear springs). With a curve on one, a time step
            whose scaled value is not positive stops the run, as FEBio's
            validation of the materials at the start of each time step
            does (FESolver::InitStep).
    """

    internal = True
    febio_type = "discrete"
    element_type = "discrete"

    def __init__(
        self,
        name,
        model,
        X,
        emap,
        params,
        n_entries,
        device,
        region=None,
        set_names=(),
        rest_length=None,
        curves=None,
        positive=(),
    ):
        self.name = name
        self.law = model
        self.device = device
        self.n = n_entries
        self.count = E = len(X)
        self.set_names = tuple(set_names)
        self._update = _make_update(model)
        self.pvec = model.param_vector(wp.float64)

        X = np.asarray(X, dtype=np.float64)
        dev = dict(device=device)
        grad_on = dict(requires_grad=True, **dev)
        self.X = wp.array(X, dtype=vec3d, **dev)
        geometric = geometric_length(self.X)
        # FEBio's L0, the distance between the reference nodes, whatever the
        # rest length is set to.
        self.geometric_length = np.array(geometric)
        self.emap = wp.array(np.asarray(emap, dtype=np.int32), dtype=wp.int32, **dev)
        self.region = wp.array(
            np.zeros(E, np.int32) if region is None else np.asarray(region, np.int32), dtype=wp.int32, **dev
        )
        # Differentiable parameters.
        self.rest_length = wp.array(geometric if rest_length is None else rest_length, dtype=wp.float64, **grad_on)
        self.params = wp.array(np.atleast_2d(np.asarray(params, dtype=np.float64)), dtype=self.pvec, **grad_on)
        self._init_curves(curves, self.params.shape[0], len(model.param_names))
        self.positive = tuple(positive)
        # Element data of the last update.
        self.data = self._new_data(requires_grad=True)
        self.status = wp.zeros(E, dtype=wp.int32, **dev)
        self.block_count = 4 * E
        # Springs of a set are consecutive when the domain is built from a
        # FEBio input. Then each set has a slice of the arrays, and its
        # parameters can be named by the set. Not so for a set without
        # springs, which could not be named: say so.
        empty = [name for k, name in enumerate(self.set_names) if not (self.region.numpy() == k).any()]
        if empty:
            raise ValueError(
                f"discrete set(s) {empty} have no springs: every set named needs at least one spring, "
                "since its parameters and outputs are a slice of the domain's arrays"
            )
        self.set_slices = self._slices_by_set(self.region.numpy(), self.set_names)

    #: `parameters()` returns full names ("<set name>.material"); the system
    #: does not put the term's name in front of them.
    qualified_parameters = True

    @staticmethod
    def _slices_by_set(region, set_names) -> dict:
        slices, start = {}, 0
        for k, name in enumerate(set_names):
            count = int((region == k).sum())
            if count == 0 or not (region[start : start + count] == k).all():
                return {}
            slices[name] = (k, start, start + count)
            start += count
        return slices if start == len(region) else {}

    def _new_data(self, requires_grad: bool) -> dict:
        opts = dict(device=self.device, requires_grad=requires_grad)
        E = self.count
        return dict(
            length=wp.zeros(E, dtype=wp.float64, **opts),
            axis=wp.zeros(E, dtype=vec3d, **opts),
            distance=wp.zeros(E, dtype=wp.float64, **opts),
            measure=wp.zeros(E, dtype=wp.float64, **opts),
            axial_force=wp.zeros(E, dtype=wp.float64, **opts),
            axial_tangent=wp.zeros(E, dtype=wp.float64, **opts),
        )

    def _launch_update(self, state: State, data: dict, status: wp.array) -> None:
        self.apply_curves(state.time)
        wp.launch(
            self._update,
            dim=self.count,
            inputs=[self.X, self.emap, state.u, self.rest_length, self.region, self.params, self.factor],
            outputs=[
                data["length"],
                data["axis"],
                data["distance"],
                data["measure"],
                data["axial_force"],
                data["axial_tangent"],
                status,
            ],
            device=self.device,
        )

    # -- Term ----------------------------------------------------------------

    def update(self, state: State) -> int:
        self._check_positive(state.time)
        self._launch_update(state, self.data, self.status)
        return int(self.status.numpy().max()) if self.count else OK

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        wp.launch(
            axial_internal_force,
            dim=self.count,
            inputs=[self.emap, self.data["axial_force"], self.data["axis"]],
            outputs=[out],
            device=self.device,
        )

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        # The block is the derivative of the force for a law that returns its
        # exact slope, which the laws here do (see nonlinear_spring.py on the
        # one difference from FEBio's finite-difference slope).
        d = self.data
        wp.launch(
            axial_stiffness,
            dim=self.count,
            inputs=[self.emap, d["axial_force"], d["axial_tangent"], d["axis"], d["length"]],
            outputs=[self.rows, self.cols, self.vals],
            device=self.device,
        )
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def parameters(self) -> dict:
        """Differentiable arrays by FEBio's discrete set names. Each entry is
        a view of the domain's own array, so values and gradients are shared
        with it. Without set names (a domain built in code), the whole
        arrays under the term's name."""
        if not self.set_slices:
            return {f"{self.name}.material": self.params, f"{self.name}.rest_length": self.rest_length}
        out = {}
        for name, (row, start, end) in self.set_slices.items():
            out[f"{name}.material"] = self.params[row : row + 1]
            out[f"{name}.rest_length"] = self.rest_length[start:end]
        return out

    def parameter_entries(self, key: str) -> np.ndarray | None:
        """The two end entries of each spring, for the rest lengths of a
        discrete set (or of the whole domain). None for the material
        parameters, which the springs of a set share."""
        if not key.endswith(".rest_length"):
            return None
        emap = self.emap.numpy()
        if not self.set_slices:
            return emap if key == f"{self.name}.rest_length" else None
        name = key[: -len(".rest_length")]
        if name not in self.set_slices:
            return None
        _, start, end = self.set_slices[name]
        return emap[start:end]

    def _check_positive(self, time: float) -> None:
        """FEBio's range check on a parameter that a load curve scales.

        FESolver::InitStep evaluates the curves at the time of the step and
        validates every material again; a spring's E is a plain double
        whose value is then the scaled one, and E > 0 fails with "Invalid
        value for parameter", which ends the run (no retry). FEBio does not
        validate the scaled values at time 0, before the first step."""
        if not self.positive or not self.time_dependent or time <= 0.0:
            return
        values = self.params.numpy() * self.factors_at(time)
        for row, curves in enumerate(self.curves):
            for index in self.positive:
                if index in curves and not values[row, index] > 0.0:
                    name = self.set_names[row] if row < len(self.set_names) else self.name
                    raise InvalidParameterError(
                        f"Invalid value for parameter: {name}.{self.law.param_names[index]} = "
                        f"{values[row, index]:g} at time {time:g} (the load curve on it brings it there; "
                        "FEBio requires it to be positive and stops the run here)"
                    )

    # -- beyond Term ---------------------------------------------------------

    @property
    def parameter_names(self) -> tuple:
        return tuple(self.law.param_names)

    def axial_force(self, state: State) -> wp.array:
        """Signed spring force per spring at `state` (tension positive), in a
        new array. For outputs and objectives; see TrussDomain.axial_force."""
        data = self._new_data(requires_grad=True)
        self._launch_update(state, data, wp.zeros(self.count, dtype=wp.int32, device=self.device))
        return data["axial_force"]

    def plot_by_set(self, variable: str) -> dict:
        """`plot(variable)` split by discrete set: {set name: array}."""
        values = self.plot(variable)
        return {name: values[start:end] for name, (_, start, end) in self.set_slices.items()}

    def plot(self, variable: str) -> np.ndarray:
        """Host copy of a plot variable at the last update, by FEBio's name
        (FEPlotDiscreteElement* in FEBioMechPlot.cpp, and FELogDiscreteElement*
        in FEBioMechData.cpp, which use the same formulas).

        FEBio computes the length, the elongation, the stretch, the percent
        elongation and the direction from the node positions, with no guard
        for a spring of zero length (the guard of the force and the stiffness
        is not applied to them). So these are FEBio's values, on purpose:

            A collapsed spring (current length 0): length 0, elongation -L0,
            stretch 0, percent elongation -1, direction (0, 0, 0), since
            vec3d::unit leaves a zero vector as it is.

            A spring of zero rest length (coincident nodes): stretch and
            percent elongation are L / 0, so inf, and NaN while its length
            is zero too.

        L0 here is the rest length array, which is the distance between the
        reference nodes unless it was set.
        """
        d = self.data
        L, L0 = d["distance"].numpy(), self.rest_length.numpy()
        if variable == "discrete element signed force":
            return d["axial_force"].numpy().copy()
        if variable == "discrete element force":
            return d["axial_force"].numpy()[:, None] * d["axis"].numpy()
        if variable == "discrete element length":
            return L.copy()
        if variable == "discrete element elongation":
            return L - L0
        if variable == "discrete element stretch":
            with np.errstate(divide="ignore", invalid="ignore"):
                return L / L0
        if variable == "discrete element percent elongation":
            # (L - L0) / L0, a fraction, not a percentage
            # (FEPlotDiscreteElementPercentElongation).
            with np.errstate(divide="ignore", invalid="ignore"):
                return (L - L0) / L0
        if variable == "discrete element direction":
            return np.where(L[:, None] == 0.0, 0.0, d["axis"].numpy())
        raise KeyError(variable)
