"""Two-node line elements: what trusses and springs have in common.

DRAFT (chordae elements, November 2026). Structure for discussion, not final.

FEBio keeps two domains for two-node elements that carry an axial force:

    "linear-truss"   FELinearTrussDomain, elements of a part, a truss material
    "discrete"       FEDiscreteElasticDomain, element sets of the Discrete
                     section, a discrete (spring) material

    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FELinearTrussDomain.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FEDiscreteElasticDomain.cpp

Both stay separate domains here (elements/truss_domain.py and
elements/discrete_domain.py), because their inputs, parameters, mass and
outputs differ. Their mechanics is one case, though. With a and b the two
nodes, e the unit vector from a to b, l the current length, and N(l) the axial
force (tension positive):

    internal force on b    N e                 (and -N e on a)
    stiffness block        K = (dN/dl - N/l) e (x) e + (N/l) I
    element matrix         [[K, -K], [-K, K]]

FEBio's two stiffness expressions are this K:

    truss    N = tau V / l,  dN/dl = V / l^2 (E_t - tau)
             K = V / l^2 (E_t - 2 tau) e (x) e + (tau V / l^2) I
             (FELinearTrussDomain::ElementStiffness)
    spring   K = (E - F / l) e (x) e + (F / l) I,  E = dF/dl
             (FENonlinearSpringMaterial::Stiffness, FESpringMaterial::Stiffness)

So K is the exact derivative of the internal force for both, and one function
serves both domains. It is also what makes the axial force N the natural
per-element output: the chord tension is N, whichever way the chord is modeled.
"""

from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import State


def uniaxial_has_history(model) -> bool:
    """True for a uniaxial law that keeps history. A law without any has one
    state entry that is always zero (materials/uniaxial.py)."""
    return tuple(model.initial_state) != (0.0,)


def require_no_history(model) -> None:
    """The discrete (spring) domain calls laws without history only.

    A law with history needs committed and trial state arrays on the
    domain, committed on convergence (elements/point_history.py). The truss
    domain has them; for springs that is reserved, so such a law is refused
    there and not run with its history ignored.
    """
    if uniaxial_has_history(model):
        raise NotImplementedError(f"{model.name}: uniaxial laws with history are not yet supported on springs")


@wp.kernel
def _reference_length(
    X: wp.array2d(dtype=wp.vec3d),  # (E, 2) reference positions
    length: wp.array(dtype=wp.float64),  # (E,)
):
    i = wp.tid()
    length[i] = wp.length(X[i, 1] - X[i, 0])


def geometric_length(X: wp.array) -> np.ndarray:
    """Distance between the two reference nodes of each element, computed on
    the device of `X` with the arithmetic of the update kernels.

    FEBio computes the initial and the current length with the same code, so
    an undeformed element has a stretch of exactly 1, and a tension-only law
    is active there (extension >= 0). The same has to hold here. A rest length
    from NumPy on the host does not give it: on CUDA the kernel's length
    differs from NumPy's in the last bit for about one element in nine, and
    half of those would start slack, with no stiffness in the first iteration.
    """
    out = wp.zeros(X.shape[0], dtype=wp.float64, device=X.device)
    wp.launch(_reference_length, dim=X.shape[0], inputs=[X], outputs=[out], device=X.device)
    return out.numpy()


@wp.func
def axial_stiffness_block(N: Any, dN_dl: Any, e: Any, l: Any):
    """K = (dN/dl - N/l) e (x) e + (N/l) I for one two-node axial element."""
    ratio = N / l
    return (dN_dl - ratio) * wp.outer(e, e) + ratio * wp.identity(n=3, dtype=N.dtype)


@wp.kernel
def axial_internal_force(
    emap: wp.array2d(dtype=wp.int32),  # (E, 2) entry of each node
    axial_force: wp.array(dtype=wp.float64),  # (E,) N, tension positive
    axis: wp.array(dtype=wp.vec3d),  # (E,) unit vector from node a to node b
    residual: wp.array(dtype=wp.vec3d),
):
    """residual -= internal force (FEBio's sign, R = external - internal).

    A chord in tension pulls its two nodes toward each other: node a receives
    +N e and node b receives -N e in the residual, as
    FELinearTrussDomain::ElementInternalForces and
    FEDiscreteElasticDomain::InternalForces assemble them. Written for reverse
    mode: it only reads N and e and adds to the residual.
    """
    i = wp.tid()
    f = axial_force[i] * axis[i]
    wp.atomic_add(residual, emap[i, 0], f)
    wp.atomic_sub(residual, emap[i, 1], f)


@wp.kernel
def axial_stiffness(
    emap: wp.array2d(dtype=wp.int32),
    axial_force: wp.array(dtype=wp.float64),  # (E,) N
    axial_tangent: wp.array(dtype=wp.float64),  # (E,) dN/dl
    axis: wp.array(dtype=wp.vec3d),
    length: wp.array(dtype=wp.float64),  # (E,) current length l
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=wp.mat33d),
):
    """Four 3x3 blocks per element, at fixed positions. Not taped."""
    i = wp.tid()
    K = axial_stiffness_block(axial_force[i], axial_tangent[i], axis[i], length[i])
    a = emap[i, 0]
    b = emap[i, 1]
    t = 4 * i
    rows[t] = a
    cols[t] = a
    vals[t] = K
    rows[t + 1] = a
    cols[t + 1] = b
    vals[t + 1] = -K
    rows[t + 2] = b
    cols[t + 2] = a
    vals[t + 2] = -K
    rows[t + 3] = b
    cols[t + 3] = b
    vals[t + 3] = K


@wp.kernel
def sum_axial_force(
    axial_force: wp.array(dtype=wp.float64),
    weight: wp.array(dtype=wp.float64),
    total: wp.array(dtype=wp.float64),
):
    """total[0] += sum_i weight_i N_i: a chord tension output as a kernel.

    An output used as an objective has to be a kernel, so a tape can
    differentiate it (decision O4 of docs/design/output.md). The weights pick
    the chords: one chord, a chord group, or all chords at a papillary tip.
    """
    i = wp.tid()
    wp.atomic_add(total, 0, weight[i] * axial_force[i])


@wp.kernel
def sum_force_on_entries(
    emap: wp.array2d(dtype=wp.int32),  # (E, 2) entry of each node
    axial_force: wp.array(dtype=wp.float64),  # (E,) N, tension positive
    axis: wp.array(dtype=wp.vec3d),  # (E,) unit vector from node a to node b
    weight: wp.array(dtype=wp.float64),  # one value per entry; 1 on the nodes of interest
    total: wp.array(dtype=wp.vec3d),
):
    """total[0] += sum over nodes of weight times the force the elements
    exert on the node: the resultant chord force on a set of nodes.

    An element in tension pulls node a toward node b with N e and node b
    toward node a with -N e. With weight 1 on the nodes of a papillary tip
    and 0 elsewhere, the total is the force the chords exert on that tip (the
    papillary muscle force of this chord set, as a vector). An element with
    both nodes in the set cancels. For a tip held fixed and loaded by nothing
    else, it is minus the reaction there.

    Not a FEBio output as such: FEBio gives the force of each spring
    ("discrete element force") and nodal reaction forces, from which the same
    sum can be formed. It is a kernel here so that it can be an objective.
    """
    i = wp.tid()
    f = axial_force[i] * axis[i]
    wp.atomic_add(total, 0, (weight[emap[i, 0]] - weight[emap[i, 1]]) * f)


class AxialOutputs:
    """Outputs the two line domains share, beyond the Term calls. A domain
    provides `_new_data`, `_launch_update`, `emap`, `count`, `n`, `device`."""

    def force_on(self, state: State, weight: wp.array) -> wp.array:
        """Resultant force the elements exert on a set of nodes at `state`,
        as a (1,) array of 3-vectors: the chord force on a papillary tip.

        `weight` has one value per entry of the field table (`entry_weights`
        makes it from entries): 1 on the nodes of interest, 0 elsewhere. On a
        `wp.Tape` the result depends on `state.u` and on the parameter
        arrays, as `axial_force` does. See sum_force_on_entries.
        """
        data = self._new_data(requires_grad=True)
        self._launch_update(state, data, wp.zeros(self.count, dtype=wp.int32, device=self.device))
        total = wp.zeros(1, dtype=wp.vec3d, device=self.device, requires_grad=True)
        wp.launch(
            sum_force_on_entries,
            dim=self.count,
            inputs=[self.emap, data["axial_force"], data["axis"], weight],
            outputs=[total],
            device=self.device,
        )
        return total

    def entry_weights(self, entries) -> wp.array:
        """A weight array for `force_on`: 1 at `entries`, 0 elsewhere."""
        w = np.zeros(self.n)
        w[np.asarray(entries, dtype=np.int64).ravel()] = 1.0
        return wp.array(w, dtype=wp.float64, device=self.device)


class ParameterCurves:
    """Load curves on material parameters of a line domain, as FEBio has them.

    FEBio counterpart
        A parameter with an `lc` attribute: FEModel::EvaluateLoadParameters
        sets it to its value in the input times the curve's value, and
        FESolver::InitStep calls that once per time step, at the time the
        step solves for, before the step's first iteration
        (FEAnalysis::SolveStep, InitStep(newTime)). The value then holds
        through the iterations of the step. For a truss's E (an
        FEParamDouble) FEBio sets a scale factor; for a spring's E or
        scale (a plain double) it sets the value. Both are the value of
        the input times the curve.

    Here
        The parameter rows (`params`) keep the values of the input, and a
        second array of rows, `factor`, holds the curve values, 1 where a
        parameter has no curve. The kernels use params * factor. `factor`
        is written on the host when the domain is evaluated at a time it was
        not last written for, so a time step writes it once, at the time
        of its state, as FEBio does. The rows stay the design variables: a
        gradient with respect to `params` is that of the input's value,
        with the curve value at each time step as a factor (the derivative
        of the scaled value is the curve value). The curve itself has no
        gradient.

    A domain calls `_init_curves` with one {parameter index: curve} per
    parameter row, where a curve is a function of time.
    """

    def _init_curves(self, curves, rows: int, size: int) -> None:
        self.curves = [dict(c or {}) for c in (curves or [])]
        if self.curves and len(self.curves) != rows:
            raise ValueError(f"{self.name}: {len(self.curves)} rows of curves for {rows} parameter rows")
        self.factor = wp.array(np.ones((rows, size)), dtype=self.pvec, device=self.device)
        self._factor_time = None

    @property
    def time_dependent(self) -> bool:
        """Whether a parameter of the domain follows a load curve."""
        return any(self.curves)

    def factors_at(self, time: float) -> np.ndarray:
        """The curve values at `time`, one row per parameter row (host)."""
        out = np.ones((len(self.curves), self.pvec._length_))
        for row, curves in enumerate(self.curves):
            for index, curve in curves.items():
                out[row, index] = float(curve(time))
        return out

    def apply_curves(self, time: float) -> None:
        """Write `factor` for `time`, if a curve is set and the time is not
        the one it was last written for."""
        if not self.time_dependent or self._factor_time == time:
            return
        self.factor.assign(self.factors_at(time))
        self._factor_time = time
