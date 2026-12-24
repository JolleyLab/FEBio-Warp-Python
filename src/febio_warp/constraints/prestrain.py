# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The prestrain constraints: a correction of the prestrain between solves.

FEBio constraint types : "prestrain"        (FEGPAConstraint)
                         "in-situ stretch"  (FEInSituStretchConstraint)
FEBio source           : https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEPreStrainConstraint.cpp
                         https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEPreStrainElastic.h
Used for               : a mesh made from an image of loaded tissue. The
                         prestrain an input gives is a first guess; with it
                         the mesh is not in equilibrium and moves. The
                         constraint changes the prestrain until the mesh
                         stays where it was imaged (Maas, Erdemir, Halloran
                         and Weiss 2016, the generalized prestrain algorithm).

What FEBio does
    A prestrain material (materials/prestrain.py) evaluates its child at
    F Fp. At every integration point Fp = Fc F0: F0 from the generator of
    the input, and a correction Fc that starts as the identity. Neither
    constraint adds a force. After a time step has converged, the solver
    asks the constraint to augment (FENewtonSolver::DoAugmentations), and
    the constraint computes a new correction at every point of every part
    with a prestrain material, from the deformation gradient F there (at
    alpha_f in a dynamic step):

        "prestrain"         Fc_next = F Fc
        "in-situ stretch"   Fc_next = Q diag(1 / l, li, li) Q^T,
                            l = |F Q a0|, li = sqrt(l) if isochoric else 1,
                            kept as it was where max_stretch > 0 and l is
                            above it

    with a0 the fiber of the child and Q its material axes. The error is
    the largest norm of Fc_next - Fc over the points of the part
    (mat3d::norm, the largest absolute column sum). The augmentation has
    converged when the error is below `tolerance` (if that is above zero)
    and at least `min_iters` augmentations were made, or `max_iters` were.
    Otherwise Fc_next replaces Fc and the step is iterated again. With
    `update` 0 the constraint does nothing.

    "prestrain" absorbs the deformation into the prestrain, so at the end
    the mesh is back where it started, in equilibrium with a prestrain that
    is no longer the one of the input. "in-situ stretch" sets the stretch of
    the correction along the first material axis from the fiber stretch.

Here
    `PrestrainConstraint` is not a term of the system: it has no residual.
    `build_system` puts it in `System.augmentations`, and the Newton loop
    calls `augment` after a converged iteration (solvers/nonlinear/newton.py).
    It keeps the corrections of the last converged time step (`commit`,
    called by Newton when a time step converges) and returns to them after
    a failed attempt (`rollback`, called by `roll_back` in
    analysis/steps.py), as FEBio's retry reads them back from its dump.
    A State carries them in its restart record under the constraint's name
    (`restart_data`, `set_restart_data`; System.history_holders), as FEBio's
    dump carries Fc, so a continued run starts from the corrections of its
    State. F0 is not in it: it is the input's, read again with the model.

    The corrected prestrain is written where the material reads it: the
    geometry field "prestrain" of the part, which this constraint makes one
    row per integration point (BrickDomain.use_point_geometry). So Fp is
    data of the kernel like any other geometry field, and not a hidden
    history: stress, tangent and the tape see it.

Gradients
    The update between solves is not differentiated. After the run, the
    converged prestrain is geometry of the part, and the adjoint of the
    final state is with respect to the parameters at that prestrain held
    fixed. The dependence of the converged prestrain on a parameter (it is
    the fixed point of the update) is not included; for "prestrain" that
    would be the implicit derivative of "the mesh as given is in
    equilibrium", which is a possible later step (docs/design/prestrain_constraints.md).
    Every State was solved with corrections of its own, so a gradient,
    reverse or forward, at one State or through a run, linearizes each State
    at those its restart record has (sensitivity/adjoint.py,
    `hold_corrections`): also a State a file gave, or one a later time step
    has gone past. It holds them (`hold`) and does not commit them, and gives
    the constraint back as it found it (`leaves_corrections`), so a rerun
    with the update off after a gradient is at the prestrain the last run
    found. `stress_measure` and `rest_measures` read a State the same way. A
    State without a record is taken at the corrections in place, and so is
    any State by the calls below these (`System.update`, `residual` and
    `tangent`, a term's `nodal_force` and `strain_energy`).

Not carried over
    A prestrain material inside a mixture (FEBio looks at the properties of
    a part's material too); a ramp other than 1 on the prestrain gradient;
    parts on shell domains, or on the `warp.fem` route of hex8 and tet4
    (solids="warp.fem": its geometry is by element, so `build` raises).
"""

import numpy as np
import warp as wp

from ..materials import prestrain as prestrain_material

GPA_TYPE = "prestrain"
IN_SITU_TYPE = "in-situ stretch"
TYPES = (GPA_TYPE, IN_SITU_TYPE)
IMPLEMENTED = "implemented"
NOT_SUPPORTED = "not yet supported"
NO_EFFECT = "no effect here"

_SETTINGS = {"update", "tolerance", "min_iters", "max_iters"}
_IN_SITU_SETTINGS = _SETTINGS | {"max_stretch", "isochoric"}
_ELEMENTS = ("hex8", "penta6", "tet4")

vec3d = wp.vec3d
mat33d = wp.mat33d


def _prestrain_parts(model):
    """(block, material record) of the parts whose material is a prestrain material."""
    out = []
    blocks = {block.name: block for block in model.mesh.blocks}
    for domain in model.domains:
        try:
            record = model.material(domain.material).params
        except (KeyError, AttributeError):
            continue
        if domain.name in blocks and record.attrs.get("type") in prestrain_material.TYPES:
            out.append((blocks[domain.name], record))
    return out


def inspect_constraint(record, model):
    """Coverage of one constraint record: (status, note), or None if it is
    not a prestrain constraint."""
    if record.type not in TYPES:
        return None
    allowed = _IN_SITU_SETTINGS if record.type == IN_SITU_TYPE else _SETTINGS
    unknown = [c.tag for c in record.children if c.tag not in allowed]
    if unknown:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(unknown)}"
    parts = _prestrain_parts(model)
    if not parts:
        return NO_EFFECT, "no part has a prestrain material"
    for block, material in parts:
        if block.febio_type not in _ELEMENTS:
            return NOT_SUPPORTED, f"part {block.name}: {block.febio_type} (hex8, penta6 and tet4 are built)"
        generator = material.child("prestrain")
        ramp = generator.child("ramp") if generator is not None else None
        if ramp is not None and ("lc" in ramp.attrs or float(ramp.value) != 1.0):
            return NOT_SUPPORTED, f"part {block.name}: a ramp other than 1 on the prestrain gradient"
        if record.type == IN_SITU_TYPE:
            child = material.child(prestrain_material.CHILD)
            if child is None or child.child("fiber") is None:
                return NOT_SUPPORTED, f"part {block.name}: the <elastic> material has no fiber"
    return (
        IMPLEMENTED,
        "the prestrain correction at every integration point, updated after a converged step until it stops "
        "changing; the adjoint of a run takes the converged prestrain as given",
    )


_KERNELS = {}


def _make_kernel(model, nodes: int, points: int):
    """The update of one part: the deformation gradient at every point, the
    new correction, its error, and (when `apply` is 1) the write of the
    correction and of Fp = Fc F0 into the geometry row of the point. And the
    write alone, of a correction that is given."""
    key = (model.name, nodes, points)
    if key in _KERNELS:
        return _KERNELS[key]
    gvec = model.geometry_vector(wp.float64)
    offsets, offset = {}, 0
    for f in model.geometry:
        offsets[f.name] = offset
        offset += f.size
    P = offsets[prestrain_material.FIELD]
    fiber_name = f"{prestrain_material.CHILD}.fiber"
    axes_name = f"{prestrain_material.CHILD}.mat_axis"
    HAS_FIBER = fiber_name in offsets
    HAS_AXES = axes_name in offsets
    A = offsets.get(fiber_name, 0)
    Q0 = offsets.get(axes_name, 0)
    NODES, POINTS = nodes, points

    def update(
        X: wp.array2d(dtype=vec3d),
        emap: wp.array2d(dtype=wp.int32),
        u: wp.array(dtype=vec3d),
        dN: wp.array3d(dtype=wp.float64),
        F0: wp.array(dtype=mat33d),  # (E Q,) the prestrain of the input
        in_situ: int,
        max_stretch: wp.float64,
        isochoric: int,
        apply: int,
        Fc: wp.array(dtype=mat33d),  # (E Q,) the correction
        geom: wp.array(dtype=gvec),  # (E Q,) geometry rows, by point
        error: wp.array(dtype=wp.float64),  # (1,) largest norm of Fc_next - Fc
    ):
        """One point: F = dx/dX, then the next correction from F and Fc
        (FEGPAConstraint::UpdateFc, or FEInSituStretchConstraint::UpdateFc with
        `in_situ` 1) and its error (FEPreStrainConstraint::Augment). With
        `apply` 1 it is written, with Fp = Fc F0."""
        e, q = wp.tid()
        row = e * POINTS + q
        J0 = mat33d()
        Jt = mat33d()
        for i in range(NODES):
            dn = vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
            Xi = X[e, i]
            J0 = J0 + wp.outer(Xi, dn)
            Jt = Jt + wp.outer(Xi + u[emap[e, i]], dn)
        F = Jt * wp.inverse(J0)
        g = geom[row]
        fc = Fc[row]
        nxt = F * fc  # FEGPAConstraint::UpdateFc
        if in_situ == 1:
            # FEInSituStretchConstraint::UpdateFc.
            Qm = wp.identity(n=3, dtype=wp.float64)
            a0 = vec3d(1.0, 0.0, 0.0)
            if wp.static(HAS_AXES):
                Qm = mat33d(
                    g[Q0], g[Q0 + 1], g[Q0 + 2], g[Q0 + 3], g[Q0 + 4], g[Q0 + 5], g[Q0 + 6], g[Q0 + 7], g[Q0 + 8]
                )
            if wp.static(HAS_FIBER):
                a0 = vec3d(g[A], g[A + 1], g[A + 2])
            stretch = wp.length(F * (Qm * a0))
            nxt = fc
            if max_stretch == 0.0 or stretch <= max_stretch:
                li = wp.float64(1.0)
                if isochoric == 1:
                    li = wp.sqrt(stretch)
                zero = wp.float64(0.0)
                U = mat33d(wp.float64(1.0) / stretch, zero, zero, zero, li, zero, zero, zero, li)
                nxt = Qm * U * wp.transpose(Qm)
        # mat3d::norm of the change: the largest absolute column sum.
        D = nxt - fc
        norm = wp.float64(0.0)
        for j in range(3):
            norm = wp.max(norm, wp.abs(D[0, j]) + wp.abs(D[1, j]) + wp.abs(D[2, j]))
        wp.atomic_max(error, 0, norm)
        if apply == 1:
            Fc[row] = nxt
            Fp = nxt * F0[row]
            for i in range(3):
                for j in range(3):
                    g[P + 3 * i + j] = Fp[i, j]
            geom[row] = g

    def write(
        F0: wp.array(dtype=mat33d),
        Fc: wp.array(dtype=mat33d),
        geom: wp.array(dtype=gvec),
    ):
        row = wp.tid()
        g = geom[row]
        Fp = Fc[row] * F0[row]
        for i in range(3):
            for j in range(3):
                g[P + 3 * i + j] = Fp[i, j]
        geom[row] = g

    _KERNELS[key] = (wp.kernel(update, module="unique"), wp.kernel(write, module="unique"), P)
    return _KERNELS[key]


class PrestrainConstraint:
    """One "prestrain" or "in-situ stretch" constraint of the input, on the
    domains of the parts that have a prestrain material.

    Args:
        record: The constraint record.
        domains: The domain terms (BrickDomain or ThreeFieldDomain) of the
            parts with a prestrain material.
        device: The Warp device.
    """

    #: The analysis steps it acts in, as `Term.steps`: all of them.
    steps = None

    #: What a reader is told of a State file without the corrections
    #: (io/state_file.py).
    restart_lacking = (
        "the file does not say at which prestrain the state was solved: it was written before the corrections of a "
        "prestrain constraint were kept, also where the update was off, or the model it was written for did not have "
        "this constraint; make the state again with this version and this model"
    )

    def __init__(self, record, domains, device):
        self.name = record.attrs.get("name", record.type)
        self.type = record.type
        self.device = device
        # FEPreStrainConstraint's constructor: update on, tolerance 0,
        # min_iters 0, max_iters -1 (no limit).
        self.active = bool(int(record.get("update", 1)))
        self.tolerance = float(record.get("tolerance", 0.0))
        self.min_iters = int(record.get("min_iters", 0))
        self.max_iters = int(record.get("max_iters", -1))
        # FEInSituStretchConstraint's constructor: max_stretch 0, isochoric on.
        self.max_stretch = float(record.get("max_stretch", 0.0))
        self.isochoric = int(bool(int(record.get("isochoric", 1))))
        #: The error of each part at the last augmentation, for a report or a test.
        self.errors = []
        self.parts = []
        for domain in domains:
            domain.use_point_geometry()
            kernel, write, offset = _make_kernel(domain.material.model, domain.nodes, domain.points)
            rows = domain.count * domain.points
            host = domain.geom.numpy()[:, offset : offset + 9].reshape(rows, 3, 3)
            self.parts.append(
                {
                    "domain": domain,
                    "kernel": kernel,
                    "write": write,
                    "F0": wp.array(host, dtype=mat33d, device=device),
                    "Fc": wp.array(np.tile(np.eye(3), (rows, 1, 1)), dtype=mat33d, device=device),
                }
            )
        # The corrections of the last converged state, and the geometry of
        # each part they were written to, which a failed attempt returns to
        # (`commit`, `rollback`).
        self.commit()

    def commit(self, trial_history=None) -> None:
        """Keep the corrections of a converged time step."""
        for part in self.parts:
            part["kept"] = (wp.clone(part["Fc"]), wp.clone(part["domain"].geom))

    def rollback(self) -> None:
        """A failed time step attempt: the corrections of the last converged
        state, in Fc and in the geometry of the part. FEBio's retry reads
        them back from its dump (FEPrestrainMaterialPoint::Serialize writes
        F0 and Fc)."""
        for part in self.parts:
            Fc, geom = part["kept"]
            wp.copy(part["Fc"], Fc)
            wp.copy(part["domain"].geom, geom)

    # The restart record, as a term's (assembly/system.py, `Term`).

    def restart_data(self) -> dict:
        """The corrections of the last converged state, one array per part.
        Given with the update off and the identity too: a State without them
        would be read as "leave what is in place", which is another prestrain
        once a later run of the system has corrected it."""
        return {f"correction{k}": part["kept"][0].numpy().copy() for k, part in enumerate(self.parts)}

    def has_history(self) -> bool:
        return True

    def history_shapes(self) -> dict:
        return {key: tuple(np.shape(v)) for key, v in self.restart_data().items()}

    def set_restart_data(self, data: dict | None, state=None) -> None:
        """Put back the corrections `restart_data` gave, in Fc and in the
        geometry of the parts. None, for a run from the start: the identity,
        as built. A constraint switched off after a run keeps what that run
        found, for a rerun at the converged prestrain (`active`; "Gradients")."""
        if data is None and not self.active:
            self.release()
            return
        self.hold(data)
        self.commit()

    def hold(self, data: dict | None) -> None:
        """`set_restart_data` without the commit, for a gradient at a State:
        the corrections of the last converged state stay kept."""
        for k, part in enumerate(self.parts):
            Fc = part["Fc"]
            values = np.tile(np.eye(3), (len(Fc), 1, 1)) if data is None else data[f"correction{k}"]
            Fc.assign(np.asarray(values, dtype=np.float64))
            self._write(part)

    def release(self) -> None:
        """Back to the kept corrections. Only the prestrain of
        the geometry rows is written, not the rows `rollback` copies: a
        gradient does not undo what a caller set in the rest of them."""
        self.put_back([part["kept"][0] for part in self.parts])

    def in_place(self) -> list:
        """A copy of the corrections the parts have now, for `put_back`."""
        return [wp.clone(part["Fc"]) for part in self.parts]

    def put_back(self, corrections: list) -> None:
        """The corrections `in_place` gave, in Fc and in the geometry."""
        for part, Fc in zip(self.parts, corrections, strict=True):
            wp.copy(part["Fc"], Fc)
            self._write(part)

    def _write(self, part) -> None:
        """Fp = Fc F0 into the geometry rows of the part."""
        wp.launch(
            part["write"],
            dim=len(part["Fc"]),
            inputs=[part["F0"], part["Fc"]],
            outputs=[part["domain"].geom],
            device=self.device,
            record_tape=False,
        )

    def correction(self, part: int = 0) -> np.ndarray:
        """The correction Fc of one part, (E, Q, 3, 3) on the host."""
        p = self.parts[part]
        return p["Fc"].numpy().reshape(p["domain"].count, p["domain"].points, 3, 3)

    def _launch(self, part, state, apply):
        domain = part["domain"]
        error = wp.zeros(1, dtype=wp.float64, device=self.device)
        wp.launch(
            part["kernel"],
            dim=(domain.count, domain.points),
            inputs=[
                domain.X,
                domain.emap,
                # FEBio reads the F its material points hold: at alpha_f in a
                # dynamic step (FEElasticSolidDomain::UpdateElementStress).
                state.domain_u,
                domain.dN,
                part["F0"],
                int(self.type == IN_SITU_TYPE),
                self.max_stretch,
                self.isochoric,
                apply,
            ],
            outputs=[part["Fc"], domain.geom, error],
            device=self.device,
        )
        return float(error.numpy()[0])

    def augment(self, state, naug: int) -> bool:
        """FEPreStrainConstraint::Augment: True when the corrections of every
        part have converged; otherwise they are replaced and the caller
        iterates the step again.

        Args:
            state: The converged state of the iteration.
            naug: The number of augmentations made before this one.
        """
        if not self.active:
            return True
        converged = True
        self.errors = []
        for part in self.parts:
            error = self._launch(part, state, 0)
            self.errors.append(error)
            ok = not (self.tolerance > 0 and error >= self.tolerance)
            if naug < self.min_iters:
                ok = False
            if self.max_iters >= 0 and naug >= self.max_iters:
                ok = True
            if not ok:
                self._launch(part, state, 1)
            converged = converged and ok
        return converged


def build(record, model, terms, device):
    """The constraint of a record, on the domains among `terms` whose part
    has a prestrain material; None when there is none."""
    names = {block.name for block, _ in _prestrain_parts(model)}
    domains = [t for t in terms if getattr(t, "name", None) in names]
    by_element = [t.name for t in domains if not hasattr(t, "use_point_geometry")]
    if by_element:
        # Dropping the constraint here would run the input with the prestrain
        # as given, which is another problem than the one asked for.
        raise ValueError(
            f"constraint {record.type!r}: part(s) {', '.join(by_element)} are on a domain without geometry by "
            'integration point (solids="warp.fem"); use the dedicated kernels (solids="dedicated")'
        )
    return PrestrainConstraint(record, domains, device) if domains else None


__all__ = ["GPA_TYPE", "IN_SITU_TYPE", "TYPES", "PrestrainConstraint", "build", "inspect_constraint"]
