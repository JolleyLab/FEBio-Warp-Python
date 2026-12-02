# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Solid material models with history at the integration point.

FEBio counterpart
    FEMaterialPointData with Init and Update: a material keeps variables at
    each material point, FEMaterialPointData::Update moves the values of the
    converged time step to "previous" before the next one, and Stress reads
    the previous values and writes the current ones. FEViscoElasticMaterial
    is the first such material here (materials/viscoelastic.py); damage,
    plasticity and a superelastic law (docs/design/nitinol.md) are of the
    same kind.

Built for Warp, not transcribed
    FEBio updates the point data in place inside Stress. Here a model with
    history is one pure function,

        update(F, g, p, committed, dt) -> (sigma, c, trial)

        F          deformation gradient
        g          geometry vector (material axes, fibers), as for a solid model
        p          float parameters, as for a solid model
        committed  state vector of the point at the last converged time step
                   (read only)
        dt         size of the time step being solved; 0 at time zero
        sigma      Cauchy stress
        c          6x6 spatial tangent in FEBio's tens4ds order: the
                   derivative of the stress with respect to the deformation
                   of this step at the committed state (the consistent
                   tangent), which Newton and the adjoint both need
        trial      state vector of the point for this iterate

    The solver calls it as often as it likes within a time step, always from
    the same committed state. When the time step converges the trial array
    becomes the committed one; when it is cut, the trial is dropped. Nothing
    is written in place, which is what lets the function run in parallel,
    lets a converged State be evaluated again on its own, and lets a tape
    follow the dependence of a step on the state before it:
    d(sigma)/d(committed) and d(trial)/d(committed) are what a reverse sweep
    over the steps of a run carries from step n + 1 to step n
    (docs/design/nitinol.md, section 5).

    This is the contract of materials/uniaxial.py with F in place of an
    axial strain and with the step size, which a rate-dependent law reads
    and a rate-independent one ignores.

What a model must keep to, for the tape
    - Build the trial vector as a new value and write each of its components
      once. Copying the committed vector and overwriting a component gives
      wrong reverse-mode gradients with no warning (found with the uniaxial
      superelastic law; materials/models/nitinol.py).
    - No sum carried through a loop of more than 16 passes: Warp unrolls
      loops of up to 16 passes only, and a carried sum in a loop that is not
      unrolled has no correct adjoint.
    - Double precision. The state vector type is fixed at wp.float64, as the
      element kernels of the reference tier are.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import warp as wp

from .model import MaterialModel


@dataclass(frozen=True)
class HistoryModel(MaterialModel):
    """Descriptor of a solid model with history. Holds functions, not data.

    It has the parameter, geometry, range and option fields of a
    MaterialModel, so the binding, the parameter arrays and the coverage
    report treat it as any other model. It has no `energy`, `cauchy` or
    tangent action of its own: without a committed state and a step size
    those are not defined, and they are None. An element asks for `update`.

    Args:
        state_names: Names of the entries of the state vector, in order.
        initial_state: State of virgin material, one number per entry.
        update: The Warp function `update(F, g, p, committed, dt)`, which
            returns the Cauchy stress, the 6x6 spatial tangent and the trial
            state.
    """

    state_names: tuple = ()
    initial_state: tuple = ()
    update: Callable | None = None

    @property
    def state_size(self) -> int:
        return len(self.state_names)

    def state_vector(self):
        """The Warp vector type of the state (double precision)."""
        return wp.types.vector(length=self.state_size, dtype=wp.float64)

    def initial_states(self, count: int) -> np.ndarray:
        """(count, state_size) rows of the virgin state."""
        return np.tile(np.asarray(self.initial_state, dtype=np.float64), (count, 1))


def has_history(model) -> bool:
    """True for a model that an element must call through `update`."""
    return isinstance(model, HistoryModel)


_POINT_KERNELS = {}


def make_point_kernel(model: HistoryModel):
    """Kernel that updates a batch of material points from their committed
    state: the counterpart of model.make_point_kernel for a model with
    history. For tests, and for fitting a law to a curve without an element."""
    if model in _POINT_KERNELS:
        return _POINT_KERNELS[model]
    pvec = model.param_vector(wp.float64)
    gvec = model.geometry_vector(wp.float64)
    svec = model.state_vector()
    mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float64)
    update = model.update

    def step(
        F: wp.array(dtype=wp.mat33d),
        geom: wp.array(dtype=gvec),
        params: wp.array(dtype=pvec),
        committed: wp.array(dtype=svec),
        dt: wp.float64,
        sigma: wp.array(dtype=wp.mat33d),
        c: wp.array(dtype=mat66),
        trial: wp.array(dtype=svec),
    ):
        i = wp.tid()
        s, cc, new_state = update(F[i], geom[i], params[0], committed[i], dt)
        sigma[i] = s
        c[i] = cc
        trial[i] = new_state

    kernel = wp.kernel(step, module="unique")
    _POINT_KERNELS[model] = kernel
    return kernel


def integrate(model: HistoryModel, F_path, times, params: dict, geometry=None, device=None):
    """Drive one material point through a deformation history, committing
    after every step.

    Args:
        model: The model.
        F_path: (steps, 3, 3) deformation gradients, one per time.
        times: (steps,) times, increasing; the first step has the size
            `times[0]`, so a path that starts at time zero starts with dt 0.
        params: Parameter values by name.
        geometry: Geometry fields by name, as for `MaterialModel.pack_geometry`.
        device: The Warp device; None is the current one.

    Returns:
        Cauchy stress (steps, 3, 3), tangent (steps, 6, 6) and committed
        state (steps, state_size) after each step.
    """
    F_path = np.asarray(F_path, dtype=np.float64).reshape(-1, 3, 3)
    times = np.asarray(times, dtype=np.float64)
    svec = model.state_vector()
    mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float64)
    p = wp.array([model.pack(wp.float64, **params)], dtype=model.param_vector(wp.float64), device=device)
    g = wp.array(model.pack_geometry(1, **(geometry or {})), dtype=model.geometry_vector(wp.float64), device=device)
    committed = wp.array(model.initial_states(1), dtype=svec, device=device)
    kernel = make_point_kernel(model)
    stresses, tangents, states = [], [], []
    before = 0.0
    for F, time in zip(F_path, times, strict=True):
        sigma = wp.zeros(1, dtype=wp.mat33d, device=device)
        c = wp.zeros(1, dtype=mat66, device=device)
        trial = wp.zeros(1, dtype=svec, device=device)
        wp.launch(
            kernel,
            dim=1,
            inputs=[wp.array(F[None], dtype=wp.mat33d, device=device), g, p, committed, float(time - before)],
            outputs=[sigma, c, trial],
            device=device,
        )
        committed, before = trial, time  # commit: the trial array becomes the committed one
        stresses.append(sigma.numpy()[0])
        tangents.append(c.numpy()[0])
        states.append(committed.numpy()[0])
    return np.array(stresses), np.array(tangents), np.array(states)
