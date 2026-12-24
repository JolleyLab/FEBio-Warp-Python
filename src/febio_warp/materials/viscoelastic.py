# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Viscoelasticity: a relaxation series around an elastic material.

FEBio material type : "viscoelastic" (FEViscoElasticMaterial, coupled)
FEBio source        : https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEViscoElasticMaterial.cpp
Used for            : the first material with history at the integration
                      points (materials/history.py). It is the law the
                      history mechanism is checked with against FEBio,
                      before laws FEBio does not have are built on the same
                      mechanism (docs/design/nitinol.md, stage 1).

What FEBio does
    The material holds a child (`elastic`), up to six relaxation terms with
    coefficients g1..g6 and relaxation times t1..t6, and g0. With Se the
    second Piola-Kirchhoff stress of the child at the deformation of the
    time step, Sep the same at the last converged time step and H_i the
    internal variable of term i (FEViscoElasticMaterial::Stress):

        a_i = exp(-dt / t_i),   h_i = (1 - a_i) / (dt / t_i)
        H_i = a_i Hp_i + h_i (Se - Sep)
        S   = g0 Se + sum_i g_i H_i
        sigma = F S F^T / J

    This is the recurrence for the hereditary integral
    S(t) = int G(t - s) dSe/ds ds with G(t) = g0 + sum_i g_i exp(-t / t_i)
    and Se taken linear in time over the step. The tangent is the child's
    spatial tangent times f = g0 + sum_i g_i h_i (FEViscoElasticMaterial::Tangent).

    With a time step of size zero (the state at time zero) Stress returns
    zero and Tangent the child's tangent, and the point data is left alone.

    FEMaterialPointData::Update, at the start of the next time step, copies
    Se and H_i to Sep and Hp_i.

Here
    `viscoelastic(child, terms)` returns a HistoryModel built from the
    child's one-pass function when the kernel is compiled, as a mixture and
    a prestrain material are built.

        parameters   g0, g1..gn, t1..tn, then the child's, prefixed "elastic."
        geometry     the child's fields, prefixed "elastic."
        state        Se (6), then H_1..H_n (6 each), as symmetric tensors in
                     the order xx, yy, zz, xy, yz, xz (FEBio's mat3ds)
        options      terms = n

    Only the first n terms are kept, n being the last term of the input
    whose coefficient is not zero: a term with g_i = 0 adds nothing to the
    stress, and its H_i would be carried for nothing (6 numbers a point).
    FEBio carries all six.

    The tangent is exact. The history enters S as a constant of the step
    (a_i Hp_i - h_i Sep), and the push-forward of a constant S adds no
    material tangent: its part of the stiffness is the initial-stress term,
    which the element forms from sigma. So f c_child is the derivative that
    Newton and the adjoint need, and tests/test_viscoelastic.py holds it
    against differences of the stress.

Not in FEBio
    Nothing: no strain energy is defined (FEBio returns 0), and none is here.

Not built
    "uncoupled viscoelastic" (FEUncoupledViscoElasticMaterial), which needs
    the three-field solid to carry history as well.
"""

from dataclasses import replace
from typing import Any

import warp as wp

from .history import HistoryModel
from .model import GeometryField, MaterialModel, ParamRange

TYPE = "viscoelastic"
CHILD = "elastic"
#: FEViscoElasticMaterial::MAX_TERMS.
MAX_TERMS = 6

_MODELS = {}


def _one_pass(child: MaterialModel):
    # Imported here: materials/febio.py imports this module.
    from .febio import one_pass

    return one_pass(child)


def viscoelastic(child: MaterialModel, terms: int = MAX_TERMS) -> HistoryModel:
    """FEBio's "viscoelastic" around `child`, with its first `terms`
    relaxation terms. One model per child and number of terms, so that two
    parts with the same material tree share their kernels."""
    if not 1 <= terms <= MAX_TERMS:
        raise ValueError(f"viscoelastic: between 1 and {MAX_TERMS} terms, not {terms}")
    if child.formulation != "coupled":
        raise ValueError("viscoelastic: the <elastic> material must be coupled (FEBio has 'uncoupled viscoelastic')")
    key = (child, terms)
    if key in _MODELS:
        return _MODELS[key]
    TERMS = terms
    first = 1 + 2 * TERMS  # g0, g1..gn, t1..tn
    last = first + len(child.param_names)
    child_combined = _one_pass(child)
    size = 6 * (1 + TERMS)
    svec = wp.types.vector(length=size, dtype=wp.float64)

    @wp.func
    def child_params(p: Any):
        return p[first:last]

    @wp.func
    def tensor_at(state: Any, offset: int):
        """The symmetric tensor stored at `offset`: xx, yy, zz, xy, yz, xz."""
        return wp.matrix_from_rows(
            wp.vector(state[offset], state[offset + 3], state[offset + 5]),
            wp.vector(state[offset + 3], state[offset + 1], state[offset + 4]),
            wp.vector(state[offset + 5], state[offset + 4], state[offset + 2]),
        )

    @wp.func
    def update(F: Any, g: Any, p: Any, committed: Any, dt: wp.float64):
        """FEViscoElasticMaterial::Stress and ::Tangent. Se: the child's second
        Piola-Kirchhoff stress; a = exp(-dt/t_i), h_i = (1 - a) t_i/dt, H_i =
        a H_i,n + h_i (Se - Se,n); S = g0 Se + sum g_i H_i; c = (g0 + sum g_i h_i)
        c_child. At dt = 0: zero stress, c_child and the committed (Se, H_i)."""
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        half = wp.float64(0.5)
        # FEBio returns zero stress and the child's tangent for a time step
        # of size zero, and leaves the point data alone. `live` is that
        # switch; the step size used below is 1 where it is off, so that no
        # 0 / 0 is formed for the tape to carry.
        live = wp.where(dt > zero, one, zero)
        step = wp.where(dt > zero, dt, one)

        se, ce = child_combined(F, g, child_params(p))
        J = wp.determinant(F)
        Fi = wp.inverse(F)
        # FEElasticMaterialPoint::pull_back: Se = J F^-1 se F^-T.
        Se = J * Fi * se * wp.transpose(Fi)
        Se = half * (Se + wp.transpose(Se))
        Sep = tensor_at(committed, 0)

        S = p[0] * Se
        f = p[0]
        trial = svec()
        trial[0] = Se[0, 0]
        trial[1] = Se[1, 1]
        trial[2] = Se[2, 2]
        trial[3] = Se[0, 1]
        trial[4] = Se[1, 2]
        trial[5] = Se[0, 2]
        for i in range(TERMS):
            x = step / p[1 + TERMS + i]
            a = wp.exp(-x)
            h = (one - a) / x
            H = a * tensor_at(committed, 6 * (i + 1)) + h * (Se - Sep)
            S = S + p[1 + i] * H
            f = f + p[1 + i] * h
            o = 6 * (i + 1)
            trial[o] = H[0, 0]
            trial[o + 1] = H[1, 1]
            trial[o + 2] = H[2, 2]
            trial[o + 3] = H[0, 1]
            trial[o + 4] = H[1, 2]
            trial[o + 5] = H[0, 2]
        # FEElasticMaterialPoint::push_forward: sigma = F S F^T / J.
        sigma = live * (F * S * wp.transpose(F)) / J
        c = (live * f + (one - live)) * ce
        return sigma, c, live * trial + (one - live) * committed

    def prefixed(name):
        return f"{CHILD}.{name}"

    def strip(values):
        return {k[len(CHILD) + 1 :]: v for k, v in values.items() if k.startswith(CHILD + ".")}

    def checks(check):
        return lambda values: check(strip(values))

    gs = tuple(f"g{i}" for i in range(1, TERMS + 1))
    ts = tuple(f"t{i}" for i in range(1, TERMS + 1))
    names = ("xx", "yy", "zz", "xy", "yz", "xz")
    model = HistoryModel(
        name=f"viscoelastic{TERMS}({child.name})",
        febio_type=TYPE,
        param_names=("g0", *gs, *ts) + tuple(prefixed(n) for n in child.param_names),
        energy=None,
        cauchy=None,
        spatial_tangent_action=None,
        pk1=None,
        tangent_action=None,
        geometry=tuple(GeometryField(prefixed(f.name), f.size) for f in child.geometry),
        # FEBio declares no range for g and t. A relaxation time that is not
        # positive has no meaning in exp(-dt / t), so it is refused here.
        param_ranges=tuple(ParamRange(t, low=0.0, low_closed=False) for t in ts)
        + tuple(replace(r, name=prefixed(r.name)) for r in child.param_ranges),
        # FEViscoElasticMaterial's constructor: g0 = 1, g_i = 0, t_i = 1.
        param_defaults=(("g0", 1.0),)
        + tuple((g, 0.0) for g in gs)
        + tuple((t, 1.0) for t in ts)
        + tuple((prefixed(n), v) for n, v in child.param_defaults),
        param_checks=tuple(checks(c) for c in child.param_checks),
        options=(("terms", TERMS),),
        formulation="coupled",
        authored="composed",
        source="https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEViscoElasticMaterial.cpp",
        state_names=tuple(f"Se_{n}" for n in names) + tuple(f"H{i}_{n}" for i in range(1, TERMS + 1) for n in names),
        initial_state=(0.0,) * size,
        update=update,
    )
    _MODELS[key] = model
    return model
