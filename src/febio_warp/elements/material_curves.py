# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Load curves on the material parameters of a solid or shell part.

FEBio counterpart: FEModel::EvaluateLoadParameters, which sets a parameter
with a load curve to the value of the input times the curve at the time being
solved. Here the values of the input stay the parameter array, `params`, with
its gradient, and `live`, which the material kernels read, is that array times
the curve values. A kernel writes it at every update, so a tape over the
update carries the gradient to the values of the input. The sections of beams
do the same (beam_domain.SectionCurves).

Design note: docs/design/sensitivity.md, section 8.
"""

# No `from __future__ import annotations` here: Warp reads the kernel's.
from typing import Any

import warp as wp


@wp.kernel
def _scale(params: wp.array(dtype=Any), factor: Any, live: wp.array(dtype=Any)):
    # One row; several rows need this by row.
    live[0] = wp.cw_mul(params[0], factor)


def curved_parameters(bound, pvec, device) -> tuple:
    """(params, live) of a part with the material `bound`, one row each. The
    same array twice if no parameter follows a load curve."""
    row = dict(dtype=pvec, requires_grad=True, device=device)
    values = bound.material.params
    params = wp.array([pvec(*[float(values[k]) for k in bound.model.param_names])], **row)
    if not bound.time_dependent:
        return params, params
    return params, wp.array([pvec(*bound.param_values(0.0))], **row)


def apply_material_curves(bound, params: wp.array, live: wp.array, time: float) -> None:
    """live = params times the curve values at `time`, by a kernel."""
    if not bound.time_dependent:
        return
    curves = bound.material.schedules
    factor = params.dtype(*[float(curves[k](time)) if k in curves else 1.0 for k in bound.model.param_names])
    wp.launch(_scale, dim=1, inputs=[params, factor], outputs=[live], device=params.device)
