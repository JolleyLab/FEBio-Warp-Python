# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Committed and trial history of a domain whose material has history.

FEBio counterpart
    FEMaterialPointData::Init and Update, and the Serialize of the material
    points for a restart.

What a domain with history does, whatever its element (the brick domain
has the same in its own file, elements/brick_domain.py; this is the same
mechanism for the line elements, written once):

    committed   the history at the last converged time step, one row per
                point. Never written after it is made: the States of the
                run hold references to it.
    trial       the history of the iterate, which `update` writes.

    A State that is being solved for is evaluated from `committed`. When
    its time step converges, `commit` gives the State the pair (the history
    it started from, the one it ended with), makes the trial array the
    committed one and takes a new trial array. A time step that is cut
    leaves the committed array as it was. A converged State is evaluated
    again from the history it holds, wherever the domain has moved on to.

    The sweeps over the steps of a run read `history`, `trial` and the pair
    of each State (sensitivity/over_steps.py, sensitivity/forward.py).
"""

import numpy as np
import warp as wp

from ..assembly.system import State


class PointHistory:
    """Mixin of a Term. The domain calls `_init_history` when it is built,
    `_history_start` in its update and `_history_evaluated` after it."""

    history = False

    def _init_history(self, svec, initial_rows: np.ndarray) -> None:
        """svec: the Warp vector type of a row. initial_rows: (points, state
        size), the history of virgin material."""
        self.history = True
        self._svec = svec
        self._initial_rows = np.asarray(initial_rows, dtype=np.float64)
        self.committed = self._virgin()
        self.trial = self._new_trial()
        # The State of the last update and the history it was evaluated
        # from, for `commit`.
        self._evaluated = None

    def _virgin(self) -> wp.array:
        return wp.array(self._initial_rows, dtype=self._svec, requires_grad=True, device=self.device)

    def _new_trial(self) -> wp.array:
        return wp.zeros(len(self._initial_rows), dtype=self._svec, requires_grad=True, device=self.device)

    def _history_start(self, state: State) -> wp.array:
        """The history `state` is evaluated from: the one it holds if it
        has converged, the committed one of the domain otherwise."""
        held = state.history.get(self.name)
        return self.committed if held is None else held[0]

    def _history_evaluated(self, state: State, start: wp.array) -> None:
        self._evaluated = None if self.name in state.history else (state, start)

    def commit(self, trial_history=None) -> None:
        if not self.history or self._evaluated is None:
            return
        state, start = self._evaluated
        state.history[self.name] = (start, self.trial)
        self.committed = self.trial
        self.trial = self._new_trial()
        self._evaluated = None

    def restart_data(self) -> dict | None:
        if not self.history:
            return None
        return {"committed": self.committed.numpy()}

    def set_restart_data(self, data: dict | None, state: State) -> None:
        if not self.history:
            return
        self._evaluated = None
        if data is None:
            self.committed = self._virgin()
        else:
            self.committed = wp.array(data["committed"], dtype=self._svec, requires_grad=True, device=self.device)
