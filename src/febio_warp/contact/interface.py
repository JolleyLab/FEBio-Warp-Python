"""Base class for contact interfaces, in the spirit of FEBio's FEContactInterface.

FEBio organizes contact as interfaces (sliding-elastic, sticky, tied, contact
potential, ...) that each own their surfaces, their search, their enforcement
law and their outputs, behind one set of calls the solver makes: update the
pairing, add to the residual, add to the stiffness, augment, serialize state.
This module gives FEBio-Warp the same seam so that new laws can be added
without touching the solver.

Every interface implements ``contracts.PhysicsTerm`` plus a pairing update and
a result dictionary. One class implements it: ``ContactPotentialTerm`` in
enforcement.py, the volume potential on its own, for code that calls it
without a run.

The contact of a run does not go through this module. Each interface there is
a ``Term`` of assembly/system.py: the volume potential (in_run.py), its
edge-to-surface form (edge_to_surface.py), sliding-elastic (sliding_elastic.py
against a fixed rigid target, sliding_pair.py between two surfaces),
edge-to-surface sliding (edge_to_surface_sliding.py, and edge_sliding.py for
the closest-point form), sticky (sticky.py) and tied contact (tied.py,
tied_elastic.py).

An interface never owns the solver loop. The analysis procedure decides when
``update_pairs`` runs (each Newton iteration for the forward solve, once for a
frozen-pairing adjoint), when ``augment`` runs, and when ``commit`` is called.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import warp as wp


@runtime_checkable
class ContactInterface(Protocol):
    """What the solver may call on any contact law."""

    name: str

    def update_pairs(self, state: Any, sync: bool = True) -> int:
        """Refresh the candidate pairing for ``state``; return the pair count (or 0 if unknown)."""
        ...

    def residual(self, state: Any, history: Any, out: Any) -> None:
        """Add the contact contribution with the internal-force sign to ``out``."""
        ...

    def linearize(self, state: Any, history: Any) -> Any:
        """Return a TangentOperator (apply, apply_transpose) at ``state``."""
        ...

    def augment(self, state: Any) -> bool:
        """Augmented-Lagrangian multiplier update; True when converged or not applicable."""
        ...

    def commit(self, trial_history: Any) -> None: ...

    def rollback(self) -> None: ...

    def results(self) -> dict[str, Any]:
        """Named outputs for io/results (gap, traction, contact area, ...)."""
        ...


class ContactInterfaceBase:
    """Defaults shared by the concrete interfaces: no augmentation, no history."""

    name = "contact"

    def augment(self, state: Any) -> bool:
        return True

    def commit(self, trial_history: Any) -> None:
        return None

    def rollback(self) -> None:
        return None

    def results(self) -> dict[str, Any]:
        return {}


class ContactSet:
    """Several interfaces acting on one state, driven as a unit by the procedure."""

    def __init__(self, interfaces: list[ContactInterface]):
        self.interfaces = list(interfaces)

    def update_pairs(self, state: wp.array, sync: bool = True) -> int:
        return sum(ci.update_pairs(state, sync=sync) for ci in self.interfaces)

    def residual(self, state: wp.array, history: Any, out: wp.array) -> None:
        for ci in self.interfaces:
            ci.residual(state, history, out)

    def linearize(self, state: wp.array, history: Any) -> _SumTangent:
        return _SumTangent([ci.linearize(state, history) for ci in self.interfaces])

    def augment(self, state: wp.array) -> bool:
        return all([ci.augment(state) for ci in self.interfaces])

    def commit(self, trial_history: Any) -> None:
        for ci in self.interfaces:
            ci.commit(trial_history)

    def rollback(self) -> None:
        for ci in self.interfaces:
            ci.rollback()

    def results(self) -> dict[str, Any]:
        out = {}
        for ci in self.interfaces:
            for k, v in ci.results().items():
                out[f"{ci.name}/{k}"] = v
        return out


class _SumTangent:
    def __init__(self, parts):
        self.parts = parts

    def apply(self, vector, out) -> None:
        for t in self.parts:
            t.apply(vector, out)

    def apply_transpose(self, vector, out) -> None:
        for t in self.parts:
            t.apply_transpose(vector, out)
