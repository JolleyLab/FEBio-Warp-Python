"""The axial force of trusses (the chord tension), written outside FEBio's files.

FEBio counterpart
    None. FEBio writes "stress" and "truss stretch" for a truss domain
    (FELinearTrussDomain::Update, FEPlotTrussStretch) and has no plot or log
    variable for the axial force.

Different, and why
    The tension of a chord is what a chord is judged by, so it is kept per
    state (StateResult.axial_force) and written here. It is not written to
    the plot file or to FEBio's log data: no name of our own goes into a
    FEBio file (docs/design/output.md, section 3.5). It goes to two places
    that are this package's own:

        VTKHDF      a cell array AXIAL_FORCE, zero on cells that are not
                    trusses (io/vtkhdf.py), with `axial_force=True`
        data files  one per truss part, in the layout of a FEBio data file
                    (`*Step`, `*Time`, `*Data`, then "element ID, value"
                    rows with 12 significant digits), so a script that
                    reads FEBio's data files reads these

    From FEBio's own files the same number follows without this package:
    `axial_force_from_febio`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io.atomic import gathering

#: The name of the quantity in this package's own files. Not a FEBio name.
AXIAL_FORCE = "axial force"


def axial_force_from_febio(stress, stretch, area, poisson_ratio: float = 0.5) -> np.ndarray:
    """The axial force of trusses from what FEBio writes for them.

    FELinearTrussDomain::Update stores the Cauchy stress s e (x) e with
    s = tau / J and J = lambda^(1 - 2 v), and the force is N = tau V / l with
    V = L A the reference volume. So

        N = s A lambda^(-2 v)

    with s the trace of the stress tensor (the stress has no other part),
    lambda FEBio's "truss stretch", A the `cross_sectional_area` of the
    domain and v the material's Poisson's ratio (0.5 unless given). For
    v = 0.5 this is s A / lambda: the stress on the current area.

    Args:
        stress: (E, 6) in FEBio's order xx, yy, zz, xy, yz, xz, or (E,) the
            axial stress itself.
        stretch: (E,) "truss stretch".
        area: Reference cross-sectional area, a scalar or (E,).
        poisson_ratio: FEBio's `v` of the truss material.
    """
    stress = np.asarray(stress, dtype=np.float64)
    axial = stress[..., :3].sum(axis=-1) if stress.ndim > 1 else stress
    return axial * np.asarray(area, dtype=np.float64) * np.power(np.asarray(stretch, np.float64), -2.0 * poisson_ratio)


def truss_parts(model, results) -> list:
    """Names of the parts that have an axial force in the results, in the
    order of the mesh."""
    if not results.states:
        return []
    kept = results.states[0].axial_force
    return [b.name for b in model.mesh.blocks if b.name in kept]


def axial_force_path(stem, name: str) -> Path:
    """The file of one truss part."""
    stem = Path(stem)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    return stem.with_name(f"{stem.name}_{safe}_axial_force.dat")


def write_axial_force(model, results, stem, failures: list | None = None) -> list:
    """Write the axial force of every truss part, one file per part:
    `<stem>_<part>_axial_force.dat`. Returns the paths written.

    The layout is that of a data file FEBio writes for a log record with
    `file=`: for each state the lines `*Step`, `*Time` and `*Data`, then one
    row per element, "element ID value", tension positive. `read_data_file`
    of output/logdata.py reads it. `failures` is as in `write_logfile`.
    """
    written = []
    for name in truss_parts(model, results):
        ids = model.mesh.block(name).ids
        text = []
        for state in results.states:
            text.append(
                f"*Step  = {int(getattr(state, 'time_step', 0))}\n"
                f"*Time  = {float(state.time):.9g}\n*Data  = {AXIAL_FORCE}\n"
            )
            text += [f"{int(i)} {value:.12g}\n" for i, value in zip(ids, state.axial_force[name])]
        path = axial_force_path(stem, name)
        with gathering(failures):
            path.write_text("".join(text), encoding="utf-8")
            written.append(path)
    return written
