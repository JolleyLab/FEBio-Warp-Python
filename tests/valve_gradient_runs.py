# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The reverse sweep of a closing valve against central differences of whole
runs, for tests/test_valve_gradient.py.

    python tests/valve_gradient_runs.py OUT.json

runs the open mitral closure and writes its report. It is a process of its own
because both deterministic modes, Warp's and cuDSS's, are to be on before the
package compiles its kernels (tests/deterministic_runs.py has the reason); the
device is FEBIO_WARP_TEST_DEVICE. The small case, `small_valve`, needs no such
mode, and the test calls `check` for it in its own process.

One check serves both cases. The base run keeps its States; `run_gradient`
gives dJ/dp for two outputs J of the end-time State, one sweep each; then each
parameter is moved up and down by a relative step and the model is run again.
What is compared is p dJ/dp, summed over the parameters that move together. `check_parameter_gradients` (sensitivity/check.py) makes the same
comparison; it does not keep the times and the iterations of the runs, by which
a wrong gradient is told from a path that changed, and takes one output.

Outputs
    edge displacement   the norm of the mean displacement of the nodes where the
                        chords of one set meet the leaflet.
    soft contact area   of contact/objectives.py, its traction scale a tenth of
                        the pressure.

Parameters: `c1` of the leaflet material and the rest length of one chord, not
a slack one (its difference would be zero, which the test refuses). The small
case also moves the pressure, the damping `C` and `c0` together, in one pair of
runs: an error in one of them shows unless another cancels it.

This file is not a test module: unittest discovery looks for test*.py.
"""

import os
import sys

if __name__ == "__main__":
    os.environ["FEBIO_WARP_TEST_DETERMINISTIC"] = "1"  # read by support.py, imported before the package

import itertools
import json
import math
import pathlib
import time
import warnings
from dataclasses import dataclass

import numpy as np
import support
import warp as wp

from febio_warp.analysis.choices import PRESETS, linear_settings
from febio_warp.analysis.steps import build_system, run
from febio_warp.contact.objectives import coaptation_measures
from febio_warp.io import read_feb
from febio_warp.model.model import LoadController, Record
from febio_warp.sensitivity.over_steps import run_gradient
from febio_warp.solvers.linear.warp_linear import cudss_installed

CLOSURE_INPUT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "references/febio/originals/cardiofem/valve_pressurization/mitral_p2prolapse.feb"
)

#: The step size of the closure by time, a load curve on `dtmax`. Contact
#: starts and spreads between 0.0018 and 0.007; with 1e-4 throughout, or 5e-5,
#: a node moves more than R_out in a step there and the run fails. 408 steps.
CLOSURE_STEP_SIZES = (
    (0.0, 1e-4),
    (0.0017, 1e-4),
    (0.0018, 4e-5),
    (0.00296, 4e-5),
    (0.003, 2e-5),
    (0.00398, 2e-5),
    (0.004, 1e-5),
    (0.00519, 1e-5),
    (0.0052, 2e-5),
    (0.00598, 2e-5),
    (0.006, 5e-5),
    (0.00695, 5e-5),
    (0.007, 1e-4),
    (0.02, 1e-4),
)


@dataclass(frozen=True)
class Case:
    """What is checked on one model.

    Args:
        name: The name of the case, for messages.
        chords: The discrete set whose leaflet ends give the edge displacement.
        moves: One entry per pair of runs, each a tuple of the parameters that
            move together, as (key of `System.parameters()`, index in that
            array). Entries 0 and 1 of the Lee-Sacks `material` are `c0`, `c1`.
        rel_step: The step of the differences, relative to each parameter.
        traction_scale: The traction scale of the soft contact area.
    """

    name: str
    chords: str
    moves: tuple
    rel_step: float
    traction_scale: float = 1.33


SMALL = Case(
    "small valve",
    "A",
    (
        (("Leaflets.material", 1),),
        (("A.rest_length", 1),),
        (("Pressure.pressure", 0), ("mass damping.C", 0), ("Leaflets.material", 0)),
    ),
    1e-5,
)
CLOSURE = Case("mitral closure", "A1", ((("Part3.material", 1),), (("A1.rest_length", 7),)), 1e-6)


def closure_model():
    """The open mitral closure, converged far enough for a gradient, on a
    prescribed time grid.

    FEBio's stepper sets the grid: `dtforce` 1 takes `dtmax`, here on a load
    curve, as the step size, and `max_retries` 0 makes a failed step an error,
    never a cut-back, which would change the grid of one run."""
    model = read_feb(CLOSURE_INPUT)
    control = model.steps[0].control
    control.child("solver").set("dtol", 1e-8)
    control.child("solver").set("etol", 1e-12)
    stepper = control.child("time_stepper")
    stepper.set("max_retries", 0)
    stepper.set("dtforce", 1)
    stepper.set("dtmax", 1, lc=2)
    if any(lc.id == 2 for lc in model.load_controllers):
        raise ValueError(f"{CLOSURE_INPUT.name} has a load controller 2 already")
    curve = Record("load_controller", {"id": "2", "type": "loadcurve"})
    curve.set("interpolate", "LINEAR")
    curve.set("extend", "CONSTANT")
    model.load_controllers.append(LoadController(2, "loadcurve", curve, np.array(CLOSURE_STEP_SIZES)))
    return model


def small_valve() -> str:
    """The text of a small valve that closes, in the units (mm, kPa, s) and
    with the material, thickness, damping and contact constants of the open
    mitral closure.

    Two flat quad4 shell leaflets, 3 mm wide and 7 and 6 mm long, elements of
    1 mm, hang at 75 degrees from clamped annulus edges 5 mm apart. Four chords
    per leaflet (nonlinear springs, slack over their first 0.5 mm) run from the
    free edge to a fixed papillary node, off the middle of the width so that
    the four differ. A pressure ramped over 2 ms closes the leaflets face to
    face; 40 dynamic steps of 1e-4, BFGS.

    The leaflets must meet face to face. With a geometry whose free edges met
    edge to edge the closed state was unstable: round-off grew over the steps,
    and no difference of runs meant anything."""
    across, width, half, angle = 3, 3.0, 2.5, math.radians(75.0)
    papillary_x, papillary_y, papillary_z = 0.3, 0.4 * width, -10.0
    nodes, quads, annulus, free = [], [], [], []

    def node(x, y, z):
        nodes.append((x, y, z))
        return len(nodes)

    for side, length in ((-1.0, 7), (1.0, 6)):
        grid = [
            [
                node(side * (half - i * math.cos(angle)), width * j / across, -i * math.sin(angle))
                for j in range(across + 1)
            ]
            for i in range(length + 1)
        ]
        annulus += grid[0]
        free.append(grid[-1])
        for a, b in itertools.pairwise(grid):
            for j in range(across):
                quad = [a[j], b[j], b[j + 1], a[j + 1]]
                quads.append(quad if side < 0 else quad[::-1])  # both normals toward the atrium
    papillary = [node(side * papillary_x, papillary_y, papillary_z) for side in (-1.0, 1.0)]

    def ids(items):
        return ",".join(str(i) for i in items)

    def rows(form, items):
        return "\n".join(form.format(i, item) for i, item in enumerate(items, 1))

    coordinates = rows('<node id="{}">{}</node>', [",".join(f"{c:.12g}" for c in x) for x in nodes])
    elements = rows('<elem id="{}">{}</elem>', [ids(q) for q in quads])
    facets = rows('<quad4 id="{}">{}</quad4>', [ids(q) for q in quads])
    thickness = rows('<e lid="{}">{}</e>', ["0.396,0.396,0.396,0.396"] * len(quads))
    chords, springs, links = [], [], []
    for k, (name, edge) in enumerate(zip("AP", free)):
        delems = "".join(f"<delem>{papillary[k]},{n}</delem>" for n in edge)
        chords.append(f'<DiscreteSet name="{name}">{delems}</DiscreteSet>')
        springs.append(f"""<discrete_material id="{k + 1}" name="{name}" type="nonlinear spring">
<scale>60</scale><measure>elongation</measure>
<force type="point"><interpolate>linear</interpolate><extend>extrapolate</extend>
<points><pt>0,0</pt><pt>0.5,0</pt><pt>1.5,1</pt></points></force></discrete_material>""")
        links.append(f'<discrete dmat="{k + 1}" discrete_set="{name}"/>')
    line = "\n".join
    return f"""<?xml version="1.0" encoding="ISO-8859-1"?>
<febio_spec version="4.0">
<Module type="solid"/>
<Material><material id="1" name="Valve" type="isotropic Lee-Sacks">
<density>1.04e-06</density><c0>200</c0><c1>2968.4</c1><c2>0.2661</c2><k>5000</k>
</material></Material>
<Mesh>
<Nodes name="Valve">
{coordinates}
</Nodes>
<Elements type="quad4" name="Leaflets">
{elements}
</Elements>
<NodeSet name="AnnulusNodes">{ids(annulus)}</NodeSet>
<NodeSet name="PapillaryNodes">{ids(papillary)}</NodeSet>
<Surface name="LeafletSurface">
{facets}
</Surface>
{line(chords)}
<SurfacePair name="self"><primary>LeafletSurface</primary><secondary>LeafletSurface</secondary></SurfacePair>
</Mesh>
<MeshDomains><ShellDomain name="Leaflets" mat="Valve" type="elastic-shell">
<shell_thickness>0</shell_thickness><shell_normal_nodal>1</shell_normal_nodal>
</ShellDomain></MeshDomains>
<MeshData><ElementData type="shell thickness" elem_set="Leaflets">
{thickness}
</ElementData></MeshData>
<Boundary>
<bc node_set="AnnulusNodes" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>
<bc node_set="PapillaryNodes" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>
<bc node_set="AnnulusNodes" type="zero shell displacement"><sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>1</sz_dof></bc>
</Boundary>
<Loads><body_load elem_set="Leaflets" type="mass damping"><C>3000</C></body_load></Loads>
<Contact><contact name="Leaflet contact" surface_pair="self" type="contact potential">
<kc>2</kc><p>4</p><R_in>0.2</R_in><R_out>0.5</R_out><R0_min>0</R0_min><w_tol>0.6</w_tol>
</contact></Contact>
<Discrete>
{line(springs)}
{line(links)}
</Discrete>
<Step><step id="1" name="close">
<Control>
<analysis>DYNAMIC</analysis><time_steps>40</time_steps><step_size>0.0001</step_size>
<solver type="solid">
<symmetric_stiffness>symmetric</symmetric_stiffness><max_refs>25</max_refs>
<dtol>1e-09</dtol><etol>1e-14</etol><rtol>0</rtol><lstol>0.9</lstol><min_residual>1e-20</min_residual>
<reform_each_time_step>1</reform_each_time_step><diverge_reform>1</diverge_reform>
<rhoi>0</rhoi><alpha>1</alpha><beta>0.25</beta><gamma>0.5</gamma>
<qn_method type="BFGS"><max_ups>10</max_ups></qn_method>
</solver>
</Control>
<Loads><surface_load name="Pressure" surface="LeafletSurface" type="pressure">
<pressure lc="1">-13.3</pressure><symmetric_stiffness>1</symmetric_stiffness><linear>0</linear>
<shell_bottom>0</shell_bottom>
</surface_load></Loads>
</step></Step>
<LoadData><load_controller id="1" type="loadcurve"><interpolate>SMOOTH</interpolate><extend>CONSTANT</extend>
<points><pt>0,0</pt><pt>0.002,1</pt></points></load_controller></LoadData>
<Output><plotfile type="febio"><var type="displacement"/></plotfile></Output>
</febio_spec>
"""


def edge_displacement(system, chords):
    """`output(u) -> (J, dJ/du)`: the norm of the mean displacement of the
    leaflet ends of the chords of one discrete set (their second nodes)."""
    pairs = next(pairs for name, pairs, *_ in system.model.discrete_sets() if name == chords)
    entries = np.asarray(system.fields.entries_of("displacement", np.unique(pairs[:, 1])))

    def output(u):
        mean = u[entries].mean(axis=0)
        norm = float(np.linalg.norm(mean))
        dJ = np.zeros_like(u)
        dJ[entries] = mean / norm / len(entries)
        return norm, dJ

    return output


def check(case: Case, model, device: str, state: str = "end", say=None) -> dict:
    """The sweep against central differences of runs of `model`, as data.

    Args:
        case: What is checked.
        model: The model, whose time steps are the same in every run.
        device: The device to run on.
        state: The State the outputs are read at and how its gradient is found.
            "end", the end-time State through `run_gradient`, is the one built.
        say: Optional callable for a line per run and per comparison.

    Returns:
        {"case", "state", "deterministic", "runs", "rows"}. A run has its
        `label`, `times`, `iterations` per step and `outputs`, the base run
        first. A row has an `output`, a `parameter`, both values of p dJ/dp
        (`sweep`, `difference`) and their `relative` difference.
    """
    if state != "end":
        raise ValueError(f'state must be "end", got {state!r}')
    say = say or (lambda line: None)
    preset = PRESETS["febio_warp"]
    linear = "fp64-lazy" if wp.get_device(device).is_cuda and cudss_installed() else None
    settings = linear_settings(linear, {}, preset["contact_pattern"])
    system = build_system(model, device=device, **{**preset, "contact_pattern": settings.contact_pattern})
    with warnings.catch_warnings():
        # The measure says its gradient in kc is incomplete; kc is not checked.
        warnings.filterwarnings("ignore", message="the adjoint gradient of 'soft contact area'")
        area = coaptation_measures(system, case.traction_scale).output("soft contact area")
    outputs = {"edge displacement": edge_displacement(system, case.chords), "soft contact area": area}
    runs = []

    def forward(label):
        start = time.perf_counter()
        try:
            results, states = run(system, keep_states=True, **settings.run_arguments())
        except Exception as error:
            raise RuntimeError(f"{case.name}, {label}: the run failed: {type(error).__name__}: {error}") from error
        u = states[-1].u.numpy()
        values = {name: output(u) for name, output in outputs.items()}
        runs.append(
            {
                "label": label,
                "times": [float(s.time) for s in states],
                "iterations": [int(s.iterations) for s in results.states[1:]],
                "outputs": {name: value for name, (value, _) in values.items()},
            }
        )
        say(
            f"{label}: {len(states) - 1} steps, {sum(runs[-1]['iterations'])} iterations, "
            f"{time.perf_counter() - start:.1f} s, {runs[-1]['outputs']}"
        )
        return states, {name: dJ for name, (_, dJ) in values.items()}

    states, seeds = forward("base run")
    gradients = {}
    for name, dJ in seeds.items():
        start = time.perf_counter()
        gradients[name] = run_gradient(system, states, {-1: dJ}, settings.linear_solver)
        say(f"sweep of {name}: {time.perf_counter() - start:.1f} s")
    del states

    rows = []
    arrays = system.parameters()
    for move in case.moves:
        base = {key: arrays[key].numpy().copy() for key, _ in move}
        parameter = " and ".join(f"{key}[{index}]" for key, index in move)
        try:
            for sign in (1.0, -1.0):
                moved = {key: values.copy() for key, values in base.items()}
                for key, index in move:
                    moved[key].flat[index] *= 1.0 + sign * case.rel_step
                for key, values in moved.items():
                    arrays[key].assign(values)
                forward(f"{parameter} {sign * case.rel_step:+.0e}")
        finally:
            for key, values in base.items():
                arrays[key].assign(values)
        up, down = (r["outputs"] for r in runs[-2:])
        for name in outputs:
            difference = (up[name] - down[name]) / (2.0 * case.rel_step)
            sweep = sum(
                float(np.asarray(gradients[name][key]).flat[index]) * float(base[key].flat[index])
                for key, index in move
            )
            relative = abs(sweep - difference) / abs(difference) if difference else math.inf
            rows.append(
                {
                    "output": name,
                    "parameter": parameter,
                    "sweep": sweep,
                    "difference": difference,
                    "relative": relative,
                }
            )
            say(f"{name}, {parameter}: sweep {sweep:.9e}, difference {difference:.9e}, relative {relative:.1e}")
    import febio_warp.contact.in_run as compiled

    mode = str(wp.get_module_options(compiled).get("deterministic"))
    return {"case": case.name, "state": state, "deterministic": mode, "runs": runs, "rows": rows}


def path_text(runs) -> str:
    """The iterations of every run, and where a run leaves the path of the
    base run. The same counts throughout point to the sweep but do not prove the
    same path: the contact pairs may still differ."""
    base = runs[0]
    lines = []
    for r in runs:
        line = f"  {r['label']}: {len(r['iterations'])} steps, {sum(r['iterations'])} iterations"
        if r is not base:
            pairs = zip(r["iterations"], base["iterations"])
            differs = [k for k, (a, b) in enumerate(pairs, 1) if a != b]
            if differs:
                k = differs[0]
                line += (
                    f"; {len(differs)} steps with another count than the base run, the first step {k} "
                    f"(time {r['times'][k]:.6g}: {r['iterations'][k - 1]}, base {base['iterations'][k - 1]})"
                )
            elif len(r["iterations"]) == len(base["iterations"]):
                line += "; the count of the base run in every step"
        lines.append(line)
    if all(r["iterations"] == base["iterations"] for r in runs):
        lines.append(
            "  Every run took the base run's iterations, which points to the gradient; the contact pairs are not "
            "compared, so a changed path is not excluded."
        )
    else:
        lines.append("  The runs took different iterations: the path may have changed, and the difference with it.")
    return "\n".join(lines)


def main(argv):
    """The closure in this process, with both deterministic modes on. A run
    that fails is written as {"error": ...}."""
    from febio_warp.solvers.linear import cudss

    cudss.DETERMINISTIC = True
    wp.config.quiet = True
    say = lambda line: print(f"mitral closure: {line}", file=sys.stderr, flush=True)
    try:
        with wp.ScopedDevice(support.DEVICE):
            report = check(CLOSURE, closure_model(), support.DEVICE, say=say)
    except Exception as error:
        pathlib.Path(argv[0]).write_text(json.dumps({"error": str(error)}))
        raise
    pathlib.Path(argv[0]).write_text(json.dumps(report))


if __name__ == "__main__":
    main(sys.argv[1:])
