# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Central differences of whole runs with respect to a patch's template, and
the adjoint against them: the targets and the table of X5 (stages c and d).

docs/design/sensitivity.md, section 16; tests/test_template_gradient.py.

    uv run tools/template_gradient_targets.py            # the table, CPU
    uv run tools/template_gradient_targets.py --write    # and store the targets

For each case, directions V in the template T (smooth, low-order polynomials
of the template's coordinates from a fixed seed; for the cap also the
uniform scale), J(T + h V) and J(T - h V) by whole runs on CPU in float64,
with F0 written into the input from the perturbed template; the directional
derivative (J+ - J-) / 2h, at three steps; and the adjoint's dJ/dT . V. The
rigid directions (two translations and the rotation in the plane) are
reported as dJ/dT . v by the adjoint and by the differences.

For the cap also differences from its converged states: the perturbed input
solved by `equilibrate` from the unperturbed run's state at the same time
(Newton at that time from there, a few iterations), at moves of 1e-5 and
1e-4 mm. These avoid the first solve from the flat template, whose result
carries a noise of about 1e-11 mm in the apex at 0 mmHg (2e-10 of it),
which differences of whole runs at moves of 1e-6 to 4e-6 mm turn into
errors up to 2.3e-5 relative, irregular in the step
(docs/design/sensitivity.md, section 16).
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import warp as wp

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import test_template_gradient as tg  # noqa: E402

from febio_warp.sensitivity.template import attach_template, rigid_directions  # noqa: E402

#: Per case: the smooth directions, whether the uniform scale is one, the
#: states compared, and the steps (the largest move of a template node, mm):
#: the one stored, and two checks. The cap's whole runs start from the flat
#: template at 0 mmHg (19 Newton iterations at time 1), and that first solve
#: ends in a negative Jacobian or fails to converge for a template moved by
#: 1e-4 mm along the uniform scale (and 1e-5 mm in a one-step input), as
#: FEBio's does from the flat start at a scale of 1.03 (patch_planning.md,
#: X3): its steps are kept to a few 1e-6 mm.
CASES = {
    "tp_cyl_strip_30mmHg": {"smooth": 6, "scale": False, "states": {"30mmHg": 1.0}, "steps": (1e-5, 1e-4, 1e-6)},
    "tp_cap_mid_excess_penalty": {
        "smooth": 4,
        "scale": True,
        "states": tg.CAP_STATES,
        "steps": (2e-6, 4e-6, 1e-6),
        "from_state": (1e-5, 1e-4),
    },
}


def directions(case, template):
    """(names, (K, N, 2) directions)."""
    spec = CASES[case]
    names, V = [], []
    if spec["scale"]:
        # The uniform scale of the template about its origin, as the cases
        # scale it (cap_template's `scale`): d/d(scale) with T = scale
        # T_iso, T_iso = T / CAP_EXCESS.
        names.append("scale")
        V.append(np.asarray(template) / tg.generator().CAP_EXCESS)
    smooth = tg.smooth_directions(template, spec["smooth"])
    names += [f"smooth{k + 1}" for k in range(len(smooth))]
    V += list(smooth)
    return names, np.array(V)


def differences(case, template, V, move, states):
    """{state: {output: (J+ - J-) / 2h}} along V, with h = move / max |V|,
    so that no template node moves by more than `move`."""
    text = tg.input_text(case)
    h = move / np.abs(V).max()
    out = {}
    for sign in (1, -1):
        system, kept = tg.solve(tg.with_template(case, template + sign * h * V, text), device="cpu")
        for at, t in states.items():
            values = tg.outputs(case, system, tg.state_at(kept, t))
            for name, J in values.items():
                out.setdefault(at, {}).setdefault(name, 0.0)
                out[at][name] += sign * J / (2 * h)
    return out


def differences_from_state(case, template, V, move, system, kept, states):
    """As `differences`, each perturbed input solved by `equilibrate` from
    the unperturbed run's converged state at the time compared."""
    from febio_warp.analysis.restart import equilibrate
    from febio_warp.analysis.steps import build_system
    from febio_warp.io import read_feb_string

    text = tg.input_text(case)
    h = move / np.abs(V).max()
    out = {}
    for sign in (1, -1):
        moved = build_system(read_feb_string(tg.with_template(case, template + sign * h * V, text)), device="cpu")
        for at, t in states.items():
            state, _ = equilibrate(moved, tg.state_at(kept, t), method="static")
            for name, J in tg.outputs(case, moved, state).items():
                out.setdefault(at, {}).setdefault(name, 0.0)
                out[at][name] += sign * J / (2 * h)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="store the targets in tests/data")
    parser.add_argument("--case", choices=sorted(CASES), action="append")
    args = parser.parse_args()
    wp.config.quiet = True
    wp.init()
    for case in args.case or CASES:
        spec = CASES[case]
        states = spec["states"]
        STEPS = spec["steps"]
        surface, template, _ = tg.case_geometry(case)
        names, V = directions(case, template)
        rigid = rigid_directions(template)
        start = time.time()
        system, kept = tg.solve(tg.input_text(case), device="cpu")
        parameter = attach_template(system, tg.PART, template, surface)
        base = {at: tg.outputs(case, system, tg.state_at(kept, t)) for at, t in states.items()}
        adjoint = {}
        for at, t in states.items():
            state = tg.state_at(kept, t)
            adjoint[at] = {name: tg.output_gradient(case, system, parameter, state, name) for name in base[at]}
        fd = {h: [differences(case, template, v, h, states) for v in V] for h in STEPS}
        fd_rigid = [differences(case, template, v, STEPS[0], states) for v in rigid]
        FROM = spec.get("from_state", ())
        fs = {h: [differences_from_state(case, template, v, h, system, kept, states) for v in V] for h in FROM}
        print(f"\n{case}  ({time.time() - start:.0f} s on CPU)")
        targets = {}
        for at in states:
            targets[at] = {}
            for name in base[at]:
                g = adjoint[at][name]
                stored = [fd[STEPS[0]][k][at][name] for k in range(len(V))]
                targets[at][name] = stored
                print(f"  {at} {name} = {base[at][name]:.9g}")
                for k, v in enumerate(V):
                    a = float(np.sum(g * v))
                    rel = "  ".join(f"{(fd[m][k][at][name] - a) / abs(a): .1e}" for m in STEPS)
                    line = (
                        f"    {names[k]:8s} adjoint {a: .10e}  (cd - adjoint) / |adjoint|, whole runs at {STEPS}: {rel}"
                    )
                    if FROM:
                        rel = "  ".join(f"{(fs[m][k][at][name] - a) / abs(a): .1e}" for m in FROM)
                        line += f" | from the state at {FROM}: {rel}"
                    print(line)
                scale = max(abs(np.sum(g * v)) for v in V)
                for label, v, d in zip(("tx", "ty", "rot"), rigid, fd_rigid, strict=True):
                    a = float(np.sum(g * v))
                    print(f"    {label:8s} adjoint {a: .2e}  cd {d[at][name]: .2e}  (largest |dJ.V| {scale:.3e})")
        if args.write:
            data = {
                "case": case,
                "what": (
                    f"Central differences of whole runs of {case} (references/small_problems/"
                    "generate_template_prestrain.py) with respect to the template T, along the directions "
                    "stored here: (J(T + h V) - J(T - h V)) / 2h, F0 written into the input from the perturbed "
                    "template, by FEBio-Warp on CPU in float64. The target of the adjoint "
                    "(docs/design/sensitivity.md, section 16; tests/test_template_gradient.py). Made by "
                    "tools/template_gradient_targets.py."
                ),
                "h": "h = move / max |V| for each direction, so that no template node moves by more than `move` (mm)",
                "move": STEPS[0],
                "check_moves": list(STEPS[1:]),
                "states": states,
                "outputs": list(base[next(iter(states))]),
                "values": base,
                "names": names,
                "directions": V.tolist(),
                "targets": targets,
                "targets_check_moves": {
                    str(m): {
                        at: {name: [fd[m][k][at][name] for k in range(len(V))] for name in base[at]} for at in states
                    }
                    for m in STEPS[1:]
                },
            }
            if FROM:
                data["from_state"] = (
                    "Differences with each perturbed input solved by equilibrate (analysis/restart.py) from the "
                    "unperturbed run's converged state at the time compared, not from the flat template; at the "
                    "moves given, the first the target"
                )
                data["from_state_moves"] = list(FROM)
                data["targets_from_state"] = {
                    str(m): {
                        at: {name: [fs[m][k][at][name] for k in range(len(V))] for name in base[at]} for at in states
                    }
                    for m in FROM
                }
            path = tg.TARGETS[case]
            path.write_text(json.dumps(data, indent=1) + "\n")
            print(f"  wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
