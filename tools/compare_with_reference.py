# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Compare a FEBio-Warp run with a stored reference of the FEBio model repository.

    python tools/compare_with_reference.py RUN INPUT.feb REFERENCE.json [--json]

RUN is the plot file `python -m febio_warp run` wrote, or the folder that
holds it (with one .xplt in it). INPUT.feb is the input that was run and
REFERENCE.json a short record of FEBio's last state, such as
references/model_repository/project_153_Parametric_Mitral.json (made by
make_reference.py there).

Reported, at the last state of each:

    the number of states and the last time;
    the displacement: the largest and the root mean square over all nodes,
    and the largest difference of a component at the nodes of the reference,
    each in percent of the reference's largest displacement;
    for an input with trusses, the axial force of each truss part, read
    from the `<stem>_<part>_axial_force.dat` files that `run --axial-force`
    writes beside the plot file: the largest difference in percent of the
    largest force of the part in the reference.

The measures are those of tests/test_model_repository.py, which uses
`differences` from here and holds them to its tolerances. The plot file is in
single precision, which limits the agreement to about 1e-7 of the largest
value. The step counts are not compared: two time steppers that cut the step
back at different steps give different counts for the same problem.

Not compared: a reference's `log_data` (project_134_Dilation_Mitral.json has
it) and medians over the nodes; tests/test_model_repository.py holds those for
the inputs that record them.

A run that is not of the input given (a different number of nodes or trusses,
or nodes the reference names that the input does not have) is refused with a
message, and the exit status is 2; it is 0 when the comparison was made,
whatever the differences.
"""

import argparse
import json
import pathlib
import sys

import numpy as np


def differences(model, ref: dict, displacement, axial_force: dict | None = None) -> dict:
    """The differences of a last state from a reference, as fractions.

    Args:
        model: The model read from the input (febio_warp.io.read_feb).
        ref: The reference, as read from its JSON file.
        displacement: The displacement at the last state, (nodes, 3) in the
            order of the model's nodes.
        axial_force: The axial force at the last state, {part: (trusses,)},
            or None where it was not written.

    Returns:
        {"displacement": {"largest", "root_mean_square", "at_nodes"}, and
        "axial_force": {part: difference}} where there are forces to
        compare. "largest" and "root_mean_square" are the differences of
        those measures, divided by the reference's own; "at_nodes" is the
        largest difference of a component at the reference's nodes, and a
        part's axial force difference the largest at a truss, each divided
        by the largest of the reference (displacement, or force of the part).
    """
    u = np.asarray(displacement, dtype=np.float64)
    if u.shape != (len(model.mesh.node_ids), 3):
        raise ValueError(
            f"the run's displacement has shape {u.shape}, the input has {len(model.mesh.node_ids)} nodes: "
            "is the run of this input?"
        )
    want = ref["displacement"]
    scale = want["largest"]
    try:
        nodes = model.mesh.node_index(want["node_ids"])
    except KeyError:
        raise ValueError(
            "the reference names nodes the input does not have: is it the reference of this input?"
        ) from None
    largest = float(np.linalg.norm(u, axis=1).max())
    rms = float(np.sqrt((u**2).sum(axis=1).mean()))
    out = {
        "displacement": {
            "largest_value": largest,
            "root_mean_square_value": rms,
            "largest": abs(largest - scale) / scale,
            "root_mean_square": abs(rms - want["root_mean_square"]) / want["root_mean_square"],
            "at_nodes": float(np.abs(u[nodes] - np.array(want["values"])).max()) / scale,
        },
    }
    if ref.get("axial_force") and axial_force is not None:
        out["axial_force"] = {}
        for part, values in ref["axial_force"].items():
            force = np.array(values)
            if part not in axial_force:
                out["axial_force"][part] = None
                continue
            ours = np.asarray(axial_force[part], dtype=np.float64)
            if ours.shape != force.shape:
                raise ValueError(f"part {part}: {ours.shape[0]} trusses in the run, {force.shape[0]} in the reference")
            out["axial_force"][part] = float(np.abs(ours - force).max()) / float(np.abs(force).max())
    return out


def plot_file_of(run: pathlib.Path) -> pathlib.Path:
    """The plot file of a run: RUN itself, or the one .xplt in the folder."""
    if run.is_dir():
        found = sorted(run.glob("*.xplt"))
        if len(found) != 1:
            raise SystemExit(f"{run} holds {len(found)} plot files; name the one to compare")
        return found[0]
    return run


def read_axial_force(model, plot: pathlib.Path) -> dict | None:
    """The axial force at the last state of each truss part, from the files
    `run --axial-force` wrote beside the plot file (output/truss_force.py),
    in the order of the part's elements. None where the input has no
    trusses or none of the files is there."""
    from febio_warp.output.logdata import read_data_file

    trusses = [b for b in model.mesh.blocks if b.febio_type == "line2"]
    if not trusses:
        return None
    stem = plot.with_suffix("")
    out = {}
    for block in trusses:
        # The same name as write_axial_force of output/truss_force.py.
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in block.name)
        path = stem.with_name(f"{stem.name}_{safe}_axial_force.dat")
        if not path.exists():
            continue
        *_, (_step, _time, _title, items, values) = read_data_file(path)
        order = {int(i): k for k, i in enumerate(items)}
        try:
            out[block.name] = values[[order[int(i)] for i in block.ids], 0]
        except KeyError:
            raise ValueError(
                f"{path.name} does not hold the trusses of part {block.name}: is the run of this input?"
            ) from None
    return out or None


def compare(run: pathlib.Path, deck: pathlib.Path, reference: pathlib.Path) -> dict:
    """Read a run and its input and compare the last state with a reference."""
    from febio_warp.io import read_feb, read_xplt
    from febio_warp.runfile import matches_sha256

    ref = json.loads(reference.read_text())
    model = read_feb(deck)
    plot_path = plot_file_of(run)
    plot = read_xplt(plot_path)
    axial_force = read_axial_force(model, plot_path)
    row = {
        "input": deck.name,
        "same_input": matches_sha256(deck, ref.get("input_sha256") or ""),
        "reference": {"febio": ref.get("febio"), "states": ref["states"], "time": ref["time"]},
        "states": len(plot.states),
        "time": float(plot.times[-1]),
        "trusses": any(b.febio_type == "line2" for b in model.mesh.blocks),
    }
    row.update(differences(model, ref, plot.variable("displacement")[-1], axial_force))
    return row


def report(row: dict, ref_largest: float) -> str:
    lines = []
    febio = row["reference"]["febio"] or {}
    lines.append(f"{row['input']} against FEBio {febio.get('version')} ({febio.get('build')})")
    if not row["same_input"]:
        lines.append("WARNING: the input is not the file the reference was made from (sha256 differs)")
    lines.append(
        f"states: {row['states']} (reference {row['reference']['states']}; not comparable across time steppers)"
    )
    lines.append(f"last time: {row['time']:.9g} (reference {row['reference']['time']:.9g})")
    d = row["displacement"]
    lines.append(
        f"displacement: largest {d['largest_value']:.6g} (reference {ref_largest:.6g}, {100 * d['largest']:.4f}%), "
        f"RMS {d['root_mean_square_value']:.6g} ({100 * d['root_mean_square']:.4f}%), "
        f"at the reference's nodes {100 * d['at_nodes']:.4f}% of the largest"
    )
    if row["trusses"]:
        if "axial_force" not in row:
            lines.append("axial force: no *_axial_force.dat beside the plot file; run with --axial-force")
        else:
            for part, value in row["axial_force"].items():
                text = "not written" if value is None else f"{100 * value:.4f}% of the part's largest"
                lines.append(f"axial force, {part}: {text}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=pathlib.Path, help="the plot file of the run, or the folder that holds it")
    parser.add_argument("input", type=pathlib.Path, help="the .feb that was run")
    parser.add_argument("reference", type=pathlib.Path, help="the reference JSON")
    parser.add_argument("--json", action="store_true", help="print one line of JSON in place of the report")
    args = parser.parse_args(argv)
    try:
        row = compare(args.run, args.input, args.reference)
    except ValueError as error:
        print(f"not compared: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(row))
    else:
        ref = json.loads(args.reference.read_text())
        print(report(row, ref["displacement"]["largest"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
