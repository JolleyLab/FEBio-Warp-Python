"""Inputs of a settled state and their FEBio references.

    PYTHONPATH=src python references/settled_state/make.py --febio FEBIO

Writes, in this folder, four inputs that end while the model still moves,
from inputs of references/small_problems; for each (of the truss, the static one), the two inputs that
`febio_warp.analysis.settle.write` makes of it, <case>_dynamic.feb and
<case>_static.feb; and what FEBio gives at the end of each of those,
<case>_<kind>.json: the last row of every log record, FEBio's version, the
build and the hash of the input.

    block          bk_mass_damping cut to 50 time steps: one Control, the
                   loads for the whole model
    block_in_step  the same with half of the pressure declared in a Step
    truss          two bars, shallow, a load that snaps them through: roots
                   of the static equations far from where the motion goes
    fold           vl_fold_truss_chords: shells, trusses, contact

tests/test_settled_state.py compares `write` with the stored inputs and this
code with the references. FEBio is develop at a2a2bdac, with MKL Pardiso, one
thread.
"""

import argparse
import json
import pathlib
import re
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
SMALL = HERE.parent / "small_problems"
sys.path.insert(0, str(SMALL))

from make_references import make_reference  # noqa: E402

from febio_warp.analysis.settle import write  # noqa: E402


#: Where the default of `write` is too short.
MAX_FACTOR = {"fold": 8.0}


def block() -> str:
    text = (SMALL / "inputs" / "bk_mass_damping.feb").read_text()
    text = text.replace("<time_steps>200</time_steps>", "<time_steps>50</time_steps>")
    return text.replace('data="uz;vz"', 'data="ux;uy;uz"')


def block_in_step() -> str:
    text = block()
    control = re.search(r"\t<Control>.*?</Control>\n", text, re.S).group(0)
    load = re.search(r"\t\t<surface_load.*?</surface_load>\n", text, re.S).group(0)
    half = load.replace("-0.05", "-0.025")
    step = (
        '\t<Step>\n\t\t<step id="1" name="pull">\n' + control + "\t\t\t<Loads>\n"
        + half.replace('"pull"', '"pull_step"') + "\t\t\t</Loads>\n\t\t</step>\n\t</Step>\n"
    )  # fmt: skip
    return text.replace(control, "").replace(load, half).replace("\t<LoadData>", step + "\t<LoadData>")


def truss() -> str:
    text = (SMALL / "inputs" / "ch_truss_rest_length.feb").read_text()
    control = re.search(r"\t<Control>.*?</Control>", block(), re.S).group(0)
    parts = {
        r"<!--.*?-->": "<!-- Two shallow bars with a sudden load on the apex. Synthetic. -->",
        r"\t<Control>.*?</Control>": control.replace("<time_steps>50<", "<time_steps>38<"),
        r"<density>.*?</density>": "<density>0.02</density>",
        r"<node id=.*</node>": '<node id="1">-10,0,0</node>\n\t\t\t<node id="2">10,0,0</node>\n\t\t\t<node id="3">0,0,1</node>',
        r"<elem id=.*</elem>": '<elem id="1">1,3</elem>\n\t\t\t<elem id="2">2,3</elem>',
        r">1,2,3</NodeSet>": ">1,2</NodeSet>",
        r">4</NodeSet>": ">3</NodeSet>",
        r">4</node_data>": ">3</node_data>",
        r"</bc>": '</bc>\n\t\t<bc name="line" node_set="junction" type="zero displacement">\n'
        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>0</z_dof>\n\t\t</bc>",
        r"<Loads>.*?</Loads>": '<Loads>\n\t\t<nodal_load name="push" node_set="junction" type="nodal_load">\n'
        '\t\t\t<relative>0</relative><dof>z</dof><scale lc="1">-0.2</scale>\n\t\t</nodal_load>\n'
        '\t\t<body_load elem_set="Chords" type="mass damping"><C>0.3</C></body_load>\n\t</Loads>',
        r"<pt>0,0</pt>": "<pt>0,1</pt>",
    }
    for old, new in parts.items():
        text, count = re.subn(old, lambda _, new=new: new, text, flags=re.S)
        assert count == 1, old
    return text


def fold() -> str:
    text = (SMALL / "inputs" / "vl_fold_truss_chords.feb").read_text()
    for part in ("Leaflet", "Chords", "FlapChord"):  # a name each: C is a parameter
        text = text.replace(f'<body_load elem_set="{part}"', f'<body_load name="damping {part}" elem_set="{part}"')
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--febio", required=True, help="FEBio develop at a2a2bdac, with MKL Pardiso")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    for case, make in (("block", block), ("block_in_step", block_in_step), ("truss", truss), ("fold", fold)):
        source = HERE / f"{case}.feb"
        source.write_text(make())
        for kind in ("static",) if case == "truss" else ("dynamic", "static"):
            deck = HERE / f"{case}_{kind}.feb"
            write(source, deck, settle=kind, max_factor=MAX_FACTOR.get(case, 5.0), device=args.device)
            with tempfile.TemporaryDirectory() as work:
                work = pathlib.Path(work)
                ref = make_reference(args.febio, deck, work, "source build, Linux, MKL Pardiso, one thread", out=work)
                assert ref is not None, f"FEBio failed on {deck.name}"
                version = re.search(r"version (\S+)", (work / f"{deck.stem}.log").read_text())
            ref["febio"]["version"] = version.group(1)  # with the commit
            ref["input"] = deck.name
            for record in ref["records"]:
                record["times"], record["values"] = record["times"][-1:], record["values"][-1:]
            (HERE / f"{case}_{kind}.json").write_text(json.dumps(ref, indent=1) + "\n")
            print(deck.name, ref["febio"]["version"], ref["records"][0]["times"])


if __name__ == "__main__":
    main()
