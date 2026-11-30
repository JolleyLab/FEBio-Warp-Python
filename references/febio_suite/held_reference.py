"""FEBio's results for a suite input run with one change, as a reference.

Usage::

    FEBIO_BIN=/path/to/febio4 python references/febio_suite/held_reference.py TestSuite \
        --build "official 4.x release, Linux, Pardiso"

Some suite inputs differ from what FEBio-Warp runs by one feature that is
not the subject of the input. `co42` (a strip pulled off a rigid surface that
holds it by sticky contact, with release by `max_traction`) is pulled by a
rigid body that is free to move in x and to turn about y; FEBio-Warp reads
rigid bodies that are fixed or moved by the input. With those two components
held the input runs, and still peels the strip off node by node.

This script writes the changed input to a temporary folder, runs FEBio on it
and stores `<case>.json` here: the times of the states (time zero and each
converged step), the iterations of each step, and the displacement of every
node at a few of the states (`steps`, indices into `times`), from FEBio's log (12 significant digits), with the FEBio version, the
build description given on the command line, and the hash of the suite input
the reference came from. Neither the suite input nor the changed input is
stored. It only records what FEBio produced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "small_problems"))
from make_references import read_log  # noqa: E402

LOGGED = '\t\t<logfile>\n\t\t\t<node_data data="ux;uy;uz" delim=","/>\n\t\t</logfile>\n\t</Output>'


def hold(text: str, record: str, components: tuple) -> str:
    """`text` with the named components of one rigid_fixed record set to 1."""
    start = text.index(f'name="{record}"')
    end = text.index("</rigid_bc>", start)
    block = text[start:end]
    for c in components:
        if f"<{c}>0</{c}>" not in block:
            raise ValueError(f"{record}: component {c} is not free in this input")
        block = block.replace(f"<{c}>0</{c}>", f"<{c}>1</{c}>")
    return text[:start] + block + text[end:]


# case: (suite input, the rigid_fixed record changed, the components held, the steps stored, what changes).
CASES = {
    "co42_held": (
        "Verify/co42.feb",
        "RigidFixed54",
        ("Rx_dof", "Rv_dof"),
        (1, 5, 10, 14, 15, 29),
        "components Rx and Rv of rigid body Material3 held (rigid_fixed RigidFixed54), free in the suite input",
    ),
}


def make(febio: str, suite: Path, case: str, build: str) -> dict:
    name, record, components, steps, change = CASES[case]
    source = (suite / name).read_bytes()
    text = hold(source.decode("latin-1"), record, components).replace("\t</Output>", LOGGED)
    with tempfile.TemporaryDirectory() as work:
        (Path(work) / f"{case}.feb").write_text(text, encoding="latin-1")
        subprocess.run(
            [febio, "-i", f"{case}.feb", "-silent"],
            cwd=work,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        log = (Path(work) / f"{case}.log").read_text(errors="replace")
    if "N O R M A L   T E R M I N A T I O N" not in log:
        raise RuntimeError(f"FEBio did not finish {case}")
    version = re.search(r"version (\d+\.\d+\.\d+)", log)
    (nodes,) = read_log(log)
    commit = subprocess.run(
        ["git", "-C", str(suite), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    return {
        "case": case,
        "suite_input": name,
        "suite_commit": commit or None,
        "suite_input_sha256": hashlib.sha256(source).hexdigest(),
        "change": change,
        "febio": {"version": version.group(1) if version else None, "build": build},
        "times": nodes["times"],
        "iterations": [int(n) for n in re.findall(r"number of iterations\s*:\s*(\d+)", log)],
        "data": nodes["data"],
        "items": nodes["items"],
        "steps": list(steps),
        "values": [nodes["values"][s] for s in steps],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("suite", type=Path, help="a checkout of https://github.com/febiosoftware/TestSuite")
    parser.add_argument("--build", required=True, help="description of the FEBio build")
    args = parser.parse_args()
    febio = os.environ.get("FEBIO_BIN")
    if not febio:
        sys.exit("set FEBIO_BIN to the febio4 executable")
    for case in CASES:
        ref = make(febio, args.suite, case, args.build)
        (HERE / f"{case}.json").write_text(json.dumps(ref) + "\n")
        print(f"{case}: {len(ref['times']) - 1} steps, {sum(ref['iterations'])} iterations")


if __name__ == "__main__":
    main()
