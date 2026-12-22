"""Generate pinned FEBio references for the small problems.

Usage::

    FEBIO_BIN=/path/to/febio4 python references/small_problems/make_references.py \
        --build "official 4.x release, Linux, Pardiso"

For each input file in ``inputs/`` this runs FEBio once and writes
``febio/<case>.json``: the data records FEBio wrote to its log file, with the
FEBio version, the build description given on the command line, and the hash
of the input file the reference came from. A reference is valid only for the
input with that hash.

This script only records what FEBio produced. It does not check FEBio's
results against anything. The comparison the harness makes is FEBio-Warp
against these files (see docs/design/verification.md).

FEBio writes log data with 12 significant digits, so a comparison against a
reference can be no tighter than about 1e-11 relative.

``--only CASE ...`` makes the references of the cases named and leaves the
others as they are. For a case in ``KEEP_FILES``, whose subject is the output
itself, FEBio's plot file (single precision) and the data files its log
records name with ``file=`` are stored beside the reference, as
``febio/<case>.xplt`` and ``febio/<case>.files/``.

``--out FOLDER`` writes the references to ``FOLDER/`` in place of
``febio/``: the references of another FEBio build beside those of the pin,
not in place of them. ``febio_dev/`` holds those of FEBio develop at the
commit each names, for the contact potential of FEBio's commit 95d1998a
(``contact="febio-dev"``; docs/design/contact_in_run.md, decision K7).
``--threads`` sets OMP_NUM_THREADS of the run (1 by default).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent

#: Cases whose plot file and log data files are kept (see the docstring).
KEEP_FILES = (
    "vo_fold_with_chords",
    "ch_truss_chords",
    "ch_spring_zero_lengths",
    "bk_surface_reaction_force",
    # The contact outputs of sliding-elastic in both forms (generate_sliding_auglag.py).
    "se_plot_patch_to_target",
    "se_al_plot_patch_to_target",
    "bm_cantilever_3d",
    "bm_spun_arm",
    "bm_retry_one_element",
    # The strain energy outputs of shells (generate_shell_energy.py).
    "en_biaxial_tri3_isotropic_elastic",
    "en_biaxial_tri3_neo_hookean",
    "en_biaxial_tri3_mooney_rivlin_three",
    "en_biaxial_quad4_isotropic_elastic",
    "en_biaxial_quad4_neo_hookean",
    "en_biaxial_quad4_mooney_rivlin_three",
    "en_biaxial_quad4_viscoelastic",
    "en_biaxial_quad4_prestrain",
    "en_pressure_tri3",
    "en_pressure_quad4",
    "en_patch_mooney_rivlin",
    # The outputs of the clip (generate_clip_outputs.py).
    "ou_rigid_lock",
    "ou_strip_moved_block",
    "ou_clip_a",
    # The plot and output levels (generate_tpvr_readers.py).
    "bk_levels_step_final_zero0",
    "bk_levels_step_final_zero1",
    "bk_levels_mixed",
    "bk_levels_final",
    "bk_plot_stride",
    # The element and nodal outputs of the material points (generate_element_outputs.py).
    "oe_block_rhoi05",
    "oe_truss_chords_rhoi05",
    "oe_block_midpoint",
    "oe_shell_dynamic_static",
    "oe_three_field_dynamic_static",
    "oe_strip_rigid_block",
    # The small TPVR deployment (generate_tpvr_deploy.py): PLOT_STEP_FINAL and two node_data files.
    "tv_small_deploy",
    "tv_small_deploy_short",  # the example run compares its plot file (examples/tpvr/small_deploy.toml)
)

RECORD = re.compile(
    r"Data Record #(\d+)\n=+\nStep = \d+\nTime = ([^\n]+)\nData = ([^\n]+)\n((?:[^\n]+\n)*)"
)


def read_log(text: str) -> list[dict]:
    """Collect FEBio's log data records as {data, items, times, values}.

    ``values[t][i]`` holds the row for time ``times[t]`` and item ``items[i]``
    (a node or element id), one number per name in ``data``.
    """
    records: dict[int, dict] = {}
    for m in RECORD.finditer(text):
        if m.group(4).startswith("File = "):
            # A record with file="...": its rows are in that file, not in
            # the log (kept for the cases in KEEP_FILES).
            continue
        rows = [
            [float(x) for x in re.split(r"[,\s]+", line.strip())]
            for line in m.group(4).splitlines()
            # A row starts with the id of its item. Anything else is a line
            # FEBio wrote into the log after the record (the time stepper's
            # "MUST POINT CONTROLLER: adjusting time step").
            if line.strip()[:1].isdigit()
        ]
        rec = records.setdefault(
            int(m.group(1)),
            {"data": m.group(3).split(";"), "items": None, "times": [], "values": []},
        )
        rec["items"] = [int(r[0]) for r in rows]
        rec["times"].append(float(m.group(2)))
        rec["values"].append([r[1:] for r in rows])
    return [records[k] for k in sorted(records)]


def make_reference(
    febio: str, deck: Path, work: Path, build: str, out: Path | None = None, threads: int = 1
) -> dict | None:
    out = out or HERE / "febio"
    work.mkdir(parents=True, exist_ok=True)
    local = work / deck.name
    shutil.copy(deck, local)
    subprocess.run(
        [febio, "-i", local.name, "-silent"],
        cwd=work,
        env={**os.environ, "OMP_NUM_THREADS": str(threads)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    text = local.with_suffix(".log").read_text(errors="replace")
    if "N O R M A L   T E R M I N A T I O N" not in text:
        return None
    version = re.search(r"version (\d+\.\d+\.\d+)", text)
    if deck.stem in KEEP_FILES:
        shutil.copy(local.with_suffix(".xplt"), out / f"{deck.stem}.xplt")
        files = out / f"{deck.stem}.files"
        files.mkdir(exist_ok=True)
        for name in re.findall(r'file\s*=\s*"([^"]+)"', deck.read_text()):
            shutil.copy(work / name, files / name)
    return {
        "case": deck.stem,
        "input": f"inputs/{deck.name}",
        "input_sha256": hashlib.sha256(deck.read_bytes()).hexdigest(),
        "febio": {"version": version.group(1) if version else None, "build": build},
        "records": read_log(text),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build", required=True, help="description of the FEBio build")
    parser.add_argument("--work", type=Path, default=HERE / "outputs")
    parser.add_argument("--only", nargs="+", default=None, help="make the references of these cases only")
    parser.add_argument("--out", default="febio", help="folder beside this script for the references (febio)")
    parser.add_argument("--threads", type=int, default=1, help="OMP_NUM_THREADS of the FEBio runs (1)")
    args = parser.parse_args()
    febio = os.environ.get("FEBIO_BIN")
    if not febio:
        sys.exit("Set FEBIO_BIN to a FEBio executable.")

    out = HERE / args.out
    out.mkdir(exist_ok=True)
    for deck in sorted((HERE / "inputs").glob("*.feb")):
        if args.only and deck.stem not in args.only:
            continue
        ref = make_reference(febio, deck, args.work, args.build, out, args.threads)
        if ref is None:
            print(
                f"{deck.stem}: FEBio did not terminate normally; no reference written"
            )
            continue
        (out / f"{deck.stem}.json").write_text(
            json.dumps(ref, separators=(",", ":")) + "\n"
        )
        # A case whose records all go to data files (file=) has none in the log.
        states = len(ref["records"][0]["times"]) if ref["records"] else "its data files'"
        print(f"{deck.stem}: {len(ref['records'])} records, {states} states")


if __name__ == "__main__":
    main()
