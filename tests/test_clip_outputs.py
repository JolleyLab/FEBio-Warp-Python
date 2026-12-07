# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The outputs of the clip against FEBio develop (Handoff AG, piece AG1).

Three inputs of references/small_problems (generate_clip_outputs.py), each
run with FEBio's value in every area, its plot file and log data files
written as the command line writes them and read back, and compared with
FEBio develop's (a2a2bdac, `febio_dev/`, the files kept with the reference):

    ou_rigid_lock          two rigid bodies with unknowns, static, a rigid
                           lock from the second step
    ou_strip_moved_block   a rigid body the input moves, static, a contact
                           potential against a shell strip
    ou_clip_a              the mini clip, dynamic, two revolute joints and a
                           contact potential

Compared, at every state:

    log     rigid_body_data (all 40 names) and rigid_connector_data (all
            12), each column against the largest value of the column in
            FEBio's file, to 1e-6 (and 1e-10 beside it for a column that
            stays near zero): measured 6e-7 at most, the forces of the
            augmented Lagrangian lock, and 2e-8 on the clip
    plot    every rigid body variable by part, and the contact traction and
            pressure by surface, against the largest value of the variable,
            to 1e-5: single precision, measured 5e-8 and better. The same
            parts and surfaces carry each variable in every state

Measured December 6, 2026 on CPU and a Quadro RTX 8000 (docs/design/output.md,
section 3.7).
"""

import json
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"

try:
    import warp as wp

    wp.config.quiet = True
    HAVE_WARP = True
except ImportError:
    HAVE_WARP = False


def run_case(case, folder):
    """Run a case, write its files to ``folder``; return (FEBio's, ours) folders and the stem."""
    from febio_warp.analysis.choices import FEBIO
    from febio_warp.analysis.steps import build_system, run
    from febio_warp.io import read_feb, write_xplt
    from febio_warp.output.logdata import write_logfile

    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    model = read_feb(CASES / ref["input"])
    results = run(build_system(model, device=DEVICE, **FEBIO))
    write_xplt(model, results, folder / f"{case}.xplt")
    write_logfile(model, results, folder / f"{case}.log", overwrite=True)
    return CASES / "febio_dev", folder


def by_name(plot, category):
    """{state: {variable: {part or surface name: values}}} of a plot file's domain or surface data."""
    if category == "domain":
        names = {d + 1: plot.domains[d].name for d in range(len(plot.domains))}
    else:
        names = {s.id: s.name for s in plot.surfaces}
    items = plot.dictionary.get(category, [])
    if not items:
        return [{} for _ in plot.states]
    return [
        {items[k].name: {names[i]: v for i, v in values.items()} for k, values in enumerate(state.data[category])}
        for state in plot.states
    ]


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class ClipOutputs(unittest.TestCase):
    def compare(self, case):
        from febio_warp.io.xplt import read_xplt
        from febio_warp.output.logdata import read_data_file

        with tempfile.TemporaryDirectory() as tmp:
            theirs, ours = run_case(case, pathlib.Path(tmp))
            for name in sorted(p.name for p in (theirs / f"{case}.files").iterdir()):
                with self.subTest(file=name):
                    a = read_data_file(theirs / f"{case}.files" / name)
                    b = read_data_file(ours / name)
                    self.assertEqual([r[1] for r in b], [r[1] for r in a])  # the times
                    self.assertEqual(b[0][2], a[0][2])  # the names
                    va, vb = np.array([r[4] for r in a]), np.array([r[4] for r in b])
                    self.assertEqual(vb.shape, va.shape)
                    # Each column against its largest value in FEBio's
                    # file, with 1e-10 beside it: a column that stays near
                    # zero holds round-off only. In a static step the
                    # velocity and acceleration are Newmark's, from the
                    # change of position, the acceleration with 4/dt^2: the
                    # out-of-plane acceleration of the static lock, at most
                    # 4.3e-7, differs by 2.5e-12 on a GPU.
                    scale = np.abs(va).max(axis=(0, 1))
                    np.testing.assert_array_less(np.abs(va - vb).max(axis=(0, 1)), 1e-6 * scale + 1e-10)
            pa, pb = read_xplt(theirs / f"{case}.xplt"), read_xplt(ours / f"{case}.xplt")
            self.assertEqual(len(pb.states), len(pa.states))
            for category in ("domain", "surface"):
                sa, sb = by_name(pa, category), by_name(pb, category)
                for variable in sa[0]:
                    with self.subTest(variable=variable):
                        scale = max((abs(v).max() for s in sa for v in s[variable].values()), default=0.0) or 1.0
                        for k, (a, b) in enumerate(zip(sa, sb, strict=True)):
                            self.assertEqual(set(b[variable]), set(a[variable]), f"state {k}")
                            for item, values in a[variable].items():
                                np.testing.assert_allclose(b[variable][item], values, rtol=0, atol=1e-5 * scale)

    def test_rigid_lock(self):
        self.compare("ou_rigid_lock")

    def test_strip_moved_block(self):
        self.compare("ou_strip_moved_block")

    def test_clip_a(self):
        self.compare("ou_clip_a")


if __name__ == "__main__":
    unittest.main()
