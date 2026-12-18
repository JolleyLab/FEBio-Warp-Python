# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A restart, for every term with history (docs/design/restart.md, section
13; Handoff BG, part BG4).

For one input per term with history and per prestrain constraint, the
inputs of the retry test (tests/test_retry_path.py, `TERMS`): the input is
run to its end, the State nearest the middle of its converged time steps is
written to a file, a new process builds the system again, reads the State
and continues the run to the end, and the two are compared
(tools/restart_sweep.py, `compare`):

    on the CPU, full Newton         1e-9 of the largest displacement, and
                                    the same iteration counts
    where the input's strategy      ten times the input's dtol
    reforms at a restart
    on a GPU                        the input's dtol, and counts within one

The new process continues the States of every term of a class at once, so
that a test pays for one start of Warp and not one per term. The terms whose
runs are slow in the retry test (`SLOW`) are in the comprehensive tier here
too.

`Guard`: every term class that keeps something from one converged state to
the next (it overrides `commit` or `restart_data`) is in `TERMS`, so that a
new term with history comes with its restart test here and its retry test.
"""

import copy
import importlib
import importlib.util
import inspect
import json
import os
import pathlib
import pkgutil
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_retry_path import CASES, SLOW, TERMS, with_time_stepper

import febio_warp
from febio_warp.analysis.steps import build_system
from febio_warp.assembly.system import Term
from febio_warp.io import read_feb_string

wp.config.quiet = True

ROOT = pathlib.Path(__file__).resolve().parents[1]
# tools/ is not a package: load the script as a module.
_spec = importlib.util.spec_from_file_location("restart_sweep", ROOT / "tools" / "restart_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)


def in_four_time_steps(case):
    """The input of one time step in four: a State in the middle of its time
    steps to restart from (the prestrain inputs of `TERMS` have one)."""
    text = (CASES / f"{case}.feb").read_text()
    changed = text.replace("<time_steps>1</time_steps>", "<time_steps>4</time_steps>", 1).replace(
        "<step_size>1</step_size>", "<step_size>0.25</step_size>", 1
    )
    assert changed.count("<time_steps>4</time_steps>") == 1 and "<step_size>0.25</step_size>" in changed, case
    model = with_time_stepper(read_feb_string(changed))
    return lambda: build_system(copy.deepcopy(model), device=DEVICE)


#: The inputs of `TERMS`, those of one time step in four.
INPUTS = {
    **TERMS,
    "prestrain constraint": lambda: in_four_time_steps("ps_gpa_block"),
    "in-situ stretch constraint": lambda: in_four_time_steps("ps_in_situ_constraint_block"),
}


def continue_in_a_new_process(names, where):
    """Continue the State of each term of `names` in `where` in one new
    process (this file run as a script), which writes what `compare` needs."""
    argv = [sys.executable, __file__, "--continue", str(where), *names]
    # The device of the tests, which support.py reads when it is imported.
    env = dict(os.environ, FEBIO_WARP_TEST_DEVICE=DEVICE)
    done = subprocess.run(argv, capture_output=True, text=True, timeout=1800, check=False, env=env)
    if done.returncode != 0:
        raise RuntimeError(f"the process that continues the runs failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")


def _slug(name):
    return re.sub(r"\W+", "_", name).strip("_")


class _Restart:
    """The runs of the terms `names`, and the check of one."""

    names = []

    @classmethod
    def setUpClass(cls):
        cls.where = pathlib.Path(tempfile.mkdtemp())
        cls.full = {}
        for name in cls.names:
            system = INPUTS[name]()()
            cls.full[name] = sweep.uninterrupted(system, cls.where / f"{_slug(name)}.npz")
        continue_in_a_new_process([n for n in cls.names if cls.full[n]["middle"] is not None], cls.where)

    @classmethod
    def tearDownClass(cls):
        import shutil

        shutil.rmtree(cls.where, ignore_errors=True)

    def check(self, name):
        if DEVICE.startswith("cuda") and name in GPU_PARTS:
            self.skipTest(GPU_PARTS[name])
        full = self.full[name]
        self.assertIsNotNone(full["middle"], f"{name}: {full['steps']} converged time steps, no middle to restart from")
        data = json.loads((self.where / f"{_slug(name)}.json").read_text())
        data["u"] = np.load(self.where / f"{_slug(name)}_u.npy")
        verdict = sweep.compare(full, data, DEVICE)
        self.assertEqual(verdict["result"], "pass", f"{name}: {verdict.get('why')} ({verdict['rule']})")


class Restart(_Restart, unittest.TestCase):
    """The terms of `TERMS` that are not slow."""

    names = [name for name in TERMS if name not in SLOW]


@comprehensive_tier("the terms whose runs are slow (test_retry_path.SLOW): about 20 s")
class RestartSlow(_Restart, unittest.TestCase):
    names = [name for name in TERMS if name in SLOW]


#: Findings of the restart sweep (docs/design/restart.md, section 13), held
#: here as expected failures until they are fixed: a fix makes the test an
#: unexpected success, which fails the run. The prestrain constraints are
#: not terms (System.augmentations) and have no restart data: a continued
#: run starts from the corrections of the input, not those of the State
#: (finding R6), and so takes other iterations to another end.
KNOWN = {
    "prestrain constraint": "R6",
    "in-situ stretch constraint": "R6",
}


#: Terms whose input, on a GPU, takes other time steps from one run to the
#: next (a count moves by one, and the automatic time stepper then steps
#: elsewhere), so that two runs from the start differ by more than the
#: input's dtol, the GPU rule of the comparison (finding R10). The restart
#: itself is exact there: continued in the same process, to 4e-15 with the
#: same counts.
GPU_PARTS = {
    "slide line, augmented": "on a GPU two runs from the start differ by 1.7e-5 of the largest displacement (dtol 1e-7)",
}


def _add_tests():
    for name in TERMS:
        cls = RestartSlow if name in SLOW else Restart
        test = lambda self, name=name: self.check(name)
        if name in KNOWN:
            test = unittest.expectedFailure(test)
        setattr(cls, f"test_{_slug(name)}", test)


_add_tests()


def _term_classes():
    """Every subclass of Term in the package, its modules imported."""
    for module in pkgutil.walk_packages(febio_warp.__path__, "febio_warp."):
        if module.name.startswith("febio_warp.__main__"):
            continue
        try:
            importlib.import_module(module.name)
        except ImportError:  # an optional dependency: its terms are not built here either
            continue
    found, todo = set(), [Term]
    while todo:
        for sub in todo.pop().__subclasses__():
            if sub not in found:
                found.add(sub)
                todo.append(sub)
    return found


def _keeps_history(cls):
    """Whether the class itself defines `commit` or `restart_data`."""
    return any(name in vars(cls) for name in ("commit", "restart_data"))


class Guard(unittest.TestCase):
    """Every term class that keeps something from one converged state to the
    next is built by an input of `TERMS`: the list of both this test and
    the retry test (tests/test_retry_path.py)."""

    def test_every_term_with_history_has_its_tests(self):
        built = set()
        for make in TERMS.values():
            system = make()()
            built |= {type(term) for term in system.all_terms}
            built |= {type(a) for a in getattr(system, "augmentations", [])}
        # A class is covered by an input that builds it or a subclass of it
        # that does not change what it keeps.
        covered = lambda cls: any(issubclass(b, cls) and not _keeps_history_between(b, cls) for b in built)
        missing = sorted(
            f"{cls.__module__}.{cls.__qualname__}"
            for cls in _term_classes()
            if _keeps_history(cls) and not inspect.isabstract(cls) and not covered(cls)
        )
        self.assertEqual(
            missing,
            [],
            "term classes with history that no input of TERMS (tests/test_retry_path.py) builds: add one, "
            "for its retry and restart tests",
        )


class Keys(unittest.TestCase):
    """Each term has a key of its own in a restart record (finding R7 of
    Handoff BG, part BG4: two revolute joints shared their class's name, and
    the record gave both the last one's multipliers)."""

    def test_two_joints_have_two_keys(self):
        system = TERMS["two revolute joints"]()()
        keys = [system.restart_keys()[id(t)] for t in system.all_terms]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertIn("rigid revolute joint #2", keys)

    def test_a_key_taken_twice_is_refused(self):
        system = TERMS["two revolute joints"]()()
        # A term before the joints with the key the second joint would take.
        rigid = next(t for t in system.all_terms if t.name == "rigid bodies")
        rigid.name = "rigid revolute joint #2"
        with self.assertRaisesRegex(ValueError, "two terms have the restart key 'rigid revolute joint #2'"):
            system.restart_keys()


def _keeps_history_between(sub, cls):
    """Whether a class between `sub` and `cls` (`sub` included, `cls` not)
    defines `commit` or `restart_data` anew."""
    for klass in sub.__mro__:
        if klass is cls:
            return False
        if _keeps_history(klass):
            return True
    return False


def _continue_main(where, names):
    """The new process: continue the State of each term, and write what
    `compare` needs."""
    where = pathlib.Path(where)
    for name in names:
        system = INPUTS[name]()()
        out = sweep.continued(system, where / f"{_slug(name)}.npz")
        np.save(where / f"{_slug(name)}_u.npy", out.pop("u"))
        (where / f"{_slug(name)}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--continue":
        _continue_main(sys.argv[2], sys.argv[3:])
    else:
        unittest.main()
