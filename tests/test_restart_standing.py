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
    on a GPU, full Newton           1e-12, and the same iteration counts

On a GPU the runs follow the GPU rule of that section: the uninterrupted runs
too are made in a process of their own, both processes with Warp's and
cuDSS's deterministic modes (Warp takes a module's options when the module is
first created, so the tests' own process is too late), and the run compared
with drops its cuDSS solvers at the State (`reference`), as a continued run,
which has none, does.

The new process continues the States of every term of a class at once, so
that a test pays for one start of Warp and not one per term. The terms whose
runs are slow in the retry test (`SLOW`) are in the comprehensive tier here
too, and on a GPU all but `QUICK_ON_GPU`: with the deterministic modes, and
two uninterrupted runs, the whole list takes minutes there.

`LostMultipliers`: that the comparison sees a restart which loses the
multipliers of the rigid lock.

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
from test_retry_path import CASES, SLOW, TERMS, with_time_stepper, without_auto_penalty

import febio_warp
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import Term
from febio_warp.io import read_feb_string
from febio_warp.io.state_file import read_state, write_state
from febio_warp.solvers.linear.warp_linear import drop_cudss_solvers

wp.config.quiet = True

CUDA = DEVICE.startswith("cuda")
#: On a GPU, relative to the largest displacement (the GPU rule).
SAME_GPU = 1e-12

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


#: The inputs of `TERMS`, those of one time step in four, and the rigid lock
#: with a penalty of 100: with the 1e4 of the retry test one augmentation
#: finds the multipliers again, and a restart without them ends the same.
INPUTS = {
    **TERMS,
    "rigid lock, augmented": lambda: without_auto_penalty("rl_lock_auglag", 1e2),
    "prestrain constraint": lambda: in_four_time_steps("ps_gpa_block"),
    "in-situ stretch constraint": lambda: in_four_time_steps("ps_in_situ_constraint_block"),
}


def reference(make, path):
    """The uninterrupted run of the GPU rule, and its middle State written to
    `path`: run once to find that State, and again, on a system built anew,
    dropping the cuDSS solvers when it has converged there. An input whose
    strategy reforms at a restart keeps its factors, and the first run."""
    first = sweep.uninterrupted(make(), path)
    if first["middle"] is None or first["reforms"]:
        return first
    system, at = make(), first["middle_time"]
    drop_cudss_solvers(system.device, system.n)  # what the first run left

    def on_state(state):
        if state.time == at:
            drop_cudss_solvers(system.device, system.n)

    results, states = run(system, keep_states=True, on_state=on_state)
    write_state(path, next(s for s in states if s.time == at), system)
    return {
        **first,
        "iterations": [int(n) for n in results.iterations],
        "times": [float(s.time) for s in states[len(states) - len(results.iterations) :]],
        "u": states[-1].u.numpy(),
    }


def in_a_new_process(what, names, where):
    """Make the runs of each term of `names` in one new process (this file
    run as a script), which writes what `compare` needs to `where`: with
    `what` "--reference" the uninterrupted ones, with "--continue" those
    continued from their States. On a GPU with both deterministic modes."""
    argv = [sys.executable, __file__, what, str(where), *names]
    # What support.py reads when it is imported: the device, and Warp's mode.
    env = dict(os.environ, FEBIO_WARP_TEST_DEVICE=DEVICE)
    if CUDA:
        env["FEBIO_WARP_TEST_DETERMINISTIC"] = "1"
    done = subprocess.run(argv, capture_output=True, text=True, timeout=1800, check=False, env=env)
    if done.returncode != 0:
        raise RuntimeError(f"the process of the runs ({what}) failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")


def _slug(name):
    return re.sub(r"\W+", "_", name).strip("_")


def _save(where, name, out):
    """What `compare` needs of a run, its arrays apart."""
    np.save(f"{where}_{_slug(name)}_u.npy", out.pop("u"))
    pathlib.Path(f"{where}_{_slug(name)}.json").write_text(json.dumps(out))


def _load(where, name):
    out = json.loads(pathlib.Path(f"{where}_{_slug(name)}.json").read_text())
    return {**out, "u": np.load(f"{where}_{_slug(name)}_u.npy")}


class _Restart:
    """The runs of the terms `names`, and the check of one."""

    names = []

    @classmethod
    def setUpClass(cls):
        cls.where = pathlib.Path(tempfile.mkdtemp())
        if CUDA:
            in_a_new_process("--reference", cls.names, cls.where)
            cls.full = {name: _load(cls.where / "full", name) for name in cls.names}
        else:
            path = lambda name: cls.where / f"{_slug(name)}.npz"
            cls.full = {name: sweep.uninterrupted(INPUTS[name]()(), path(name)) for name in cls.names}
        in_a_new_process("--continue", [n for n in cls.names if cls.full[n]["middle"] is not None], cls.where)

    @classmethod
    def tearDownClass(cls):
        import shutil

        shutil.rmtree(cls.where, ignore_errors=True)

    def check(self, name):
        full = self.full[name]
        self.assertIsNotNone(full["middle"], f"{name}: {full['steps']} converged time steps, no middle to restart from")
        # As on the CPU on either device: the same counts.
        verdict = sweep.compare(full, _load(self.where / "continued", name), "cpu")
        self.assertEqual(verdict["result"], "pass", f"{name}: {verdict.get('why')} ({verdict['rule']})")
        if CUDA and verdict["rule"] == "same":
            self.assertLessEqual(verdict["difference"], SAME_GPU, f"{name}: the end state")


#: What stays in the quick tier on a GPU: contact with multipliers, a beam
#: law with history, and a constraint with multipliers.
QUICK_ON_GPU = ("sliding-elastic, augmented", "fiber beam section", "node distance, augmented")
#: The terms of the comprehensive tier.
LATER = [name for name in TERMS if name in SLOW or (CUDA and name not in QUICK_ON_GPU)]


class Restart(_Restart, unittest.TestCase):
    """The terms of the quick tier."""

    names = [name for name in TERMS if name not in LATER]


@comprehensive_tier("the terms whose runs are slow: about 20 s on the CPU, minutes on a GPU (all but QUICK_ON_GPU)")
class RestartSlow(_Restart, unittest.TestCase):
    names = LATER


@(comprehensive_tier("two runs of the rigid lock") if CUDA else lambda test: test)
class LostMultipliers(unittest.TestCase):
    """The check above fails for a State without the multipliers of the
    rigid lock: 1.6e-6 of the largest displacement, and other counts."""

    def test_rigid_lock(self):
        make = INPUTS["rigid lock, augmented"]()
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "middle.npz"
            full = sweep.uninterrupted(make(), path)
            system = make()
            state = read_state(path, system)
        data = state.restart.terms["rigid lock"]
        for key in ("L", "U"):
            self.assertGreater(np.abs(data[key]).max(), 0.1)
            data[key] = np.zeros_like(data[key])
        results, states = run(system, start=state, keep_states=True)
        cont = {
            "iterations": [int(n) for n in results.iterations],
            "times": [float(s.time) for s in states[len(states) - len(results.iterations) :]],
            "u": states[-1].u.numpy(),
        }
        verdict = sweep.compare(full, cont, "cpu")
        self.assertEqual(verdict["result"], "fail")
        self.assertGreater(verdict["difference"], 1e-7)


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


def _add_tests():
    for name in TERMS:
        cls = RestartSlow if name in LATER else Restart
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


def _process_main(what, where, names):
    """The new process: the runs of each term, and what `compare` needs of
    them (`in_a_new_process`)."""
    if CUDA:
        from febio_warp.solvers.linear import cudss

        assert wp.config.deterministic == wp.DeterministicMode.RUN_TO_RUN  # by support.py
        cudss.DETERMINISTIC = True
    wp.set_device(DEVICE)
    where = pathlib.Path(where)
    for name in names:
        path = where / f"{_slug(name)}.npz"
        if what == "--reference":
            _save(where / "full", name, reference(INPUTS[name](), path))
        else:
            system = INPUTS[name]()()
            drop_cudss_solvers(system.device, system.n)  # what the term before left
            _save(where / "continued", name, sweep.continued(system, path))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("--reference", "--continue"):
        _process_main(sys.argv[1], sys.argv[2], sys.argv[3:])
    else:
        unittest.main()
