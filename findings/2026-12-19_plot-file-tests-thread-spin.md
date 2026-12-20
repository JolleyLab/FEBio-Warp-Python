# The plot-file tests were slow from OpenMP threads that spin, not from their own work

**Question.** In a whole comprehensive round, `tests/test_febio_studio_plot_files.py` took about a
third of the time on each device. Should those tests move to the `all` tier?

**Answer.** No. FEBio Studio's `fbs` reader starts OpenMP threads that spin while they wait, so with
every core busy one load took 10.0 s (91.6 s of CPU time) against 0.9 s on one thread. With the
reader on one thread the module took 17 s on the CPU and 18 s on a GPU, against 639 s and 624 s.

| Whole round, comprehensive, `--require-data` | Before | Reader on one thread |
| --- | --- | --- |
| CPU | 2,050 s | 1,445 s |
| The longer GPU half | 1,915 s | 1,355 s |
| Plot-file module, CPU | 639 s | 17 s |
| Plot-file module, GPU | 624 s | 18 s |

The other tests of the round ran faster as well, with no threads spinning beside them. One load of
`hex8_neo_hookean.xplt` on an idle machine took 0.27 s.

**Measured on.**

- Commit: not recorded
- Inputs: the comprehensive tier with the FEBio test suite, the model repository and FEBio Studio's
  reader present; the CPU and the two GPU halves run side by side
- Device: a workstation with two RTX 6000 Ada
- Versions: not recorded

**What would change it.** An `fbs` build whose threads do not spin, or a reader run that is no longer
a separate process with its own environment.

**Where it is used.** `OMP_NUM_THREADS=1` for the reader in `tests/studio_support.py`, and the tests
kept below `all` (`testing.md` TT9): no faster check of FEBio Studio reading exists to leave below
it.
