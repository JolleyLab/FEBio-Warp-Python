---
name: febio-small-case
description: Use when adding a small generated FEBio input with its FEBio reference under references/small_problems, and a test against it.
---

# A small case with its FEBio reference

Read `references/small_problems/README.md` first: it lists every case and the builds of the stored references.

1. **Write the case in a generator.** A topic of several cases gets `generate_<topic>.py` beside `generate.py`, with a `cases()` function returning `{name: (text, tier, tags)}`, imported in `main()` of `generate.py`; a single case can go in `generate.py` itself. Geometry is generated; nothing derived from patient data. Mirror or extend a suite problem and say which in the docstring. Name by the prefixes in use (`bk_` block, `sh_` shell, `ch_` chords, `mp_` material point, ...).
2. **Run the generator**: `uv run references/small_problems/generate.py`. It rewrites every `inputs/*.feb` and `cases.json`. Keep only the new input and its index entry: restore any other input it changed (`git checkout -- references/small_problems/inputs/OTHER.feb`), since a changed input needs its reference made again.
3. **Look at FEBio's response first**: copy `inputs/CASE.feb` to a scratch folder and run `$FEBIO_BIN -i CASE.feb -silent` there; check that the displacements and the iterations in its log are what the case is meant to show (a load far too small or too large makes a weak reference).
4. **Make the reference** with the pinned build of FEBio develop (`docs/design/verification.md`, section 4; `tools/build_febio.sh` builds it and prints the path of `febio4`), for the new case only:

   ```bash
   FEBIO_BIN=/path/to/febio4 uv run references/small_problems/make_references.py --only CASE --out febio_dev --build "BUILD"
   ```

   BUILD describes the build actually used: `FEBio develop at commit 32f11dd1, source build, Linux, GCC <version>, MKL <version> Pardiso, 1 thread; not a release`, with the commit that `$FEBIO_BIN -info` prints and the MKL version that `tools/build_febio.sh` prints; do not type them from memory. FEBio runs with one thread by default. FEBio 4.13.0 (`FEBIO_COMMIT=4.13.0`, references in `febio/`) only where the case is for `--preset febio_4_13`.
5. **Do not edit the reference by hand.** It records FEBio's version and build and the hash of the input; a changed input needs a new reference, in the same commit.
6. **Write the test** against the reference (`tests/test_body_force.py` is a short model: it reads the case's JSON file; do not check the input's hash, since Git tracks the input): the quantity compared, the tolerance and where it came from (FEBio's log has 12 significant digits), and FEBio's iterations where they are expected to match. Quick tier unless it takes more than about 5 s (`AGENTS.md`, "Tests"). A new test file goes in an area of `tests/unittest_suites.py`.
7. **Run the test** on CPU and on a GPU: `uv run tools/run_tests.py --domain AREA`, and with `--device cuda:0`.
8. **Update the README** of `references/small_problems`: the count in its first line (count `inputs/*.feb`) and the case in the list, with its generator, test and build.
