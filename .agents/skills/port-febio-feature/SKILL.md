---
name: port-febio-feature
description: Use when implementing something FEBio has (a material, element, load, constraint, contact interface, connector or solver option) in FEBio-Warp.
---

# Port a FEBio feature

The rules are in `AGENTS.md` ("Mechanics conventions", "Tests") and `CONTRIBUTING.md`; this is the order of work. Plan before code: steps 1 to 3 come first.

1. **Find the inputs that use it**, and pick the smallest:
   - FEBio's test suite, in the folder `FEBIO_TEST_SUITE` names: `grep -l '<feature name>' "$FEBIO_TEST_SUITE"/Verify/*.feb`.
   - The model repository, in the folder `FEBIO_MODEL_REPOSITORY` names (`references/model_repository/README.md`).
   - The small problems: `references/small_problems/cases.json` (the tags name features).
   - What the run path does with it today: `uv run -m febio_warp inspect INPUT.feb` (read, built or refused).
2. **Read FEBio's source** for the feature and for what activates it in a step, at the commit of the pinned build (`tools/build_febio.sh`). Note its parameter names and defaults; what FEBio does at initialization and at activation (which comes first), in each iteration and at augmentation; and what a retried time step restores. Where the source leaves doubt, settle it with a FEBio run on the smallest case.
3. **Write the reading into the area's design note** under `docs/design/` before code. Edit the note so that it describes the design as it will be built, and replace what is no longer true; do not append a dated entry (the form is in `docs/design/README.md`). It says what FEBio does (with source files), what will be built, what is refused, and the decision points.
4. **Build it for Warp**, keeping FEBio's formulation, input names and output definitions. What is not built is refused by the coverage report, with the reason. Pass `device=None` and both `inputs` and `outputs` to `wp.launch()` where it may be differentiated.
5. **Compare on the smallest case**, on CPU and on a GPU: steps, iterations in every time step, and the norm or the logged values, against a stored FEBio reference. The pinned build uses FEBio's skyline solver, which refuses `non-symmetric` storage; such a reference needs a build with MKL. If no suite input isolates the feature, make one with the skill `febio-small-case`. Put the test in an area of `tests/unittest_suites.py`.
6. **Put what was measured in the pull request and the commit body**, with the FEBio commit. Where the result informed a decision (a setting, a default, a design choice, a rejected option), write a finding record (`findings/README.md`). In the note, change only the standing table row or the one-line reason. A departure from FEBio goes in `docs/design/deviations.md`; a feature FEBio does not have goes, as one row, in `docs/design/beyond_febio.md` only (`AGENTS.md`, "Mechanics conventions").
7. **A question for the FEBio developers** goes in `docs/design/open_questions.md`, after it has been checked against the source.
8. **Stop and ask a maintainer** when FEBio's behavior looks like a fault, or when a design decision is not settled by the notes.

Before the merge, run the tests as `AGENTS.md`, "Tests", asks, and say in the pull request what ran.
