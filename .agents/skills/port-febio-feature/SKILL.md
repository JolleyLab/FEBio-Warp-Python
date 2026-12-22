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
2. **Read FEBio's source** for the feature and for what activates it in a step, at the pinned commit of FEBio develop (`docs/design/verification.md`, section 4). Note its parameter names and defaults; what FEBio does at initialization and at activation (which comes first), in each iteration and at augmentation; and what a retried time step restores. Where the source leaves doubt, settle it with a FEBio run on the smallest case.
3. **Write the reading into the area's design note** under `docs/design/` before code. Edit the note so that it describes the design as it will be built, and replace what is no longer true; do not append a dated entry (the form is in `docs/design/README.md`). It says what FEBio does (with source files), what will be built, what is refused, and the decision points.
4. **Build it for Warp**, keeping FEBio's formulation, input names and output definitions. What is not built is refused by the coverage report, with the reason. Pass `device=None` and both `inputs` and `outputs` to `wp.launch()` where it may be differentiated.
5. **Compare on the smallest case**, on CPU and on a GPU: steps, iterations in every time step, and the norm or the logged values, against a stored FEBio reference. If no suite input isolates the feature, make one with the skill `febio-small-case`. Put the test in an area of `tests/unittest_suites.py`. Where it is cheap, add a check that does not depend on FEBio: a closed form, the force as the derivative of an energy, the tangent as the derivative of the force, a rigid rotation, a balance of forces, or mesh refinement.
6. **Write within the documentation budget** (`AGENTS.md`): the number in its test, the measurement in the pull request and the commit body with the FEBio commit, a finding only if it set a default or rejected an option, one register row for a departure or an addition.
7. **A question for the FEBio developers** goes in `docs/design/open_questions.md`, after it has been checked against the source; one about a suspected fault, only after step 8.
8. **Stop and ask a maintainer** when a design decision is not settled by the notes, or when FEBio's behavior still looks like a fault after the checks and the second review of `AGENTS.md`, "Mechanics conventions". For the fault, say in a few lines what was seen, both views, what it affects and a recommendation. Once the maintainer agrees, it goes in `docs/design/open_questions.md`, worded as our reading and open to correction; a corrected form offered as an option has its row in `docs/design/deviations.md`.

Before the merge, run the tests as `AGENTS.md`, "Tests", asks, and say in the pull request what ran.
