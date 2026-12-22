---
name: review-febio-warp
description: Use when reviewing a pull request, a branch, a diff or a design note of FEBio-Warp, before a maintainer reads it.
---

# Review a change

The standards are in `AGENTS.md`, `CONTRIBUTING.md` and the design notes; a review checks the change against them.

1. **Read the stated intent**: the pull request description (what was checked against and what ran), the commit messages, the design note or handoff. Sketch the smallest change that would meet it, before reading the diff.
2. **Read the whole diff** (`gh pr diff N` for an open pull request; for a merged one, `git diff M^1 M` with M its merge commit; or `git diff main...BRANCH`) and compare it with the sketch. Name what the change has that the sketch does not need.
3. **Each claim rests on a run that happened**: agreement with FEBio, a timing, "passes on CPU and GPU". Find the run (the pull request text, a log, a test). Run a small one again where it is cheap, for example the new test: `uv run tools/run_tests.py --domain AREA`.
4. **The FEBio reference** is named with its version or commit and its build (a new one: `docs/design/verification.md`, section 4), the quantity and the tolerance, and the tolerance was measured, not chosen to pass.
5. **FEBio's behavior stays one value and the default.** Departures are in `docs/design/deviations.md`; additions FEBio does not have are one row each in `docs/design/beyond_febio.md` only, with a test that holds it to FEBio where it reduces (`AGENTS.md`, "Mechanics conventions").
6. **Tests**: did the areas run cover what the change reaches (`AGENTS.md`, "Tests"), including the callers of any shared code it changes? Does a new test fill a gap, in which tier, and what runtime does it add? Was anything run wider or more often than section 8 of `docs/design/testing.md` asks?
7. **Documents**: run `uv run -m unittest discover -s tests -p test_doc_budget.py`; confirm that `tests/doc_budget.json` has no raised number and no new entry, that no row or finding was split, and that no history moved into a log string or a new file. The design note is updated in place (`docs/design/README.md`). A change that rests on a measurement that set a default or rejected an option has its finding record (`findings/README.md`). No host names; modest wording about Warp, cuDSS and FEBio; questions for others only in `docs/design/open_questions.md`. The rows of `docs/design/deviations.md` and `docs/design/beyond_febio.md` that describe code the diff changes are still true. Report the words added and removed in documents and comments. For a diff that touches `AGENTS.md` or a skill: each new rule is stated once, contradicts nothing in `CONTRIBUTING.md`, and the diff removes no safety, data or testing rule. A skill is split by job, never by size: split it when its description needs an "or" joining two different triggers. Long reference material goes in a file beside the `SKILL.md`. A diff to `CONTRIBUTING.md` needs MJ's explicit approval and a `Contributing-change:` trailer in its commit.
8. **Report concerns in order of weight**, each with its location (`file:line`), the problem and the evidence. Keep a demonstrated fault apart from a question. Post nothing on GitHub unless asked.
