# Design notes

One note per development area. A note states the formulation, the FEBio source it follows, the
interfaces it adds to `src/febio_warp/`, and how the implementation will be verified. A note is
added or updated in the same pull request as the code it describes, or ahead of it for discussion.

"Built" means a first implementation on `main`, tested and compared with FEBio where a counterpart
exists; no design here is settled. The [README table](../../README.md#design-and-status) lists what
is built by area.

## The form of a note

A note says what the code does today. Its parts, in order: a summary; a flow diagram; the design as
built; the differences from FEBio, with the derivation and the FEBio source kept; the tests; the
decision points. [TEMPLATE.md](TEMPLATE.md) is the skeleton for a new note.

- A note is not a log. When a change makes it wrong, edit the sentence or the row in place. Git
  keeps the history.
- No dates in prose. Dates appear only in the one table of standing measurements, one row per
  current setting: value, input, device class, versions, commit. A row is replaced when it is
  measured again.
- A replaced choice keeps at most one line: the reason, its number, and a link to its finding
  record.
- A note is short: at most 4,000 words, and 5,000 for `linear_solve.md`, `sensitivity.md` and
  `contact.md`; most need 1,500 to 3,000. `tests/test_design_notes.py` holds the cap for a note
  rewritten to it, and holds every other note to its present length until it is rewritten.
  `deviations.md` and `beyond_febio.md` are registers, limited per row and not by length.
- Tests own their numbers. A number a test asserts lives in that test, with its comment; the note
  does not copy it. The note keeps the one table of standing measurements.
- What FEBio does stays, with its source file and commit: it cannot be read back from the code,
  and the FEBio developers read it.
- A result that sets a default or rejects an option, and that no test reproduces, is a finding
  record in `findings/` at the top of the repository, not a paragraph in a note. Other
  measurements go in the commit body, which git keeps (a pull request description is not in a
  clone). Earlier evidence is in git history: the tag `docs-before-distill-2026-12` holds the
  notes as they were before they were cut.
- A decision is one row: its id, what was chosen, and one line of why. An open decision keeps its
  options.
- Decision and row ids are permanent and unique within their note. A dropped decision keeps a
  one-line stub, since code cites it. Code and skills cite a note as `note.md, section N`,
  `note.md ID` (for example `rigid_bodies.md R3`) or `note.md, row N`, not a bare id: some letters
  are used by two notes.
- Questions for other teams go only in [open_questions.md](open_questions.md).

## Start here

| Page | What it is |
|---|---|
| [overview.md](overview.md) | How the pieces fit, and where the design follows FEBio and where it differs |
| [open_questions.md](open_questions.md) | What is open and who is asked, on one page, kept current |
| [deviations.md](deviations.md) | Where the code differs from FEBio, why, and how to get FEBio's behavior back |
| [beyond_febio.md](beyond_febio.md) | What runs here and is not in FEBio, and how each addition is kept equivalent |
| [remaining_areas.md](remaining_areas.md) | What stands between the code and the applications; decisions by reviewer |
| [valve_workflow.md](valve_workflow.md) | The open valve inputs: what runs, and what a repair still needs |
| [work_plan.md](work_plan.md) | Record of the first work packages and milestones; states [decision P1](work_plan.md#p1-the-first-open-question-how-a-new-term-enters-the-system), how a new term enters the system |

## By area

| Area | Note | Decisions | State |
|---|---|---|---|
| Model, `.feb`, `.xplt`, VTKHDF | [model.md](model.md) | [M1 to M9](model.md#9-decision-points) | Built |
| Output registry, log data | [output.md](output.md) | [O1 to O4](output.md#5-decision-points) | Built; results are not streamed |
| Restart, solving again from a state | [restart.md](restart.md) | [RS1 to RS9](restart.md#7-decision-points) | Built |
| Materials | [materials.md](materials.md) | [T1 to T14](materials.md#decision-points) | Built; under redesign after review |
| Prestrain constraints | [prestrain_constraints.md](prestrain_constraints.md) | [Decisions](prestrain_constraints.md#6-decision-points) | Built |
| Patch planning: a flat template on a 3D suture line | [patch_planning.md](patch_planning.md) | [P1 to P5](patch_planning.md#5-decision-points) | Design only: gap survey and steps X1 to X5 |
| Superelastic nitinol | [nitinol.md](nitinol.md) | [NT1 to NT10](nitinol.md#9-decision-points) | Built: history, its gradients, the uniaxial law on trusses and beams. Not started: the three-dimensional law on solids |
| Elements: solids and shells | [elements.md](elements.md) | [E1 to E6](elements.md#7-decision-points) | Built |
| Trusses and springs, chordae | [trusses_and_springs.md](trusses_and_springs.md) | [C1 to C10](trusses_and_springs.md#7-decision-points), [C12 to C14](trusses_and_springs.md#13-trusses-for-chordae-what-is-next) | Built |
| Beams | [beams.md](beams.md) | [BM1 to BM4](beams.md#7-decision-points) | Built: `linear-beam`, `invariant-beam`, fiber sections, contact of an edge with a surface. Design only: friction of a wire |
| Contact: the laws and interfaces | [contact.md](contact.md) | [N1 to N7](contact.md#decision-points) | Built, in penalty forms |
| Contact in a run | [contact_in_run.md](contact_in_run.md) | [K1 to K10](contact_in_run.md#7-decision-points) | Built |
| Shape enforcement | [shape_enforcement.md](shape_enforcement.md) | [F1 to F7](shape_enforcement.md#6-decision-points) | Built |
| Dynamics, mass damping, body force | [dynamics.md](dynamics.md) | [D1 to D5](dynamics.md#7-decision-points) | Built |
| Several analysis steps | [steps.md](steps.md) | [ST1 to ST6](steps.md#7-decision-points) | Built |
| Constraints | [constraints.md](constraints.md) | [B1 to B4](constraints.md#5-decision-points) | Built |
| Rigid bodies, the rigid wall | [rigid_bodies.md](rigid_bodies.md) | [R1 to R9](rigid_bodies.md#10-decision-points) | Built: the wall, the elimination, bodies with open components. Not built: connectors under load |
| Run path: unknowns, terms, Newton step, gradients | [run_path.md](run_path.md) | [R1 to R8](run_path.md#12-decision-points) | Template on `main` |
| Assembly | [assembly.md](assembly.md) | | Decided: full assembly |
| Linear solve, nonlinear strategy, GPU | [linear_solve.md](linear_solve.md), [cudss_needs.md](cudss_needs.md), [cudss_settings.md](cudss_settings.md) | [L1 to L6](linear_solve.md#7-decision-points) | Built; preconditioning for shells not studied |
| Sensitivity: adjoint, reverse and forward sweeps, fits | [sensitivity.md](sensitivity.md) | [S1 to S10](sensitivity.md#6-decision-points), [F1 to F7](sensitivity.md#11-forward-sensitivities), [G1 to G5](sensitivity.md#12-reach-and-coloring-as-a-shared-tool), [H1 to H3](sensitivity.md#13-a-fit-with-the-jacobian) | Built |
| Verification against FEBio | [verification.md](verification.md) | [V1 to V6](verification.md#decision-points) | Built: references and suite comparisons. Not built: a runner that compares fields with a pinned FEBio build |
| Test tiers (`ci`, `quick`, `comprehensive`, `all`) and runs by area | [testing.md](testing.md) | [TT1 to TT8](testing.md#6-decision-points) | Built |

[integration.md](integration.md) is a record: how the first drafts were made to fit together before
they were merged to `main` on November 27, 2026.

Notes describing the pilot phase are in [`pilots/docs/`](../../pilots/docs/).
