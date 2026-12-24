# Open questions and decisions

One page that lists what is open and who is asked. It is an index: each question is stated once, in the note that has its evidence, and this page links there. The page is kept current with the code, so a link to it stays valid: a pull request that raises, answers or settles a question updates its row here in the same change.

**How to answer.** Comment on the pinned issue "Open questions and decisions" of the repository, or open an issue or a pull request against the note a row links to. An answer is recorded where the design is described (a row of [deviations.md](deviations.md) or a comment in the code, with the issue number), and its row here is removed.

**How to read the rows.** Statements about FEBio are our reading of its source at commit `e4df3f8` unless a row names another, with runs of FEBio 4.13.0 built from it where a run names no other build. Statements about cuDSS, nvmath-python and Warp are our reading of their documentation and of what we measured. All of it is open to correction. None of these questions blocks the work: in each case the code follows FEBio's behavior unless the linked note says otherwise, and no existing default was changed.

**What is here.** At most five questions for each team, the ones whose answer would change most what is built here or what it does by default, in order of priority. The rest wait in the short list at the end and move up when a question here is answered. Answered and decided questions are recorded where the design is described. A question's number is permanent and is not reused; a number not listed here is answered or waits on no answer (this code follows FEBio), and its text is in git history.

## 1. For the FEBio team

In the order we would ask them.

| # | Question | Status |
| --- | --- | --- |
| 33 | In `FELinearConstraintManager::AssembleResidual` and `AssembleStiffness` the constraint is looked up as `m_LCT(en[nodei], i%ndn)`, which seems to treat the element-local dof position as the global dof index. For `elastic-shell` elements (local order x, y, z, sx, sy, sz) a `linear constraint` BC with parent `sx` then appears not to be found, so the parent's residual and stiffness are not carried to the child. On a two-element case with sx = -x, FEBio 4.13.0 and develop converge in 16 iterations to a state where the front-face residual vanishes but the back-face force is unbalanced; swapping parent and child, or using the Constraints-section set, gives 4 or 10 iterations and one common answer. A suture on a ring of shells with E's back face as a parent (`sx` of E = `sx` of the start node + offset, or = `x` of E) stopped (NaN at t 0.7) or failed in its first time step in FEBio 4.13.0; written with front-face parents, it agrees ([finding](../../findings/2026-12-04_suture-forms-on-a-ring.md)). Is a shell dof as parent outside the intended use of this BC, or should the lookup go through the element's dof list? ([deviations.md](deviations.md), row 8k; [constraints.md](constraints.md), section 8) | Open |
| 34 | Without a `type` on the `ShellDomain`, an uncoupled material runs on `three-field-shell` on quad4 (`m_b3field_quad` true) and on `elastic-shell`, with the pressure U'(J) at each point, on tri3 (`m_b3field_tri` false). The second locks: on 18 tri3 of a curved sheet under pressure, Mooney-Rivlin at k / mu = 16, it deflects 41 percent of the first (FEBio 4.13.0; 89 percent at k / mu = 1, 15 percent at 160). Is the tri3 default deliberate, and would you advise `three-field-shell` for tri3 shells with uncoupled materials? Not followed here: `three-field-shell` is built, and an uncoupled material on `elastic-shell` is refused with a note that names it ([elements.md](elements.md), section 5 and E7) | Open |
| Suite | FEBio's test suite repository (`febiosoftware/TestSuite`) shows no license. This project's tests read its inputs and stored values from a checkout at commit `986005f`, and CI fetches it at that commit for each run; no file of the suite is copied into this repository. Is that use acceptable? | Open |
| 38 | A `mass damping` body load on a `linear-beam` part: `FEElasticBeamDomain::ElementBodyForce` (and `ElementBodyForceStiffness`) hands the beam's material point to `FEMassDamping::force`, which takes `ExtractData<FEElasticMaterialPoint>()` of it; a beam's point is an `FEElasticBeamMaterialPoint` only, so the pointer is null. FEBio 4.13.0 (e4df3f8, MKL) stops with a segmentation fault on `bm_cantilever_3d` made dynamic with such a load, at C = 5 and at C = 0. The body force otherwise integrates H_i f rho A over the element, which for f = C v is C times the beam's translational consistent mass times v. Is mass damping on a beam meant to work, and would it read the nodal velocity there? Here it runs as C M v on the translations ([beams.md](beams.md), section 12) | Open |
| 36 | `FEElasticBeamMaterialPoint` and `FEElasticBeamDomain` have no `Serialize` (`e4df3f8`; develop at `a2a2bdac`), so the dump that `FEAnalysis::Solve` reads back after a failed time step does not return a `linear-beam` point's `m_Rt`, `m_Ri`, `m_k` and `m_kn`: the retried time step starts from the rotation and curvature the failed attempt left. In runs that bend in one plane: the displacements still converge to those of a run without failures, the nodal rotations in the plot file are then off (`bm_retry_one_element`: -0.0297 at the tip where it has turned by 0.615), and a beam may not converge again after one failure (E7's beam alone: the retry starts at a residual of 5.5 where the failed attempt ended at 1.8e-4, and all ten retries fail). Is it intended, or is a `Serialize` missing? Followed here by default (`beam_retry="febio"`), with the points restored as a choice ([beams.md](beams.md), section 9; [deviations.md](deviations.md), row 8l) | Open |

## 2. For the cuDSS and nvmath-python teams

In order of priority. The cuDSS team has answered the earlier requests (1 to 10), and the answers are recorded in [linear_solve.md](linear_solve.md) where the design is described. Questions 11 to 13 came with the move to cuDSS 1.0 and are drafted, not sent. Nothing here is a complaint: cuDSS is what made these runs practical.

| # | Request or question | Status |
| --- | --- | --- |
| 14 | A few new blocks on existing factors. With the analysis made only when a nonzero block falls outside the pattern ([linear_solve.md](linear_solve.md#lazy-analysis-and-the-neighbour-pattern)), successive patterns of the mitral closure (44,646 unknowns, 2.36 million nonzeros) still differ by a few blocks at a time, and each such change costs an analysis. We understand that an analysis cannot be updated. Is there a way to carry a few new blocks as a low-rank correction on existing factors, inside cuDSS or, as we read it, by a Woodbury solve built on the solve phase with several right-hand sides? Contact, fracture and adaptive codes may share this shape | Held: measured, a few percent of the closure; see "Held" |
| 12 | With the matching off, is the analysis (reordering and symbolic factorization) a function of the pattern alone, so that one analysis serves every matrix of its pattern whatever the values? We rely on it, measured but not documented | Not sent yet |
| 11 | With the matching off, a singular matrix is factored with its zero pivot perturbed (near the pivot epsilon, 1e-13 in FP64) and the solve returns a finite, wrong answer. Is the count of perturbed pivots of a factorization (`npivots`) the intended way to tell a singular matrix from a regular one in that setting? We test each solution's row-wise backward error instead, and count the pivots ([linear_solve.md](linear_solve.md), "Every direct back-solve is tested") | Not sent yet |
| 13 | The pivot epsilon reads -1 before the factorization and 1e-13 after it (FP64; 1e-5 for FP32). Is -1 "the default for the precision", resolved at the factorization, and is it absolute, as we read the documentation? We pin 1e-13 and 1e-5 ([linear_solve.md](linear_solve.md), "Every cuDSS setting is pinned") | Not sent yet |

## 3. For the Warp team

| # | Question | Where | Status |
| --- | --- | --- | --- |
| 1 | How should a new term enter the system: is a registry keyed by FEBio's type names the structure to choose, and is there a Warp or Newton convention it should follow? | [overview.md P1](overview.md#p1-how-a-new-term-enters-the-system) | Open |
| 3 | Double precision in `wp.Mesh` and `wp.Bvh` queries | The facet search of contact (`contact/search.py`) | Open |
| 2 | Incremental assembly: adding or removing a few blocks of a `BsrMatrix` without sorting all triplets, or summing two block matrices of fixed patterns through a map | [linear_solve.md](linear_solve.md#a-pattern-that-only-grows-and-factors-reused-across-solves) | Open |

## 4. Decisions for reviewers

Each note ends with its decision points; the [index](README.md) lists them by area. The one that crosses areas:

| Decision | Options | Today | For | Where |
| --- | --- | --- | --- | --- |
| P1 (also ST1). How a new term enters the system | Edit shared functions per term; or a registry | Shared functions | Steve, Jeff, Warp team | [overview.md P1](overview.md#p1-how-a-new-term-enters-the-system), [steps.md](steps.md#8-what-a-later-move-to-a-registry-would-touch) |


## Held

Measured and set aside, each with the condition that reopens it; and what waits to be said.

- **cuDSS's transpose solve for the adjoint** ([record](../../findings/2026-12-20_cudss-transpose-adjoint.md)): built and measured on a branch at `f2aafcd`, the same gradients, no gain on the reverse sweep of the open mitral closure, not merged. Reopen when forward sensitivities and the adjoint are wanted from one factorization at the same state, when many adjoint right-hand sides are solved against held factors, or for a tangent whose pattern is not symmetric (friction, FEBio's nonsymmetric options).
- **A Woodbury correction for blocks outside the analysed pattern** (question 14; [record](../../findings/2026-12-20_woodbury-out-of-pattern.md)): reopen only if later timings show the analyses that contact causes above about 25 % of the closure's time, with back-solves measured as cheap.
- **The explicit one-point rule of tet4** (`elements/fem_domain.py`, NVIDIA/warp#2459): drop it, and its comment, when the Warp pin moves past 1.20.1 to a release with the fix.
- **Changes to the smooth contact's R_out rule** ([record](../../findings/2026-12-23_r-out-rule-reread.md)): reword the slack-junction note for dynamic steps; reform once when a quasi-Newton direction breaks `R_out`. Measured in-process, not built: full Newton took the fewest solves on the public valves, though the reform was faster on two. Leaving rotation entries out is dropped: on beams in contact it would have removed no rejection ([record](../../findings/2026-12-23_r-out-rule-beam-rotations.md)). Reopen when a rejection comes from a rotation entry alone (a rigid body beside contact is not measured), or when a run must keep BFGS (CPU). Scaling the step: not without a floor on the factor.
- **For the cuDSS and Warp teams, held until the speed work ends**: their answer on the transpose solve was right (it works through the bindings' configuration on the pinned versions, FP32 factors included), with nothing to request.

## Next in line

One line each; the evidence is in the linked note.

- Warp 4: a step bound that prevents pass-through, or a continuous collision query, in a form another solver could call (the contact step rule, [contact_in_run.md](contact_in_run.md)).
- FEBio 9: whether a `zero displacement` that starts in a later step is meant to return its components to zero, and overlapping conditions to follow the order of activation; followed here ([steps.md](steps.md#7-decision-points), ST3, ST5).
- FEBio 41: three Newton tangents of FEBio 4.13.0 at alpha_f below 1 are not derivatives (the shell's shape gradients of the end of the step, alpha_f squared on the three-field dilatational stiffness, the three-field midpoint rule); with `max_refs` 25 FEBio stops on reformations in small inputs. Intended? Followed here ([dynamics.md](dynamics.md), section 12).
- FEBio 42: whether a constant body force on a `linear-beam` part is meant to act opposite to the same load on solids, shells and trusses; one direction for all here ([deviations.md](deviations.md), row 17b).
- FEBio 27: whether `node_reloc` of `tied-node-on-facet` is meant to leave the solids strained against the moved nodes; refused here until answered ([contact.md](contact.md#tied-contact-node-on-facet-penalty-form)).
