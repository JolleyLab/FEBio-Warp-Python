# Open questions and decisions

One page that lists what is open and who is asked. It is an index: each question is stated once, in the note that has its evidence, and this page links there. The page is kept current with the code, so a link to it stays valid: a pull request that raises, answers or settles a question updates its row here in the same change.

**How to answer.** Comment on the pinned issue "Open questions and decisions" of the repository, or open an issue or a pull request against the note a row links to. An answer is recorded where the design is described (a row of [deviations.md](deviations.md) or a comment in the code, with the issue number), and its row here is removed.

**How to read the rows.** Statements about FEBio are our reading of its source at commit `e4df3f8`, with runs of FEBio 4.13.0 built from that commit where a run is named. Statements about cuDSS, nvmath-python and Warp are our reading of their documentation and of what we measured. All of it is open to correction. None of these questions blocks the work: in each case the code follows FEBio's behavior unless the linked note says otherwise, and no existing default was changed.

**What is here.** At most five questions for each team, the ones whose answer would change most what is built here or what it does by default, in order of priority. The rest wait in the short list at the end and move up when a question here is answered. Answered and decided questions are recorded where the design is described. The other questions we have noted about FEBio's source, where this code follows FEBio and waits on no answer, keep their numbers in [deviations.md, section 5](deviations.md#5-questions-these-raise) (1 to 31 and 40) and in the note of their area (35 in [contact.md](contact.md#edge-to-surface-sliding-contact-febios-form), 37 in [deviations.md](deviations.md), row 8m, 39 in [rigid_bodies.md](rigid_bodies.md), section 16).

## 1. For the FEBio team


In the order we would ask them, with the numbers of [deviations.md, section 5](deviations.md#5-questions-these-raise), which runs to 31 and 40; 33 to 39 are numbered here.

| # | Question | Status |
| --- | --- | --- |
| 33 | In `FELinearConstraintManager::AssembleResidual` and `AssembleStiffness` the constraint is looked up as `m_LCT(en[nodei], i%ndn)`, which seems to treat the element-local dof position as the global dof index. For `elastic-shell` elements (local order x, y, z, sx, sy, sz) a `linear constraint` BC with parent `sx` then appears not to be found, so the parent's residual and stiffness are not carried to the child. On a two-element case with sx = -x, FEBio 4.13.0 and develop converge in 16 iterations to a state where the front-face residual vanishes but the back-face force is unbalanced; swapping parent and child, or using the Constraints-section set, gives 4 or 10 iterations and one common answer. A suture on a ring of shells with E's back face as a parent (`sx` of E = `sx` of the start node + offset, or = `x` of E) stopped (NaN at t 0.7) or failed in its first time step in FEBio 4.13.0; written with front-face parents, it agrees ([constraints.md](constraints.md), section 10). Is a shell dof as parent outside the intended use of this BC, or should the lookup go through the element's dof list? ([deviations.md](deviations.md), row 8k; [constraints.md](constraints.md), section 8) | Open |
| 34 | Without a `type` on the `ShellDomain`, an uncoupled material runs on `three-field-shell` on quad4 (`m_b3field_quad` true) and on `elastic-shell`, with the pressure U'(J) at each point, on tri3 (`m_b3field_tri` false). The second locks: on 18 tri3 of a curved sheet under pressure, Mooney-Rivlin at k / mu = 16, it deflects 41 percent of the first (FEBio 4.13.0; 89 percent at k / mu = 1, 15 percent at 160). Is the tri3 default deliberate, and would you advise `three-field-shell` for tri3 shells with uncoupled materials? Not followed here: `three-field-shell` is built, and an uncoupled material on `elastic-shell` is refused with a note that names it ([elements.md](elements.md), section 5 and E7) | Open |
| Suite | FEBio's test suite repository (`febiosoftware/TestSuite`) shows no license. This project's tests read its inputs and stored values from a checkout at commit `986005f`, and CI fetches it at that commit for each run; no file of the suite is copied into this repository. Is that use acceptable? | Open |
| 38 | A `mass damping` body load on a `linear-beam` part: `FEElasticBeamDomain::ElementBodyForce` (and `ElementBodyForceStiffness`) hands the beam's material point to `FEMassDamping::force`, which takes `ExtractData<FEElasticMaterialPoint>()` of it; a beam's point is an `FEElasticBeamMaterialPoint` only, so the pointer is null. FEBio 4.13.0 (e4df3f8, MKL) stops with a segmentation fault on `bm_cantilever_3d` made dynamic with such a load, at C = 5 and at C = 0. The body force otherwise integrates H_i f rho A over the element, which for f = C v is C times the beam's translational consistent mass times v. Is mass damping on a beam meant to work, and would it read the nodal velocity there? Here it runs as C M v on the translations ([beams.md](beams.md), section 12) | Open |
| 36 | `FEElasticBeamMaterialPoint` and `FEElasticBeamDomain` have no `Serialize` (`e4df3f8`; develop at `a2a2bdac`), so the dump that `FEAnalysis::Solve` reads back after a failed time step does not return a `linear-beam` point's `m_Rt`, `m_Ri`, `m_k` and `m_kn`: the retried time step starts from the rotation and curvature the failed attempt left. In runs that bend in one plane: the displacements still converge to those of a run without failures, the nodal rotations in the plot file are then off (`bm_retry_one_element`: -0.0297 at the tip where it has turned by 0.615), and a beam may not converge again after one failure (E7's beam alone: the retry starts at a residual of 5.5 where the failed attempt ended at 1.8e-4, and all ten retries fail). Is it intended, or is a `Serialize` missing? Followed here by default (`beam_retry="febio"`), with the points restored as a choice ([beams.md](beams.md), section 9; [deviations.md](deviations.md), row 8l) | Open |

## 2. For the cuDSS and nvmath-python teams

In order of priority. Requests 1 and 2 are what would help a valve closure most; the workload and the measurements are in [linear_solve.md](linear_solve.md), section 6. Questions 10 to 13 came with the move to cuDSS 1.0 and are drafted, not sent: they go when the series that pinned the settings is in. 12 is first because the code relies on its answer. Nothing here is a complaint: cuDSS is what made these runs practical.

| # | Request or question | Status |
| --- | --- | --- |
| 12 | With the matching off, is the analysis (reordering and symbolic factorization) a function of the pattern alone, so that one analysis serves every matrix of its pattern whatever the values? We rely on it, measured but not documented | Not sent yet |
| 2 | The solve with the transpose on existing factors, through nvmath-python. cuDSS 1.0 has the solve mode; as far as we can tell nvmath-python 1.1.0 does not expose it. With it, where Newton's tangent is the exact one, the reverse sweep of a gradient would need no transposed matrix and no analysis of its own. Through a small `ctypes` wrapper it worked here (6 ms at 108,000 unknowns), so this is a question about packaging and API, not about the solver | Open |
| 1 | Reuse of an analysis when the pattern changes a little. Two successive patterns of a closure differ only in the blocks of the contact pairs that entered or left the list, a small part of some 260,000 blocks. Is there a way to update the symbolic analysis, or to skip the reordering by passing the permutation of the previous pattern and redo only the symbolic factorization? The user permutation alone was tried here and was not faster, and reading the partition tree through the bindings did not work at a first attempt; we may well be missing the intended path. Our workaround is a pattern that is a superset (blocks of pairs near contact kept as zeros), which trades analyses for fill ([linear_solve.md](linear_solve.md#what-warp-and-cudss-offer-for-this-as-surveyed)) | Open |
| 10 | The matching (cuDSS 1.0's default AUTO, MAX_DIAG_PRODUCT for a general matrix): it needs the values at the analysis. Is its permutation and scaling meant to be kept for every later factorization of the same solver, as we measured, rather than computed again? An analysis made on a singular matrix (a zero block row) then returned a non-finite solution for every regular matrix of the pattern, which a new solver solved to round-off ([restart.md](restart.md), R11) | Not sent yet |
| 11 | With the matching off, a singular matrix is factored with its zero pivot perturbed (near the pivot epsilon, 1e-13 in FP64) and the solve returns a finite, wrong answer. Is the count of perturbed pivots of a factorization (`npivots`) the intended way to tell a singular matrix from a regular one in that setting? We test each solution's row-wise backward error instead, and count the pivots ([linear_solve.md](linear_solve.md), "Every direct back-solve is tested") | Not sent yet |

## 3. For the Warp team

| # | Question | Where | Status |
| --- | --- | --- | --- |
| 1 | How should a new term enter the system: is a registry keyed by FEBio's type names the structure to choose, and is there a Warp or Newton convention it should follow? | [work_plan.md, P1](work_plan.md#p1-the-first-open-question-how-a-new-term-enters-the-system) | Open |
| 3 | Double precision in `wp.Mesh` and `wp.Bvh` queries | [linear_solve.md](linear_solve.md#a-pattern-that-only-grows-and-factors-reused-across-solves), item (d) | Open |
| 2 | Incremental assembly: adding or removing a few blocks of a `BsrMatrix` without sorting all triplets, or summing two block matrices of fixed patterns through a map | [linear_solve.md, item (a)](linear_solve.md#a-pattern-that-only-grows-and-factors-reused-across-solves) | Open |

## 4. Decisions for reviewers

Each note ends with its decision points; the [index](README.md) lists them by area. The one that crosses areas:

| Decision | Options | Today | For | Where |
| --- | --- | --- | --- | --- |
| P1 (also ST1). How a new term enters the system | Edit shared functions per term; or a registry | Shared functions | Steve, Jeff, Warp team | [work_plan.md](work_plan.md#p1-the-first-open-question-how-a-new-term-enters-the-system), [steps.md](steps.md#8-what-a-later-move-to-a-registry-would-touch) |

## Next in line

One line each; the evidence is in the linked note.

- FEBio 27: whether `node_reloc` of `tied-node-on-facet` is meant to leave the solids strained against the moved nodes; refused here until answered ([contact.md](contact.md#tied-contact-node-on-facet-penalty-form)).
- cuDSS 13: whether a pivot epsilon of -1 means the default for the precision, resolved at the factorization, and absolute; drafted, not sent. We pin 1e-13 and 1e-5 ([linear_solve.md](linear_solve.md), "Every cuDSS setting is pinned").
