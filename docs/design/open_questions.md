# Open questions and decisions

One page that lists what is open and who is asked. It is an index: each question is stated once, in the note that has its evidence, and this page links there. The page is kept current with the code, so a link to it stays valid: a pull request that raises, answers or settles a question updates its row here in the same change.

**How to answer.** Comment on the pinned issue "Open questions and decisions" of the repository, or open an issue or a pull request against the note a row links to. An answer is recorded in the note, and the row here moves to "answered" with the date and the outcome.

**How to read the rows.** Statements about FEBio are our reading of its source at commit `e4df3f8`, with runs of FEBio 4.13.0 built from that commit where a run is named. Statements about cuDSS, nvmath-python and Warp are our reading of their documentation and of what we measured. All of it is open to correction. None of these questions blocks the work: in each case the code follows FEBio's behavior unless the linked note says otherwise, and no existing default was changed.

Status of every row on November 30, 2026: open.

## 1. For the FEBio team

The questions are numbered as in [deviations.md, section 5](deviations.md#5-questions-these-raise), which has the source references and the evidence. Question 14 came with the rigid bodies moved by the input ([constraints.md](constraints.md)). Questions 12 and 13 came with the outputs ([output.md](output.md); question 13 is in its [section 3.3](output.md#33-log-data)) and are stated here: FEBio's behavior is followed in all three, so none is a deviation, and that list has only a line for each to keep the numbering whole. Every feature that FEBio does not have is described in [deviations.md, section 2](deviations.md#2-additions-that-febio-does-not-have), and [beyond_febio.md](beyond_febio.md) indexes how each is kept equivalent to FEBio. Questions 18 to 20 came with sticky contact ([contact.md](contact.md#sticky-contact-penalty-form)); FEBio's behavior is followed in 18 and 19.

| # | Question | Kind | Status |
| --- | --- | --- | --- |
| 1 | The sign of the body force stiffness in the shell domain is opposite to the solid and truss domains. Is it intended? | Possibly unintended | Open |
| 7 | A body load with an element set acts on the whole of every domain the set touches. Is it meant for the named elements only? | Possibly unintended | Open |
| 8 | In a static step the tangent has the stiffness of a `mass damping` load, though the damping force is zero there. Is it intended? | Possibly unintended | Open |
| 9 | A `zero displacement` that starts in a later step returns its components to zero, and overlapping conditions follow the order of activation. Are both intended? | Possibly unintended | Open |
| 10 | With `reform_each_time_step` 0 the solid solver keeps the quasi-Newton update vectors and their count from one time step to the next, where the base solver zeroes the count. Which is intended? | Possibly unintended | Open |
| 11 | In a time step that does not start with a reformation, the prescribed-displacement term of the first right-hand side is the one of the last reformation. Is it intended? | Possibly unintended | Open |
| 12 | The `contact gap` of a contact potential is, per integration point, the distance to the first passing point of each element that no earlier point of the same facet has found, and zero for a point that finds no new element; so a facet value is near a quarter of a distance. Is that the intended meaning of the variable? ([output.md, section 3.2](output.md#32-gap-pressure-and-area-of-a-contact-potential)) | Possibly unintended | Open |
| 13 | In a log `format` string, `%n` prints the two characters `%s` and a line break in place of the text before it (`DataRecord::printToFormatString`). Is it intended? Followed here as it is | Possibly unintended | Open |
| 14 | A rigid body whose rotation was prescribed in one step (`rigid_rotation`) and is fixed in the next, beside another rotation component that is then prescribed, returns to zero rotation about the fixed axis in the first time step: the rotation vector of such a step is built from the prescribed values alone (`FERigidSolverNew::UpdateRigidBodies`, `m_bpofr`). Keeping it takes all three components prescribed with `relative`. Is the return to zero intended? Followed here as it is, and the coverage report names the step | Possibly unintended | Open |
| 17 | A `surface_data` record of `contact area` logs zero when a surface load names the same surface as the contact interface, and the area when the load has the same facets under another name. Is that intended? Not followed here: this code logs the area of the contact surface ([deviations.md](deviations.md), row 8d) | Possibly unintended | Open |
| 18 | The `gap_offset` of a sticky interface is along the nodal normal of the primary surface as first computed and does not turn with a primary that rotates (the arms of the open clip input turn by 70 degrees). Is it intended? | Possibly unintended | Open |
| 19 | The projection of a sticky interface has no search radius: a node behind the secondary surface attaches however far away it is. Is the distance meant to be the user's care? | Possibly unintended | Open |
| 20 | When the closest point projection ends at the nearest node, the facet coordinates are left at (0, 0) and the sticky interface then holds the node to the center of that facet. Is it intended? | Possibly unintended | Open |
| 21 | In `FEEdgeToSurfaceContactPotential::Update` the reference distance of a point pair is compared with `R0_min` as its square (`L12 = (R2 - R1).norm2()`), where `FEContactPotential` compares the distance, and the reference positions of the facet points it reads are not set by the class. Is either intended? Until answered, `R0_min` above zero is refused for this interface | Possibly unintended | Open |
| 22 | A restart, by our reading, does not carry the stiffness, its factors or the quasi-Newton updates and starts with a reformation, so a restarted BFGS run would agree with the uninterrupted one within the convergence tolerances and not in iteration counts. Is the reading right? And would FEBio want another code to read or write its dump file ([restart.md](restart.md), RS3 and RS6)? | Is our reading right? | Open |
| 23 | A part list that names a part the model does not have is read without a message and the part left out (an assertion that release builds do not have), so a load on the list acts on the other parts, or on every part when none is left. Would an error be welcome? Not followed here: the input is refused | Possibly unintended | Open |
| 24 | `FEYeoh::DevTangent` has 2 W11 / J where the derivative of `FEYeoh::DevStress` has 4 W11 / J, and where `FEMooneyRivlin`, `FEVerondaWestmann` and `FEArrudaBoyce` have 4. A finite difference of FEBio's stress agrees with 4; only the iterations are affected ([deviations.md](deviations.md), row 8i) | Possibly unintended | Open |
| 4 | Is the element-pair form of `w_tol` essential to the contact potential's results on valve models, or a cost saving? | Essential, or a cost saving | Open |
| 5 | About a fifth of the contact area of the open mitral input at closure comes from pairs between nearby points of the same leaflet. Is that known, and what would you recommend? | Known? | Open |
| 6 | With the default 2 x 2 contact points per facet, a few facets of opposing leaflets pass through each other briefly as the leaflets first meet. Is that known, and what would you recommend? | Known? | Open |
| 2 | Would the derivative of the mass damping force be welcome as FEBio's stiffness for it? | Welcome in FEBio? | Open |
| 3 | Would a tension-only truss, a smooth form of it, and an axial force plot variable for trusses, be of use in FEBio? | Welcome in FEBio? | Open |
| 15 | Would a rest length, or a prestretch, per truss element be of use in FEBio, and an area per element? Today a truss has the length of its node distance and the one area of its domain ([deviations.md](deviations.md), rows 9 and 9a) | Welcome in FEBio? | Open |
| 16 | Would a nonlinear truss material be of use in FEBio, and is `elastic-truss` meant to do that job? In one trial, `Ogden` on one truss of `elastic-truss` did not converge (FEBio 4.13.0; the input is not stored). Here an `Ogden truss` (FEBio's six terms) is checked against one hex8 of FEBio's `Ogden` in uniaxial stress ([deviations.md](deviations.md), row 10b) | Welcome in FEBio? | Open |

One practical question, stated here since it belongs to no note: FEBio's test suite repository (`febiosoftware/TestSuite`) shows no license. This project's tests read its inputs and stored values from a checkout at commit `986005f`, and CI fetches it at that commit for each run; no file of the suite is copied into this repository. Is that use acceptable? Status: open.

One note on FEBio Studio, from loading plot files with its `fbs` module (FEBio Studio `6838094`): its plot reader appears to flush the file after closing it, which ended the Python process on some files, FEBio's own included. The source lines, what valgrind showed and the smallest change we can see are in [model.md, section 6](model.md#6-input-needed). We also ask whether building `fbs` outside the program, as `tools/build_fbs.sh` does, is a use you support. Status: open.

## 2. For the cuDSS and nvmath-python teams

The requests are numbered as in [cudss_needs.md, section 3](cudss_needs.md#3-what-would-help-in-the-order-it-would-help-us), a note written to be read on its own, with the workload, the measurements and the commands to repeat them.

| # | Request or question | Status |
| --- | --- | --- |
| 1 | Reuse of an analysis when the pattern changes by a few blocks: can the symbolic analysis be updated, or the reordering skipped with the previous permutation? The user permutation alone was tried and was not faster; reading the partition tree through the bindings did not work at a first attempt ([linear_solve.md](linear_solve.md#what-warp-and-cudss-offer-for-this-as-surveyed)) | Open |
| 2 | The solve with the transpose on existing factors, through nvmath-python (cuDSS 1.0 has it; nvmath-python 1.0.1 does not load cuDSS 1.0) | Open |
| 3 | Refactorization: does `DirectSolver.factorize()` on new values use it, and is there a faster path? | Open |
| 4 | The symmetric matrix type: the gain to expect, and how indefinite matrices are handled | Open |
| 5 | Block (BSR) input in place of scalar CSR | Open |
| 6 | Memory shared with the pools of CuPy and Warp, after `ALLOC_FAILED` on a nearly empty GPU | Open |
| 7 | The cost of a solve on existing factors, and several right-hand sides per call. Since November 30 also: could `reset_operands` take a right-hand side with another number of columns, so that factors made for a vector serve a matrix ([linear_solve.md](linear_solve.md#factor-and-back-substitute-as-two-calls))? | Open |
| 8 | The deterministic mode of cuDSS is reachable only through `nvmath.bindings.cudss`. Could `DirectSolver` expose it? ([linear_solve.md](linear_solve.md#repeatability-from-run-to-run)) | Open |
| 9 | Factors stored in single precision (cuDSS 1.0): with a quasi-Newton strategy the factors are an approximation, so cheaper ones may do. Not tried, for the reason of request 2 ([linear_solve.md](linear_solve.md#what-warp-and-cudss-offer-for-this-as-surveyed)) | Open |

Requests 8 and 9 came up after `cudss_needs.md` was written and are not yet in it.

## 3. For the Warp team

| # | Question | Where | Status |
| --- | --- | --- | --- |
| 1 | How should a new term enter the system: is a registry keyed by FEBio's type names the structure to choose, and is there a Warp or Newton convention it should follow? | [work_plan.md, P1](work_plan.md#p1-the-first-open-question-how-a-new-term-enters-the-system) | Open |
| 2 | Incremental assembly: adding or removing a few blocks of a `BsrMatrix` without sorting all triplets, or summing two block matrices of fixed patterns through a map | [linear_solve.md, item (a)](linear_solve.md#a-pattern-that-only-grows-and-factors-reused-across-solves) | Open |
| 3 | Double precision in `wp.Mesh` and `wp.Bvh` queries | The same place, item (d) | Open |
| 4 | A step bound that prevents pass-through, or a continuous collision query, in a form another solver could call | The same place, item (e) | Open |
| 5 | The deterministic mode refused one kernel that adds into its own block slots, and needed a record bound for another. Is a gather over a node-to-element list the form to prefer for repeatable sums? | [linear_solve.md](linear_solve.md#repeatability-from-run-to-run) | Open |
| 6 | `fem.RegularQuadrature(fem.Cells(tetmesh), order=0)` in Warp 1.19 gives one point at (1/2, 1/4, 1/8) with weight 3/4, so the integral of 1 over a tetrahedron is 3/4 of its volume; orders 1 to 3 give the volume. Is a rule of order 0 meant to integrate a constant on a simplex? The tet4 domain here passes its one-point rule explicitly since November 30 | [run_path.md, section 5](run_path.md) | Open |

## 4. Decisions for reviewers

Each note ends with its decision points; these are the ones the work of November 2026 touched. "Today" is what the code does while the decision is open.

| Decision | Options | Today | For | Where |
| --- | --- | --- | --- | --- |
| P1 (also ST1). How a new term enters the system | Edit shared functions per term; or a registry | Shared functions | Steve, Jeff, Warp team | [work_plan.md](work_plan.md#p1-the-first-open-question-how-a-new-term-enters-the-system), [steps.md](steps.md#8-what-a-later-move-to-a-registry-would-touch) |
| L6. The default material tangent (the default nonlinear strategy was taken December 1, 2026: what the input asks, issue 70) | The exact tangent; FEBio's, which applies an input's `tangent_scale` | Taken December 1, 2026 (issue 70, Steve Maas): FEBio's. The value an input states is applied, 1 where it states none, and our own models leave it at 1. The exact tangent stays, by name | Steve, MJ: decided | [linear_solve.md](linear_solve.md#strategies-measured-on-a-gpu), [decisions](linear_solve.md#7-decision-points) |
| L6, T14. Whether `tangent_scale` is applied by default | Applied, as FEBio; or not | Taken December 1, 2026 (issue 70): applied, as FEBio; `material_tangent="exact"` leaves it out | Steve, MJ: decided | [deviations.md](deviations.md#0-defaults-and-febios-value-for-each), [materials.md](materials.md#decision-points) |
| ST2. One system with active flags, or a system rebuilt per step | Flags; rebuild | Flags | Warp team, MJ | [steps.md](steps.md#7-decision-points) |
| ST3 to ST6. A later fixed condition, static then dynamic, overlapping conditions, dynamic then static | As FEBio behaves; or otherwise | As FEBio was measured to behave; a static step after a dynamic one is refused | Steve, Jeff | [steps.md](steps.md#7-decision-points) |
| The contact step rule (K8) when FEBio's contact form runs with a quasi-Newton strategy | Keep rejecting an attempt in which a node moves farther than `R_out`; or leave it to the line search there, as FEBio does | Kept. Not yet a row of a note | Steve | [linear_solve.md](linear_solve.md#febios-quasi-newton-strategy), [contact_in_run.md, K8](contact_in_run.md#7-decision-points) |
| Whether the reference tier runs in Warp's deterministic mode | Always; in tests only; not at all | Not at all; nothing is verified by bitwise agreement. Not yet a row of a note | Warp team, MJ | [linear_solve.md](linear_solve.md#repeatability-from-run-to-run) |
| Whether a run may override a solver setting of the input, such as `reform_each_time_step` | The input only; or an argument of the run | The input only. Not yet a row of a note | Steve, MJ | [linear_solve.md](linear_solve.md#strategies-measured-on-a-gpu) |
| O1 to O4. How outputs are compared, where derived variables are computed, results in memory, outputs as objectives | See the note | A first registry is built: compared with FEBio's plot file from the unmodified input (O1 a); device kernels for what needs the State or the contact points, and for the element mean, the principal stresses and the right stretch of the brick domain; `warp.fem` solids take principal stresses on the host (O2); every state kept in memory (O3); new domain producers are kernels on the State (O4) | Steve, Warp team | [output.md](output.md#5-decision-points) |
| Which output names to write beyond those the open mitral closure input requests | Only the closure's; those the stored logs use; more | Decided by MJ, 2026-11-29: what makes sense for the FEBio tools and FEBio Studio. Added from values the terms hold: the spring variables, `truss stretch`, `right stretch`, `contact area`, `nodal velocity`, and the log names `effective stress`, `discrete element elongation` and `stretch`. Names that need a new value are listed in the note | MJ | [output.md](output.md#7-open-and-reserved) |
| W2. The authors' annuloplasty inputs | The band and suture `.feb` files of Aslan et al. and the script that computes the per-node displacements | None in this repository. The held per-node displacement the band needs is checked on a small case; the suture is not built: the FEBio form of its constraint cannot be read from the paper | MJ, the input's authors | [valve_workflow.md](valve_workflow.md#42-what-the-published-repairs-use) |
| B1. The route for linear constraints, if the suture needs them | Eliminate, as FEBio's `linear constraint` boundary condition does; or a penalty or multiplier term, as FEBio's constraint set and `node distance` are | None built; refused by the coverage report | Steve, MJ | [constraints.md](constraints.md#7-what-masking-reserves), [valve_workflow.md](valve_workflow.md#42-what-the-published-repairs-use) |
| C12 to C14. The chord tension in FEBio's plot file; the nonlinear chord law; how a rest length is given outside code | See the note | Outside FEBio's files only; Ogden, built with one term on November 29 on MJ's go-ahead for G5 and with FEBio's six terms on December 1; in code only | MJ | [trusses_and_springs.md](trusses_and_springs.md#13-trusses-for-chordae-what-is-next) |
| AH1, AH2. Whether a FEBio plugin is how additions are offered to FEBio; who decides that an addition goes ahead of FEBio | See the note | No plugin; MJ decided the truss additions of November 29 | MJ, Steve | [beyond_febio.md](beyond_febio.md#4-decisions) |
| RS1 to RS9. Starting a run from a given state: the interface, where the restart record lives, the strategy at a restart, solving again after a parameter change, a dynamic end state, the file, what a restart may change, added steps, the command line | See the note | `run(system, start=state)` with a record on each kept State; a new strategy at a restart, as FEBio by our reading; `equilibrate` as an addition, static when the state is at rest and dynamic otherwise; a file of this package's own; no added steps and no command line option | MJ, Steve, Warp team | [restart.md](restart.md#7-decision-points) |

Decided, for the record: a body load with an element set keeps FEBio's meaning (question 7 above asks whether FEBio intends it); a load on some elements only would come as one value per element ([dynamics.md, section 4](dynamics.md#4-proposed)).
