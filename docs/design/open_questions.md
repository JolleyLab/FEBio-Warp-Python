# Open questions and decisions

The short list of what needs someone's input, in order of priority. Shortened on December 3, 2026 to the questions the work cannot settle by itself; a question that FEBio's behavior or a measurement can answer is not on this page.

None of these blocks the work: in each case the code follows FEBio's behavior unless the linked note says otherwise.

**How to answer.** Comment on the pinned issue "Open questions and decisions" of the repository, or open an issue or a pull request against the note a row links to. An answer is recorded in the note and the row leaves this page.

**Keeping it short.** A new question goes into the note that has its evidence (section 3 says where). A row is added here only when a maintainer asks for it.

## 1. Needs input

| # | Question | For | Today | Where |
| --- | --- | --- | --- | --- |
| 1 | How should a new term (an element, a load, a contact law) enter the system: by editing shared functions for each term, or through a registry keyed by FEBio's type names? Is there a Warp or Newton convention it should follow? | Steve, Jeff, Warp team | Shared functions | [work_plan.md, P1](work_plan.md#p1-the-first-open-question-how-a-new-term-enters-the-system), [steps.md](steps.md#8-what-a-later-move-to-a-registry-would-touch) |
| 2 | Annuloplasty: which FEBio feature does the suture of Aslan et al. use (the `linear constraint` boundary condition, the constraint set, or `node distance`), and can the band and suture inputs be shared? | MJ, the inputs' authors | All three features are built; the suture is not, since its form cannot be read from the paper | [valve_workflow.md](valve_workflow.md#42-what-the-published-repairs-use) |
| 3 | FEBio's test suite repository (`febiosoftware/TestSuite`) shows no license. The tests here read its inputs and stored values from a checkout at a pinned commit, CI fetches it for each run, and no file of the suite is copied into this repository. Is that use acceptable? | FEBio team | As described | [verification.md](verification.md) |
| 4 | Which of the additions made here would FEBio want: a tension-only truss, a rest length or prestretch and an area per truss element, a nonlinear truss material, an analytic cylinder beside the rigid wall? Is a plugin the way to offer them? | Steve, Jeff | Here only, each listed in the register | [beyond_febio.md](beyond_febio.md#4-decisions) |
| 5 | Double precision in `wp.Mesh` and `wp.Bvh` queries (single precision only in Warp 1.20.0, as far as we can tell): is it planned, or is there a route you would recommend for a code that runs in double? | Warp team | A hash grid in double and our own tests on facets | [linear_solve.md](linear_solve.md#a-pattern-that-only-grows-and-factors-reused-across-solves), item (d) |

## 2. Answered since November 30, 2026

- **FEBio, by Steve Maas (issue 70):** the sign of the body force stiffness in the shell domain was not intended and is corrected; the derivative of the mass damping force is FEBio's stiffness, and the slide-line has the linearization of its force; the edge-to-surface contact potential compares the reference distance. Each is recorded in [deviations.md](deviations.md#5-questions-these-raise).
- **The default nonlinear strategy and material tangent (issue 70):** what the input asks, with `tangent_scale` applied as FEBio does ([deviations.md](deviations.md#0-defaults-and-febios-value-for-each)).
- **cuDSS and nvmath-python:** the nine requests of [cudss_needs.md](cudss_needs.md#3-what-would-help-in-the-order-it-would-help-us) were answered by the teams on December 2, 2026. The answers are not yet written into that note. The transpose solve waits on a released nvmath-python that loads cuDSS 1.0.
- **Warp:** a rule of order 0 is meant to integrate a constant on a tetrahedron; the result we saw is a known bug in rules built with an explicit family, fixed on Warp's `main`. The tet4 domain here passes its one-point rule explicitly.

## 3. Where everything else is recorded

These need no answer for the work to go on, and are kept where their evidence is.

- **Observations on FEBio's behavior**, 30 of them, each followed here unless its row says otherwise: [deviations.md, section 5](deviations.md#5-questions-these-raise). The three we would look at first, as possibly unintended: three tangents of a dynamic step with `alpha_f` below 1 that are not the derivative of their residual (25); a body load with an element set that acts on the whole of every domain the set touches (7); `node_reloc` of `tied-node-on-facet`, which leaves the elements strained against the mesh as written and is refused here until answered (27). On FEBio Studio's plot reader: [model.md, section 6](model.md#6-input-needed).
- **Decision points**: at the end of each note, indexed in the [list of design notes](README.md).
- **Further notes for the Warp team** (incremental assembly, where Warp 1.20.0 has options we have not yet tried; a step bound against pass-through; repeatable sums in the deterministic mode): [linear_solve.md](linear_solve.md#a-pattern-that-only-grows-and-factors-reused-across-solves).
