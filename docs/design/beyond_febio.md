# Ahead of FEBio: what runs here and is not in FEBio

A register, kept current with the code. Started November 29, 2026, with the truss work for chordae. For Steve Maas, Jeff Weiss and everyone who adds a feature. Nothing here is settled: section 3 is a proposal.

**What this is.** FEBio is the reference: its inputs, formulations, names and outputs are followed. Some work now goes past it, where an application needs something FEBio does not have yet (chordae are the first case). This page lists every such addition, says how it is kept equivalent to FEBio where FEBio has a counterpart, and what FEBio would need for the two to be the same again. The aim is that an addition is ahead of FEBio for a while and not apart from it.

**How it relates to the other pages.** [deviations.md](deviations.md) lists every difference from FEBio, including defaults and internal arrangement, with the setting that gives FEBio's behavior back. This page is the part of it that FEBio cannot do at all today: an input FEBio will not read, an argument with no FEBio counterpart, an output FEBio does not write. The questions for the FEBio developers are indexed in [open_questions.md](open_questions.md).

## 1. The rules an addition follows

1. **FEBio's behavior stays one value, and the default**, unless a measurement and a row of [deviations.md](deviations.md) say otherwise. An input that FEBio reads runs here as FEBio runs it.
2. **An addition reduces to FEBio somewhere, and a test holds it there.** Each row below names the setting or the regime in which the addition must give FEBio's result, and the test that compares the two on a FEBio reference. Where no such regime exists, the row says so and names the closed form or finite difference it is checked against.
3. **Names are the ones FEBio would give.** A new material type or parameter follows its nearest FEBio sibling, so that if FEBio adopts it the input does not change. Until then the coverage report marks it "not a FEBio material: FEBio-Warp only".
4. **Nothing of ours goes into a FEBio file.** A quantity FEBio has no name for is written to this package's own files ([output.md](output.md), section 3.5).
5. **Each addition has a question for the FEBio developers** in [open_questions.md](open_questions.md): would it be welcome in FEBio, and under what name.
6. **Open or private.** A general feature checked on public or generated inputs is listed here. Work built on unpublished methods or lab data is in the private repository, which keeps a register of its own in the same form.

## 2. The register

"Equivalence today" is one of: **reduces** (a setting or regime gives FEBio's result, tested against FEBio), **restated** (FEBio can state the same model another way, tested against FEBio), **none** (no FEBio counterpart; checked otherwise). "Status" is one of: here only; asked (a question is with the FEBio developers); in FEBio since a version, at which point the row is compared directly and then removed.

| # | Addition | How it is asked for | Nearest in FEBio | Equivalence today | What FEBio would need | Status |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | Rest length of a truss or spring as a parameter | The argument `rest_length` of `build_system`, as {part or set: lengths}, or the parameter arrays `<name>.rest_length` | The length is the distance between the reference nodes | **Reduces**: the default is FEBio's value. **Restated**: a spring with a slack length (`ch_spring_chords`), and a truss-only network with its nodes at the rest lengths (`ch_truss_rest_length`), both against FEBio 4.13.0 (`tests/test_truss_chordae.py`). A truss that shares nodes with other elements has no FEBio form | A rest length, or a prestretch, per truss element | Asked (question 15) |
| A2 | `tension-only linear truss` | The material type in an input, or `trusses="tension-only"` for every `linear truss` part | `linear truss`, which carries compression; `tension-only linear spring` for the name and the rule at the slack point | **Reduces**: equal to `linear truss` while every truss is stretched (`ch_truss_chords` against FEBio) | A truss material with `Stress` and `Tangent` zero below a stretch of 1 | Asked (question 3) |
| A3 | `smooth tension-only linear truss` | The material type with `smoothing_strain`, or `trusses="smooth"` with `truss_smoothing_strain` | None | **Reduces** to A2 for a smoothing strain of zero and outside the band, so to `linear truss` above it. In the band: closed form and central differences | The same material with one more parameter | Asked (question 3) |
| A4 | `smooth tension-only linear spring` | The material type with `smoothing_length`, or `springs="smooth"` with `spring_smoothing_length` | `tension-only linear spring`; a `nonlinear spring` with `smooth` interpolation | **Reduces** to FEBio's law for a smoothing length of zero and outside the band (`tests/test_truss_and_spring_elements.py`) | A spring material with one more parameter | Here only |
| A5 | The axial force of a truss (chord tension) as an output | `StateResult.axial_force`; `--axial-force` and `write_axial_force` (a data file per part); the VTKHDF array `axial force` | `stress` and `truss stretch` | **Restated**: N = s A lambda^(-2v) from FEBio's own plot file of `ch_truss_chords` (`tests/test_truss_force_output.py`) | A plot and a log variable for the axial force of a truss | Asked (question 3) |
| A6 | The resultant chord force on a node set | `force_on(state, weight)` of a truss or spring domain | The sum of `discrete element force` over the springs at those nodes; the nodal reaction where the nodes are fixed | **Restated**: against FEBio's reaction at the apex of `ch_spring_chords` | Nothing; a convenience and an objective | Here only |
| A7 | Gradients through a solve and through the steps of a run | `sensitivity/` | None: FEBio has no adjoint | **None**. Central differences of this code ([sensitivity.md](sensitivity.md)) | An adjoint | Here only |
| A8 | The smooth form of the contact potential, with contact points by facet size and a kept pair list | `contact="smooth"` (the default) | `contact potential` | **Reduces** in the sense of rule 1 only: `contact="febio"` is FEBio's form. The smooth form is another model; its leaflet stresses on the open mitral input are as close to FEBio's as those of FEBio's form ([contact_in_run.md](contact_in_run.md)) | The smooth form as an option of the interface | Here only |
| A9 | Smooth measures of contact for objectives | `contact/objectives.py` | `contact area` | **Reduces**: the soft contact area tends to FEBio's as its traction scale goes to zero | Nothing; objectives | Here only |
| A10 | A count of intersecting facet pairs per state | The results of a contact interface | `check_intersections`, which fails the step | **None**: it reports and does not act | Nothing | Here only |
| A11 | `Ogden truss`, and its forms `tension-only Ogden truss` and `smooth tension-only Ogden truss`: a nonlinear chord law | The material type in an input with `c1` and `m1` (and `smoothing_strain`); `trusses="tension-only"` or `"smooth"` turns an `Ogden truss` part into its tension-only form | The solid material `Ogden` (same parameter names, one term); `linear truss` for the structure of the element. FEBio's `elastic-truss` domain, which takes a solid material, stops at the reformation limit on one truss with this material | **Restated**: the force and Cauchy stress of one truss equal those of one hex8 of FEBio's `Ogden` in uniaxial stress, `ch_ogden_uniaxial`, to 2e-5, which is the volume change of FEBio's cube (`tests/test_ogden_truss.py`). The tension-only forms **reduce** to it above a stretch of 1 and above the band | A truss material with this law; or `elastic-truss` with a stiffness that is the derivative of its force | Asked (question 16) |

Rows A4 and A6 to A10 were built before this page and are described in [deviations.md](deviations.md), section 2 (rows 11 and 13 to 14e); they are repeated here so that the register is whole. The exact tangents that are defaults here (mass damping, slide-line, material) are not additions in this sense: FEBio has each, in another form, and [deviations.md](deviations.md), section 0, has them.

## 3. Proposal: how equivalence is kept as this grows

Ideas, in the order they could be taken. The first two are in force; the others are for discussion.

1. **The reduction test** (rule 2). In force for every row above.
2. **This register with a test.** `tests/test_beyond_febio.py` fails when the code has an addition this page does not name: a value of a `build_system` choice that is not FEBio's, a `build_system` argument that is not a choice, or a material type marked FEBio-Warp only. So a commit that adds one cannot leave the page behind. [AGENTS.md](../../AGENTS.md) asks for the row in the same commit.
3. **A FEBio plugin as the reference for each addition that is a material or an output.** FEBio loads plugins that register new materials and plot variables. A small plugin with the same type strings (`tension-only linear truss`, a plot variable for the axial force) would let FEBio itself run an input that uses an addition, so the comparison would be FEBio with the plugin against this code on one input, as for everything else. It would also be the form in which the addition is offered to FEBio. Not built and not yet tried; whether a truss material and a truss rest length can be added from a plugin without changes to FEBio's truss domain is the first thing to find out.
4. **A watch on the pinned FEBio.** When the FEBio commit the references are made with moves, run FEBio on a one-element input for each "FEBio-Warp only" type string. Today FEBio refuses each; when it accepts one, the row moves to "in FEBio" and gets a direct comparison. This can be a test that is skipped without a FEBio executable.
5. **Saying what FEBio can still run.** For a model that uses additions, report which of them have a FEBio form ("restated" above) and write that FEBio input, so a result can be re-run in FEBio where that is possible: a changed spring rest length as a slack length, for one.
6. **A fixed place in each release note** for rows added and rows that FEBio caught up with.

## 4. Decisions

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| AH1 | Whether a FEBio plugin is the way additions are offered to FEBio (idea 3) | A plugin kept beside this repository; pull requests to FEBio directly; neither until asked | To be discussed with Steve | MJ, Steve |
| AH2 | Who decides that an addition goes ahead of FEBio | Each author; MJ for each | MJ for each, with a row here before the code is merged | MJ |
