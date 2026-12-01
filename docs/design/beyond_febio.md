# Ahead of FEBio: what runs here and is not in FEBio

A register, kept current with the code. Started November 29, 2026, with the truss work for chordae. For Steve Maas, Jeff Weiss and everyone who adds a feature. Nothing here is settled: section 3 is a proposal.

**What this is.** FEBio is the reference: its inputs, formulations, names and outputs are followed. Some work now goes past it, where an application needs something FEBio does not have yet (chordae are the first case). This page lists every such addition, says how it is kept equivalent to FEBio where FEBio has a counterpart, and what FEBio would need for the two to be the same again. The aim is that an addition is ahead of FEBio for a while and not apart from it.

**Which page holds what.** [deviations.md](deviations.md) is the source: its section 2 describes each addition (what it is, how it differs, what was measured) and its section 5 has the questions for the FEBio developers. This page is an index of those rows from one point of view, equivalence: how each addition is asked for, where it must give FEBio's result and the test that holds it there, and what FEBio would need. It does not describe an addition again; a number or a description is changed in deviations.md. [open_questions.md](open_questions.md) indexes the questions.

## 1. The rules an addition follows

1. **FEBio's behavior stays one value, and the default**, unless a measurement and a row of [deviations.md](deviations.md) say otherwise. An input that FEBio reads runs here as FEBio runs it.
2. **An addition reduces to FEBio somewhere, and a test holds it there.** Each row below names the setting or the regime in which the addition must give FEBio's result, and the test that compares the two on a FEBio reference. Where no such regime exists, the row says so and names the closed form or finite difference it is checked against.
3. **Names are the ones FEBio would give.** A new material type or parameter follows its nearest FEBio sibling, so that if FEBio adopts it the input does not change. Until then the coverage report marks it "not a FEBio material: FEBio-Warp only".
4. **Nothing of ours goes into a FEBio file.** A quantity FEBio has no name for is written to this package's own files ([output.md](output.md), section 3.5).
5. **An addition that FEBio could adopt is put to the FEBio developers** as a question in [deviations.md](deviations.md), section 5: would it be welcome, and under what name. The last column says which are asked, which are not asked yet, and which need nothing from FEBio (an objective, a report, a gradient).
6. **General features on public inputs.** An addition listed here is a general feature, checked on public or generated inputs.

## 2. The register

"Equivalence" is one of: **reduces** (a setting or regime gives FEBio's result, tested against FEBio), **restated** (FEBio can state the same model another way, tested against FEBio), **none** (no FEBio counterpart; checked otherwise). "Row" is the row of [deviations.md](deviations.md), section 2, that describes the addition. "Question" is the number in its section 5, "not asked yet", or "nothing to ask". When FEBio has an addition, its row is compared directly and leaves this table.

| # | Addition | How it is asked for | Equivalence, and the test that holds it | What FEBio would need | Row | Question |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | Rest length of a truss or spring as a parameter | The argument `rest_length` of `build_system`, or the parameter arrays `<name>.rest_length` | **Reduces**: the default is FEBio's value. **Restated** as a spring with a slack length and as a truss-only network with moved nodes (`tests/test_truss_chordae.py`) | A rest length, or a prestretch, per truss element | 9 | 15 |
| A2 | `tension-only linear truss` | The material type in an input, or `trusses="tension-only"` | **Reduces** to `linear truss` while every truss is stretched (`tests/test_truss_chordae.py`) | A truss material with no stress below a stretch of 1 | 10, 14f | 3 |
| A3 | `smooth tension-only linear truss` | The material type with `smoothing_strain`, or `trusses="smooth"` with `truss_smoothing_strain` | **Reduces** to A2 for a smoothing strain of zero and outside the band (`tests/test_truss_chordae.py`) | The same material with one more parameter | 10a, 14f | 3 |
| A4 | `smooth tension-only linear spring` | The material type with `smoothing_length`, or `springs="smooth"` with `spring_smoothing_length` | **Reduces** to FEBio's `tension-only linear spring` for a smoothing length of zero and outside the band (`tests/test_truss_and_spring_elements.py`) | A spring material with one more parameter | 11, 14e | Not asked yet |
| A5 | The axial force of a truss (chord tension) as an output | `StateResult.axial_force`; with `--axial-force`, a data file per part (`write_axial_force`) and the VTKHDF array `axial force` | **Restated** from the `stress` and `truss stretch` of FEBio's own plot file (`tests/test_truss_force_output.py`) | A plot and a log variable for the axial force of a truss | 12 | 3 |
| A6 | The resultant chord force on a node set | `force_on(state, weight)` of a truss or spring domain | **Restated** as FEBio's reaction at a fixed apex (`tests/test_truss_and_spring_elements.py`) | Nothing | 13 | Nothing to ask |
| A7 | Gradients through a solve and through the steps of a run; of a chord tension with its direct part | `sensitivity/` | **None**: central differences of this code (`tests/test_truss_design_gradients.py` for trusses) | An adjoint | 14 | Nothing to ask |
| A8 | The smooth form of the contact potential, with contact points by facet size | `contact="smooth"` (the default) | **Reduces** in the sense of rule 1 only: `contact="febio"` is FEBio's form | The smooth form as an option of the interface | 14a, 14c | Not asked yet |
| A9 | Smooth measures of contact for objectives | `contact/objectives.py` | **Reduces**: the soft contact area tends to FEBio's `contact area` as its traction scale goes to zero | Nothing | 14b | Nothing to ask |
| A10 | A count of intersecting facet pairs per state | The results of a contact interface | **None**: it reports and does not act | Nothing | 14d | Nothing to ask |
| A11 | `Ogden truss`, `tension-only Ogden truss` and `smooth tension-only Ogden truss` | The material type in an input with `c1` to `c6` and `m1` to `m6`, of which it gives the terms it uses (and `smoothing_strain`); `trusses="tension-only"` or `"smooth"` on an `Ogden truss` part | **Restated** as one hex8 of FEBio's solid `Ogden` in uniaxial stress, with one term and with three (`tests/test_ogden_truss.py`). The tension-only forms **reduce** to it above a stretch of 1 and above the band | A truss material with this law | 10b | 16 |
| A12 | Where a truss is anchored, as a parameter | The parameter arrays `<part>.reference_position`; `move_anchor`, `anchor_gradient` | **Reduces**: the default is the node position. **Restated** with `rest_length_follows=True` as the input with the node moved (`tests/test_truss_design_gradients.py`) | Nothing with the lengths following; a rest length per element (A1) with the lengths kept | 9a | 15 |
| A13 | Forward sensitivities: the derivative of every displacement with respect to chosen parameter directions, at a static state and through the steps of a run; the Jacobian of chosen displacements, or of any outputs of a state (chord tensions) with their direct dependence on the parameters | `sensitivity/forward.py`: `parameter_sensitivity`, `run_sensitivity`, `displacement_jacobian`, `output_jacobian` | **None**: the adjoint of this code contracted with a random weight, and central differences of whole runs extrapolated to step zero (`tests/test_forward_sensitivity.py`) | A sensitivity analysis; its optimization module would take the Jacobian in place of its finite differences | 14g | Nothing to ask |
| A14 | A Levenberg-Marquardt fit with the Jacobian of the forward sensitivities | `sensitivity/fit.py`: `levenberg_marquardt`; `examples/chordae/fit_chord_lengths.py` | **None** as built: closed-form least-squares problems, and a fit of the model's own shape (`tests/test_fit_with_jacobian.py`). FEBio has the method with a finite-difference Jacobian; a comparison on its `op` problems needs decision S5 first | The Jacobian of a run with respect to its parameters | 14h | Not asked yet |
| A15 | Solving again from a converged state after a parameter array was changed | `equilibrate(system, state)` (`analysis/restart.py`), with `rest_measures` for a state of a dynamic step | **None**: FEBio's restart continues the same model (that part, `run(system, start=state)`, is not an addition). Checked against this code's run from the start with the changed parameter, where the model has one equilibrium (`tests/test_equilibrate.py`); the same file keeps a case where the two differ | Nothing | 14i | Nothing to ask |

The exact tangents that are defaults here (mass damping, slide-line, material) are not additions in this sense: FEBio has each, in another form, and [deviations.md](deviations.md), section 0, has them.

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
