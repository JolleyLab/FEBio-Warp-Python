# How the drafts fit together

Draft for discussion, November 25, 2026. For Steve Maas, Jeff Weiss, Ryan Black and the Warp team.

The central model and input and output ([model.md](model.md), pull request 5), the material layer ([materials.md](materials.md), pull request 2), contact ([contact.md](contact.md), pull request 1) and the verification inputs ([verification.md](verification.md), pull request 4) were drafted separately. A combined branch merged the four and made them agree where they meet; all of them, with the run path template, were merged to `main` on November 27, 2026. This note covers only what the combined branch added, which is small, and what it leaves open.

## The path through the code

```mermaid
flowchart TB
    feb([".feb, spec 4.0"]) --> reader["read_feb<br/><i>io/feb.py</i>"]
    reader --> model["<b>Model</b><br/>FEBio names, records and arrays<br/><i>model/</i>"]
    model --> bind["bind_material<br/><i>materials/febio.py</i>"]
    model --> block["from_febio_block<br/><i>contact/potential.py</i>"]
    bind --> layer["Material layer<br/>models, solid mixtures, ranges<br/><i>materials/</i>"]
    bind --> cov["Coverage report<br/><i>coverage.py</i>"]
    layer --> elem["Element kernel (fixture)<br/><i>elements/brick8.py</i>"]
    block --> contact["Contact potential<br/><i>contact/</i>"]
    elem --> run["Static step (fixture)<br/><i>analysis/static.py</i>"]
    layer --> path["Run path, since November 27<br/><i>analysis/steps.py</i>"]
    contact -->|a term of the run<br/>since November 28| path
    run --> out([".xplt, VTKHDF"])
    path --> out
    refs["FEBio references<br/><i>references/</i>"] -.->|same input files| reader
```

## What disagreed, and what it is now

| Where the drafts met | Before | Now |
| --- | --- | --- |
| A FEBio material in the model, and the material layer | Compile had a stand-in neo-Hookean and a `backend` switch. | One function, `bind_material` in `materials/febio.py`, is used by compile and the coverage report. The stand-in and the switch are removed. |
| Solid mixtures | In the material layer only; compile looked up flat types. | `<material type="solid mixture">` with `<solid>` children is composed by the binding. Children are named `solid[0]`, `solid[1]`, the form FEBio uses in its plot filters (`FEBioMechPlot.cpp`). |
| A parameter on a load curve | Two implementations of FEBio's curve (the model's load controller and the material layer's schedule); compile reported `lc` on a material parameter as not supported. | The binding hands the model's load controller to the material. The step updates the parameter array at the time being solved. |
| Failure codes from kernels | The element and the material layer numbered a negative Jacobian and a non-finite result differently. | One set, in `materials/status.py`. |
| The contact potential block | `from_febio_block` took a dict. | It takes the model's contact record as `read_feb` stores it, or a dict. |
| Units | The contact note and a leftover constants file said the package works in SI. | The package computes in the units of the input file, as FEBio does. The comparisons with FEBio depend on that. |
| Notes and status tables | Notes in two places; the README still described input and output as building on pyfebio. | Notes are in `docs/design/`; the README table links each draft. |

The element and the static step of this note are the test fixture of pull request 5; the run path template ([run_path.md](run_path.md)) has since replaced them as the path a run takes, and the fixture remains for comparison. They were changed only to take the bound material.

## Found on the way

- **`tangent_scale` on isotropic Lee-Sacks.** The mitral reference input sets `tangent_scale` to 10. In `FEIsotropicLeeSacks::Tangent` it multiplies `c0` in the tangent only, so the tangent is deliberately not the derivative of the stress. When this note was written the material layer had no such parameter. Since November 28 the term it adds is a function of the material model beside the exact tangent, applied to Newton's tangent on request ([materials.md](materials.md), T14 as built).
  Since November 28 the coverage report lists it as having no effect on the solution, with the reason, and the exact tangent is used ([deviations.md](deviations.md), row 3). FEBio's scaled tangent for Newton is the choice `material_tangent="febio"` of a run, and since December 1, 2026 the default: the value an input states is applied (issue 70).

## Left open

These belong to the next design, elements and assembly, and were not decided here.

1. **Sign of the residual.** The contact term follows `contracts.py` (internal + contact - external). The fixture follows FEBio (`FESolidSolver2`: R = external - internal). One convention has to be chosen when loads, contact and domains share an interface. Closed on November 28: the contact term of a run uses FEBio's sign ([contact_in_run.md](contact_in_run.md)).
2. **Contact in a run.** As merged, contact points were not built from the model's surfaces, and the contact term was not assembled with the domains. Closed on November 28 ([contact_in_run.md](contact_in_run.md)).
3. **Per-element material axes.** The open device inputs give them as mesh data. The binding reads `mat_axis` given as two vectors on the material and, since November 30, 2026, `ElementData` of type `mat_axis` with one `a` and `d` per element of a part ([materials.md](materials.md), "Per-element material axes"). Closed for a single material; a mixture is item 6.
4. **Uncoupled materials.** Uncoupled HGO is in the material layer and agrees with FEBio at a material point. It runs on FEBio's three-field solid on hex8 and penta6 (built November 30, 2026, in the penalty form; [elements.md](elements.md), section 6). On tet4, where FEBio runs it on the plain solid, the coverage report lists it as not yet supported.
5. **Chordae.** The spring and truss laws are in the material layer. Truss and spring elements, for static and dynamic steps, bound to the `Discrete` section and to truss parts, is described in [trusses_and_springs.md](trusses_and_springs.md).
6. **A mixture's own `mat_axis`.** FEBio applies it on top of the children's. The binding reports it as not supported.
7. **FEBio's defaults.** A parameter missing from the input is still refused (question 2 in [model.md](model.md)).
8. **Two readings of the material-point inputs.** The material-point test of pull request 4 parses its inputs itself. The binding tests repeat its coupled cases through the reader. The two can become one when pull request 4 is rebased on the reader.

## How it was checked

First on CPU, Warp 1.19.0, on Python 3.11 and 3.13: 118 tests, 116 pass and 2 skip (both need a GPU). On November 27 the same 118 were run on a GPU (a workstation with two Quadro RTX 8000 (Warp 1.19.0, driver 580.82.07), Python 3.12) and all pass. Without VTK installed the two VTK adapter tests skip as well; VTK has since been added to the dev extra, so the test workflow runs them.

- The comparisons of pull request 5 with FEBio (single hex8, single quad4 shell, 8-element block, 9-element shell patch, displacement and stress to 1e-10) pass with materials taken from the material layer through the binding.
- The nine coupled material-point cases of pull request 4 agree with their stored FEBio references to 1e-10, in stress and tangent, when the input is read with `read_feb`, bound with `bind_material`, and evaluated through the one-pass function an element calls. They include isotropic elastic, which has no one-pass function of its own, and HGO with material axes away from the global frame.
- A modulus on a load curve: for the stored FEBio run of `bk_modulus_load_curve.feb`, the bound material evaluated at FEBio's logged deformation and time gives FEBio's logged stress to 2e-10 at every step, across the change in modulus. When this was written the run itself needed a pressure load, which was not implemented then, so this is a material-point check and not a solve.
- A two-component solid mixture built from a record equals the sum of its components to 1e-14.

Not checked: no FEBio run was made for this note (the references are the stored ones); a solve with a time-dependent parameter or with a mixture.
