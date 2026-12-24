# Prestrain constraints: correcting a prestrain until the imaged mesh is in equilibrium

December 2, 2026. Built: `constraints/prestrain.py`, the per-point geometry of `elements/brick_domain.py`, and the augmentation step of `solvers/nonlinear/newton.py`. The materials it acts on are in [materials.md](materials.md).

## 1. Summary

- **What it is for.** A mesh made from an image is of loaded tissue. A prestrain material says so, but the prestrain an input can give is a guess, and with a guess the mesh moves when it is solved. FEBio's two constraints, `prestrain` and `in-situ stretch`, correct the prestrain until it does not (Maas, Erdemir, Halloran and Weiss 2016).
- **How FEBio does it.** After a time step converges, the constraint computes a new prestrain correction at every integration point from the deformation there, and the step is iterated again; this repeats until the correction stops changing. No force is added.
- **Here** the corrected prestrain is written into the geometry field the material already reads, which becomes one row per integration point for those parts. The Newton loop gained the one hook this needs.
- **Agreement with FEBio 4.13.0:** suite problems `ps02` and `ps04` take FEBio's 15 iterations and its norm; three generated blocks agree in displacements and stresses to 1e-9.
- **Gradients:** available at the converged prestrain held fixed, and tested so. Not through the update itself. Section 4 says what the full derivative would take.

## 2. How it runs

```mermaid
flowchart LR
    newton["Newton iterations<br/>of one time step"] --> conv{"converged?"}
    conv -- no --> newton
    conv -- yes --> aug["each constraint:<br/>new correction at every point,<br/>error = largest change"]
    aug --> done{"all within tolerance,<br/>and min_iters made?"}
    done -- no --> write["write Fp = Fc F0<br/>into the geometry of the points;<br/>residual of the updated model"]
    write --> newton
    done -- yes --> commit["commit the step"]
```

At an integration point the material is evaluated at F Fp with Fp = Fc F0: F0 from the input's generator, Fc the correction, the identity at the start. F is the deformation gradient the point holds: in a dynamic step with alpha_f below 1 that of alpha_f x + (1 - alpha_f) x_n (`ps_in_situ_constraint_rhoi05`).

| Constraint | New correction | Converged when |
| --- | --- | --- |
| `prestrain` (`FEGPAConstraint`) | Fc_next = F Fc | the largest norm of Fc_next - Fc over the points of a part is below `tolerance` (when that is above zero), and `min_iters` augmentations were made; or `max_iters` were |
| `in-situ stretch` (`FEInSituStretchConstraint`) | Fc_next = Q diag(1/l, li, li) Q^T with l = \|F Q a0\| the fiber stretch, li = sqrt(l) when isochoric; unchanged where `max_stretch` > 0 and l is above it | the same |

The norm is FEBio's `mat3d::norm`, the largest absolute column sum. After an augmentation that has not converged FEBio sets the reformation count of the step back to zero, evaluates the residual of the updated model, and reforms the stiffness only with full Newton or `reform_augment`; the iteration count runs on. All of that is followed (`solvers/nonlinear/newton.py`, at "DoAugmentations"), which is why the counts are FEBio's.

## 3. What was changed in the code

| Piece | Change | Why this way |
| --- | --- | --- |
| Material geometry of the brick and three-field domains | `geom` may have one row per integration point (`use_point_geometry`), row e Q + q; the kernels take a flag | FEBio keeps Fc at the material point. Here the prestrain is already a geometry field of the material kernel, so the correction goes where stress, tangent and the tape read it. Parts without a constraint keep one row per element |
| Newton loop | After a converged iteration, `System.augmentations` are asked to augment; if any has not converged the iteration goes on | The one place FEBio's augmentations enter. Other augmented Lagrangian features (the three-field solid, contact) can use the same hook later; none does yet |
| `constraints/prestrain.py` | One kernel per part: F at the point, the new correction, the error, and the write | Not a term of the system: it has no residual and no tangent |
| Coverage | The two constraint types, with their settings; `reform_augment` is read | A ramp other than 1 on the prestrain gradient, a part that is not hex8, penta6 or tet4, and a prestrain material inside a mixture are refused or left out, and said so |

## 4. Gradients

The constraint is a fixed-point iteration between solves, which the adjoint of a run does not differentiate. What there is:

- **At the converged prestrain.** After the run the corrected prestrain is the geometry of the part. With the update switched off (`constraint.active = False`) a rerun is an ordinary solve with that prestrain, and the adjoint agrees with central differences to 1e-6 (`tests/test_prestrain.py`, `test_gradient_at_the_converged_prestrain`). This is the derivative with respect to material parameters and loads of everything that happens after the prestrain is found: the forward simulation on a prestrained valve or vessel.
- **At each State of a run.** Every State has corrections of its own, and a gradient, reverse or forward, holds each State at its own, which its restart record carries; so do `stress_measure` and `rest_measures`; afterwards the constraint is as the run left it (`GradientsThroughAConstraint`). The record has them with the update off too, the identity included; a State file without them is refused, the update on or off, because it does not say at which prestrain it was solved.
- **Not included:** how the converged prestrain itself changes with a parameter. With the update on, the gradient is therefore not the derivative of the run, and it can be far from it: `ps_gpa_block` under a nodal load, three static steps, Poisson's ratio: -0.0554 with the corrections held, +0.0003 for the whole run.
- **What that would take.** For `prestrain`, the fixed point has a plain statement: the mesh as given is in equilibrium, R(u = 0; Fp, p) = 0. The prestrain is then an implicit function of the parameters, but it is not unique (many prestrain fields equilibrate one mesh), and FEBio's answer is the one its iteration reaches from F0. A derivative of that would differentiate the iteration, or replace it by a defined problem (for example the closest Fp to F0 that equilibrates the mesh). Either is a piece of work with a design decision in it and is not started.

For the valve and patch work this split is the useful one: the prestrain is found once for a geometry, and the quantities of interest and their gradients come from the loading that follows.

## 5. Not built

- A prestrain material inside a mixture (FEBio looks at the properties of a part's material as well).
- A ramp other than 1 with a constraint.
- Parts on shell domains, and parts on the `warp.fem` route of hex8 and tet4 (`solids="warp.fem"`), whose geometry is by element: the build refuses the constraint there by name. tet4 on the dedicated kernels is built since December 2, 2026 (`ps_gpa_tet4_block`, `ps_in_situ_constraint_tet4_block`: FEBio's 13 and 27 iterations, stress to 4e-12 of the largest value; [elements.md](elements.md), section 6).
- The density of a prestrained part divided by det Fp per point: with inertia or a body force on
  the part it is refused with `prestrain`, and with `in-situ stretch` if `isochoric` is 0
  ([materials.md](materials.md)).

## 6. Decision points

| # | Question | Proposal | For |
| --- | --- | --- | --- |
| P1 | Is the gradient at the converged prestrain enough for the applications, or is the derivative of the prestrain itself needed? | Enough for now; revisit when an objective depends on the prestrain found | MJ |
| P2 | Should the corrected prestrain be written to output, so that a later run can start from it without the constraint? | Yes, as a per-point map, when a workflow needs it; FEBio has `prestrain correction` plot variables to follow | MJ, Steve |
| P3 | Should the augmented Lagrangian of the three-field solid use the new hook? | Yes, as its own piece; it is the other user of augmentations in the valve inputs | Jeff, Steve |
