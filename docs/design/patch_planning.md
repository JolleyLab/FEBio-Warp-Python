# Patch planning: a flat template on a 3D suture line, posed in FEBio-Warp

Design note, December 4, 2026 (v0.2: the offset rows brought up to date with pull request 136; v0.3: X2's two patch cases run against FEBio, section 6, and the pin of section 4 written with a front-face parent; v0.4: FEBio's four shells on a pressurised cap, under P2 in section 5). Nothing here is built and nothing is settled. Step X0 of Handoff X: bring the physics of the patch planner (`JolleyLab/slicerheart_patch_flattening`, `physics_ml/`) into FEBio-Warp so the planner can pose its problems here and drop its own membrane (`warp_membrane.py`). All mechanics go into FEBio-Warp; the planner only poses the problem (MJ, December 4, 2026).

**Direction (MJ, December 4, 2026).** Follow FEBio's formulations, input names and outputs; build for Warp; make differentiation a first concern. So every gap and every step below says what gradient it has or would need: which arrays are parameters, whether the terms involved are `adjoint_ready`, and what is held as geometry. Decision P1 is weighed with the gradient with respect to the template first.

**What this rests on.** Three kinds of evidence, named in the table of section 3 row by row.

- **`inspect` runs** (`uv run -m febio_warp inspect`), on CPU (Intel Core i9-9940X, CUDA hidden), at `main` `d330a68`, on copies of `references/small_problems/inputs/sh_tri3_pressure.feb` (18 tri3 `elastic-shell` elements, thickness 0.1, a follower pressure on every facet). 26 material types were tried by copying the first parameter block of each type found in `references/**/*.feb`: 22 had a block and were inspected, 4 had none. Nine more inputs were inspected for the rim and the seam (section 4). `inspect` says whether the reader and the builder accept an input; **nothing was solved**, so no statement here is about a result.
- **Reading the source** of FEBio-Warp at `d330a68`, file by file as cited.
- **The planner** as Handoff X read it (`physics_ml/warp_membrane.py`, `inverse.py`, `synthetic_dataset.py`, reports 03 and 05 at `7a0dc9f`), with the header and the `inflate` kernel of `warp_membrane.py` reread for this note. The numbers of Handoff R (a pinned circular membrane at 1.04 to 1.16 of Hencky's solution, a held edge at 0.87 to 0.95, at `7eb1104`) are quoted from there and were not rerun.
- **Handoff S** (annuloplasty, step S3: a suture on a small ring), which also needs the offset. Thread S runs on another machine and its local state was not seen; it built the offset in its step S3, merged to `main` as pull request 136 (`b79c39f`, December 4, 2026), after the rest of this note was read at `d330a68`. The rows on the offset below were rechecked by `inspect` at `b79c39f`.

## 1. Summary

- **What the planner solves.** "Inflate": the rest shape is a flat 2D template (the cut patch); the unknowns are 3D positions; rim vertices are held on the 3D suture line; a transmural pressure acts as a follower load; a discrete hinge term (rest angle zero, so a flat sheet) gives some bending stiffness. Materials are StVK, an incompressible neo-Hookean membrane, and that plus an HGO fiber term. Equilibrium is found by L-BFGS on the energy. The inverse finds the template from a loaded target by an adjoint through that equilibrium.
- **What FEBio-Warp has.** tri3 and quad4 `elastic-shell`, follower pressure on tri3 facets, the coupled materials a patch would use (all runnable on tri3 by `inspect`), `prestrain elastic` with one `F0` per element (now also accepted on tri3 shells by `inspect`), a linear constraint by elimination and a Constraints-section linear constraint set, and an adjoint through one equilibrium with respect to every parameter array.
- **What it lacks.** A reference that is not the mesh as written (the template), uncoupled materials on shells, gradients with respect to anything that is geometry (node coordinates, `F0`, shell thickness), and the adjoint of the elimination. A strain energy measure was missing until December 4, 2026 (FEBio's `element strain energy` and `sed`, section X5).
- **The prestrain route (P1 b) looks like the shorter way, and especially for gradients.** The planner's own `inflate` already treats the template as a rest metric over unknown 3D positions, which is what `prestrain elastic` with `F0` = the gradient of the template-to-surface map does. With the mesh on the planned 3D surface the rim is already on the suture line, so a pin on the midsurface needs no offset (section 4), darts are shared nodes, and the gradient with respect to the template is the existing adjoint plus `F0` as a parameter array and a small per-element kernel. The sewing route needs the reserved shape gradient and an adjoint for its constraints. This is a reading of the code, not a result: X3 decides.
- **Steps.** X0 this note; X1 the tri3 and quad4 shell against closed forms and FEBio; X2 the two patch cases (a midsurface pin that moves the rim, a seam whose sides start apart) on the offset that thread S built in its step S3 (decision P5, on `main` since pull request 136; needed by the sewing route, not by the prestrain route); X3 the two routes compared (stages 1 and 2 of the prestrain route done, then parked by MJ on December 4, 2026; restart plan in section 6, X3); X4 materials on shells; X5 the gradient design (parked until X3 reaches the cap). Each step is its own pull request, small cases only, CPU and one GPU.

## 2. How the steps depend on each other

```mermaid
flowchart TD
    X0["X0 Design note (this note, docs only)"] --> X1["X1 Shell on closed forms, tri3 and quad4<br/>stop for P2"]
    S3["Handoff S, S3:<br/>nonzero offset of the linear constraint<br/>(thread S, decision P5; merged, PR 136)"]:::outside --> X2
    X0 --> X2["X2 Two patch cases on the offset:<br/>midsurface pin, dart seam"]
    X0 --> X4["X4 Materials on shells"]
    X1 --> X3["X3 Template as reference:<br/>prestrain route, sewing route<br/>stop for P1"]
    X2 --> X3
    X3 --> X5["X5 Gradients with respect to the template<br/>design only, stop for MJ"]
    X4 --> X5
    classDef outside stroke-dasharray: 5 5
```

S3 is another thread's step (dashed), done. X2 feeds only the sewing route of X3. If P1 settles on the prestrain route, X2 can wait for a case that needs it.

## 3. What the planner uses, and where FEBio-Warp stands

Basis: **I** an `inspect` run for this note, **S** reading FEBio-Warp's source, **H** Handoff X or R (planner side, or a measurement not rerun). Gradient: what exists at `d330a68`, or what the piece would need.

| What the planner does | FEBio-Warp at `d330a68` | Basis | Gap | Gradient |
| --- | --- | --- | --- | --- |
| Triangle membrane (constant strain, 2D to 3D map) with a hinge bending term (Grinspun et al. 2003, rest angle zero) | tri3 and quad4 `elastic-shell`: the tri3 shell is the six-node wedge of its two faces with FEBio's six points (`elements.md`, "As built: tri3 shell"). No membrane element, no hinge term | S, H | X1. Handoff R measured 1.04 to 1.16 of Hencky's solution for a pinned circular membrane and 0.87 to 0.95 with a held edge, mesh dependent. Whether that is the element (locking of the linear wedge) or the edge condition is not separated | Material parameters of a tri3 shell: adjoint against central differences (`tests/test_tri3_shell.py`). A hinge element would need its own adjoint and a row in [beyond_febio.md](beyond_febio.md) |
| Other shell formulations | Only `elastic-shell`. FEBio's `elastic-shell-eas` and `-ans` are quad shell domains (`elements.md`, section 4 and decision E1: `elastic-shell` only for now) | S | Open until X1 says whether they matter at 0.3 to 1 mm | None today; an EAS element would carry its enhanced strains as unknowns to be condensed, which the adjoint would have to follow |
| Reference = flat template, current = 3D | The reference is the mesh as written. `prestrain elastic` evaluates the child at F Fp with Fp = (1 - ramp) I + ramp F0, one F0 per element from a `mat3` map (`materials/prestrain.py`) | S | X3: two routes (P1) | Node coordinates are not parameters ("Shape gradients" reserved, [sensitivity.md](sensitivity.md), section 9). F0 is held in the domain's geometry array, which is not in `parameters()` and has no `requires_grad` (`elements/brick_domain.py`: `parameters()` returns the material row only). `ramp` is a material parameter and has a gradient |
| `prestrain elastic` on tri3 shells | With an `F0_map` of 18 elements: material and map "implemented", verdict runnable. FEBio's `prestrain` constraint on the same part: "not yet supported: part Part1: tri3 (hex8, penta6 and tet4 are built)". `uncoupled prestrain elastic`: refused, uncoupled | I | Not solved: whether it gives FEBio's answer on a shell, and whether FEBio runs it on `elastic-shell`, is for X3 | As the row above. The prestrain constraint's update is not differentiated anywhere ([prestrain_constraints.md](prestrain_constraints.md), section 4); the patch does not need it |
| Rim held on the 3D suture line (a membrane, so on the midsurface, free to rotate) | A displacement prescribed per node from a map; `zero shell displacement`. Holding both faces clamps the rim. A midsurface pin at the mesh position is accepted today two ways (section 4). A pin that moves the rim (the sewing route) is a linear constraint with a nonzero offset, constant or on a load curve: runnable at `b79c39f` (Handoff S, S3; pull request 136) | I, S | X2: the patch case, for the sewing route only | Prescribed values are not parameters (sensitivity.md, section 11, "Which parameters"). The elimination has `adjoint_ready = False` for any offset: the adjoint does not yet spread its solution to dependent entries (the README's "Next" for sensitivity). The penalty form of the constraint set is adjoint-ready (section 4) |
| Darts: a slit in the template whose two sides meet on one 3D seam | Two nodes that start apart, tied: a nonzero offset (runnable at `b79c39f`), or one constraint set per component with its own `rhs` in the augmented form (accepted by `inspect`) | I, S | X2 on the offset, or none on the prestrain route where the seam nodes are shared | Augmented form: not adjoint-ready. Shared nodes: nothing to differentiate |
| Follower pressure on triangles | Built for tri3 facets, front or back face, FEBio's three-point rule | S | None | The pressure value is a parameter; adjoint against central differences on tri3 facets of a tet4 block (`tests/test_tri3_pressure.py`) and on a quad4 shell over six steps (`tests/test_sensitivity_over_steps.py`) |
| Start from a 3D guess (the planned surface), solve at full load | `equilibrate` (`analysis/restart.py`) asks for a converged State of the system and refuses a part with history. Not a FEBio feature (row A15 of beyond_febio.md). A static run from flat failed on a sphere cap near 37 percent of the load (Handoff R) | S, H | X3. On the prestrain route the mesh is the guess, so a start from a given shape may not be needed | The adjoint is at a converged state however it was reached, so the start does not enter the gradient |
| StVK | `isotropic elastic`: runnable on tri3 | I | None. FEBio's is a 3D St Venant-Kirchhoff in a shell, not a plane-stress membrane law | Material parameters |
| Incompressible neo-Hookean membrane (plane stress) | `neo-Hookean` (compressible, 3D): runnable. Refused on shells with "uncoupled; needs a multi-field element": `Mooney-Rivlin`, `Ogden`, `Yeoh`, `Veronda-Westmann`, `Arruda-Boyce`, `Fung orthotropic`, `Holzapfel-Gasser-Ogden`, `trans iso Mooney-Rivlin`, `uncoupled solid mixture`, `uncoupled prestrain elastic` (10 of 10 tried) | I | X4 | Material parameters, once runnable |
| HGO fiber term, angle in template coordinates | Runnable on tri3: `HGO unconstrained` (with a `mat_axis` vector), `solid mixture` holding `fiber-exp-pow`, `coupled trans-iso Mooney-Rivlin`. Axes per element are read | I | X4: check on tri3 against FEBio. On the prestrain route an axis given in template coordinates has to be carried to the 3D mesh through F0; how FEBio composes the axes with Fp is to be read in X3 | Axes are geometry, not parameters, like F0 |
| Patch materials to come (pericardium, ePTFE, Dacron) | Runnable on tri3: `isotropic Lee-Sacks`, `Fung-ortho-compressible`, `Ogden unconstrained`, `coupled Mooney-Rivlin`, `coupled Veronda-Westmann`, `viscoelastic`. No parameter block in `references/` and not inspected: `wrinkle Ogden`, `elastic membrane`, anisotropic Lee-Sacks, `uncoupled viscoelastic`. The first three are deferred in [materials.md](materials.md); `uncoupled viscoelastic` is not read (history on the three-field solid is not built) | I, S | Only if MJ names a material that is missing | Material parameters. `viscoelastic` has history: the reverse sweep carries it, and `equilibrate` refuses it |
| Equilibrium by L-BFGS on the energy | Newton or FEBio's quasi-Newton with a direct solve | S | None. Expected to be faster; to measure in X3 | The adjoint uses the assembled tangent: one transpose solve |
| Inverse: adjoint through equilibrium with respect to the template coordinates, Hessian products by finite differences | Adjoint through one equilibrium and through the steps of a run; forward sensitivities and a Levenberg-Marquardt fit with their Jacobian. Node coordinates, F0 and shell thickness are not parameters. The one geometry that is a parameter is a truss end (`reference_position`, row A12 of beyond_febio.md) | S | X5 | X5: F0 (prestrain route) or node coordinates (sewing route), thickness. Hessian products: forward over adjoint is not built; the forward sensitivities give the Jacobian of the displacements, which a Gauss-Newton product needs |
| Objective: nodal distance to the target, plus the membrane strain energy of the loaded state as a criterion | FEBio's log `sed` and `devsed` and plot `element strain energy`, compared with FEBio on shells (December 4, 2026; docs/design/output.md, section 3.6). FEBio's plot `strain energy density` is for solids only. Material models carry an energy function, used by the midpoint rule; `viscoelastic` defines none, as in FEBio. For `prestrain elastic` this code defines the child's energy at F Fp over det Fp, where FEBio reports zero (`materials/prestrain.py`, "Not in FEBio") | S | X5 | A reduction over the integration points, taped, so its direct part and its part through the displacements both reach the adjoint. For prestrain the energy is past FEBio and needs its register row |
| Level 1 "flatten" (3D rest to 2D, no load) | Not a FEBio problem | H | Decision P3 | Stays in the planner, with its own tape |
| Dataset: about 5 000 shapes x 4 states of small solves | One model per run; no batch of models | H | Later. Measure the cost per solve first | None |
| Python 3.10 minimum | `requires-python >= 3.11` | S | Decision P4 | None |

**Changed from the table of Handoff X, by these runs and readings.**

1. `prestrain elastic` is accepted on tri3 shells by `inspect` once an `F0_map` is supplied (the design session's input had none, so its refusal was of the map). FEBio's `prestrain` constraint is refused on tri3 shells by name.
2. A midsurface pin at the mesh position needs no offset: `inspect` accepts it by elimination with offset 0, and in the constraint set in both forms. The refusal of the offset stands for a pin that moves the rim.
3. The elimination is not adjoint-ready at any offset, which the handoff did not say; its gradient is a gap of its own.
4. The planner's `inflate` already takes the template as the rest metric of unknown 3D positions, which is the arrangement of the prestrain route.
5. The FEBio-Warp side of the HGO row: an axis in template coordinates has to pass through F0 on the prestrain route.
6. The offset is built by thread S in its step S3 (decision P5, MJ, December 4, 2026), merged as pull request 136, with an offset on a load curve and a `node distance` target on a load curve, checked against FEBio 4.13.0 on a suture ring ([constraints.md](constraints.md), section 10). X2 keeps only the two patch cases.

[materials.md](materials.md) still lists "the other prestrain generators (`in-situ stretch`) and FEBio's `prestrain` constraint" as deferred; both are on `main` since December 2 ([prestrain_constraints.md](prestrain_constraints.md)). That line is out of date; it is left for a change to that note.

## 4. Holding the rim, tying a seam

A shell node here has two variables: the `displacement` u of the front face and the `shell displacement` w of the back face (the back face is the node less its director; [elements.md](elements.md), "As built: tri3 shell"). Through the thickness the shell is interpolated between the faces, so the point halfway through the thickness moves by (u + w) / 2. A membrane pin holds that point and leaves the rotation free. Clamping both faces also holds the rotation.

Inspected on `sh_tri3_pressure.feb` (I = `inspect`, CPU):

| Way | Written as | FEBio name | `inspect` | Gradient |
| --- | --- | --- | --- | --- |
| Clamp both faces | `zero displacement` and `zero shell displacement` | Same | Runnable (the base input) | Nothing to differentiate; not a pin |
| Pin at the mesh position, by elimination | For each rim node and component, `<bc type="linear constraint">` with parent `x` (`y`, `z`), child `sx` (`sy`, `sz`) of the same node with value -1, `offset` 0: u = -w. A parent `sx` (`sy`, `sz`) is the same constraint, but FEBio 4.13.0 does not find it when it assembles an `elastic-shell` element ([constraints.md](constraints.md)): parents on the front face only | `FELinearConstraint` | Inspected in X0 in the form with parent `sx` (runnable, 12 records on 4 nodes). The front-face form, with an offset, is X2's `sh_two_step_patch_rim_pin`, run against FEBio (section 6) | `adjoint_ready = False` for any elimination (`constraints/linear_constraints.py`, "Differentiation") |
| Pin at the mesh position, in the constraint set | `<constraint type="linear constraint">` with `0.5 z + 0.5 sz` per equation | `FELinearConstraintSet` | Runnable: one equation and three equations, penalty and augmented | Penalty (`laugon` 0): adjoint-ready, `penalty` is a parameter, and the pin is approximate by the penalty. Augmented: "no gradients (the multipliers are history)" |
| Move the midsurface to a target, in the constraint set | The same with `rhs` = the target, augmented (`laugon` 1) | `FELinearConstraintSet` | Runnable ("1 equation(s), augmented Lagrangian") | Not adjoint-ready. With `laugon` 0 the `rhs` is not read, as in FEBio: the residual enforces c = 0 (noted by `inspect`) |
| Move a degree of freedom to a target, by elimination | `offset` nonzero, constant or on a load curve; on a shell, the parent on the front face as above (x = -sx + 2 m moves the midsurface by m) | `FELinearConstraint` | Runnable at `b79c39f` ("with an offset of 0.05 on load curve 1"); in X2 against FEBio on a rim and on a dart, to 4e-12 (section 6) | Forward built by thread S (S3, P5; pull request 136), with the offset held in a device array. The adjoint refuses any system with a table of dependent entries: "the adjoint solution is not spread to the dependent entries" (`sensitivity/adjoint.py`) |
| A seam whose sides start apart | Augmented set, `16 z - 13 z` = `rhs` | `FELinearConstraintSet` | Runnable; X2's `sh_two_step_patch_dart_set` against FEBio (section 6) | Not adjoint-ready. `rhs` is one value per set: a seam needs a set per pair and component whose gap is not zero; the components whose gap is zero can share one set |
| Two nodes drawn to a distance | `<constraint type="node distance">` with `target`, `relative`, penalty or augmented | `FEDistanceConstraint` | Not inspected here; built on `main` and read inside a step (`constraints/node_distance.py`) | Penalty form: adjoint-ready, with `penalty` and `target` as parameters, unless a later step declares it with `relative` 1 (the activation distance is then history). Augmented: not adjoint-ready. It acts on the front-face `displacement` only, so it cannot hold a midsurface; its force is along (x_a - x_b) / l, which has no direction when the two nodes meet, so a seam closed to zero gap is not its case (to confirm on a run). At `d330a68` only `penalty` was read on a load curve; since pull request 136 `target` follows its load curve too |

Readings.

- **On the prestrain route** the mesh is the planned surface and the rim is on the suture line, so the pin is at the mesh position: the elimination with offset 0 runs forward today, and the penalty set runs with a gradient today. X2's offset is not on this path.
- **On the sewing route** the rim moves from the flat template to the suture line: a nonzero offset on a load curve (built, S3; the patch cases are X2), or the augmented set with `rhs`, or a displacement prescribed on both faces (a clamp). The two force forms (the set with `rhs`, `node distance`) remain alternatives. None of the three has a gradient today, though for the planner the suture line is data, so no gradient with respect to it is wanted; what is wanted is that the constraint lets the adjoint through, which the elimination does not yet and the augmented set does not.
- Both constraint forms are FEBio's; nothing here is past FEBio.

## 5. Decision points

| # | Decision | Options | Interim rule | For |
| --- | --- | --- | --- | --- |
| P1 | How the flat template becomes the reference | (a) **Sew**: mesh the template flat, drive the rim to the suture line, then pressure. Needs X2 and a way past the buckling seen from flat. (b) **Prestrain**: mesh the planned 3D surface and give each element F0 = the gradient of the template-to-surface map (`prestrain elastic`, one matrix per element). No sewing step, darts are shared nodes, the template enters as F0 | Try (b) first on small cases because its pieces exist; keep (a) as the check. Choose after X3. A proposal from reading the code, not a result | MJ |
| P2 | Triangle element for a patch | (a) tri3 `elastic-shell` as FEBio has it. (b) quad4, with a quad remesh in the planner. (c) A triangle membrane with hinge bending, which FEBio does not have (a starred item, with its row in beyond_febio.md and deviations.md, section 2) | **Decided (MJ, December 4, 2026): (a), tri3 `elastic-shell`, mesh edge about 0.5 mm.** On the pressurised cap ("P2 measured", below): tri3 and quad4 `elastic-shell` agree within 1.2 percent on the refined mesh, so (b) without EAS or ANS buys nothing and costs a quad remesh; tri3 is within 2.9 percent of EAS at 10 to 30 mmHg and v = 0.3, inside X1's rim-condition spread; its adjoint exists. Reopened if (i) X3 finds compression or wrinkling (at 0 mmHg, or a template with excess material), or (ii) a nearly incompressible patch material is wanted, in which case tri3 `three-field-shell` needs this comparison (X4). The gap at 1 mmHg and EAS as the odd one out at v = 0.45 are recorded, not decisive | MJ, Steve |
| P3 | Level 1 flatten | Stays in the planner as a geometric method (no load, no FEBio counterpart), or moves | Stays | MJ |
| P4 | Planner's minimum Python once it depends on FEBio-Warp | 3.11 for the physics extra only, or for the package. Check the Python of the current 3D Slicer release first | Physics extra only | MJ |
| P5 | Who builds the nonzero `offset` of the `linear constraint` boundary condition | (a) Thread S, in its step S3 (a suture on a ring needs it too). (b) This thread, in X2 | **Decided (MJ, December 4, 2026): (a). Done:** pull request 136, with FEBio's reading in [constraints.md](constraints.md), section 10. What X2 needed from it is in section 6, X2 | MJ |

These are numbered for this note; [prestrain_constraints.md](prestrain_constraints.md) and [work_plan.md](work_plan.md) have decisions named P1 of their own.

### P1 weighed with the gradient first

The gradient wanted is dJ/dT, with T the template's 2D node coordinates and J the distance of the loaded state to the target (plus, as a criterion, its membrane strain energy).

| | (a) Sew | (b) Prestrain |
| --- | --- | --- |
| Where T enters | The reference node coordinates of the flat mesh, read by every element, the pressure (through its facets) and the directors | Only F0 per element: for a tri3, F0 = [surface edges][template edges]^-1 in the element's plane, with unit stretch along the normal. A closed form in T, smooth while no template triangle degenerates |
| What the adjoint needs | dR/dX for every term that reads X: the reserved shape gradient (sensitivity.md, section 9). In Warp the kernels take X as an input array, so a tape could carry it if X were a parameter array, but every term (shell, pressure, directors) has to be checked for it | dR/dF0, which is the material kernel's dependence on its geometry row, already on the tape inside the material evaluation; F0 has to become a parameter array (`requires_grad`, in `parameters()`). Then dF0/dT, a small kernel on the same tape. One transpose solve as now |
| The path | A dynamic or staged run from flat, through the buckling. The reverse sweep over steps exists, but the sewing constraint must be adjoint-ready (section 4: none is today), and a gradient through a buckled path is sensitive to which branch the run took | One static solve from the 3D mesh; the gradient is at that converged state and does not depend on how it was reached |
| Other parameters | Material parameters, pressure, as now | The same, and `ramp` |
| What it misses | Nothing of the planner's formulation | F0 is one matrix through the thickness, so the bending moment of a flat sheet bent to the surface is left out: the stress-free state is the curved surface with the template's metric, where the planner's hinge has rest angle zero. A per-point F0 that varies through the thickness would put it back: the wedge kernel of tri3 shells is the one that has per-point geometry for the prestrain constraints (`use_point_geometry`), but whether that path is reachable from a shell part is not checked |
| FEBio counterpart | A FEBio input | A FEBio input: FEBio 4.13.0 runs `prestrain elastic` on `elastic-shell` with F0 as a map over a shell part (X3, stage 2) |

Reading: (b) asks for one array to become a parameter and one small kernel; (a) asks for the shape gradient across every shell term, an adjoint for the sewing constraint, and a path that is hard to differentiate. Whether (b) gives the planner's answer closely enough, given the bending it leaves out, is what X3 measures.

### P2 measured: FEBio's four shells on a pressurised cap (FEBio only, December 4, 2026)

Step 2 of the order MJ set for P2 today (energy outputs, this comparison, P2, then EAS or ANS in FEBio-Warp only if P2 picks quad4 or the valve work wants it). FEBio only: nothing is built in FEBio-Warp.

**The case** (`references/small_problems/generate_patch_shell_compare.py`, `sh_cap_*`; 48 inputs, all run, all stored). A spherical cap of base radius 10 mm and rise 2.5 mm (sphere radius 21.25 mm): a quarter of X1's O-grid disk lifted onto the sphere, with symmetry on the two cut edges as in X1's Hencky case. `isotropic elastic`, E = 5 MPa (a patch-like modulus chosen for this comparison, not fitted to a tissue), v = 0.3 and, on a second set, 0.45; thickness 0.1, 0.3 and 1.0 mm; mesh edge about 1.0 mm (coarse: 183 nodes, 160 quad4 or 320 tri3 on the quarter) and 0.5 mm (refined: 652 nodes, 608 quad4 or 1216 tri3), quad4 and tri3 on the same nodes. The rim is pinned on the midsurface with front-face parents (x = -sx, section 4). A follower pressure on the front face, ramped from 0 to 30 mmHg (4.0 kPa) in steps of 1 mmHg under FEBio's time stepper (dtmax 1, at most five cuts of a failing step), logged at 1, 10 and 30 mmHg. The cells are wound so that the normal points into the cap; FEBio's `pressure` pushes against the normal, so it inflates the dome. A planner whose normals point out of the dome has to flip the sign or the winding. Formulations: tri3 `elastic-shell`, quad4 `elastic-shell`, quad4 `elastic-shell-eas`, quad4 `elastic-shell-ans`. FEBio 4.13.0 at `e4df3f8` (the pinned build), one thread per run.

The whole cap was run first (2497 nodes refined); its refined inputs and references are over the repository's 500 KB limit for a file, so the quarter is what is stored. Every quantity of the quarter is within 0.23 percent of the whole cap's (median 0.02 percent), so every reading below holds for both; the whole cap is not stored.

**What is read.** The apex displacement (front face), the largest midsurface displacement ((u + w) / 2, from FEBio's log of the shell degrees of freedom `sx`, `sy`, `sz`), the largest principal and the largest effective Cauchy stress over the elements (FEBio's element average, through the thickness too), and the rim force N = t sigma_mm: the mean over the elements that touch the rim of the stress along the meridian, times the reference thickness. The rim reaction as a force is not available: FEBio logs zero reaction at every node of the pin (all its degrees of freedom are parents or children of a `linear constraint`, X2; held in the test), and its total vertical part is p pi a^2 / 4 on the quarter for every formulation, by statics. N is what differs, and stands in for it. The spread is (largest - smallest) over the four formulations at one mesh, in percent of the refined EAS value. The refined EAS value is a scale, not a reference: no formulation is taken as the truth (at v = 0.45 and t = 1, EAS is the odd one out). `patch_shell_compare.json` holds every number; `uv run references/small_problems/generate_patch_shell_compare.py --print` prints these tables from it, those of v = 0.45 included.

**The spreads at every thickness and pressure, for both Poisson's ratios** (percent; displacement: the larger of the two displacement spreads; stress and rim force: the largest of the three):

| t (mm) | mmHg | displacement, v 0.3, h 1 / 0.5 | stress and rim force, v 0.3, h 1 / 0.5 | displacement, v 0.45, h 1 / 0.5 | stress and rim force, v 0.45, h 1 / 0.5 |
| --- | --- | --- | --- | --- | --- |
| 0.1 | 1 | 16.6 / 7.7 | 4.6 / 2.4 | 17.1 / 8.7 | 8.7 / 5.4 |
| 0.1 | 10 | 3.2 / 1.1 | 1.2 / 0.5 | 3.4 / 1.4 | 1.4 / 0.4 |
| 0.1 | 30 | 1.1 / 0.4 | 0.8 / 0.3 | 1.2 / 0.5 | 0.5 / 0.2 |
| 0.3 | 1 | 18.3 / 7.0 | 2.9 / 1.3 | 25.9 / 18.4 | 6.1 / 2.6 |
| 0.3 | 10 | 7.5 / 2.9 | 2.0 / 0.7 | 11.0 / 7.4 | 4.6 / 1.6 |
| 0.3 | 30 | 3.1 / 1.2 | 1.0 / 0.5 | 4.5 / 2.9 | 1.5 / 1.2 |
| 1 | 1 | 4.5 / 2.9 | 1.8 / 1.4 | 5.3 / 5.3 | 7.4 / 7.1 |
| 1 | 10 | 4.0 / 2.6 | 1.7 / 1.3 | 5.1 / 5.1 | 7.1 / 6.9 |
| 1 | 30 | 3.3 / 2.1 | 1.6 / 1.2 | 4.7 / 4.7 | 6.7 / 6.4 |

**Each thickness at v = 0.3** (displacements in mm, stresses in kPa, N in N/m; columns are formulation and mesh edge in mm):

**t = 0.1 mm, v = 0.3.**

| mmHg | quantity | tri3 1 | tri3 0.5 | quad4 1 | quad4 0.5 | EAS 1 | EAS 0.5 | ANS 1 | ANS 0.5 | spread, h 1 (%) | spread, h 0.5 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | apex \|u\| (mm) | 0.05525 | 0.05046 | 0.05352 | 0.05004 | 0.04843 | 0.04829 | 0.04863 | 0.04842 | 14.1 | 4.5 |
| 1 | largest midsurface \|u\| (mm) | 0.05635 | 0.05192 | 0.05542 | 0.05143 | 0.04835 | 0.04821 | 0.04856 | 0.04834 | 16.6 | 7.7 |
| 1 | largest principal stress (kPa) | 14.88 | 14.53 | 14.81 | 14.51 | 14.22 | 14.19 | 14.23 | 14.2 | 4.6 | 2.4 |
| 1 | largest effective stress (kPa) | 14.82 | 14.51 | 14.78 | 14.48 | 14.26 | 14.25 | 14.26 | 14.25 | 3.9 | 1.8 |
| 1 | rim force N (N/m) | 1.291 | 1.3 | 1.291 | 1.3 | 1.33 | 1.32 | 1.331 | 1.319 | 3.0 | 1.5 |
| 10 | apex \|u\| (mm) | 0.491 | 0.4808 | 0.4877 | 0.4798 | 0.4759 | 0.4755 | 0.4763 | 0.4757 | 3.2 | 1.1 |
| 10 | largest midsurface \|u\| (mm) | 0.4902 | 0.48 | 0.4869 | 0.479 | 0.475 | 0.4747 | 0.4755 | 0.4749 | 3.2 | 1.1 |
| 10 | largest principal stress (kPa) | 135.4 | 134.9 | 135.3 | 134.9 | 134.7 | 134.7 | 134.6 | 134.7 | 0.6 | 0.2 |
| 10 | largest effective stress (kPa) | 135.9 | 135.5 | 135.9 | 135.5 | 135.3 | 135.4 | 135.3 | 135.3 | 0.5 | 0.1 |
| 10 | rim force N (N/m) | 10.97 | 10.92 | 10.96 | 10.91 | 11.09 | 10.96 | 11.1 | 10.96 | 1.2 | 0.5 |
| 30 | apex \|u\| (mm) | 1.146 | 1.137 | 1.143 | 1.136 | 1.133 | 1.133 | 1.133 | 1.133 | 1.1 | 0.4 |
| 30 | largest midsurface \|u\| (mm) | 1.144 | 1.135 | 1.141 | 1.134 | 1.131 | 1.131 | 1.131 | 1.131 | 1.1 | 0.4 |
| 30 | largest principal stress (kPa) | 363 | 363 | 363.2 | 363.1 | 362.9 | 363 | 362.7 | 363 | 0.1 | 0.0 |
| 30 | largest effective stress (kPa) | 364.6 | 364.9 | 365.1 | 365.1 | 364.8 | 365 | 364.6 | 364.9 | 0.2 | 0.0 |
| 30 | rim force N (N/m) | 26.83 | 26.47 | 26.79 | 26.45 | 26.99 | 26.52 | 27.01 | 26.53 | 0.8 | 0.3 |

**t = 0.3 mm, v = 0.3.**

| mmHg | quantity | tri3 1 | tri3 0.5 | quad4 1 | quad4 0.5 | EAS 1 | EAS 0.5 | ANS 1 | ANS 0.5 | spread, h 1 (%) | spread, h 0.5 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | apex \|u\| (mm) | 0.01941 | 0.01754 | 0.0188 | 0.01732 | 0.01642 | 0.01639 | 0.0167 | 0.01664 | 18.3 | 7.0 |
| 1 | largest midsurface \|u\| (mm) | 0.01958 | 0.01827 | 0.01925 | 0.01813 | 0.01746 | 0.01732 | 0.01761 | 0.01752 | 12.2 | 5.5 |
| 1 | largest principal stress (kPa) | 5.066 | 4.972 | 5.047 | 4.961 | 4.945 | 4.937 | 4.942 | 4.931 | 2.5 | 0.8 |
| 1 | largest effective stress (kPa) | 5.038 | 4.953 | 5.024 | 4.943 | 4.898 | 4.893 | 4.906 | 4.9 | 2.9 | 1.2 |
| 1 | rim force N (N/m) | 1.297 | 1.302 | 1.297 | 1.302 | 1.33 | 1.318 | 1.326 | 1.314 | 2.5 | 1.3 |
| 10 | apex \|u\| (mm) | 0.187 | 0.1788 | 0.1843 | 0.1779 | 0.174 | 0.1738 | 0.1753 | 0.1749 | 7.5 | 2.9 |
| 10 | largest midsurface \|u\| (mm) | 0.1862 | 0.1779 | 0.1834 | 0.177 | 0.1732 | 0.173 | 0.1744 | 0.1741 | 7.5 | 2.9 |
| 10 | largest principal stress (kPa) | 48.05 | 47.42 | 47.85 | 47.36 | 47.11 | 47.1 | 47.16 | 47.16 | 2.0 | 0.7 |
| 10 | largest effective stress (kPa) | 48.64 | 48.07 | 48.49 | 48.02 | 47.77 | 47.77 | 47.82 | 47.82 | 1.8 | 0.6 |
| 10 | rim force N (N/m) | 12.11 | 12.09 | 12.1 | 12.09 | 12.29 | 12.17 | 12.28 | 12.15 | 1.6 | 0.7 |
| 30 | apex \|u\| (mm) | 0.4988 | 0.4892 | 0.4956 | 0.4883 | 0.4839 | 0.4837 | 0.4853 | 0.4848 | 3.1 | 1.2 |
| 30 | largest midsurface \|u\| (mm) | 0.4963 | 0.4868 | 0.4931 | 0.4858 | 0.4815 | 0.4812 | 0.4828 | 0.4824 | 3.1 | 1.2 |
| 30 | largest principal stress (kPa) | 135 | 134.4 | 134.8 | 134.4 | 134.2 | 134.2 | 134.1 | 134.2 | 0.6 | 0.2 |
| 30 | largest effective stress (kPa) | 136.8 | 136.4 | 136.8 | 136.4 | 136.1 | 136.2 | 136.1 | 136.2 | 0.5 | 0.2 |
| 30 | rim force N (N/m) | 32.56 | 32.35 | 32.53 | 32.33 | 32.87 | 32.48 | 32.84 | 32.44 | 1.0 | 0.5 |

**t = 1 mm, v = 0.3.**

| mmHg | quantity | tri3 1 | tri3 0.5 | quad4 1 | quad4 0.5 | EAS 1 | EAS 0.5 | ANS 1 | ANS 0.5 | spread, h 1 (%) | spread, h 0.5 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | apex \|u\| (mm) | 0.007019 | 0.006905 | 0.006982 | 0.006892 | 0.006721 | 0.00671 | 0.006861 | 0.006851 | 4.4 | 2.9 |
| 1 | largest midsurface \|u\| (mm) | 0.006919 | 0.006806 | 0.006883 | 0.006793 | 0.006622 | 0.006612 | 0.006762 | 0.006752 | 4.5 | 2.9 |
| 1 | largest principal stress (kPa) | 1.536 | 1.53 | 1.535 | 1.53 | 1.524 | 1.523 | 1.528 | 1.527 | 0.8 | 0.5 |
| 1 | largest effective stress (kPa) | 1.607 | 1.6 | 1.606 | 1.6 | 1.591 | 1.59 | 1.598 | 1.597 | 1.0 | 0.7 |
| 1 | rim force N (N/m) | 1.219 | 1.211 | 1.218 | 1.211 | 1.24 | 1.227 | 1.226 | 1.213 | 1.8 | 1.4 |
| 10 | apex \|u\| (mm) | 0.06784 | 0.06683 | 0.06752 | 0.06672 | 0.06524 | 0.06515 | 0.06644 | 0.06636 | 4.0 | 2.6 |
| 10 | largest midsurface \|u\| (mm) | 0.06686 | 0.06586 | 0.06654 | 0.06575 | 0.06427 | 0.06419 | 0.06547 | 0.06539 | 4.0 | 2.6 |
| 10 | largest principal stress (kPa) | 15.08 | 15.02 | 15.07 | 15.02 | 14.98 | 14.97 | 15 | 15 | 0.7 | 0.4 |
| 10 | largest effective stress (kPa) | 15.78 | 15.73 | 15.78 | 15.72 | 15.65 | 15.64 | 15.7 | 15.7 | 0.9 | 0.6 |
| 10 | rim force N (N/m) | 11.94 | 11.86 | 11.93 | 11.85 | 12.13 | 12.01 | 12 | 11.87 | 1.7 | 1.3 |
| 30 | apex \|u\| (mm) | 0.1905 | 0.1881 | 0.1897 | 0.1878 | 0.1845 | 0.1843 | 0.1872 | 0.187 | 3.3 | 2.1 |
| 30 | largest midsurface \|u\| (mm) | 0.1877 | 0.1853 | 0.1869 | 0.185 | 0.1817 | 0.1815 | 0.1843 | 0.1842 | 3.3 | 2.1 |
| 30 | largest principal stress (kPa) | 43.64 | 43.52 | 43.63 | 43.52 | 43.45 | 43.42 | 43.47 | 43.46 | 0.5 | 0.2 |
| 30 | largest effective stress (kPa) | 45.75 | 45.62 | 45.75 | 45.62 | 45.46 | 45.44 | 45.56 | 45.56 | 0.6 | 0.4 |
| 30 | rim force N (N/m) | 34.36 | 34.1 | 34.33 | 34.09 | 34.87 | 34.5 | 34.53 | 34.15 | 1.6 | 1.2 |

**Iterations and FEBio's time per run** (total equilibrium iterations over the 30 time steps; FEBio's elapsed time, with eight runs at a time on the 28-core workstation, so the times compare runs with each other, not with an idle machine). No run cut a step, so no case needed a finer step.

| case | t = 0.1, h 1 | t = 0.1, h 0.5 | t = 0.3, h 1 | t = 0.3, h 0.5 | t = 1, h 1 | t = 1, h 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| tri3, v = 0.3 | 98; 0.8 s | 99; 5.4 s | 90; 0.8 s | 90; 5.0 s | 90; 0.8 s | 90; 5.0 s |
| quad4, v = 0.3 | 98; 0.8 s | 99; 5.6 s | 90; 0.8 s | 90; 5.1 s | 90; 0.8 s | 90; 5.1 s |
| EAS, v = 0.3 | 101; 5.9 s | 101; 24.8 s | 93; 5.5 s | 92; 22.8 s | 90; 5.2 s | 90; 22.2 s |
| ANS, v = 0.3 | 104; 3.9 s | 101; 16.7 s | 90; 3.4 s | 90; 15.0 s | 90; 3.3 s | 90; 15.0 s |

| case | t = 0.1, h 1 | t = 0.1, h 0.5 | t = 0.3, h 1 | t = 0.3, h 0.5 | t = 1, h 1 | t = 1, h 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| tri3, v = 0.45 | 103; 0.9 s | 103; 5.8 s | 90; 0.8 s | 90; 5.1 s | 90; 0.8 s | 90; 5.1 s |
| quad4, v = 0.45 | 103; 0.9 s | 103; 5.8 s | 90; 0.8 s | 90; 5.1 s | 90; 0.8 s | 90; 5.0 s |
| EAS, v = 0.45 | 121; 7.0 s | 119; 29.1 s | 94; 5.5 s | 95; 23.4 s | 90; 5.3 s | 90; 22.2 s |
| ANS, v = 0.45 | 109; 4.1 s | 105; 17.6 s | 90; 3.4 s | 90; 15.0 s | 90; 3.4 s | 90; 14.9 s |

**Reading.**

- **At 10 and 30 mmHg and v = 0.3 the four formulations agree within X1's edge-condition spread (2 to 6 percent)** on the refined mesh at every thickness: within 2.9 percent for displacements and 1.3 percent for stresses and rim force at v = 0.3, and within 1.2 percent for everything at 30 mmHg for t = 0.1 and 0.3. The coarse mesh is within it too, except the displacement at t = 0.3 and 10 mmHg (7.5 percent). At v = 0.45 this does not hold everywhere: on the refined mesh the displacement spread is 7.4 percent at t = 0.3 and 10 mmHg, and at t = 1 about 5 percent in displacement (4.7 to 5.3) and about 7 percent in rim force (6.4 to 7.1), EAS being the odd one out (below).
- **At 1 mmHg they do not, for displacements at t = 0.1 and 0.3**: 7.7 and 7.0 percent on the refined mesh, 17 and 18 percent on the coarse one. Stresses and the rim force stay within 2.4 percent (refined) and 4.6 percent (coarse). At this pressure the cap is near its unloaded shape and bending carries a larger share, and `elastic-shell` (tri3 and quad4 alike) is mesh-sensitive where bending matters, the cause not established (it deflects more than EAS and ANS and comes down on refinement, where X1's bending locking gave too small a deflection): its displacements move by up to 10.7 percent (tri3) and 8.5 percent (quad4) from h 1 to h 0.5, where those of EAS and ANS move by less than 1 percent. At 30 mmHg the cap acts as a membrane and the mesh hardly matters for any of them.
- **t = 1 at v = 0.3 is not an exception**: 2.1 to 2.9 percent (refined) for displacements at every pressure, inside the edge-condition spread. The expected separation at t = 1 appears only at v = 0.45 (below).
- **tri3 against quad4 `elastic-shell`.** Within 1.2 percent of each other on the refined mesh in every quantity at v = 0.3, and within 3.3 percent on the coarse one (the apex at t = 0.3 and 1 mmHg). The triangle is not worse than the quad of the same domain here; both are farther from EAS and ANS than from each other.
- **v = 0.45.** The spreads grow: at t = 0.3 the displacement spread is 18 percent at 1 mmHg and 7.4 percent at 10 mmHg on the refined mesh. At t = 1 one formulation separates: EAS gives the smallest displacement (the others are 4.3 to 5.4 percent above it) and the largest rim force (the others are 6.3 to 7.3 percent below it), at every pressure and on both meshes, while tri3, quad4 and ANS agree within 1 percent. At v = 0.3 and t = 1 EAS is also the stiffest, by less (the others 1.5 to 4.5 percent above it in displacement, 1.0 to 1.8 percent below it in rim force). Why EAS is the stiffer one on this cap is not established here. On X1's plates the two-face factor (1 - 2v) / (1 - v)^2 made `elastic-shell` and ANS the stiffer ones in bending (ANS measured in pull request 144; `elements.md`, E8), so the difference on the cap is not that factor alone.
- **Cost.** On these small systems the element work dominates: EAS takes 6.7 to 8.1 times the time of quad4 `elastic-shell` on the coarse mesh and 4.3 to 5.0 times on the refined one, ANS 4.3 to 4.7 and 2.9 to 3.0 times. (On the whole cap, where the skyline solve dominated, the ratios were 2.2 to 2.6 and 1.3 to 1.4 for EAS.) Iterations are 90 (three per time step) at t = 0.3 and 1, and 98 to 121 at t = 0.1, the most for EAS at v = 0.45.

**For P2.** On this patch-like case and at the pressures a patch carries (10 to 30 mmHg) the choice of FEBio shell matters less than the rim condition did in X1: at v = 0.3, tri3 `elastic-shell`, option (a), is within 3 percent of EAS on the refined mesh. At v = 0.45 the refined spreads reach 7.4 percent (displacement, t = 0.3, 10 mmHg) and, at t = 1, about 5 percent in displacement and 7 percent in rim force. It differs where bending carries the load (low pressure, thin), where the coarse mesh gives up to 18 percent more displacement than refined EAS; on the 0.5 mm mesh, up to 7.7 percent. Whether 1 mmHg matters for the planner, and whether a nearly incompressible patch material (v near 0.5) is wanted, are the questions this leaves for P2. Not measured: a non-spherical surface, a rim that moves (the sewing route), materials other than `isotropic elastic`, and FEBio-Warp (which runs tri3 and quad4 `elastic-shell` and agrees with FEBio on them in X1, and builds neither EAS nor ANS). Tests: `tests/test_patch_shell_compare.py` (quick tier, area `elements`, no FEBio-Warp runs) recomputes every number of the table from the stored references and holds the readings above on it.

## 6. Steps

Each step is its own pull request with its tests, small cases only (seconds each), CPU and one GPU, no valve runs. Testing as `AGENTS.md` says for the areas a change reaches.

### X0. This note

The rechecks above; this note; its row in the index. Docs only, no test run. Stop and report before any push.

### X1. The shell as a building block (stop for P2)

Cases with closed-form answers, each a `.feb` in `references/small_problems` run once in FEBio and stored: uniform biaxial stretch, cantilever strip, plate under pressure with a clamped and with a simply supported edge (the simply supported edge written as the midsurface pin of section 4), Hencky's pressurised membrane. Grid: tri3 and quad4; thickness 0.1, 0.3, 1.0 mm; mesh edge 1.0 and 0.5 mm; `isotropic elastic`.

One table: FEBio-Warp against FEBio (to solver tolerance), and both against the closed form. That separates "the port differs" from "the element is stiff on triangles". If tri3 is far from the closed form in FEBio too, say so and stop for P2. Tests in the quick tier, area `elements`.

Gradient: nothing new. One adjoint check against central differences on the Hencky case (pressure and material) keeps the tri3 path covered at the thicknesses the patch uses.

### X2. Two patch cases on the offset (Handoff S, S3: merged; run December 4, 2026)

The offset itself is thread S's (decision P5), merged as pull request 136: the parent's own increment from the start of a time step goes to the first right-hand side, as FEBio does, and the table's spread takes the offsets as a lift. FEBio's reading is in [constraints.md](constraints.md), section 10. X2 did not build it again; it ran two patch cases on it, and they showed one small fix (the nodal reaction, below).

**The rule on parent faces.** On a shell, every `linear constraint` boundary condition is written with a front-face parent (`x`, `y`, `z`) and shell degrees of freedom only as children. FEBio 4.13.0 does not find a constraint whose parent is `sx`, `sy` or `sz` when it assembles an `elastic-shell` element ([constraints.md](constraints.md)); FEBio-Warp runs that form, but FEBio cannot be the reference for it. Seen here too: the dart tied on both faces by elimination, with the back-face tie written with parent `sx` on side A, stops in FEBio's first time step at the most reformations (25; the residual falls from 2.8e-5 to 4.6e-8, linearly), where FEBio-Warp takes 3 iterations per time step. With front-face parents only, the back faces of a seam cannot be tied by elimination: the two front faces of a pair are already parent and child, and no front-face degree of freedom is left to be the parent of a back-face tie. A seam on both faces is then the set form.

**Staged, simplest first** (MJ, December 4, 2026: the basics before the patch cases, and stop at the first stage that fails). All four stages agree with FEBio; none needed cutbacks or a change of solver settings.

**Stage 1, the offset with a shell degree of freedom as child, on two tri3 shells** (`sh_patch_offset_*`; the unit square, the edge x = 0 clamped on both faces, the midsurface of the two nodes of x = 1 raised by 0.05, half a thickness: parent `z`, child `sz`, value -1, offset 0.1; one static step of ten time steps, no load). `constant`: the offset constant, all of it from the first time step (its increment on the first right-hand side). `curve`: on a ramp. `set`: the cross-check in the Constraints section, 0.5 z + 0.5 sz = 0.05, augmented.

| Case | max \|u\| | Displacement | Stress | Iterations, FEBio | Iterations, FEBio-Warp | Midsurface off target |
| --- | --- | --- | --- | --- | --- | --- |
| `offset_constant` | 0.050 | 9.6e-13 | 4.8e-13 | 12 | 12 | 0 |
| `offset_curve` | 0.050 | 9.4e-13 | 4.8e-13 | 30 | 30 | 0 |
| `offset_set` | 0.050 | 8.6e-13 | 3.3e-13 | 13 | 13 | 4.2e-6 (augmentation tolerance) |

The three end at the same shells (the set to its augmentation tolerance); the raised edge turns by 3.2 and 4.9 degrees at its two nodes. FEBio takes 0.003 to 0.01 s, FEBio-Warp 0.03 to 0.05 s on CPU with its kernels loaded.

**Stage 2, an edge raised by one thickness, then a pressure** (`sh_two_step_patch_edge_*`; the unit square in 3 x 3 cells, 18 tri3, the edge x = 0 clamped, the edge x = 1 raised by 0.1 over step 1 and held, a follower pressure of 1e-3 in step 2). `pin`: per node and component parent `x` (`y`, `z`), child `sx` (`sy`, `sz`), offsets 0, 0, 0.2 on the ramp. `clamp`: both faces of the edge held, z and sz prescribed to 0.1.

| Case | max \|u\| | Displacement | Stress | Iterations, FEBio | Iterations, FEBio-Warp |
| --- | --- | --- | --- | --- | --- |
| `edge_pin` | 0.099 | 5.0e-13 | 6.9e-13 | 30, 27 | 30, 27 |
| `edge_clamp` | 0.100 | 5.0e-13 | 2.6e-12 | 30, 25 | 30, 25 |

The pinned midsurface is on target exactly at every state; the pinned edge turns by 7.5 to 8.8 degrees in step 1 and 9.6 to 11.2 under the pressure, the clamped one by 0; the two squares differ by 25 % and 32 % of the largest displacement after steps 1 and 2. FEBio takes 0.03 s, FEBio-Warp 0.1 s.

**Stages 3 and 4, the rim and the dart.** These were run before the staging was asked for, and are harder than it asks (the rim moves by up to 6.6 thicknesses with a 20 degree tilt, where stage 3 asks for a gentle lift of a few thicknesses; the dart opens by 2 thicknesses at its middle, where stage 4 asks for a narrow slit; it is closed without pressure in step 1 and pressed in step 2, as stage 4 asks). They converged in FEBio and FEBio-Warp alike in 1 to 10 iterations per time step, without cutbacks, so they were kept as they are rather than made gentler. Their set forms (`rim_set`, `dart_set`) were also run before the staging, which asks for the set only at stage 1 or 2. Cases (`references/small_problems/generate_patch_constraints.py`; tri3 `elastic-shell`, neo-Hookean E = 1, v = 0.3, thickness 0.1, static, two steps of ten time steps: step 1 sews, step 2 applies a follower pressure with the sewing held; FEBio 4.13.0 at `e4df3f8`, the pinned build, one run each, stored):

- **Rim**, a disk of 37 nodes and 54 elements, its 18 rim nodes drawn so that the midsurface goes to the rim enlarged by 5 %, tilted by 20 degrees and lifted by 0.3 (up to 6.6 thicknesses), pressure 0.01. `rim_pin`: per rim node and component, parent `x`, child `sx` with value -1, offset 2 m on a load curve (x = -sx + 2 m). `rim_clamp`: both faces moved by m (prescribed displacement and shell displacement from maps). `rim_set`: 0.5 x + 0.5 sx = m as a linear constraint set per node and component, augmented, `rhs` constant.
- **Dart**, a square of 52 nodes and 72 elements clamped at its outer edge, with a fisheye dart along its middle (three node pairs, 0.2 apart at the middle), pressure 0.005. `dart_tie`: per pair and component, x_A = x_B + g, parent on side A, offset g on a load curve that closes the gap over step 1; front faces only, so the seam is a hinge. `dart_set`: front and back faces tied as sets, augmented, `rhs` constant (a set per pair and face for y, whose gaps differ; the x and z ties, whose `rhs` is 0, as the twelve equations of one set).

FEBio-Warp against FEBio, CPU (`tests/test_patch_constraints.py`, all 21 states of each case; the difference is the largest over nodes, components and states, over the largest |u| of the run; iterations per step as step 1, step 2; times are the wall clock of the run alone with Warp's kernels loaded, FEBio's from its log, taken while other test runs shared the machine):

| Case | max \|u\| | Displacement | Stress | Iterations, FEBio | Iterations, FEBio-Warp | FEBio | FEBio-Warp, CPU | FEBio-Warp, GPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rim_pin` | 0.649 | 7.7e-13 | 3.6e-12 | 30, 40 | 30, 40 | 0.11 s | 0.25 s | 0.35 s |
| `rim_clamp` | 0.654 | 7.6e-13 | 3.9e-12 | 30, 30 | 30, 30 | 0.09 s | 0.19 s | 0.29 s |
| `rim_set` | 0.649 | 7.7e-13 | 4.1e-12 | 19, 66 | 19, 66 | 0.14 s | 0.63 s | 1.14 s |
| `dart_tie` | 0.160 | 2.3e-12 | 2.9e-12 | 30, 30 | 30, 30 | 0.10 s | 0.25 s | 0.34 s |
| `dart_set` | 0.120 | 3.7e-12 | 2.6e-12 | 16, 46 | 16, 46 | 0.12 s | 0.30 s | 0.40 s |

The iteration counts agree in every time step, augmentations included. On a Quadro RTX 8000 (`cuda:0`) the displacements and stresses agree with FEBio to the same digits (7.7e-13 to 3.7e-12) with the same counts. Patches this small are faster on CPU; the GPU column is a check, not a speed.

What each form holds (FEBio-Warp; agreeing with FEBio as above):

| Check | Result |
| --- | --- |
| Rim pin: the midsurface (u + w) / 2 on t m in step 1 and on m in step 2 | Within 1.7e-18 at every state (written, not solved for) |
| Rim pin: the edge turns | The director at the rim turns by 20.0 degrees in step 1 (the step is the tilt and a uniform stretch) and by 4 to 43 degrees under the pressure; with the clamp it stays at 0 |
| Pin against clamp | They differ by 6.8 % of the largest displacement after step 1 and 15 % after step 2 |
| Rim set against rim pin, t = 1 to 2 | 1.2e-5 to 4.6e-5 of the largest displacement; the midsurface within 3.0e-5 of its target (augmentation tolerance 1e-4) |
| Dart tie: the gap | (1 - t) of the opening over step 1, then 0, within 3e-17; the back faces, not tied, stay up to 0.09 apart |
| Dart tie: the seam carries force | The elements' force on side A is 5.4e-3 (in y, middle pair) at the end of step 1, carried to side B by the elimination |
| Dart set: the gap | Within 9.8e-6 on both faces from t = 1 |
| Dart on both faces by elimination (parent `sx`; FEBio-Warp only) against FEBio's `dart_set` | 4.2e-5 of the largest displacement from t = 1, the set's augmentation tolerance; built in the test from the stored `dart_tie` input, not stored, since FEBio does not run it |

**The set form.** The linear constraint set expresses both cases, with one difference: `rhs` is one constant, so the set asks for the target from the first time step where the offset ramps it (the states of step 1 differ by design; from t = 1 they agree with the elimination to the augmentation tolerance). FEBio and FEBio-Warp agree on the set form as on the elimination, to 4e-12 with the same augmentations. One thing to know when writing sets: a set whose multiplier is zero (here the z tie of the middle pair, zero by symmetry) has FEBio's test of an augmentation, |L1 - L0| / L1, as a ratio of round-off, and the count of augmentations is then decided by noise: with the dart's 18 one-equation sets FEBio took 41 and 95 iterations and FEBio-Warp 16 and 54, with the displacements still within 1.5e-9. Grouping the zero-`rhs` equations into one set removed it.

**The fix X2 showed: the nodal reaction at a linear constraint.** FEBio assembles element forces through `FEResidualVector::Assemble`, which hands what lands on a parent to `FELinearConstraintManager::AssembleResidual`, so the parent's share is added to its children and the parent, which has no equation, reports a reaction of zero (`FESolidSolver2::Residual`, `m_Fr`). FEBio-Warp's `collect` took the element forces before that carry: on `dart_tie` it differed from FEBio's log by up to 5.8e-3 (FEBio logs 0 at the parents, and 0 at the children in step 1), and on the suture ring (`sh_two_step_suture_ring_linear`, whose `Rx` FEBio-Warp had not been compared on) 24 times FEBio's largest value. `LinearConstraints.carry_reaction` now does the same carry and clears the parents' constrained components; both agree with FEBio to 5e-16 and 4e-11 (`DartTieTests.test_seam_reaction_is_febio_s`, `LinearConstraintTests.test_reaction_at_the_suture_is_febio_s`, each failing without it). The nodes of a rigid body, which share the table, are left as they were.

Not done here, seen in passing: on the suture ring's prescribed form, FEBio-Warp's reaction at the prescribed node leaves out the pressure (4.5 of 442 at the end of step 2, zero in step 1); FEBio's `FEResidualVector::Assemble` counts every assembled vector at a prescribed degree of freedom. `collect` notes that surface loads there were not yet checked against FEBio.

Neither case needed a parent that another condition prescribes, or a constraint declared in a step.

**Gradient.** The elimination has no adjoint: `adjoint_ready = False`, and `parameter_gradient` refuses with "the adjoint solution is not spread to the dependent entries", leaving no gradient written (`RimPinTests.test_adjoint_refuses_the_elimination`); the augmented set is refused by name ("its history is not kept per state"). What the adjoint would need, for a table T that is constant in u (and an offset that is prescribed data): the forward Newton solves the reduced system T^T K T du_m = T^T R for the unknowns (the master entries and the components the dependent entries keep) and spreads du = T du_m + lift. The adjoint is the transpose of that map. Solve (T^T K T)^T lambda_m = T^T dJ/du, with dJ/du first carried from the dependent entries to their masters (the same `carry_residual` as the residual); then spread lambda to the dependent entries, lambda = T lambda_m, without the lift (an offset is data, not a parameter); then lambda . dR/dp as now, with dR/dp taken at every entry, dependent entries included, before the carry. Two parts are new: the carry of dJ/du (a parent's displacement read by J is a child's by the chain rule) and the spread of lambda (the dependent rows are masked today, so their part of dR/dp would be lost). The reduced matrix A K T (A = T^T for a constant table) is already assembled for the forward solve (`Reduction.carry_blocks`, `transform`), and the adjoint takes its transpose as now. A coefficient on a load curve changes T between time steps but not within one, so a static state needs nothing more; the sweep over steps (`over_steps`) would take T per state. The rigid body with unknowns uses the same table and would get the same two parts. For the planner, the offset (the suture line) is data, so no gradient with respect to it is wanted; what is wanted is that the constraint lets the adjoint through. X3's prestrain route needs none of X2.

### X3. The template as the reference (stop for P1)

Geometries: a developable strip on a cylinder (membrane strain zero expected) and the sphere cap of the planner's tests. The `cap` fixture's normals point against the dome (Handoff R, item 5): fix the sign in the case, not in the planner.

- **Prestrain route.** A helper that takes the 3D mesh and the template coordinates and returns F0 per element (in-plane gradient, unit stretch along the normal). Written as a Warp kernel in double precision from the start, so X5 can put it on the tape unchanged; a NumPy copy for the test. Solve with the rim pinned on the midsurface (section 4), at 0 and at 30 mmHg. Run the same input in FEBio first, to learn whether FEBio runs `prestrain elastic` on `elastic-shell`; read what `ramp` does to the first iterations. FEBio's prestrain constraint is not needed and is refused on shells here.
- **Prestrain route, stages 1 and 2 (run December 4, 2026).** Stage 1, the helper: `materials/template_prestrain.py` gives F0 = [s1 s2 n] [t1 t2 e3]^-1 per tri3, the template laid in the x-y plane of the stress-free state, so F0 is the deformation gradient from the template to the surface, a rotation where the surface's triangle is the template's moved rigidly; its rotation part matters only to a child with material axes, which then take them in the template's frame. It refuses a degenerate triangle or a template turned the other way (det F0 < 0). A float64 Warp kernel with the points as inputs and F0 as the output of `wp.launch`, a NumPy copy, and `element_data_xml` to write F0 as FEBio's "mat3" map. Its gradient: a closed form in t and x, dF0 = -F0 dT T^-1 in the template, held against central differences to 1e-7 relative on two elements; smooth while neither triangle degenerates, and large as the template's triangle gets small. The normal column is the facet normal, which differs from a shell's nodal directors on a curved mesh. **Use it with `ramp` constant at 1:** FEBio's Fp = (1 - ramp) I + ramp F0 mixes I with the rotation in F0 = R U, so mid-ramp Fp carries a stretch of its own (cos(theta / 2) at ramp = 1/2 for a pure rotation by theta, singular at 180 degrees). If a ramped path is wanted, the alternative is the rotation-free V = F0 R^T (the same F0 F0^T, a closed-form, differentiable 2 x 2 square root, fibers then in the surface's frame); not built. `check_triangles` runs for NumPy inputs only, not on the Warp-array path a gradient takes; that a fibered child takes its axes in the template's frame is read from FEBio's formula and not yet tested. Tests (`tests/test_template_prestrain.py`, area `materials`): the identity, a uniform stretch, a rigid rotation (F0 = R U), a shear, a template moved in its plane on a bent pair, the refusals, the gradient.

  Stage 2, one tri3 `elastic-shell` element in FEBio 4.13.0 (the pinned build): **FEBio runs `prestrain elastic` on `elastic-shell`**, with F0 as a map over a shell part (`<F0 type="map">`, a "mat3" `<ElementData elem_set>`), and nothing in `FEElasticShellDomain` treats it apart: the shell's F at each point is multiplied by Fp in the global frame as on a solid. Two inputs (`generate_template_prestrain.py`): `tp_tri3_held`, the element tipped out of the x-y plane and held on both faces with `ramp` 0 to 1, gives neo-Hookean's stress at Fp = (1 - ramp) I + ramp F0 to FEBio's twelve logged digits (FEBio runs it with no equations, one iteration per time step); `tp_tri3_relax`, the element free in its plane, takes its template's shape at ramp = 1, front and back faces alike, with no stress at any state (3 iterations per time step; FEBio warns "No force acting on the system", which is expected here). `tp_tri3_held` ramps F0, so it checks FEBio's formula, not a physical loading path. FEBio-Warp against FEBio: 4.5e-13 of the displacement (0.15), 4.7e-14 of the stress (0.094), the same iterations in every time step, on CPU and on `cuda:1`.

- **Parked (MJ, December 4, 2026); restarted December 15 with 3a to 3c (below).** X3 stops after stages 1 and 2 of the prestrain route, which land as their own pull request; no stage 3 now. The restart plan, stopping at the first disagreement:
  - **Decide first: which surface F0 measures.** The mesh nodes are the shell's front face, so F0 takes the front face's metric, and a pin on the midsurface (section 4) holds the rim h/2 inside the planned surface: a template error of about h / 2R (1.5 percent at h = 0.3 mm, R = 10 mm). Either shift the meshed surface out by h/2 along the directors, or accept it and record it.
  - **3a, a fold.** Two tri3 folded by 20 degrees on their shared edge, the template their exact unfolding, `ramp` 1, only rigid motions held: u = 0 and no stress (the first case where nodal directors differ from facet normals). The same fold with the template scaled by 0.95, both faces held: neo-Hookean at each element's F0. The same fold with `ramp` on a curve: record the mid-ramp stress (the trap above). A gradient check with respect to the template's nodes.
  - **3b, a cylindrical strip.** R = 10 mm, a 90 degree arc, 2 mm wide, mesh edge 0.5 mm (about 250 tri3), structured, nodes on the cylinder, the template the chord-length unfolding, free: zero displacement and stress.
  - **3c, the strip under pressure.** The same strip at 30 mmHg, symmetry at the ends of the arc, held axially: hoop stress about pR/h, FEBio against FEBio-Warp.
  - **Then the cap** at 0 and 30 mmHg with a template that has excess material; the rim held in both the elimination form and the penalty form (X5 needs the penalty, since the elimination has no adjoint, section 6, X2); and dJ/dT by central differences.
  - **The bending left out** by an F0 constant through the thickness (section 5, P1): estimated well under 1 percent on the shape with a pinned rim; to be measured against the sewing route, and stresses at the surfaces near the rim to be qualified.
  - **The other steps meanwhile.** X5 is parked until X3 reaches the cap. Of X4, what remains (tri3 on `three-field-shell` against FEBio) is wanted only if a nearly incompressible patch material is. E8 (the EAS and ANS shell build, in the shell thread) is not needed, since P2 chose tri3.
- **Prestrain route, stage 3 (run December 15, 2026): 3a to 3c agree.** The restart plan's first three cases, with FEBio 4.13.0 (`e4df3f8`, MKL Pardiso, one thread) and FEBio-Warp on CPU and on one Quadro RTX 8000; five inputs of `generate_template_prestrain.py`, tested in `tests/test_template_prestrain_shapes.py` (areas `materials` and `elements`, quick tier). Which surface F0 measures was not decided; what the cases say about it is below. `ramp` is 1 everywhere but in the one case that records the trap.

  | Case | Expected | FEBio | FEBio-Warp (CPU; GPU) | Difference | Iterations (FEBio, here) |
  | --- | --- | --- | --- | --- | --- |
  | 3a `tp_fold_free`: two tri3 folded by 20 degrees on their exact unfolding, rigid motions held | u = 0, no stress | u 1.3e-16, stress 2.8e-16 | u 1.0e-16, stress 9.6e-17; 6.0e-17, 1.4e-16 | 3.1e-16 at most | 1, 1 |
  | 3a `tp_fold_scaled`: the unfolding scaled by 0.95, both faces held | neo-Hookean at each F0, largest 0.0909 | to 3.8e-14 of it | to 1e-14 of it | 3.8e-14 | 1, 1 |
  | 3a `tp_fold_scaled_ramp`: the same, `ramp` 0 to 1 in ten steps | neo-Hookean at (1 - ramp) I + ramp F0 | to 4.8e-14 | to 3e-16 | 4.8e-14 | 10, 10 |
  | 3b `tp_cyl_strip_free`: R = 10 mm, 90 degrees, 2 mm wide, 256 tri3, chord-length unfolding, free | u = 0, no stress | u 3.0e-15 mm, stress 2.5e-14 MPa | u 3.7e-15, stress 1.0e-13; 2.5e-15, 5.6e-14 | 1.2e-13 | 1, 1 |
  | 3c `tp_cyl_strip_30mmHg`: the strip at 30 mmHg on its inner face, symmetry at the arc's ends, held axially, h = 0.3 mm, E = 10 MPa | mean hoop stress p r / h | 0.135789 MPa | 0.135789 MPa, both devices | 4.8e-13 (u, of 0.127 mm), 5.4e-13 (stress) | 21, 21 |

  Readings.
  - **3a.** In `tp_fold_free` the nodal directors on the shared edge are 10 degrees from each facet normal in F0's third column, and nothing moves: at u = 0 a shell's F is I through the thickness, and F0 is a rotation, so the stress-free state does not see the directors. The case does not hold F0 apart from I (F0 = I gives the same), which is what the scaled fold and the central differences do. **Mid-ramp stress** (`tp_fold_scaled_ramp`, ramp = 1/2, element 1, global frame): sx 0.0408422, sy 0.0440839, sz 0.0219686, sxz -0.00254008, in FEBio and here alike. The rotation-free path I + (V - I) / 2 with V = F0 R^T would give sx 0.0473383, sy 0.0479254, sz 0.0290415, sxz -0.00332974: 16 percent more across the fold and 9 percent more along it, from a 10 degree rotation. The smallest singular value of Fp at ramp = 1/2 is 0.99615. Recorded, not fixed.
  - **Central differences, 3a.** du/dT of `tp_fold_free` (both faces of the four nodes against the template's eight coordinates, two solves per direction, h = 1e-5) is stored in `tests/data/tp_fold_free_template_cd.json`, the target for an adjoint (X5); no adjoint is built. It is the same with h = 1e-4 and 1e-6 within 1.1e-8 (largest entry 1.02); the template's translations and in-plane rotation give zero within 1.5e-8; FEBio's central differences of the front face, 16 runs of the same inputs, agree within 3.1e-12; GPU and CPU within 2.5e-12. Every perturbed solve took one Newton iteration in both codes. The test recomputes two directions.
  - **3c against p r / h.** The front face (the mesh's nodes) is the inner one, the directors pointing to the axis, so the back face lies at R + h. At 30 mmHg the front face's radius goes from 10 to 10.1276 mm and the thickness from 0.3 to 0.29827 mm. The mean hoop stress is p r / h with these deformed values within 0.013 percent, and 1.85 percent above p R / h with the reference ones. With the midsurface's deformed radius it would be 1.5 percent more than it is. Along the arc it varies by 0.1 percent, in FEBio and here alike; the cause was not traced. One candidate, not tested: the directors at the arc's ends lean out of the planes of symmetry by half an element's angle (1.4 degrees), since each end node has elements on one side only. The mean radial stress is -0.0019 MPa (about -p / 2), and the axial 0.0397 MPa.
  - **What exercises F0.** 3b and 3c do not. On an isometric unfolding F0 is a rotation, and for an isotropic material (neo-Hookean here) only F0 F0^T = I matters, so F0 = I gives the same answer in both, and in `tp_fold_free`. 3c checks the shell under pressure on a curved mesh carrying a prestrain, not the prestrain itself. Only the scaled fold (with its ramped variant) and the central differences test an F0 that is not a rotation, and the break checks (Fp = I, and F0 transposed) fail those tests only.
  - **Front face or midsurface.** 3a and 3b do not depend on the choice: with F0 a rotation, the curved shell is stress-free at u = 0 through its whole thickness, whichever surface F0 is measured on. In 3c the hoop stress follows the radius of the face the pressure acts on, which here is the front face, the mesh, as equilibrium says. If the meshed surface is moved out by h / 2 so that the midsurface is the planned one, the loaded face moves with it. None of the three pins a rim, so none measures the h / 2R template error; that is for the cap.
  - **Time zero.** Where `ramp` is 1 from the start (`tp_fold_scaled`), FEBio logs zero stress at time 0, since its material points have not been evaluated, while this code logs the prestrain's stress at the initial state (0.0909). Every solved state agrees. This is a difference in the output at time 0 only, recorded in [deviations.md](deviations.md), row 8p, and left as it is; the tests compare stress from the first time step in that case.
  - FEBio warns "No force acting on the system" in the free cases, and in every step of 3c, as it does in every step of `sh_tri3_pressure` but one; the solutions converge.
  - Not started then: the cap (case 1 below), the sewing route, X5.
- **Prestrain route, the cap, case 1 (run December 15, 2026): FEBio and FEBio-Warp agree; the front face or the midsurface matters far more than 1 percent, so the cap stops here for MJ.** The first forward case of the line after 3a to 3c. The quarter cap of `generate_patch_shell_compare.py` (base radius 10 mm, rise 2.5 mm, R = 21.25 mm, mesh edge about 1 mm, 183 nodes, 320 tri3 `elastic-shell` with their normals into the cap), h = 0.3 mm, neo-Hookean (E = 5 MPa, v = 0.3) in `prestrain elastic`, `ramp` 1, symmetry on x = 0 and y = 0 on both faces, the rim pinned on the midsurface by elimination (x = -sx, section 4). One step: time 0 to 1 the prestrain alone at 0 mmHg, then a follower pressure on the front face (the inside of the dome) to 30 mmHg in steps of 1 mmHg, logged at 0, 10 and 30 mmHg. Two inputs of `generate_template_prestrain.py`, tested in `tests/test_template_prestrain_shapes.py` (`CapCaseOneTests`, areas `materials` and `elements`, quick tier). FEBio 4.13.0 (`e4df3f8`, MKL Pardiso, one thread); FEBio-Warp on CPU and on one Quadro RTX 8000.
  - **The template.** A sphere has no isometric unfolding. The template is the geodesic polar map (azimuthal equidistant) scaled by k = 0.99006, the value that makes the area mean of the meridional and hoop log stretches zero (`cap_template`): F0 stretches the meridians by 1 / k = 1.0100 and the circles of latitude by sin(phi) / (phi k), from 1.0100 at the apex to 0.9701 at the rim; det F0 from 0.980 to 1.020 over the elements. A least-squares flattening of the mesh would be a little closer to isometric; the radial map was chosen because it is closed-form and reproduces to the digit. x and y are swapped in the template so that det F0 > 0 with the cap's winding.

  | Case | Expected | FEBio | FEBio-Warp (CPU; GPU) | Difference | Iterations (FEBio, here) |
  | --- | --- | --- | --- | --- | --- |
  | `tp_cap_iso`, F0 on the front face (the mesh), 0 mmHg | not stress-free; agree with FEBio | apex sinks 0.465 mm; largest \|u\| 0.466 mm; stress to 0.158 MPa | the same | 5.0e-13 mm (u), 4.7e-13 MPa (stress), both devices | 97, 97 (all 31 steps) |
  | the same, 10 and 30 mmHg | agree with FEBio | largest \|u\| 0.129 and 0.329 mm | the same | 5.0e-13 (u), 5.2e-13 (stress) at most | (above) |
  | `tp_cap_iso_mid`, F0 on the midsurface, 0, 10, 30 mmHg | agree with FEBio | largest \|u\| 0.682, 0.311, 0.206 mm | the same | 5.0e-13 (u), 5.2e-13 (stress) at most | 97, 97 |

  The differences are at the twelfth digit of FEBio's log (about 3e-12 of the largest stress); the rim's midsurface stays at zero displacement in both codes. FEBio warns "No force acting on the system" in 29 of the 31 steps, as in 3c, and that dtmax is ignored with must points. FEBio took 6 iterations in the first step (the prestrain alone), 4 in one other and 3 in each of the rest. A break check (F0 transposed in `materials/prestrain.py`) fails both tests.
  - **Front face or midsurface (the review's question of which surface F0 measures), measured.** The midsurface case takes F0 from the nodes moved by half of FEBio's nodal director (outward, h / 2 = 0.15 mm); its F0 is longer than the front face's by 0.66 percent on average (the square root of the ratio of det F0), about h / 2R (0.71 percent).

    | At 0 mmHg | F0 on the front face | F0 on the midsurface | Difference |
    | --- | --- | --- | --- |
    | Rim meridional force N = h sigma_mm, mean over the 32 rim elements (N/mm) | -0.00341820 | -0.00252247 | 26 percent |
    | Largest midsurface \|u\| (mm, at the apex, downward) | 0.465342 | 0.681239 | 46 percent |
    | Mean stress, area mean of trace(sigma) / 3 (MPa) | -0.0123286 | -0.00953176 | 23 percent |

    At 30 mmHg the same three differ by 11, 37 and 12 percent (N 0.0291 against 0.0322 N/mm; largest \|u\| 0.337 against 0.213 mm; mean stress 0.0591 against 0.0660 MPa). Both codes give these numbers alike. **The choice is not a 1 percent matter on this cap.** The h / 2R estimate is right for F0 itself, but the cap's response at 0 mmHg is driven by strains of the same order (the template's own mismatch is -3 to +1 percent), and the shallow pinned dome turns a change in its in-plane length into a change of rise: 0.66 percent more stretch in F0 sinks the apex by 0.22 mm more. Recorded, and **stopped for MJ**: cases 2 to 4 (an excess template, the penalty rim, the 0.5 mm mesh) were not started. What would settle it is which surface the planner's 3D suture line and target shape describe: if they describe the midsurface, F0 on the midsurface and the mesh moved out by h / 2 (or the template measured there); if the mesh is the tissue-facing face, the front face as built.
  - **Compression.** At 0 mmHg the circles of latitude near the rim are in compression, the hoop stress down to -0.158 MPa (front face) and -0.142 MPa (midsurface), and it stays at 30 mmHg (-0.126 and -0.107 MPa): the template's hoop shortening of up to 3 percent at the rim is more than the pressure takes up. No wrinkling showed: the largest displacement is at the apex up to 10 mmHg, and Newton converged in 3 or 4 iterations per pressure step. But the quarter with symmetry planes and a 1 mm mesh cannot show a wrinkle shorter than the mesh or one that breaks the symmetry, so this is not evidence against wrinkling; it is the condition under which section 5 reopens P2 (tri3 at 0.5 mm), to be weighed with case 2.
  - Time per case: FEBio about 1.1 s each; FEBio-Warp about 2 s on CPU and 0.6 s on the GPU (after the kernels are compiled).
- **Sewing route.** The same cases from the flat mesh, by a damped dynamic step as the lab's valve inputs do, and by pressure first then sewing. Needs X2, or the augmented set with `rhs`. If a start from a given shape is needed, propose it as a supported feature (it is not FEBio's); do not lean on `equilibrate` outside its docstring.
- Compare the two routes with each other, with FEBio on the same inputs, and with the planner's `inflate`, in mm rms. Report iterations and time against the planner's L-BFGS.

Gradient: on the prestrain route, one adjoint check with respect to material parameters and pressure at the converged state, which the code already supports, and a central-difference check of dJ/dT through F0 written into the input (two solves per direction), as the target for X5.

### X4. Materials on shells

What remains (tri3 on `three-field-shell` against FEBio) is wanted only if a nearly incompressible patch material is (MJ, December 4, 2026; section 6, X3).

1. Read what FEBio's `elastic-shell` does with an uncoupled material (the guess is that it evaluates the full stress, deviatoric plus pressure, without the three-field average; to confirm in `FEElasticShellDomain`). If FEBio runs them, build the same and remove the refusal; if not, leave it.
2. A single tri3 element and a small patch against FEBio for the materials a patch would use: `isotropic Lee-Sacks`, `HGO unconstrained` with per-element axes, `Fung-ortho-compressible`, `Ogden unconstrained`.

Gradient: material parameters through the existing adjoint; one check against central differences per material on the single element.

**Item 2 done** (pull request 141, December 4, 2026; gradients completed December 15, 2026). The cases are `sm_tri3_<material>` and `sm_patch_<material>` of `generate_shell_materials.py`. All eight agree with FEBio 4.13.0 (`e4df3f8`) on the displacement of every node and the stress of every element at every state, to 4e-11 of the largest value or less, on CPU and on a GPU (`tests/test_shell_materials.py`, `CoupledOnTri3Tests`). The stored references come from the skyline build. A rerun with the MKL Pardiso build of the same commit agrees with them to 1.4e-12, with the same iteration counts as FEBio-Warp except HGO. On HGO, FEBio-Warp takes one iteration fewer in the first step on CPU on both cases, and the same count as FEBio on a GPU on the single element. Parameter gradients through one tri3 agree with central differences: Lee-Sacks to 1.6e-9, HGO to 5e-8, Fung-ortho-compressible to 1.3e-7, and Ogden to 1.1e-8 in the parameters the input sets (`GradientTests`). The three Ogden terms the input leaves at FEBio's c = 0 are checked to 1e-4 (3.6e-7 on CPU, 8.7e-6 on a GPU, with the same adjoint on both): a difference about a value of zero steps by 1e-8 only.

### X5. Gradients with respect to the template (design only; Fable)

Parked until X3 reaches the cap (MJ, December 4, 2026). Depends on P1. Write the design as an addition to [sensitivity.md](sensitivity.md) and stop for MJ before building.

- Prestrain route: F0 from geometry to a parameter array; the kernel from T to F0 on the tape; the axes of a fiber material carried with it.
- Sewing route: the reserved shape gradient, and the adjoint of the constraint used.
- Shell thickness as a parameter: it sets the directors and so the back face, which is geometry today.
- A membrane strain energy measure for the planner's criterion: FEBio's plot variable `element strain energy` (the integral of the strain energy density over the reference volume of each element), with the log's `sed` (its mean over the integration points) as the check. FEBio's `strain energy density` plot variable is written for solid domains only, not for shells (docs/design/output.md, section 3.6). Both are built and compared with FEBio on one element and on the sheet (December 4, 2026); for `prestrain elastic` FEBio reports zero, which is what is written under its names, so a nonzero prestrain energy is past FEBio and needs its own name and a row in beyond_febio.md. The planner's membrane energy and FEBio's shell energy, which includes bending, agree only where bending is negligible.
- Hessian-vector products: the planner uses finite differences; forward over adjoint is not built here.
- Check against central differences and against the planner's `check_gradient` (0.5 percent there).

## 7. Not in scope

The planner's own changes (its solve function on FEBio-Warp, the dependency, retiring `warp_membrane.py`); batched solves for the dataset; suture uptake and discrete sutures; contact of the patch with anatomy; wrinkling materials; the neural surrogate; the level 1 flatten (P3).

## 8. Depends on

[elements.md](elements.md) (the tri3 and quad4 shell, decision E1), [materials.md](materials.md) and [prestrain_constraints.md](prestrain_constraints.md) (prestrain, the uncoupled refusal), [constraints.md](constraints.md) (the two linear constraints), [restart.md](restart.md) (`equilibrate`), [sensitivity.md](sensitivity.md) (sections 9 and 11).
