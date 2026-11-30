# Constraints: normal displacement, and what masking reserves

First template for discussion, November 26, 2026 (v0.2). Design only: there is no code for this note. Nothing here is settled. Part of the set introduced in [remaining_areas.md](remaining_areas.md).

**Status, November 28, 2026.** Still design only for constraints. On the loads side, `nodal_load`, `nodal_force` and `mass damping` now exist as templates ([trusses_and_springs.md](trusses_and_springs.md), [dynamics.md](dynamics.md)), and a load written inside the single step of a model is built as a load of the model. The constant body force (`const`, `body force`) exists too ([dynamics.md](dynamics.md)); suite problems `dy01`, `dy02`, `dy17`, `sh10`, `sh32` and `sh34` run with it.

**Status, November 29, 2026.** `normal displacement`, linear constraints and rigid bodies that respond to load are still design only, and the coverage report refuses them. A rigid body whose six components the input fixes or prescribes in every step is moved as geometry since November 29 (`constraints/rigid_parts.py`; [valve_workflow.md](valve_workflow.md), decision W1 (a)): `rigid_displacement`, `rigid_rotation`, and a `rigid revolute joint` with a prescribed rotation where it leaves no other freedom, against FEBio on two small cases (`tests/test_rigid_moved.py`). FEBio's rules for the rotation of such a body across steps are followed, and the coverage report says where they move a body (a rotation fixed in a step that prescribes another returns to zero; to keep it, all three components are prescribed with `relative`). Three other things of this area were built since the first draft, with shape enforcement and with the analysis steps, and the `constraints/` package now holds them. A prescribed displacement can take one value per node from a scalar `NodeData` map (`constraints/prescribed.py`). FEBio's `slide-line` constraint is a term of a run (`constraints/slide_line.py`; [shape_enforcement.md](shape_enforcement.md)). A rigid body that is fixed in all six components is read as geometry, with its nodes fixed in the field table (`constraints/rigid_parts.py`, `constraints/rigid.py`). With several analysis steps, the conditions of a step act while it runs, and the field table holds one mask per step with the matrix pattern unchanged ([steps.md](steps.md)), which is option (a) of decision B3.

**Scope.** The one boundary condition the open TPVR input needs that the run path does not have, `normal displacement`, and a statement of how the masking approach would extend to the constraint types that are reserved.

## 1. Summary

- **`normal displacement` is a prescribed displacement with a direction per node.** It fits the existing mask with no change to the matrix or the solver.
- **The directions are fixed when the condition is activated**, from the reference geometry, as FEBio does.
- **Linear constraints and rigid bodies do not fit masking as it is.** Two routes are outlined for later. Which one is a question already put to Steve in the run path note (point 1), and is not repeated.

## 2. How a constrained component is handled

```mermaid
flowchart LR
    rec["Boundary records<br/>zero displacement<br/>zero shell displacement<br/>prescribed displacement<br/>normal displacement"] --> table["Field table<br/>state per component:<br/>free, fixed, prescribed"]
    rec --> target["Target values per step time<br/>from load curves"]
    table --> mask["Mask<br/>rows and columns zeroed,<br/>unit diagonal"]
    target --> rhs["Right-hand side<br/>first iteration carries the<br/>prescribed increment"]
    mask --> solve["Linear solve<br/>pattern unchanged"]
    rhs --> solve
```

The first three record types exist in the run path. This note adds the fourth, which is not built.

## 3. What FEBio does

From `FEBioMech/FEPrescribedNormalDisplacement.cpp` and `FECore/FEPrescribedBC.cpp` at `e4df3f8`.

| Item | FEBio |
| --- | --- |
| Class | `FEPrescribedNormalDisplacement`, a prescribed surface condition on the `displacement` variable |
| Parameters | `scale` (may follow a load curve), `surface_hint`, `relative` |
| Normals | With `surface_hint` 0: at activation, for each facet and each of its corners, the cross product of the two edges at that corner in the reference configuration is added to the node. The sums are normalized |
| Value | The node's normal times `scale`, for all three components |
| `relative` | The displacement the node had at activation is added to the value |
| State | All three displacement components of every surface node become prescribed |

In TPVR file 3599 there are two, one on each crimping tube, each with `scale` 22 on its own load curve, `surface_hint` 0 and `relative` 1. The tubes are tri3 shells. The condition names the `displacement` variable only, so the tubes' `shell displacement` components are not prescribed by it.

## 4. Proposed

| Topic | Proposal | Why |
| --- | --- | --- |
| Normals | Computed once on the host when the condition is activated, by FEBio's rule, and stored per node | They do not change during the run. The computation is a short loop over facets |
| Values | The target of a node is its stored normal times the current `scale`, plus the displacement at activation when `relative` is set | The field table already produces target values per step time for prescribed components |
| Mask | The three components are marked prescribed | Nothing else changes: same matrix pattern, same solve |
| `scale` as a parameter | Held in a device array so the target can be differentiated with respect to it | The crimp depth is then available as a design variable. The adjoint already gives the sensitivity to a prescribed displacement |
| `surface_hint` other than 0 | Refused by the coverage report | The open inputs use 0 |

**Alternative considered.** Constrain only the normal component and leave the tangential components free. That is a different condition from FEBio's, which prescribes all three components along a fixed direction.

## 5. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| B1 | Linear constraints and rigid bodies with masking | Routes A and B of section 7 | None yet. Point 1 of the run path note asks Steve whether numbering by (node, variable) loses anything these need | Steve |
| B2 | Prescribed values as parameters | (a) Constants from load curves. (b) Device arrays that carry gradients | (b). The adjoint solution already gives the sensitivity to a prescribed displacement, so the crimp depth and similar values become design variables at no extra solve | Warp team |
| B3 | When boundary conditions change between steps | (a) Rebuild the masks, keep the matrix pattern. (b) Renumber | (a), which is why masking was chosen. Built as (a) ([steps.md](steps.md)); still open | Steve |
| B4 | The rotation of a rigid body across steps | FEBio's rules as they are (a fixed rotation is zero in a step that prescribes another; `relative` on all three keeps the vector and adds to it). Or, in addition, an argument of a run that composes a step's prescribed rotation with the body's orientation when the step starts, which FEBio's prescribed rotations cannot express | FEBio's rules, built. No addition for now: the published clip turns its arms by joints, whose rotation FEBio composes already, so nothing in hand needs it. Question 14 of [open_questions.md](open_questions.md) asks whether the return to zero is intended | Steve, MJ |

## 6. Verification

FEBio test suite first (commit `986005f`).

| Input | Source | What it exercises |
| --- | --- | --- |
| Fixed and prescribed displacements | Suite, throughout | Already exercised by the run path cases |
| `ma49` | Suite | The only suite problem with `normal displacement`. It uses the `Shenoy` material, which is not planned, so it cannot be run as is |
| A small tube of quad4 or tri3 shells with `normal displacement` on a load curve and `relative` 1 | To add | The normals, the values and `relative` |

## 7. What masking reserves

Masking keeps every unknown in the system and fixes the matrix pattern. Two constraint types need more than a mask.

| Type | FEBio | Needed by | Route A | Route B |
| --- | --- | --- | --- | --- |
| Linear constraints | `FELinearConstraintManager`, which the solver consults when it numbers equations and prepares a step | No open input checked. The published suture annuloplasty may: its paper names "a linear constraint boundary condition", and FEBio has three features that could be meant, two of them terms and one not linear ([valve_workflow.md](valve_workflow.md), section 4.2) | Eliminate through a sparse transformation u = T q applied to the matrix and residual (`bsr_mm`) | Enforce by penalty or multipliers as a term |
| Rigid bodies and joints | `FERigidSolver`: rigid body unknowns replace the nodes' own | A body that responds to load: the last step of the published clip procedure. The published step of the mitral dilation model does not need them: its bodies are moved by the input, and that is built without unknowns | The same transformation, with rigid body unknowns as extra entries of the field table and their own update rule | Stiff penalty ties, which is not what FEBio does |

Route A keeps FEBio's formulation and costs a matrix product per iteration with a pattern that is fixed once the constraints are known. No choice is proposed here.

## 8. Depends on

Masking of constrained components (run path, section 4). Step activation is in [steps.md](steps.md).
