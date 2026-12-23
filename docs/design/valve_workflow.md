# The open valve inputs: what runs, and what a repair still needs

How a valve model runs end to end on this code: the open inputs, what each asks for, and what a
repair (a clip, an annuloplasty, a changed chord) has and lacks. Formulations are in the notes of
each area: [model.md](model.md) (reading, the coverage report, the plot file, 3D Slicer),
[materials.md](materials.md), [elements.md](elements.md) (the valve shell, section 4),
[trusses_and_springs.md](trusses_and_springs.md), [contact.md](contact.md),
[contact_in_run.md](contact_in_run.md), [rigid_bodies.md](rigid_bodies.md), [steps.md](steps.md)
and [output.md](output.md). The form and its rules are in [README.md](README.md#the-form-of-a-note).

**Summary.**

- A valve input is a `.feb` file, from the FEBio model repository (projects 134, 137, 153) or
  built in FEBio Studio, for instance from the meshes SlicerHeart's Valve FEM Export writes. `python -m febio_warp inspect` gives the coverage report;
  `python -m febio_warp run` runs it with FEBio's value in every area, and `--preset febio_warp`
  with the settings that suit this code (`analysis/choices.py`).
- The coverage report refuses nothing in the open forward valve inputs. `Parametric_Mitral.feb`
  and `Dilation_Mitral.feb` are held against FEBio by tests; the closure of `P2Prolapse_Mitral.feb`
  is held against this code's stored run, and compared with FEBio by an example.
- The four steps of the published clip procedure run on a small clip, with FEBio's iterations in
  every time step. The authors' later steps and annuloplasty inputs are not public (W2).
- Refused: a revolute joint with a prescribed moment or damping, the secant shell forms,
  `node_reloc`, and gradients through rigid bodies that have unknowns.

```mermaid
flowchart LR
    A[".feb: model repository,<br/>FEBio Studio"] --> B["read_feb,<br/>coverage report"]
    B --> C["build_system: shells, chords,<br/>contact, rigid bodies, steps"]
    C --> D["run: BFGS or Newton,<br/>cuDSS or host solve"]
    D --> E["plot file, log data, VTKHDF"]
    D --> F["reverse or forward sweep"]
```

## 1. The inputs

| Input | Project | What it is | State |
| --- | --- | --- | --- |
| `P2Prolapse_Mitral.feb` | 134 | Mitral closure, prolapsing P2, 13.3 kPa: 7,200 quad4 shells (isotropic Lee-Sacks), 100 chord springs in 8 sets, mass damping, leaflet self-contact by the contact potential, dynamic. Stored as `references/febio/originals/cardiofem/valve_pressurization/mitral_p2prolapse.feb` with FEBio 4.9.0's log data | Runs to the end (section 2) |
| `Dilation_Mitral.feb` | 134 | A second valve (7,230 shells, 95 springs) with a clip of three rigid tet4 bodies, two revolute joints, two `sticky` interfaces, a contact potential declared in the step. Step 1 of the clip procedure | Held against FEBio develop (section 7) |
| `Parametric_Mitral`, `Parametric_Tricuspid`, `Parametric_Annular_Dilation`, `Patient_Mitral` | 153 | Shell valves with `linear truss` chords, pressure, mass damping on a part list, contact potential, dynamic | `Parametric_Mitral` held against FEBio 4.13.0 (section 6) |
| `FINESSE_Mitral`, `FINESSE_HLHS`, `FINESSE_CAVC` | 137 | Leaflets pulled to an imaged surface | Agree with FEBio ([shape_enforcement.md](shape_enforcement.md)) |

The repository inputs are not copied here; tests read them from `FEBIO_MODEL_REPOSITORY` and skip
without it ([verification.md](verification.md)). Chords are springs in project 134 (one term per
spring law, row 18 of [deviations.md](deviations.md)) and trusses in project 153; both have
gradients in rest length, area and force curve ([trusses_and_springs.md](trusses_and_springs.md)).

## 2. The closure input: what would make it good, not only running

| Item | State |
| --- | --- |
| Plot variables (`contact gap`, `contact pressure`, `discrete element force`, `Lagrange strain`, `shell thickness`, `relative volume`, `reaction forces`) | Written with FEBio's types and layout, springs as plot domains; each against FEBio 4.13.0 on `vo_fold_with_chords` (`tests/test_valve_outputs.py`) |
| Log data: `Ux;Uy;Uz;s1;E1` per leaflet region, `contact gap`, `contact area` | FEBio's file names, headings and format ([output.md](output.md), section 3.3). `Ux`, `Uy`, `Uz` are components of the right stretch tensor. `examples/valve/mitral_closure.py` compares them with FEBio's: per region, the mean and 95th percentile of `s1` and `E1` |
| A complete FEBio reference | FEBio 4.9.0 and 4.13.0 end in an error at time 0.0135 of 0.02; FEBio develop passes it slowly (K9 and section 8 of [contact_in_run.md](contact_in_run.md)). A closure input with a completed FEBio run is the first thing to ask for |
| A kept check | `tests/test_valve_closure.py` (comprehensive tier, cuDSS) runs past the first leaflet contact on the preset and holds counts, onset, area and norm against a stored run of this code |
| BFGS and `tangent_scale` | A run follows the input's BFGS and `tangent_scale` 10, FEBio's path; the preset takes the exact material tangent, which reaches the same states in fewer iterations (L6 of [linear_solve.md](linear_solve.md)) |
| `w_tol` | FEBio's forms gate per element pair; the smooth form excludes by reference distance (K3 of [contact_in_run.md](contact_in_run.md)), so their contact areas differ |
| Regurgitation | Three smooth contact measures exist; none has a gradient before contact, and no orifice area is computed |

## 3. The clip input: what it asks for

`Dilation_Mitral.feb`: one dynamic step of 100 increments of 1e-4, Broyden with `max_ups` 10,
non-symmetric stiffness. FEBio sources at `e4df3f8`.

| Feature | FEBio | Here |
| --- | --- | --- |
| Three `rigid body` tet4 parts; `rigid_fixed` on all but x of the base and all but x and the rotation about x of each arm; `rigid_displacement` in x for all three | `FERigidMaterial`, `FERigidFixedBCNew`, `FERigidPrescribedBC` | Bodies with unknowns, since joints connect them ([rigid_bodies.md](rigid_bodies.md)). The pivot is the material's `center_of_mass`, (0, ±1.55, 0), 3.56 in z from the arm mesh's centroid |
| Two `rigid revolute joint`, augmented Lagrangian, `auto_penalty`, `prescribed_rotation` of 70 degrees on a curve | `FERigidRevoluteJoint` | FEBio's term (`constraints/rigid_revolute.py`; [rigid_bodies.md](rigid_bodies.md), sections 5 and 15). `rotation` is the base (`body_b`) relative to the arm (`body_a`), so the arm turns by minus it. Both axes are x, which leaves FEBio's e1 and e2 zero, unread by the prescribed form |
| Two `sticky`: penalty 1000 on a curve, `gap_offset` 0.2, `flip_secondary` 1; primary an arm's tri3 surface, secondary the leaflet | `FEStickyInterface` | Built (`contact/sticky.py`); section 4 |
| A second `contact potential`, leaflet against one arm, declared in the step, `kc` on a curve | `FEContactPotential`, `FEAnalysis::Activate` | Runs. FEBio puts none of its force on the nodes of a body with unknowns, and neither does this code (`contact/in_run.py`, `add_force_off_rigid_nodes`) |
| `mass damping`, `C` on a curve; `surface reaction force` | `FEMassDamping`, `FEBioMechPlot` | Read; the surface reaction is written for a named surface (`output/registry.py`) |

`secant_stress` and `secant_tangent` at 0, FEBio's default, are read; 1 is refused
(`tests/test_domain_settings.py`).

**About the input itself.** Its curves run to time 0.05 (a second sticky penalty from 0.03, a clip
translation from 0.02), and the step ends at 0.01: it is the first stage of a longer procedure. The
first sticky penalty's curve has its points out of order (`0,0`, `0.00999,0`, `0.001,1`, `1,150`).
FEBio does not sort them (`FELoadCurve::Init` copies; `PointCurve::value` bisects, assuming order),
so the curve is zero before 0.00999 and then 2.34 at 0.01. `LoadController.value`
(`model/model.py`) keeps file order and searches as FEBio does
(`tests/test_load_curve_extend.py`). No FEBio result is published with it.

**What it exercises.** The sticky penalties are zero until the last time step and until 0.03, and
the second contact potential's `kc` until the last two steps. In FEBio's plot file the offset arm
nodes stay at least 1.30 (anterior) and 2.14 (posterior) from their leaflet nodes. Nothing attaches
and the arms exert no force: the file tests rigid bodies through joints, parameters on curves, an
interface declared in a step and a second closure. The grasp is tested on the small clip (section 6).

## 4. Contact for a repair

| Kind | FEBio name | Built | Not built |
| --- | --- | --- | --- |
| Leaflet against leaflet | `contact potential` | FEBio's forms (4.13.0, develop) and the smooth form; `kc` on a curve with its gradient; `laugon` ([contact_in_run.md](contact_in_run.md)) | Gradients in the radii and exponent |
| Leaflet against a device | `contact potential` on another part | Against a rigid body moved or with unknowns (sections 9b, 9c there); edge to surface | |
| Grasp | `sticky` | Penalty and augmented Lagrangian, `snap_tol`, `max_traction`, declared in a step ([contact.md](contact.md#sticky-contact-penalty-form)) | Forward-sweep gradients |
| Tie | `tied-node-on-facet`, `tied-elastic` | Penalty forms ([contact.md](contact.md#tied-contact-node-on-facet-penalty-form)) | Augmented Lagrangian; `node_reloc` refused |
| Pull to a surface | `sliding-elastic`, `tension` | A fixed rigid target ([shape_enforcement.md](shape_enforcement.md)) | A moving target |
| Sliding, friction | `sliding-elastic` | Penalty form, two deformable surfaces, two passes, `auto_penalty`, stick and slip ([contact.md](contact.md#friction)) | Augmented Lagrangian; shell bottoms |

**What `sticky` is in FEBio** (`FEStickyInterface.cpp`). Each primary node, moved by `gap_offset`
along its normal, is projected onto the secondary surface by closest point. A free node attaches
when it has passed through the surface along the secondary normal (reversed by `flip_secondary`) by
more than minus `snap_tol`, only while the penalty is not zero, and in any update, so between
iterations. Its facet and facet coordinates are then kept and the traction is the penalty times the
whole gap vector, times the reference area of the primary surface at the node. Above
`max_traction` in the normal direction a node lets go. Three details matter for a match: the
projection has no search radius; the normal of `gap_offset` is that of `FESurface::Init` and does
not turn with the arm (`tests/test_sticky.py`); and `contact gap` and `contact pressure` are zero
on a sticky surface, which fills `contact traction`.

**Here.** Per node the term keeps attached or not, the facet and two coordinates; between events it
is linear springs with an exact, constant tangent. Attachments follow the Newton iterates, so
FEBio's are reproduced on FEBio's iterates (row 8e of [deviations.md](deviations.md)). For gradients
they are held as found (S3 of [sensitivity.md](sensitivity.md)): a kept State carries them and the
adjoint puts them back (`sensitivity/adjoint.py`, `hold_history`;
`tests/test_gradients_through_anchors.py`).

### 4.1 The same contacts read from FEBio's source and its test suite

From FEBio's source at `e4df3f8` and its test suite at `986005f` (549 inputs, 92 with contact).
Sticky, the two tied interfaces and the stick state of `sliding-elastic` are one force: a spring of
stiffness penalty times area between a point of the primary surface and a material point of the
secondary surface held once chosen, on the whole gap vector. They differ in where the points are,
and when the anchor is chosen and let go.

| Interface | Points | Anchor found by | Chosen | Released | Gap held at | Area |
| --- | --- | --- | --- | --- | --- | --- |
| `sticky` (`FEStickyInterface`) | Nodes | Closest point, no radius | On crossing (`snap_tol`), penalty not zero | Normal traction above `max_traction`, if set | Zero, after `gap_offset` | Reference, per node |
| `tied-node-on-facet` (`FETiedInterface`) | Nodes | Closest point, within `max_distance` | At activation | Never | Zero, or the shell offset | Reference, per node |
| `tied-elastic` (`FETiedElasticInterface`) | Integration points | Ray along the primary normal, `search_radius` | At activation | Never | The gap at activation | Current, per point |
| `sliding-elastic` stick (`FESlidingElasticInterface`) | Integration points | The same ray | Last converged projection | Slip above `fric_coeff` times the normal traction; tension unless `tension` 1 | Zero, after `offset` | Current, per point |

A suture line or stitch is `tied-node-on-facet` or `sticky`; surfaces held apart as tied are
`tied-elastic`; a grasp that can slip is `sliding-elastic` with friction. Hence W3
([contact.md](contact.md#the-anchored-point-term)). In the suite, `sliding-elastic` has 34 inputs,
`tied-elastic` 6, `sticky` 3 (`co42`, `sh30`, `sh31`, each with a pulling body free in some
components), `tied-node-on-facet` 1 (`co26`) and the contact potential 1 (`co62`). Tests hold
`co26`, `co07`, `co41`, `co47`, `co62` and `co42` against FEBio ([contact.md](contact.md)).

### 4.2 What the published repairs use

From Aslan et al. (arXiv:2509.22865v1; doi:10.1007/s10439-025-03959-w, not checked for differences),
four repairs on the two valves of project 134, with the contact potential and `sticky` only.

- **Edge-to-edge clip.** Leaflet contact potential (`kc` 2, `p` 4, `R_in` 0.2, `R_out` 0.5,
  `w_tol` 0.6); `sticky` between each arm and a leaflet. Steps: 1, pressure with the arms opening;
  2, leaflets pass between the arms; 3, arms close with sticky on; 4, the held components let go by
  TARGET `rigid_force` and `rigid_moment` ramped to zero, arms joined to the base by `rigid lock`,
  pressure again. Staged capture adds a step.
- **Band annuloplasty.** A displacement per annulus node from the reduction wanted, then pressure.
- **Suture annuloplasty.** The suture's end node drawn toward its start node, stopping 0.4 short,
  with "a linear constraint boundary condition" on adjacent annulus nodes, then pressure.

The clip comes in four sizes, and the locks have penalty 100 with `auto_penalty`. An annulus held by
radial linear springs (0.15 to 0.5 N/mm) was tested against a pinned one, found to differ little,
and the pinned one used. It reports the 95th percentile of first principal strain and stress, the
regurgitant orifice area (by a shrink-wrap and ray casting on the result) and the contact area, and
no chord or clip forces.

**The band.** A per-node displacement applied in step 1 and held through step 2 agrees with FEBio
4.13.0 on `sh_two_step_held_map` (`tests/test_two_step_held_map.py`; [steps.md](steps.md),
section 12). The hold is a top-level condition on a curve constant after step 1, since one declared
in step 1 ends with it; and the shell back face moves with the front face, since FEBio's director is
D0 + u - su (`FESSIShellDomain.cpp`).

**The suture.** The paper gives no FEBio form. FEBio has three under those words: the boundary
condition `linear constraint` (`FECore/FELinearConstraint.cpp:49`; u_parent = offset + sum of value
x u_child, by elimination through `FELinearConstraintManager`, a parent not allowed as another's
child; suite `mi04`, `mi05`, `mi37`), the constraint `linear constraint` (`FEAugLagLinearConstraint.cpp:93`;
a term by penalty, augmented Lagrangian or multipliers; `mi01`, `mi19`) and `node distance`
(`FEDistanceConstraint.cpp:37`; a nonlinear term; `nl01`). A distance is not linear in the
displacements, so the paper's phrase cannot be both. All three agree with FEBio 4.13.0 on a ring,
`sh_two_step_suture_ring_*` (`tests/test_suture_ring.py`; [constraints.md](constraints.md),
section 10, with the interim choice). Which the authors used joins W2.

## 5. What else a repair workflow needs

| Operation | State |
| --- | --- |
| Steps switching loads, conditions and interfaces; static after dynamic; one run's end as another's start; the `Initial` section | Built ([steps.md](steps.md), [restart.md](restart.md)) |
| Place, close and release a clip: joints, `sticky`, TARGET loads, `rigid lock` | Built, joints and locks under load included ([rigid_bodies.md](rigid_bodies.md), sections 5, 14 and 15) |
| Move the annulus or papillary tips by a per-node map on a curve | Built, against FEBio |
| Replace, shorten or add a chord | Built, with gradients with respect to every chord |
| Sew an edge or a patch; regions with own material and thickness | Ties built, not tried on a suture line; regions and thickness read |
| Remove part of a leaflet | A changed mesh, through the model and 3D Slicer ([model.md](model.md), section 4) |
| Report what a surgeon reads | Contact area, chord forces, per-region `s1` and `E1` written; coaptation height and orifice area not |
| Gradients through a repair | Through dynamic steps with self-contact and held anchors. Refused through bodies with unknowns (`constraints/rigid_system.py`, `adjoint_ready`), so through the clip. Placement of a clip or suture is no term's parameter |

## 6. Built and not built

| # | Piece | Held by |
| --- | --- | --- |
| 1 | Outputs of the closure input | `tests/test_valve_outputs.py` |
| 2 | The closure as a kept check | `tests/test_valve_closure.py`; FEBio's comparison in `examples/valve/mitral_closure.py` |
| 3 | `kc` and mass damping `C` on curves, with gradients | `tests/test_parameter_load_curves.py` |
| 4 | Several steps, activation by step | `tests/test_steps.py` |
| 5 | Rigid parts the input moves, and contact on them | `tests/test_rigid_moved.py`, `tests/test_contact_moved_rigid.py` |
| 6 | `sticky` and `tied-node-on-facet` as one term | `tests/test_sticky.py`, `tests/test_sticky_auglag.py`, `tests/test_tied.py` |
| 7 | The clip input, step 1 | `tests/test_model_repository.py`, `Project134` |
| 8 | Bodies with unknowns, joints, lock, TARGET loads | `tests/test_rigid_unknowns.py`, `tests/test_rigid_lock.py`, `tests/test_rigid_revolute.py` |
| 9 | Gradients through a grasp: adjoint only, anchors held | `tests/test_gradients_through_anchors.py` |

**The small clip.** `references/small_problems/generate_clip.py` writes `mc_clip_a` to `mc_clip_d`:
two shell strips and a three-body clip through the four published steps, a stage at a time.
`tests/test_rigid_revolute.py` holds each against FEBio develop at `a2a2bdac` with its iterations
in every time step and its augmentation reports in order (stage c the grasps, stage d the release
and locks), and holds `mc_clip_d`, `mc_clip_chords` and the valve-sized `mc_clip_valve_b` on the
preset against stored runs of this code.

**Project 153.** `Project153` in `tests/test_model_repository.py`: nothing refused in the four
inputs, mass damping on a part list reaching every chord part, the part-list contact surfaces of
`Patient_Mitral.feb`, and `test_parametric_mitral_against_febio` (comprehensive tier, cuDSS):
displacement and every truss's axial force against FEBio 4.13.0 at the last state, by the measures
of `tools/compare_with_reference.py`. The time steppers cut steps at different times, so counts
are not compared.

**Gradients and timing.** `examples/valve/closure_gradient.py` (reverse sweep of a soft contact
area), `closure_jacobian.py` (forward sweep over the rest lengths) and `fit_chord_lengths.py` (a
fit of rest lengths to a closed shape) run on the closure with the smooth form
([sensitivity.md](sensitivity.md), sections 11 and 13). The gradient of a contact output at the end
time needs a check in the time step before it is used: on `P2Prolapse_Mitral` with a fixed grid of
408 time steps and `dtol` 1e-8 (Quadro RTX 8000), halving the steps moved the reverse sweep's gradient of the contact
area (p dJ/dp) from 7.4 to 12.5 in the pressure and from -69.0 to -64.5 in a chord's rest length,
and the area itself by 0.01 %. No difference was taken at the halved steps, and these runs are not
in the record below, whose gradients are at the input's own time stepper and tolerances.
`tools/time_applications.py` times `Parametric_Mitral`, `P2Prolapse_Mitral`, `Dilation_Mitral` and a
small device input for the pin gate ([compatibility](../compatibility.md#version-policy)).
`tools/application_matrix.py` runs the six inputs of projects 134 and 153, two device inputs and a
patch forward, three times, restarted and killed; its record is
`references/febio_suite/application_matrix.json`. On the `febio_warp` preset `Patient_Mitral` stops
at time 0.0066 of 0.02 (a node moves more than `R_out` in one iterate at the last retry); the other
five reach the end. Restarted after a kill, two of the eight inputs that finish end more than 1e-12
from the uninterrupted run: project 152 (2.5e-12, within the spread of its repeats) and
`Parametric_Tricuspid` (2.2e-8, four times that spread, cause not known).

## 7. The clip input against FEBio

FEBio 4.13.0 runs `Dilation_Mitral.feb` as published to the end (section 8, "Standing measurements"), and the coverage report gives it as runnable. `Project134` in
`tests/test_model_repository.py` (all tier, cuDSS) runs it on the preset against FEBio develop at
`a2a2bdac`, run on a copy with `tangent_scale` 1, which changes how FEBio iterates and not what it
solves (`references/model_repository/project_134_Dilation_Mitral.json`). It holds the displacement
at the reference's nodes in the median and the largest only against a gross change, the 95th
percentiles of `s1` and `E1`, and the contact area as a ratio to FEBio's, since the two contact
models fold the leaflets differently near one commissure and the smooth form does not count the
pairs FEBio's `w_tol` leaves active. Counts are not compared. It does not test the grasp.

In FEBio's run each arm follows the prescribed angle to 4.4e-5 rad in the first time step and
4.2e-7 from the third on, with `auto_penalty` raising the joint penalty from 5 to about 7.6e4 in
the first step. No load reaches the arms in this step, so this does not show how close a joint
under a grasp's load stays.

## 8. Decision points

| Id | Question | Decision | Why | Decides |
| --- | --- | --- | --- | --- |
| W1 | Rigid bodies for the clip | (b), FEBio's rigid system: six unknowns per body, joints and locks as FEBio's terms. (a), moving geometry, stays for a body the input fixes or moves in all six components and no connector joins (`constraints/rigid_parts.py`). (c), bodies from Newton, the physics library, not taken | The arms respond to load in step 4; a joint read as prescribed motion left FEBio's iterations on the small clip | MJ: FEBio's rigid system (b); (a) kept for bodies the input fully moves |
| W2 | The clip input as published; the authors' other inputs | **Open.** Test step 1 with the published file and follow FEBio's reading of the unordered curve. Ask the authors for the full procedure with FEBio results, whether that order is intended, the band and suture inputs and the script of the per-node displacements, the suture's FEBio form, the shells' back face, and how the annulus is held under the suture | None of these is in the open copy of project 134 | MJ, the authors |
| W3 | Sticky and tied as one term | (c): one anchored-point term with the rule for choosing and releasing the anchor as its parameter (`contact/anchored.py`), built at nodes with `sticky` and `tied-node-on-facet` as settings; the integration-point forms are separate terms. (a) tied as "attached from the start" and (b) two terms are its narrower options | Section 4.1 | Steve |
| W4 | The grasp for gradients | FEBio's form, attachments held in the reverse sweep; a smooth form only if gradients across the event matter | As contact pairs (S3) | Jeff, Warp team |
| W5 | Which outputs first | Per-region `s1` and `E1`, `contact gap`, `contact area`, `discrete element force`; built | The published post-processing reads them | MJ, the lab |
| W6 | Which repairs after the clip | **Open.** For the lab to rank, one input each | Section 5 | MJ |

### Standing measurements

A FEBio run no test repeats.

| Setting | Value | Input | Device class | Versions | Commit | Finding |
| --- | --- | --- | --- | --- | --- | --- |
| FEBio run as published, 2026-11-28 | Normal termination at 0.01; 43,385 equations; 118 time steps, 1,506 iterations, 215 reformations, 98 warnings that the quasi-Newton limit was reached; 196 s, of which 80 in the model update, 40 in the linear solve, 29 in the stiffness; contact area 94.0 | `Dilation_Mitral.feb` | CPU, 8 threads | FEBio 4.13.0, MKL Pardiso | `e4df3f8` | |
| Closure of the open mitral input, this code against FEBio's skyline build, not as a pair | Here 8 minutes (FEBio's contact form) and 77 s (smooth form); FEBio with the skyline solver 2 hours 19 minutes | `P2Prolapse_Mitral.feb` | GPU with cuDSS; FEBio on CPU | FEBio build and commit not recorded | | |

## 9. Reserved

- A clip or device as a deformable body.
- Gradients with respect to where an interface attaches or a clip or suture is placed.
- Fluid, and anything of the cycle beyond a pressure on the leaflets.
