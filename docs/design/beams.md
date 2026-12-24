# Beams: FEBio's `linear-beam` and a beam with gradients

FEBio's geometrically exact beam (`linear-beam`) on line2 and line3, static and dynamic; a fiber
section on it; a two-node beam of this code with gradients (`invariant-beam`), its contact and
robustness settings; and the first pieces of a beam frame deployed in a vessel. It leans on
[elements.md](elements.md), [nitinol.md](nitinol.md) (section 8.1) and
[contact_in_run.md](contact_in_run.md). The form is in [README.md](README.md#the-form-of-a-note).

## 1. Summary

- **FEBio's beam is followed as FEBio has it**, straight reference and non-symmetric stiffness
  included (`elements/beam_domain.py`). A beam node has the entries `displacement` and `rotation`.
  The rotation of a section is kept at the integration points and updated from every Newton
  iterate (`Term.incremental_update`), so the domain has history and no gradient (section 6).
- **The `invariant-beam`** (section 12; [beyond_febio.md](beyond_febio.md) A20): two nodes, strains
  from their relative rotation, one section at the middle. Its state is a function of the nodal
  unknowns, its tangent symmetric, and both sweeps differentiate it. It converges to FEBio's beam
  under refinement; off by default.
- **Sections:** FEBio's linear one, or fibers with a uniaxial law (`superelastic beam`, A19), with
  load curves on the constants.
- **Refused:** a curved reference; a line3 `invariant-beam`; a node of it within 0.1 rad of a whole
  turn; alpha_f below 1 on it, and on FEBio's beam unless alpha_m is 1; a load curve on the
  density, or on A, I1, I2 in a dynamic analysis.

## 2. What the suite inputs need

FEBio's suite inputs `bt02` (five line2) and `bt03` (two line3) roll a cantilever up by an end
moment; `bt04` spins an arm of four line3 by a `prescribed rotation` on a `math` controller; `bt05`
loads a line3 cantilever dynamically (suite at `986005f`). They ask for `zero rotation`, a `nodal_load` on a rotation
component, beam mass, and the plot variables `beam stress`, `beam stress couple`, `beam strain`,
`beam curvature`, `rotation` and `nodal acceleration`.

## 3. What FEBio does, by our reading

FEBio at `e4df3f8` (4.13.0): `FEBioMech/FEElasticBeamDomain.cpp`, `FEElasticBeamMaterial.cpp`, the
beam parts of `FESolidSolver2.cpp` (`UpdateKinematics`, `UpdateIncrements`, `Update`),
`FEFixedRotation.cpp`, `FEPrescribedRotation.cpp`, `FEBioMechPlot.cpp`. Our reading, not a statement
of the FEBio team; the docstring of `elements/beam_domain.py` has the expressions.

| Item | FEBio |
| --- | --- |
| Elements | `FE_BEAM2G2`, `FE_BEAM3G2`, two Gauss points. Straight: L0 the distance of the ends |
| Frame | E3 along the element; E2 = E3 x (0, 1, 0) if E3 is within 60 degrees of x, else E3 x (1, 0, 0); E1 = E2 x E3 |
| Section | Gamma = R^T G0 - E3, Kappa = R^T k; N = Q diag(G A1, G A2, E A) Q^T Gamma, M = Q diag(E I1, E I2, G (I1 + I2)) Q^T Kappa |
| Rotation update | `IncrementalUpdate(ui, final)`: R = exp(dr) R_i R_p, k = T(dr) dr/dS + exp(dr) k_n from the iterate's interpolated increments; `final` false for each line-search trial, true when taken |
| Prescribed rotation | In the first iteration of a time step only, log(Q_p^T Q_t) |
| Nodal rotation | Composed within a time step, added to the total; at convergence composed through quaternions (`UpdateIncrements(m_Ut, m_Ui)` in `Quasin`), after the plot is written. The quaternion's angle is in [0, 2 pi] with its sign kept, so a turn theta in (2 pi, 4 pi) becomes theta - 4 pi |
| Plotted strain | `beam strain`, `beam curvature` are R Gamma and R Kappa (`FEPlotBeamStrain`, `FEPlotBeamCurvature`) |
| Dynamics | Translational mass rho A H_a H_b, its inertia at the end-of-step acceleration (`mp.m_dpt = mp.m_at * A_rho`); I alpha + w x I w with I = R I0 R^T, a full mass matrix of the point; angular velocity and acceleration nodal, by Newmark in material form. `InitAccelerations` keeps those of the displacement only |
| Linear solver | The skyline solver refuses the non-symmetric matrix: beam references come from an MKL (Pardiso) build |
| A failed time step | `FEElasticBeamMaterialPoint` has no `Serialize` (`e4df3f8`; develop at `a2a2bdac`): the dump read back after a failure leaves `m_Rt`, `m_Ri`, `m_k`, `m_kn` as the failed attempt left them ([deviations.md](deviations.md), row 8l) |
| Mass damping | `FEElasticBeamDomain::ElementBodyForce` gives `FEMassDamping::force` a point without an `FEElasticMaterialPoint`: a segmentation fault whatever C (question 38 of [open_questions.md](open_questions.md)) |
| Load curves | `FESolver::InitStep` calls `FEModel::EvaluateLoadParameters` before every time step; the section is total, so a step in E acts on the whole strain |

## 4. Design as built

```mermaid
flowchart LR
    U["Iterate increment"] --> IU["incremental_update:<br/>point rotations, curvature"]
    IU --> S["Section: linear,<br/>or fibers with a law"]
    S --> R["Residual, stiffness blocks"]
    R --> N["Newton, non-symmetric solve"]
    N -->|converged| C["commit; restart record"]
```

- **Field table.** `rotation` (`u`, `v`, `w`) at beam nodes; `zero rotation` and `prescribed
  rotation` in the replay of activation; a `nodal_load` on a rotation component is a moment.
- **The nodal value is FEBio's**, folded total included (`State.rotation_total`,
  `compose_rotation_vectors`); the mechanics do not read it.
- **History** per point (R_p, R_i, k_n, R, k), in the domain, committed with the time step and in
  the restart record (BM1).
- **Kernels**: one launch each for the point update, resultants, residual and blocks, line2 and
  line3 alike, in double precision. Outputs in `output/registry.py`; line3 in `io/xplt.py`.
- **`math` controller** (`model/math_expression.py`): a function of `t` as a syntax tree of
  numbers, `t`, `pi` and `e`, + - * / ^, and fourteen functions; `var` is refused.

## 5. Line2 and line3

On r in [-1, 1], line2: ((1 - r) / 2, (1 + r) / 2); line3, ends then middle: (r (r - 1) / 2,
r (r + 1) / 2, 1 - r^2). Two Gauss points at -1/sqrt(3) and 1/sqrt(3), weight 1.

## 6. Gradients

A converged state of FEBio's beam is not a function of the nodal values: the point rotations carry
the iterates. The adjoint of one state is then not the derivative of the run, and a sweep would need
the sensitivities of that history. The domain is `adjoint_ready` False with no parameter, and the
fiber section on it is forward only. The tangent is checked against differences of the residual in
an iterate's increment. Gradients come from a second element whose state is a function of the
nodal unknowns: BM2, the `invariant-beam` of section 12.

## 7. Decision points

| Id | Question | Decision | Why | Decides |
| --- | --- | --- | --- | --- |
| BM1 | Where the point history lives | The domain, committed per time step, and the restart record | `Term.commit`; a restart needs it ([restart.md](restart.md), section 3) | Warp team, Steve |
| BM2 | A beam with gradients | A second element beside FEBio's, the `invariant-beam` | Differentiable superelastic devices. Open to review | MJ, Jeff |
| BM3 | The initially straight element | As FEBio; a curved wire is a chain | FEBio is the reference | Steve |
| BM4 | The `invariant-beam`'s rotation rows | Conjugate to the rotation vectors, not moments | A symmetric tangent; the line search holds (section 12) | MJ, Jeff, Steve |
| BM5 | A beam's points after a failed time step | **Proposed:** FEBio's (`beam_retry="febio"`), the points restored as a choice | FEBio is the reference, also where it looks like an omission (question 36 of [open_questions.md](open_questions.md)) | MJ, Steve |
| BM6 | Beam settings of `--preset febio_warp` | `beams="invariant"`, which brings its 1 rad rotation cap, `edge_contact="closest"`, `line_search="edge-contact"`; FEBio's values stay the defaults | The project 152 baseline runs to the end ([finding](../../findings/2026-12-07_beam-preset-project-152.md)) | MJ |

## 8. Tests

FEBio's element: `tests/test_beam.py` (one point, rigid motions, tangent, mass and inertia, the
angular update and folded rotation); `tests/test_febio_suite.py` (`bt02`, `bt03`, `bt05` against the
suite); `tests/test_beam_febio.py` (`bm_cantilever_3d`, out of plane, and `bm_spun_arm` against
FEBio 4.13.0 with MKL; `bt04` near FEBio's iteration count; mass damping);
`tests/test_beam_retries.py`; `tests/test_beam_curves.py`; `tests/test_fiber_beam.py`. Section 12:
`tests/test_invariant_beam.py`, `tests/test_invariant_beam_fibers.py`, `tests/test_beam_contact.py`,
`tests/test_edge_contact_choice.py`, `tests/test_edge_sliding_rim.py`. A slide line onto a line of
beams: `tests/test_slide_line_beam.py`; on its static case (`sl_beam_static`, 8 coarse elements) the
two forms differ by 24 % in deflection, and by 6, 1.6 and 0.4 % at 16, 32 and 64 elements. Section
13: the tests it names. Tolerances are in the tests. `bt04`'s stored norm is not compared: past t = 12 its motion
amplifies round-off, and two FEBio builds disagree there too.

## 9. FEBio's beam as built, and a failed time step

All of section 3 is followed, the folded nodal rotation and the plotted frame included. With
FEBio's Newton strategy the iterates are FEBio's to round-off; with another the result differs by
the discretization error of the rotation interpolation.

**A failed time step.** FEBio's dump holds no beam point, so a retry starts from what the failed
attempt left. This code does the same by default (`beam_retry="febio"`, `BeamDomain.retry_history`,
BM5); `beam_retry="restored"` (`--beam-retry`) returns the points to the last converged state. In
the cases held, bending in one plane, the displacements agree under both, the nodal rotations
differ, and under FEBio's rule a beam that fails once may not converge again. Out of plane, a
failure by a negative Jacobian or in a line search, a dynamic step and a `superelastic beam` are not
measured. When every retry fails the error names `beam_retry="restored"`. The `invariant-beam` has
no point state. With edge contact this follows FEBio's E7 ([contact.md](contact.md), "A failed time
step").

## 10. Dynamic steps

- **Mass.** The translational consistent mass is a number per block, applied by the system
  (`mass_coefficients`); the rotational inertia, a full matrix of the state, is the domain's own
  (`_inertial_residual`, `_inertial_stiffness`, FEBio's `ElementMassMatrix` M22).
- **Angular kinematics**: the `v` and `a` of a rotation entry are spatial, by FEBio's Newmark rule
  in the material frame (`analysis/dynamics.py`, `_rotation_kinematics`). A dynamic step sets the
  nodal rotation to that of exp(r) Q_n where a static one adds.
- **Initial accelerations**: the rotational inertia enters the solve's mass
  (`add_initial_mass_blocks`); its angular accelerations are not kept, and time zero is output as
  FEBio's plot file has it.
- **Time integration**: this code applies every mass at alpha_m a + (1 - alpha_m) a_n, so a beam
  with alpha_f below 1 is refused unless alpha_m is 1 (`rhoi` 0.5; [dynamics.md](dynamics.md));
  `rhoi` 0 runs and differs from FEBio on `bm_spun_arm` for the same reason.
- The dynamic tangent has no check by differences; FEBio's iteration counts on `bt05` and
  `bm_spun_arm` are the evidence.

## 11. A fiber-integrated section

The `superelastic beam` material ([beyond_febio.md](beyond_febio.md) A19) takes the axial force and
bending moments from a uniaxial law integrated over fibers, in FEBio's element unchanged
(`elements/fiber_beam_domain.py`, whose docstring has the section, the fiber rule and the added
tangent terms); shear and torsion stay FEBio's. Fibers are placed from A, I1 and I2, so a linear law
gives FEBio's section to round-off. Piece B1 of [nitinol.md](nitinol.md), section 8.1. FEBio's
two-node element has shear at its Gauss points in bending, so with a superelastic section it needs
a fine mesh. Forward only.

## 12. A beam that carries gradients

For nitinol devices (self-expanding valves, septal occluders): differentiable in Warp and checked
against FEBio's beam in the linear range (BM2). `elements/invariant_beam_domain.py`, the domain type
`invariant-beam` on a line2 part with a `linear-beam` or `superelastic beam` material.

**The element.** Nodes a and b, rotation vectors theta, Lambda = exp(theta), length L:

    phi      = log(Lambda_a^T Lambda_b)             relative rotation
    Lambda_m = Lambda_a exp(phi / 2)                the section at the middle
    Kappa    = phi / L
    Gamma    = Lambda_m^T (x_b - x_a) / L - E3

The strains of the geometrically exact beam
([Simo and Vu-Quoc 1986](https://doi.org/10.1016/0045-7825(86)90079-4)) interpolated through the
relative rotation, so objective and path independent; for two nodes and one point exactly those of
[Crisfield and Jelenic 1999](https://doi.org/10.1098/rspa.1999.0352) and
[Jelenic and Crisfield 1999](https://doi.org/10.1016/s0045-7825(98)00249-7). The nodal moments are
not theirs (plain test functions) but follow from the virtual work, so the internal force is the
gradient of a discrete energy; the two agree to first order in an element's rotation. Their
unknowns are rotation matrices updated by spins; ours are total rotation vectors added to.

| Choice | Why | Cost |
| --- | --- | --- |
| Total rotation vector, added to | The state alone gives the element: R(u, p) = 0 defines u | No whole turn (`WHOLE_TURN`); its entries leave FEBio's update rule (`additive_rotations`); a node may not belong to both beams |
| One section per element | No shear in bending, no locking | A chord of its arc: second order in length |
| Tangent G D G^T / L plus twelve reverse passes for the geometric part | Exact; fibers evaluated once, never differentiated | Slower than a hand-derived part ([finding](../../findings/2026-12-02_invariant-beam-tangent.md)) |

**The rotation rows (BM4)** are Jl(theta)^T m, conjugate to the rotation vectors. With moments
there the tangent is not symmetric and FEBio's line search, which follows the work of the residual,
stalls on the loaded elbow; with these the internal force is the derivative of the section's work,
the tangent symmetric to round-off. The price: a nodal load on a rotation component is the force
conjugate to the rotation vector, a moment only while the node turns little or about the load's
axis. Converting a true moment is not built.

**With a superelastic section** (piece B3 of [nitinol.md](nitinol.md)): one launch over elements
and fibers that a tape follows, positions and areas from A, I1 and I2 so they carry gradients, fiber
states held by each State (`elements/point_history.py`). The forward sweep refuses a fiber within
the difference step of a corner of the law (`_require_smooth`); the reverse sweep is the one.

**Dynamic steps.** The consistent translational mass of a bar and one rotary inertia per node,
rho (2/3)(I1 + I2) L / 2, on the rotation vector's second derivative, with no gyroscopic term:
small for a slender wire, and the system applies mass and damping as for a solid. Mass and body
force are written from the `section` array at every update, so they pass it a gradient
(`tests/test_invariant_beam_gradients.py`). alpha_f below 1 is refused. A thick
strut spun fast needs the real term (Jelenic and Crisfield 1999, section 2.2).

**Contact with a surface**, both forms on the centerline, without moment or friction, with
gradients: the smooth edge-to-surface contact potential (A21; `contact/edge_to_surface.py`,
`contact="smooth"`), from the wire's surface (`radius`) to points on the facets by facet size,
without penetration; and `edge-to-surface sliding` (A22; `contact/edge_sliding.py`), a penalty on
the gap to the closest point of the surface (a `wp.Mesh` refitted at each update), compression
only, any facet size, a symmetric tangent by fifteen reverse passes. FEBio's own edge potential
places facet points at the facet nodes, so a wire falls between them on facets large beside R_out.

**The choice of a run.** `beams="invariant"` (`--beams invariant`, in `--preset febio_warp`) runs
every line2 part with a beam material as this element; line3 keeps FEBio's. The coverage report and
banner say so (`analysis/choices.py`; `tests/test_invariant_beam.py`, `Binding`).

**Robustness.** On the project 152 baseline of the FEBio model repository, its frame remeshed for
this element, three faults outside the element's equations stopped runs, and one at far iterates
inside it. The preset meets each (BM6), the last through `beams="invariant"`, which brings its 1 rad rotation cap:

- *FEBio's edge contact at a valley.* FEBio's `edge-to-surface sliding contact` pushes a node along
  one facet's normal; between two facets forming a valley the force jumps as the node changes
  facet, the residual has no root, and Newton stalls with either beam. `edge_contact="closest"` runs
  each such interface as `edge-to-surface sliding` (`EdgeSliding.from_febio_form`), whose force
  turns continuously across a valley (at a ridge it jumps, as FEBio's). It keeps the edges, surface
  and penalty with its curve; radius 0, Gauss points for nodes, quad4 as two triangles, a reach of
  the longest facet edge; `search_tol`, `seg_up`, `search_radius` not read; friction refused.
- *The open rim.* Past an open rim the gap is to the rim facet's plane, the energy tapered by
  psi = (1 - s^2)^2 over `rim_width` (a quarter of the mean open-edge length), so the force has no
  jump and a point further beside the rim is free (`tests/test_edge_sliding_rim.py`).
- *The line search.* Where the full step slides a wire across a valley, FEBio's `lstol` 0.9 cuts
  each step to about a tenth. `line_search="bracket"` (`bracket_line_search`) brackets the root of
  the work when the full step overshoots, else follows FEBio; `"edge-contact"` uses it only with an
  edge-to-surface sliding contact (`tests/test_edge_contact_choice.py`).
- *The element at a far iterate.* The exact tangent's geometric part can be indefinite and the
  solve returns a near-null mode amplified. Newton scales an increment that turns a node of this
  element by more than `ROTATION_CAP` (1 rad) as a whole to it before the line search
  (the element's class attribute `rotation_cap`; `solvers/nonlinear/newton.py`). A capped iterate is never converged; path only
  (`tests/test_invariant_beam.py`, `RotationCap`).

Such inputs' accepted states are roots only to their `dtol` and `etol`; an adjoint needs tighter.

**Mass damping on a beam part.** What FEBio's body force integrates, H_i C v rho A, is C times the
translational consistent mass times v; that runs here through the part's mass blocks, with the
rotary inertia on the `invariant-beam` ([deviations.md](deviations.md), row 8n).

**Load curves on the section.** Both beams read it through `beam_domain.SectionCurves`: the input's
values stay the parameter array, and a kernel in `update` forms the values in use, so a gradient
reaches the input. Refused: a curve on the density; on A, I1 or I2 in a dynamic analysis; on A with
a body force on the part (`beam_coverage`). Against FEBio 4.13.0 on `bm_cantilever_curves`
(`tests/test_beam_curves.py`).

**The simple nitinol level and a round wire.** `nitinol.effective_modulus_nitinol_beam` multiplies E
and G by a factor after a release time, FEBio's STEP curve on both; `nitinol.round_wire` sets
A = A1 = A2 = pi r^2 and I1 = I2 = pi r^4 / 4 from one radius, static and without a body force on the
part. On the `invariant-beam` `<part>.release_factor` and `<part>.wire_radius` have gradients. Both
refuse a fiber section.

## 13. Toward a beam-based frame expansion

A frame of beams crimped and released into a vessel, step by step toward the frame inputs of
model repository projects 136 (tet4) and 152 (`linear-beam`), a simple vessel first.

### 13.1 The ring in a vessel

`tests/test_ring_in_tube.py`: a zigzag ring of six crowns (48 elements) crimped by radial forces or
by the cylinder of 13.6, contact with a neo-Hookean vessel brought on by a curve on its penalty, and
released. Elastic and superelastic rings (the latter deployed on the unloading plateau); the
gradient of the deployed mean radius in the vessel's stiffness, the law, the penalty and the
section agrees with differences of runs; `ReleasedRing` adds the release factor and round wire.
Crimping a superelastic ring by forces is fragile; the frame's crimp is a prescribed displacement
(T2); the cylinder of 13.6 is a reference test.

### 13.2 What contact a thin wire needs

A wire of 0.1 to 0.3 mm meets vessel facets of 0.5 to 2 mm: the sliding form takes any facet size,
the potential needs points at about R_out. In order: (1) the wire as a line with an effective
radius, the cover's thickness added (built; right for a bare wire, the standoff but not the
spreading for a covered one); (2) a cover as membrane or shell elements tied to the wire's nodes,
in contact through the surface potential (not built); (3) friction (13.3).

### 13.3 Friction

`fric_coeff` on FEBio's `edge-to-surface sliding contact` (`contact/edge_friction.py`;
[beyond_febio.md](beyond_febio.md) A25; FEBio's class has none): regularized Coulomb per edge node,
the tangential part of the vector to an anchor capped at mu t_n, the normal law FEBio's. The anchor,
a material point of the surface, is committed per time step and moved by the return mapping after a
slip, so a steady slide keeps mu t_n. Non-symmetric tangent; gradients refused; refused with
`edge_contact="closest"`. Checked in closed form and against differences
(`tests/test_edge_friction.py`), not against FEBio. Cloth on tissue is surface on surface, where
`sliding-elastic` has friction ([contact.md](contact.md)); it waits for the cover.

### 13.4 Steps toward a beam-based frame expansion

| # | Piece | Status |
| --- | --- | --- |
| T1 | The ring in a vessel, with gradients | Built (13.1) |
| T2 | A crimp by prescribed displacement from the frame's geometry (axis, target radius), no contact | Not built ([nitinol.md](nitinol.md), section 10). The analytic `rigid cylinder` (13.6), a contact crimp, is built as a reference test |
| T3 | A frame of several rings joined by connectors, and its generator (crowns, rows, strut length, wire radius), so frame geometry is a set of numbers | Not built. The shape gradient it needs is built for a static, elastic frame: `node_position` ([sensitivity.md](sensitivity.md), section 9) |
| T4 | A curved and tapered vessel, generated | Not built |
| T5 | Vessel material: neo-Hookean, HGO with fibers, prestretch | On `main` for solids |
| T6 | A dynamic release with mass damping | The beam's dynamics are built |
| T7 | The cover, then friction | 13.2, 13.3 |
| T8 | One frame as beams and as tets in one vessel, the tet4 frames of effective modulus of project 136 as reference, beside the beam frame of project 152 | Not built; expected to differ where a section deforms, which a beam cannot |

T3 is next.

### 13.5 The inverse problem on the ring

`levenberg_marquardt` (`sensitivity/fit.py`) recovers the vessel's modulus from the deployed ring of
13.1, the target being the model's own result: forward columns for the elastic ring, the reverse
sweep through the fiber history for the superelastic one (`tests/test_ring_inverse.py`). Every
parameter moves the ring by a change of radius, so its shape fixes one number, the vessel's modulus
with the device known; it is sensitive where ring and vessel are of comparable stiffness. Not
checked against FEBio. On this run `run_sensitivity` gives the columns of the vessel's modulus and
the contact penalty, and refuses those of the ring's law and the crimp load, which cross switches of
the law; use `run_gradient`. The superelastic ring crimped by forces deploys to these radii:

| Vessel modulus | Deployed radius | d(radius)/d(log E), reverse sweep |
| --- | --- | --- |
| 1 | 10.857 | -0.129 |
| 3 | 10.379 | -0.600 |
| 10 | 9.913 | -0.216 |
| 30 | 9.767 | -0.075 |

### 13.6 The crimping tool as an analytic cylinder

The `rigid cylinder` (`constraints/rigid_cylinder.py`; [beyond_febio.md](beyond_febio.md) A23) holds
a node set inside or outside a cylinder by a penalty on the gap from the wire's surface (`offset`);
its radius follows a load curve, so the crimp is a prescribed motion of the tool, and an extent with
a `ramp` serves a sheath drawn back. FEBio would crimp with a meshed tool and contact.
`tests/test_rigid_cylinder.py` holds it. Crimping the superelastic ring alone shows two plateaus of
the summed radial force, about 26 to 28 on loading and 12 to 13 on unloading.

The first iterate of a time step attempt holds the nodes that pressed at its start from both sides,
so that a frame follows an opening tool at about the time steps asked (the module's docstring, "Opening").

A frame crimped by `prescribed displacement` lets go in one jump of its reaction, and may fail. The
`nodal tether` (`constraints/nodal_tether.py`; A40) crimps by geometry too, with springs whose
stiffness fades; its docstring says how to choose the fade (`tests/test_nodal_tether.py`).

### 13.7 The frame's density is a choice of the input: a remesh tool

FEBio's two-node beam needs short elements; its three-node beam and the `invariant-beam` far fewer.
`febio_warp.remesh` (`tools/remesh_frame.py`) resamples the frame along its struts, by a length or by
splitting, and leaves the rest of the input unchanged. Junctions, ends, corners and nodes named by a
set or shared with another part are kept; sets and Edge lists over the whole frame are rewritten;
references it cannot rewrite are refused. FEBio weights an edge node by half its listed segments,
and the published project 152 inputs list four frame elements twice and leave four out, so each new
segment is listed as often as its original (`--edge frame` lists the frame once). Held by
`tests/test_remesh_frame.py`; the remeshed small deployments of the case `tv_small_deploy` are FEBio
references.
