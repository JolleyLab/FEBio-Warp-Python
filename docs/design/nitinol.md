# Superelastic nitinol: a material with history, built around the gradients

What a superelastic law for device frames gives the applications, the laws built, history at the
integration points that carries them, how a run with history is differentiated, and the staged plan.
It leans on [beams.md](beams.md) (the fiber section, the beam with gradients, the ring in a vessel),
[sensitivity.md](sensitivity.md) (the sweeps over the steps of a run) and
[materials.md](materials.md) ("Nitinol at two levels"). The form and its rules are in
[README.md](README.md#the-form-of-a-note).

## 1. Summary

- **Three uses.** (a), the one that matters most: a deployment that samples the vessel, whose
  unknown properties the deployed shape of a frame carries; the gradient of deployment outputs in
  the vessel's parameters and prestretch, through a superelastic frame in contact. (b) Frame shape.
  (c) The nitinol constants.
- **One mechanism serves every parameter**: the reverse sweep carries an adjoint of the internal
  variables from step n+1 to n (section 5), one more reverse pass of the tape per step.
- **Built:** history at integration points, held against FEBio on `viscoelastic`; both sweeps
  through it; two uniaxial superelastic laws checked against their papers, on trusses and on beam
  fibers, forward on FEBio's beam and with gradients on the `invariant-beam`; a superelastic ring
  released into a vessel, with gradients (section 8). **Not built:** section 10, first the
  three-dimensional law.
- **No FEBio equivalent:** no source file of FEBio 4.13.0 at `e4df3f8` names a superelastic,
  shape-memory or nitinol material. Past the linear range every piece is "unverified" (section 7),
  with its row in [beyond_febio.md](beyond_febio.md) (A7, A18, A19, A20).
- **The crimp of a frame is a prescribed displacement taken from the geometry, with no contact.** A
  crimp by contact (the tubes of the model repository inputs, the `rigid cylinder`) or by forces is a
  reference test only (section 8.1).

## 2. What the applications need

| Need | What in the law gives it | Effective modulus (level 1) |
| --- | --- | --- |
| A crimp | The loading plateau | None: crimp stresses mean nothing |
| Radial force after release | The lower, unloading plateau | One release modulus (0.75 E in the project 136 inputs) |
| The deployed shape | The frame's force against diameter meeting the vessel's | A linear frame, so the shape follows the vessel less |
| Response to a pressure change | Elastic reloading from the plateau | The release modulus |
| Strains for fatigue | Transformation strain at strut bends | Elastic bending |

**The inferred vessel stiffness is sensitive to**, in order: the unloading plateau at body
temperature (first order: 10 percent there is about 10 percent in a stiffness scale); how far a
partial crimp transformed the material; the austenite modulus, where the frame recovers almost
fully; the asymmetry, since struts bend. The loading plateau, martensite modulus and hysteresis
width matter once a pressure change is observed (section 6).

## 3. The laws

FEBio, by our reading of `e4df3f8`: no material of this kind, so the input names follow the papers
(NT7).

**First law** (`NITINOL_SUPERELASTIC_UNIAXIAL`, `materials/models/nitinol.py`): the linear flow rule
of Auricchio and Taylor (1997) in uniaxial stress at one temperature with alpha zero; one modulus,
the martensite fraction and the stress of the last step as state. The truss gives it the
logarithmic strain and takes the Kirchhoff stress, as the paper does. Along a branch the fraction is
linear in the stress, so the update is one linear equation, exact for a step of any size, with no
local iteration; which transformation is active is decided as in Auricchio, Taylor and Lubliner
(1997), section 5.3. The equations and their numbers are in the module docstring.

**Second law** (`NITINOL_SUPERELASTIC_TWO_MODULI`): the two moduli of Auricchio and Sacco (1997)
with their Reuss rule, and separate transformation stresses and strain in compression, by two ratios
(`compression_stress_ratio`, `compression_strain_ratio`), of which the alpha of Auricchio, Taylor and
Lubliner is one case (`asymmetry_from_alpha`). The update is still closed form (one quadratic), exact
for any step size, with an exact tangent. An input asks for it with `E_martensite`, `alpha` or the
ratios.

**Differences from the papers.** A step that enters a plateau counts the transformation from the
start stress, which integrates the rate equation exactly; the papers' discrete equations count from
the stress of the last step, so for such a step their result depends on the step size. Two moduli
with asymmetry is in neither of the first two papers; the beam paper of Auricchio and Sacco has
both. A flat plateau is refused: the finish stress must be the larger.

**Not built:** exponential kinetics; the three-dimensional law (Auricchio and Taylor, section 4, at
finite strain; Auricchio, Taylor and Lubliner, section 5); a tensor internal variable (Souza, Mamiya
and Zouain 1998; Auricchio and Petrini 2004). The tet4 frames of model repository project 136 would need
the solid form; beams come first (NT1), as in the project 152 frame.

## 4. History at the integration points

**FEBio, by our reading of `e4df3f8`.** A material keeps point data; `FEMaterialPointData::Update`
(`FECore/FEMaterialPoint.cpp`) moves the converged values to "previous" at the start of the next time
step, and `Stress` reads the previous values and writes the current ones in place
(`FEViscoElasticMaterial::Stress`, `FEViscoElasticMaterialPoint::Update`,
`FEBioMech/FEViscoElasticMaterial.cpp`).

**Here** a model with history is a pure function,
`update(F, g, p, committed, dt) -> (sigma, c, trial)` for solids (`materials/history.py`) and
`update(strain, p, committed) -> (stress, tangent, trial)` for uniaxial laws
(`materials/uniaxial.py`), with c the consistent tangent. Within a time step every evaluation starts
from the same committed array and writes the trial one. On convergence the domain gives the State
the pair (history it started from, history it ended with, `State.history`), makes the trial the
committed array and takes a new trial; a cut step leaves the committed array (NT8;
`elements/point_history.py`, `elements/brick_domain.py`). A converged State can be evaluated again
on its own, and the restart record carries the history ([restart.md](restart.md), section 3).

**Carried by:** the hex8, penta6 and shell kernels (FEBio's `viscoelastic`, the first law with
history, NT3); trusses (`superelastic truss`); the fibers of a beam section (`superelastic beam`).
**Refused:** a law with history on tet4, which the dedicated kernel carries but which has no
comparison with FEBio (`compiled.py`; `warp.fem` refuses it too), and on springs (`line2.py`); alpha_f = 1/2 with history; the adjoint or forward sensitivity of one state, and
`equilibrate`, with a part with history.

**For the tape** (`materials/history.py`): the trial vector is built new, never by copying the
committed one and writing a component, which gives wrong reverse-mode gradients without warning; no
sum carried through a loop of more than 16 passes, which Warp does not unroll; double precision.

## 5. The adjoint of a path-dependent run

### 5.1 Equations

Step n solves R_n(u_n; q_{n-1}, s_{n-1}, p) = 0 and then sets q_n = Q_n(u_n; q_{n-1}, p): the
residual reads the committed history, since the update solves the local problem inside itself. The
reverse sweep gains q_bar, the sensitivity of the output to the history in hand, and passes it
through static steps too. The equations, after Michaleris, Tortorelli and Vidal (1994), are in
[sensitivity.md](sensitivity.md), sections 7 and 14, and in `sensitivity/over_steps.py`. K_n is the exact
tangent with the consistent tangent of the update in it.

### 5.2 In Warp

One tape per step (kinematics, update, residual), run backward twice: seeded with q_bar_n at the
trial history, then, after the transpose solve, with lam_n at the residual (NT9). Newton iterations
are not recorded. The forward sweep carries dq_n by differences (`sensitivity/forward.py`).

### 5.3 Every parameter the same way

| Parameter | Use | What it needs beyond the sweep |
| --- | --- | --- |
| Vessel material parameters, prestretch F0 | (a) | Nothing; the sweep still carries the frame's q_bar, since the vessel moves the frame's history through the displacements |
| Loads, crimp depth | all | Nothing |
| Nitinol constants | (c) | Nothing; care at the switches (5.5) |
| Truss areas, rest lengths, anchors; beam section, wire radius, release factor | (b) | Built: parameter arrays with gradients ([beams.md](beams.md), section 12) |
| Reference coordinates of a frame, solid or beam | (b) | Built for a static, elastic beam ([sensitivity.md](sensitivity.md), section 9); independent of history (stage 9) |

### 5.4 What makes the law differentiable

- **An exact consistent tangent** (Simo and Taylor 1985), checked against differences and the tape.
- **No iteration on the tape.** Both laws are closed forms; a local iteration would run off the tape
  with an adjoint from the implicit function theorem, carried as a custom adjoint, as
  `materials/spectral.py` carries its closed-form one.
- **Branches by `wp.where` on candidates**, with the denominators of branches not taken replaced by
  1, and the new state built by a constructor.
- **The active set held at the converged state**: the tape replays the branch the forward update
  took, so the gradient is that of the path taken (S3 of [sensitivity.md](sensitivity.md)).

### 5.5 Where the derivative is one-sided

At a switch the derivative is that of the branch the forward run chose; a central difference across
it disagrees by an amount that shrinks with its step.

| Switch | When a point is on it | Branch taken |
| --- | --- | --- |
| Start of a transformation | The stress is at a start value | Elastic |
| Saturation | The fraction reaches 0 or 1 in the step | The saturated value, elastic tangent |
| Load reversal | The strain increment changes sign | That of the new direction |
| Neutral loading | A point on a plateau whose strain did not change: a frame at rest | Round-off decides; stress and state are continuous. The reverse sweep replays one branch and is right. The forward sweep differences on two sides, so it checks for a kink and refuses (`_require_smooth`) |

`tests/test_truss_history.py` (`Switches`) shows each case. A smoothed law is NT5.

### 5.6 Contact, storage, and the cheaper route

**Contact** of frame and vessel: the smooth edge-to-surface potential or `edge-to-surface
sliding` ([beams.md](beams.md), section 12), pairs held (S3); friction has no gradient.
**Storage:** every converged state's history, beside u, v and a; checkpointing is S7.

**The cheaper route, not built.** A superelastic law is path-independent along a branch. If the
state at the end of the crimp, q_c, does not depend on the unknowns, every point then unloads
without reversing, and the final state is at rest, the gradient is the static adjoint at the final
state with the committed history set to q_c (with the history of the step before, a frame at rest
shows its elastic tangent everywhere). It holds for vessel parameters and loads after the crimp,
one quasi-static or damped release, and outputs of the final state; not for frame shape, nitinol
constants, crimp depth, an overshooting release or a pressure cycle. Its check is one residual
evaluation: the final displacements in one step from q_c give a zero residual if the path was
monotonic (NT2).

## 6. The inverse problem of use (a), as an outline

What the design must not close off; nothing here is drawn from patient data.

| Element | What it is | What it asks of the code |
| --- | --- | --- |
| Observations | Frame positions or diameters after deployment | Outputs of the final State; a distance to a surface for an image (H3 of [sensitivity.md](sensitivity.md)) |
| Unknowns | A vessel stiffness scale, perhaps by region; a prestretch | Parameters by region; by element once G4 is answered |
| Known | Frame geometry, nitinol constants at body temperature, crimp diameter, vessel shape | |
| Objective | Squared position differences, with a prior | `levenberg_marquardt` (`sensitivity/fit.py`), its Jacobian from the reverse sweep, since the forward one refuses at switches |

**One deployment identifies** one point of the vessel's force against diameter at each level: a
stiffness scale, not the constants of a nonlinear wall law, nor stiffness apart from thickness or
prestretch. So the fit takes one scale per region, the rest as priors; the ring's shape measures one
number ([beams.md](beams.md), section 13.5). A frame on its plateau is the favorable case.

**A second observation** adds the nonlinearity (a second size or a sizing balloon: two runs,
shared parameters), the tangent stiffness (diameters at two pressures; the frame reloads, so the
history sweep is needed), or regional stiffness.

## 7. Verification without FEBio

### 7.1 Which label a piece carries (NT10)

| Label | What it takes | What can reach it |
| --- | --- | --- |
| **Verified against FEBio** | The same input run by the pinned FEBio, at a stated tolerance | History at the integration points, on `viscoelastic`; the fiber section in its linear range, through `linear-beam` |
| **Verified against exact solutions of the published law; no FEBio equivalent** | Each line of the update beside an equation of its source, agreement with exact solutions the code did not produce, and every consistency check; or an independent implementation of the same law | The update at a point on the paths the exact solutions cover; a section in pure bending |
| **Unverified: no FEBio equivalent**, with the checks that passed | Anything less | The law in an element under contact; every gradient, naming its difference check (A7) |

Consistency checks are needed for every label and lift none; agreement with another law is
plausibility, with experiments validation.

### 7.2 Checks

From first principles: the closed-form uniaxial response and loop; tension against compression;
pure bending against the law integrated over the same fibers; the tangent against differences; step
refinement (exact along a branch for these laws); gradients against central differences of whole
runs, and the forward sweep against the reverse one. From the literature: the papers' discrete
equations as residuals, on their constants for an NDC wire; the seven points of the uniaxial-strain
exact solution of Aycock, Rebelo and Craven (2024); the rectangular section in pure bending of
Auricchio and Sacco's beam paper, its peak and unloading plateau read from a figure.

### 7.3 What is published in the open

No open code was found with the same law: simcoon (GPL-3.0) has a different SMA law, a plausibility
check at most; it was found by search, not installed or run, and its code is not to be copied in; none was found in MOOSE, MFront/TFEL,
Code_Aster or FEniCS-based codes, which proves nothing. For constants and validation, the
"Roundrobin SMA modeling" wire data (Sittner et al. 2009) and the tube tests of Reedlunn et al.
(2014) are the first to try; neither was downloaded. Datasets found by search, not downloaded:
Zenodo record 15396379 (tensile tests of NiTi) and Mendeley Data rsfg5474tr (superelastic tubes in
axial and torsional loading). Plateaus against temperature: Pelton, DiCello and Miyazaki (2000).
Moment-curvature relations of pseudoelastic beams, for shape and not digits: Atanackovic and
Achenbach (1989), Rejzner, Lexcellent and Raniecki (2002), Mirzaeifar et al. (2013). Device
simulations with a law of this family: Petrini et al. (2005), Kleinstreuer et al. (2008). No open stent benchmark with geometry,
constants and radial force as data was found.

### 7.4 What this leaves unverified

The law at a point reaches the second label on uniaxial paths; the frame in contact and every
gradient stay "unverified".

## 8. Staged plan

Stages 1 to 3 contain no nitinol and serve any law with history.

| # | Piece | As built, and its tests |
| --- | --- | --- |
| 1 | History at integration points, first on FEBio's `viscoelastic` | Built (section 4); against FEBio on five generated inputs, one with cut time steps, and the suite's `ma06` |
| 2 | The history adjoint in `run_gradient` | Built; against differences of whole runs, static, dynamic, through cut steps |
| 3 | History in the forward sweep (`run_sensitivity`) | Built; refuses at a switch (5.5) and across a restart ([restart.md](restart.md), R12) |
| 4 | The uniaxial law on trusses (`superelastic truss`) | Built; a loop is the law's own integration; both sweeps on a three-bar truss |
| 5 | The law beside its papers | Built for the uniaxial laws (section 3); no measured curve |
| 6 | The three-dimensional law at a point | Not built |
| 7 | That law in hex8, then tet4 | Not built; tet4 carries history on the dedicated kernel and waits for a comparison with FEBio |
| 8 | Use (a) on a generated public example | Built with beams in its smallest form, as B4 |
| 9 | Shape: reference coordinates of a solid or a beam as a parameter | Static, elastic beams only; independent of 1 to 8 |

### 8.1 The order for beams

Beams first (NT1): wire frames and braided meshes of self-expanding valves and septal occluders,
round wire first and rectangular struts second. Stages 6 and 7 wait behind these pieces.

| # | Piece | As built |
| --- | --- | --- |
| B1 | A fiber-integrated section in FEBio's `linear-beam`, forward only (`superelastic beam`) | `linear-beam` to round-off while no fiber transforms; pure bending against the law over the same fibers; FEBio's two-node element needs a fine mesh with it ([beams.md](beams.md), section 11) |
| B2 | A beam with gradients (`invariant-beam`, NT4, BM2) | [beams.md](beams.md), section 12 |
| B3 | B1 on B2, in the reverse sweep | Pure bending exact on 4 elements; gradients for the law, the section and the loads against differences of runs, static and dynamic; the forward sweep agrees or refuses |
| B4 | A superelastic ring released into a vessel | The gradient of its deployed radius through the history ([beams.md](beams.md), section 13.1); the vessel's modulus recovered by the fit (its section 13.5) |

**The crimp.** A frame is crimped by a prescribed displacement computed from its geometry (an axis
and a target radius), with no contact in the crimp step; the tool that writes it is not built
(section 10). The ring tests crimp by radial forces or by the `rigid cylinder` ([beams.md](beams.md),
section 13.6), and the inputs of projects 136 and 152 by contact with two tubes: reference tests only.

Next: the frame generator and the steps after it, T3 to T8 of [beams.md](beams.md), section 13.4.
The effective-modulus level on a beam and a section from a wire radius are in its section 12.
A low-fidelity level beside the fiber section waits on its cost on a whole device.

## 9. Decision points

Each was taken for the first version and stays open to review.

| Id | Question | Decision | Decides |
| --- | --- | --- | --- |
| NT1 | First target: a solid frame or a wire frame as beams | Beams: "superelastic beams are what we are most likely to use" | MJ |
| NT2 | The cheaper route of 5.6: a result, or a check of the history sweep | Both, with its test saying when it may be used. Not built | MJ |
| NT3 | Which history law proves the foundation | FEBio's `viscoelastic`: smooth, in the suite, checkable against FEBio | MJ, Steve |
| NT4 | A fiber section and a beam form with gradients | Built, as two additions past FEBio (B1 to B3; BM2 of [beams.md](beams.md)) | MJ, Jeff |
| NT5 | A smoothed law for fits that cross a switch | Not until a fit shows the need | MJ |
| NT6 | Kinetics, moduli, asymmetry | Linear kinetics, two moduli, asymmetry by parameters that default to none | MJ |
| NT7 | Would FEBio want a superelastic material, and under what names | To ask; until then names follow the papers | Jeff, Steve |
| NT8 | Where history lives | The domain keeps committed and trial arrays; each State holds its pair (S11 of [sensitivity.md](sensitivity.md)); this also answers BM1 of [beams.md](beams.md) | Warp team, Steve |
| NT9 | Two reverse passes over one tape per step: intended use, and as cheap as one pass each | Used; the cost against one pass is not measured. As G3 of [sensitivity.md](sensitivity.md) | Warp team |
| NT10 | The labels of 7.1 | Three labels; consistency checks alone never lift "unverified" | MJ, Steve |

## 10. Not built

- The prescribed-displacement crimp tool from a frame's geometry (8.1).
- The three-dimensional law and its elements (stages 6, 7); tet4 history.
- Shape of a solid frame (stage 9); the frame generator (T3 of [beams.md](beams.md), section 13.4).
- The cheaper route of 5.6; the initial history as a parameter; outputs of a history part's stress
  in `output_jacobian`; checkpointing of stored histories.
- Exponential kinetics; temperature dependence (a field the law reads, no heat equation); permanent
  set; a tensor internal variable; a smoothed law (NT5).
- Constants of a device alloy and a measured curve. Wanted from the user: a uniaxial loop of a device
  material at body temperature, public or publishable; what a deployment gives as observations (no
  patient data); a word on NT10 and on any decision of section 9.

## 11. References

Checked through OpenAlex.

- Auricchio F, Taylor RL, Lubliner J. Comput Methods Appl Mech Engrg 146 (1997) 281-312. [doi:10.1016/s0045-7825(96)01232-7](https://doi.org/10.1016/s0045-7825(96)01232-7)
- Auricchio F, Taylor RL. Comput Methods Appl Mech Engrg 143 (1997) 175-194. [doi:10.1016/s0045-7825(96)01147-4](https://doi.org/10.1016/s0045-7825(96)01147-4)
- Auricchio F, Sacco E. Int J Non-Linear Mech 32 (1997) 1101-1114. [doi:10.1016/s0020-7462(96)00130-8](https://doi.org/10.1016/s0020-7462(96)00130-8)
- Auricchio F, Sacco E. J Intell Mater Syst Struct 8 (1997) 489-501. [doi:10.1177/1045389x9700800602](https://doi.org/10.1177/1045389x9700800602)
- Souza AC, Mamiya EN, Zouain N. Eur J Mech A/Solids 17 (1998) 789-806. [doi:10.1016/s0997-7538(98)80005-3](https://doi.org/10.1016/s0997-7538(98)80005-3)
- Auricchio F, Petrini L. Int J Numer Methods Engrg 61 (2004) 807-836. [doi:10.1002/nme.1086](https://doi.org/10.1002/nme.1086)
- Michaleris P, Tortorelli DA, Vidal CA. Int J Numer Methods Engrg 37 (1994) 2471-2499. [doi:10.1002/nme.1620371408](https://doi.org/10.1002/nme.1620371408)
- Simo JC, Taylor RL. Comput Methods Appl Mech Engrg 48 (1985) 101-118. [doi:10.1016/s0045-7825(85)90054-4](https://doi.org/10.1016/s0045-7825(85)90054-4)
- Aycock K, Rebelo N, Craven B. Adv Eng Softw 191 (2024) 103609. [doi:10.1016/j.advengsoft.2024.103609](https://doi.org/10.1016/j.advengsoft.2024.103609); [arXiv:2305.19191](https://arxiv.org/abs/2305.19191)
- Sittner P, Heller L, Pilch J, et al. Roundrobin SMA modeling. ESOMAT 2009. [doi:10.1051/esomat/200908001](https://doi.org/10.1051/esomat/200908001)
- Reedlunn B, Churchill CB, Nelson EE, Shaw JA, Daly SH. J Mech Phys Solids (2014). [doi:10.1016/j.jmps.2012.12.012](https://doi.org/10.1016/j.jmps.2012.12.012)
- Pelton AR, DiCello JA, Miyazaki S. Minimally Invasive Therapy and Allied Technologies (2000). [doi:10.3109/13645700009063057](https://doi.org/10.3109/13645700009063057)
- Petrini L, Migliavacca F, Massarotti P, Schievano S, Dubini G, Auricchio F. J Biomech Eng (2005). [doi:10.1115/1.1934203](https://doi.org/10.1115/1.1934203)
- Kleinstreuer C, Li Z, Basciano CA, Seelecke S, Farber MA. J Biomech (2008). [doi:10.1016/j.jbiomech.2008.05.032](https://doi.org/10.1016/j.jbiomech.2008.05.032)
- Atanackovic TM, Achenbach M. Continuum Mech Thermodyn (1989). [doi:10.1007/bf01125887](https://doi.org/10.1007/bf01125887)
- Rejzner J, Lexcellent C, Raniecki B. Int J Mech Sci (2002). [doi:10.1016/s0020-7403(02)00011-5](https://doi.org/10.1016/s0020-7403(02)00011-5)
- Mirzaeifar R, DesRoches R, Yavari A, Gall K. Int J Solids Struct (2013). [doi:10.1016/j.ijsolstr.2013.01.035](https://doi.org/10.1016/j.ijsolstr.2013.01.035)

## 12. Tests

| File | What it holds | Reference |
| --- | --- | --- |
| `tests/test_viscoelastic.py`, `tests/test_febio_suite.py` | Stage 1: stress and tangent, blocks, cut steps, restart, refusals; `ma06` | FEBio 4.13.0 |
| `tests/test_history_adjoint.py` | Both sweeps through history; restarts refused | Differences of runs |
| `tests/test_material_architecture.py` | Tape gradient through a strain history at a point; the level 1 frame material | Differences; the open inputs |
| `tests/test_superelastic_against_paper.py` | Both laws against their papers and Aycock, Rebelo and Craven; the section in bending | Published equations and values |
| `tests/test_truss_history.py` | `superelastic truss` in a run and both sweeps; the switches | The law's own integration; differences |
| `tests/test_fiber_beam.py` | B1 | `linear-beam` (held against FEBio); the law over fibers |
| `tests/test_invariant_beam_fibers.py` | B3 | The linear section; differences of runs |
| `tests/test_ring_in_tube.py`, `tests/test_ring_inverse.py`, `tests/test_rigid_cylinder.py` | B4, the fit, the reference crimps | Differences of runs; the model's own shape |
| `tests/test_invariant_beam.py`, `tests/test_beam_curves.py` | B2; release factor and round wire | FEBio 4.13.0 on the beam inputs; FEBio's STEP-curve form; differences |
