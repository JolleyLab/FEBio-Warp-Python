# Material models

How a FEBio material becomes one Warp kernel, and the models built. Code:
`src/febio_warp/materials/`. It leans on [elements.md](elements.md) (the domains, the three-field
solid), [trusses_and_springs.md](trusses_and_springs.md) (uniaxial laws), [nitinol.md](nitinol.md)
(the superelastic law) and [prestrain_constraints.md](prestrain_constraints.md). The form and its
rules are in [README.md](README.md#the-form-of-a-note).

## 1. Summary

- **FEBio's structure, composed before compilation.** Typed parameters with FEBio's ranges, axes and
  fibers as separate properties, mixtures, the uncoupled split, prestrain and history follow FEBio,
  but each material tree is composed in Python when the kernel is built: one kernel, no branch on
  material type (T1).
- **One binding,** `bind_material` (`materials/febio.py`), for compile, the coverage report and the
  tests. What it cannot run it reports under FEBio's name, and that part does not run.
- **Built:** 21 FEBio solid types, the wrappers `viscoelastic`, `prestrain elastic` and
  `uncoupled prestrain elastic`, and both kinds of solid mixture (section 3.5).
- **Held** to FEBio's source in closed form, to FEBio runs, and to its own derivatives and tape
  gradients (section 6). Where FEBio's tangent or energy is not the derivative the adjoint needs, the
  derivative is kept (section 4).
- **Refused,** among others named below: an uncoupled material on `elastic-shell`, `uncoupled
  viscoelastic`, history on tet4 or the three-field solid, per-element axes on a mixture.

## 2. How it runs

```mermaid
flowchart TB
    feb(["FEBio material"]) --> bind["bind_material<br/>issues by FEBio name"]
    bind --> p["Float parameters p<br/>differentiable"]
    bind --> opt["Options<br/>select code"]
    bind --> g["Geometry g<br/>mat_axis, fiber, F0"]
    opt --> compose["Composition in Python"]
    compose --> kernel["One kernel per material tree"]
    p --> kernel
    g --> kernel
    kernel --> j{"J > 0 and finite?"}
    j -- no --> fail["status code, zeros;<br/>time step cut"]
    j -- yes --> out["Cauchy stress, 6x6,<br/>trial history"]
    out --> elem["Elements, warp.fem, MFEM exchange"]
```

## 3. Design

### 3.1 A model

A model (`model.py`, `MaterialModel`) is a set of pure Warp functions of the deformation gradient
`F`, a geometry vector `g` with named fields the model declares (`mat_axis`, nine numbers; `fiber`,
three), the float parameters `p` by FEBio tag, and, with history, the committed state. It returns
what a FEBio material returns in the current configuration (updated Lagrangian with Cauchy stress,
as Jeff Weiss advised): `energy`, `cauchy`, `spatial_tangent_action` (c : d), and optionally
`stress_and_tangent`, both at once with the 6x6 in FEBio's `tens4ds` order (`voigt.py` has
helpers for FEBio's `dyad1s` and `dyad4s`). One pass is several times cheaper than six actions
([finding](../../findings/2026-11-25_tangent-one-pass-and-assembly-routes.md)); the action stays for
matrix-free use, and the checks compare the two. First Piola stress and its action are on every
model. The functions are generic in the float type. A vector component is written once, or its
adjoint is wrong (`examples/material_interface/warp_component_write_gradient.py`).

**Parameters.** Floats sit in an array by region or element, which mapped parameters and gradients
work on. It holds the values of the input. A load curve (`lc`; `schedule.py`, with FEBio's STEP
rule, the value of the first point whose time is greater than t) is a factor beside it: at every
update a kernel writes values times curve to the array the material kernels read
(`elements/material_curves.py`). `ParamRange` mirrors
`FE_RANGE`, `FE_RANGE_NOT_EQUAL` included (Ogden's exponents); `param_checks` holds FEBio's
`Validate()` tests across parameters (Fung: v12 <= sqrt(E1 / E2), and companions); `param_defaults`
holds FEBio's constructor values (Ogden, Yeoh, Arruda-Boyce `N`, the fibers, trans-iso
Mooney-Rivlin, `g0`), and the binding sets prestrain `ramp` 1 and a child `k` of an uncoupled mixture
0; any other missing parameter is reported. Integer, boolean and enumeration
parameters select code and are fixed at build (T3). Density is on the `Material`, in no kernel.

**Geometry,** evaluated once at setup (`geometry.py`). `mat_axis` of type `vector` is built as
`FEMat3dVectorMap` does. A fiber is n0 = Q f: f from `<fiber>` of type `vector`, `angles` or
`local` (node n1 to n2 of each element, `FELocalVectorGenerator`), Q the frame it sits in. FEBio
refuses `mat_axis` on a fiber material and so does the binding: Q comes from the mixture or the
element (T2).

**Gradient.** `p`, `F` and `g` carry tape gradients; options none.

### 3.2 Composition

- **`solid mixture`** (`compose.py`, `FEElasticMixture`): the sum of the children, labelled
  `solid[0]`, `solid[1]`, ..., each reading its own slice of `p` and `g`. Mixtures nest. The
  mixture's own `mat_axis` Qp composes with each solid's as Qp Q (`FEMaterial::GetLocalCS`).
  Refused: fewer than two solids. Not built: per-child weights (FEBio's default 1) and children
  with history.
- **`uncoupled solid mixture`** (`FEUncoupledElasticMixture`): the sum of the deviatoric parts, with
  its own `k` and `pressure_model`; a child's `k` is carried and read by nothing, as in FEBio. A
  coupled child, which FEBio adds whole, is refused.
- **`prestrain elastic`** and **`viscoelastic`** wrap one child (sections 3.6, 3.7).

### 3.3 Failure inside a kernel

FEBio throws `NegativeJacobian` and cuts the time step. A kernel cannot throw, so it writes one
status code per point (`status.py`): J is checked before the material is called, a non-finite
result is reported and zeroed, and the host reads the worst status after the launch and cuts the
step. Non-finite is treated as a negative Jacobian because FEBio retries on
`NANInResidualDetected` and `NANInSolutionDetected` too (`FECore/FEAnalysis.cpp`).

### 3.4 Uncoupled materials and the pressure model

An uncoupled model supplies its deviatoric functions; `volumetric.py` gives U, U' and U'' for
FEBio's four pressure models, and the three-field solid combines them ([elements.md](elements.md),
section 6). Coupled models are the default; uncoupled ones are for near incompressibility on a
multi-field element (Jeff Weiss).

On shells an uncoupled material runs on `three-field-shell` ([elements.md](elements.md), E7) where
the `ShellDomain` names it and on quad4 without a type, FEBio's default there. On `elastic-shell`,
FEBio's tri3 default, FEBio takes U'(J) at each point, which locks: refused
([open_questions.md](open_questions.md), question 34), as is `three-field-shell` in a dynamic step.

**`pressure_model` (AD1).** At `e4df3f8` an enum parameter of `FEUncoupledMaterial`
(`FEBioMech/FEUncoupledMaterial.cpp`): "default", "NIKE3D", "Abaqus", "Abaqus (GOH)", or 0 to 3
(`FEFileSection::parseEnumParam`); the base constructor sets 0, `FEHolzapfelGasserOgden`'s 3, and the
input replaces it. Read here for every uncoupled model, mixture and prestrain wrapper
(`_with_pressure_model`); a model with another value is a copy named `__pressure_model_<index>`,
since domains keep kernels by name. Other values are refused.

### 3.5 The library

| FEBio type | File in `models/` | Notes |
| --- | --- | --- |
| `neo-Hookean`, `isotropic elastic` | `neo_hookean.py`, `isotropic_elastic.py` | |
| `isotropic Lee-Sacks` | `lee_sacks_isotropic.py` | `tangent_scale` (4.2); ranges (T4) |
| `HGO unconstrained`, `Holzapfel-Gasser-Ogden` | `hgo_unconstrained.py`, `hgo_uncoupled.py` | energy at k2 = 0 (T5); fiber switch (4.3) |
| `Ogden unconstrained`, `Ogden` | `ogden.py` | six terms; eigenvalues (4.1); for patches (Kizilski et al., Ann Biomed Eng 2025, [doi:10.1007/s10439-025-03870-4](https://doi.org/10.1007/s10439-025-03870-4)) |
| `Fung-ortho-compressible`, `Fung orthotropic` | `fung_orthotropic.py` | `Validate()` checks; patches with distinct circumferential and axial responses (Kizilski et al.) |
| `Mooney-Rivlin`, `coupled Mooney-Rivlin`, `Veronda-Westmann`, `coupled Veronda-Westmann`, `Arruda-Boyce`, `Yeoh` | `mooney_rivlin.py`, `veronda_westmann.py`, `arruda_boyce.py`, `yeoh.py` | uncoupled forms share `invariant_dev_stress_and_tangent`; Yeoh (4.1) |
| `fiber-exp-pow`, `fiber-pow-linear`, and `-uncoupled` | `fiber.py` | in a mixture |
| `trans iso Mooney-Rivlin`, `coupled trans-iso Mooney-Rivlin` | `trans_iso_mooney_rivlin.py` | fiber energy (4.1) |

**Fibers.** FEBio's switch: `fiber-exp-pow` adds stress and tangent at In - lam0^2 >= machine
epsilon and energy at >= 0, so with mu > 0 the stress jumps there, and with beta = 2 the tangent
too; the uncoupled form switches at In~ = 1. Nothing is smoothed. **Trans-iso Mooney-Rivlin** adds
one fiber with an exponential toe and a linear continuation (`FEFiberExpLinearUC`,
`FECoupledTransIsoMooneyRivlin`); the coupled class applies no axes to its fiber, as in FEBio; with
c3 = 0 the uncoupled form takes FEBio's substitute; `<active_contraction>` is not read.

**Nitinol, effective modulus** (`models/nitinol.py`): an elastic model with a STEP curve on E, as in
the published valve-frame model (Zelonis et al., arXiv 2507.06337). The open files 3598 to 3603 of
project 136 of the FEBio model repository settle what the paper leaves unclear: `isotropic elastic`, E = 4.0e7,
v = 0.33, density 6.45e-6, the curve through (0.998063, 1) and (1, 0.75). The superelastic law is in
[nitinol.md](nitinol.md).

**Not built:** `Arruda-Boyce unconstrained`; other fiber laws (`fiber-exp-linear`, `fiber-NH`, ...);
`continuous fiber distribution`; damage; `uncoupled viscoelastic`; anisotropic Lee-Sacks; the
membrane materials (in no suite input, read by no FEBio domain we found). Fluid, biphasic, reactive
and growth models stay in FEBio.

### 3.6 History at the integration points

**The contract** (`history.py`, `HistoryModel`): `update(F, g, p, committed, dt) -> (sigma, c,
trial)`, with c the consistent tangent. FEBio writes point data in place inside `Stress`; here
nothing is, so the update runs in parallel, a converged State can be evaluated again, and a tape
follows d(sigma)/d(committed). The uniaxial laws share the contract (`uniaxial.py`).

**In the element** (`elements/brick_domain.py`: hex8, penta6, quad4 and tri3 shells): a committed
and a trial array per point. Every iterate reads the committed one; `Term.commit` at a converged
time step makes the trial committed, and a cut time step leaves it alone. FEBio copies current to
previous at the start of the next time step (`FEMaterialPointData::Update`); every evaluation sees
the same values. A State holds the history its time step started from and ended with
(`State.history`); `State.at(u)` keeps it, and the restart record carries it.

**`viscoelastic`** (`FEViscoElasticMaterial::Stress`): S = g0 Se + sum g_i H_i,
H_i = exp(-dt / t_i) Hp_i + h_i (Se - Sep), h_i = (1 - exp(-dt / t_i)) / (dt / t_i), around a
coupled child without history; the tangent is the child's times g0 + sum g_i h_i, the exact
derivative. Terms run to the last nonzero coefficient; a time step of size zero gives zero stress,
as in FEBio. `g0`, `g_i` or `t_i` given as a map is refused.

**Refused:** history on tet4 (no FEBio comparison yet), on `warp.fem`, on the three-field solid
(hence no `uncoupled viscoelastic`), in a dynamic step with alpha_f = 1/2 (its stress correction
needs a strain energy), and in `equilibrate` (the solve would be a time step of no given size).

**Gradient.** The reverse and forward sweeps over a run carry the history
([sensitivity.md](sensitivity.md), section 7); the adjoint of one state alone refuses such a part.

### 3.7 Prestrain

`prestrain elastic` and `uncoupled prestrain elastic` (`prestrain.py`; `FEPrestrainElastic`,
`FEPreStrainUncoupledElastic`) evaluate the child under `<elastic>` at F Fp, composed when the
kernel is compiled, around any solid model.

- **`prestrain gradient`** (`FEConstPrestrainGradient`): Fp = (1 - ramp) I + ramp F0; `ramp` a
  float parameter, F0 a geometry field: the identity, nine numbers, or one matrix per element
  (`<ElementData data_type="mat3">`).
- **`in-situ stretch`** (`FEInSituStretchGradient`): Fp = lam A + li (I - A), A = a (x) a with a
  the child's fiber, li = 1 / sqrt(lam) when isochoric; built per element as F0 with ramp 1.
- **Uncoupled:** the child's deviatoric stress at F Fp, plus the wrapper's own k and pressure model
  at the J of F, as `FEUncoupledMaterial` adds it.
- **Density:** FEBio divides it by det Fp. The mass here is not divided, so with inertia or a body
  force on the part a prestrain that changes volume is refused: by F0, constant or a map, at any
  ramp of a curve, or by a constraint (`prestrain`; `in-situ stretch` with `isochoric` 0). Without
  them the density is not used.
- **Energy:** FEBio defines none; here the child's at F Fp divided by det Fp, of which the stress is
  the derivative.

F0 from a flat template is A24 of [beyond_febio.md](beyond_febio.md). **Gradient:** the ramp, the
child's parameters, F and F0 (A26).

### 3.8 Per-element material axes

**`<ElementData type="mat_axis">`.** At `e4df3f8` FEBio reads it in
`FEBioMeshDataSection4::ParseMaterialAxes`: each row `<e lid="i">` gives `a` and `d`, and the frame
is `mat3d(a, d)`: e1 = a, e3 = a x d, e2 = e3 x e1, normalized. If the part's material has the
property `mat_axis` (`Holzapfel-Gasser-Ogden` and `HGO unconstrained` do), the frames become a map
set as its `mat_axis`, replacing one the material gave; otherwise no material reads them. Here
`element_axes` builds one frame per element into the domain's geometry rows, which the kernels read
as `geom[e]`; for an isotropic material the record is reported as having no effect. Refused: rows
missing (FEBio leaves those frames zero); the `generator` form and `format="mat_points"`; a set that
is not a part; vectors that give no frame; a mixture.

**On shells** FEBio uses each frame as it is at every point of both faces: neither
`FEElasticShellDomain` nor `FESSIShellDomain` turns it into the shell's plane. Here the same.

**`<mat_axis type="local">` (AD2).** `FEMat3dLocalElementMap` (`FECore/FEMat3dValuator.cpp`): three
node numbers from 1; all zero or less give 1, 2, 4, and a third zero or less takes the second. In
reference positions: a = x(n2) - x(n1); d = x(n3) - x(n1), or (0, 1, 0) when n3 is n2 (then
(1, 0, 0) if |d . a| > 0.999); c = a x d, b = c x a; the normalized columns a, b, c. Here
`local_element_axes`, per part (`element_maps`). Refused: a node number past the element's nodes,
nodes on one line, the type inside a mixture or wrapper, and a material on a second part without the
record of the first, where FEBio's map has no values. A record on the part replaces the local axes,
as in FEBio.

**Gradient.** None with respect to a per-element frame; parameter gradients hold with frames in
place.

### 3.9 Single precision

The reference tier runs in FP64. FP32 serves soft tissue at finite strain, not stiff parts at small
strain with large rotation, such as a nitinol frame meshed with solids
([finding](../../findings/2026-11-25_single-precision-small-strain.md); T11).

### 3.10 Consumers

Element kernels take the stress and the 6x6. `warp.fem` integrands call the same functions with no
adapter, through first Piola stress and the action. The MFEM exchange (`exchange.py`) writes stress
and the 6x6 into caller-owned memory; its volumetric energies match the FEBio-MFEM plugin's `QUAD`
(FEBio `Abaqus`) and `ST91` (`NIKE3D`, `Abaqus (GOH)`). The MFEM-side shim is not written and the GPU
pointer path has not been run (T9).

## 4. Differences from FEBio

### 4.1 Where the derivative is kept

- **`Yeoh`'s tangent** ([deviations.md](deviations.md), row 8i). `FEYeoh::DevTangent` starts from
  (2 W11 / J) dyad1s(b~), where the derivative of `FEYeoh::DevStress` has 4 W11 / J, as
  `FEMooneyRivlin`, `FEVerondaWestmann` and `FEArrudaBoyce` have. The model keeps the derivative.
  FEBio's logged tangent equals it plus exactly that difference (`mp_yeoh_uniaxial`,
  `mp_yeoh_general`); the stress is FEBio's. A run with c2 to c6 not all zero can take other
  iterations and converges to the same.
- **`Ogden`'s eigenvalues** (row 8h). FEBio sets two eigenvalues of b equal when closer than 1e-12
  (`FEOgdenMaterial::EigenValues`). Here the tangent takes its branch on the corrected values, and
  stress and energy use the computed ones, since a corrected value sends the adjoint of one
  principal stress to another eigenvalue. The stress goes through `spectral_apply` (`spectral.py`),
  whose closed-form adjoint (Daleckii and Krein) is exact at equal stretches, the undeformed and
  every equibiaxial state, where a tape through `wp.eig3` loses a term.
- **The trans-iso fiber energy** (row 8j): the integral of the fiber stress, a 32-point
  Gauss-Legendre rule over the toe and closed form beyond, continuous at `lam_max`, where FEBio's
  coupled class jumps. No stress depends on it. The rule is two loops of 16: Warp unrolls up to 16
  passes, and a sum through a loop not unrolled has no correct adjoint.
- **HGO's energy at k2 = 0** (T5). `FEHolzapfelUnconstrained` allows k2 = 0 and divides by it in
  the energy; here (k1/2) E^2 f(k2 E^2), f(x) = (exp(x) - 1) / x, finite with a correct derivative.
- **Lee-Sacks ranges** (T4): FEBio declares none; here c0, c1, c2, k >= 0.

### 4.2 T14 as built

The model keeps the exact tangent. A model whose FEBio counterpart has `tangent_scale` gives
`newton_tangent_correction(F, g, p, tangent_scale)`, what the setting adds for Newton: for isotropic
Lee-Sacks, where c0 enters the tangent in one term (`FEIsotropicLeeSacks::Tangent`),
dyad4s(I) 2 c0 (tangent_scale - 1) / J. The brick domain (hex8, penta6, tet4, the shells) adds it to
Newton's tangent when `apply_tangent_scale` is set, and `linearize(exact=True)` never has it.
`build_system` sets the flag with `material_tangent="febio"`, the default
([deviations.md](deviations.md), row 3); `"exact"` leaves it out. Solids through `warp.fem` never
apply it, and the coverage report says so wherever it is not applied. On `sh_lee_sacks_pressure`
the setting costs iterations; FEBio's counts under full Newton and BFGS are in
`tests/test_tangent_scale.py`.

### 4.3 The HGO fiber switch at the reference state (AF5)

FEBio adds a family's stress and tangent where E = kappa (I1~ - 3) + (1 - 3 kappa)(I4~ - 1) >= 0
(`FEHolzapfelGasserOgden::DevTangent`; `FEHolzapfelUnconstrained` the same), and so does
`hgo_uncoupled.py`. The tangent term does not vanish at E = 0, and at zero displacement in a
distorted element E is about 1e-16 of either sign, so each device's rounding picks the branch per
point. The first iterates from the reference state then differ from FEBio's and between CPU and GPU,
by at most one iteration in the cases held; converged states agree. Matching FEBio would take its
arithmetic bit for bit, so it is left
([finding](../../findings/2026-12-06_hgo-fiber-switch-first-iterates.md)); `tests/test_local_axes.py`
holds the counts per device, with kappa 0.1, since near 1/3 the frame hardly matters.

## 5. Standing measurements

| Setting | Value | Input | Device class | Versions | Commit | Finding |
| --- | --- | --- | --- | --- | --- | --- |
| Build of a composed mixture, first call (T1, T10) | 1.6 s for two components, 3.1 s for eight; across processes, the kernels of four models and a mixture 12.8 s cold on two cores, 0.03 s from the cache | material-point batches | CPU | Warp 1.19.0 | not recorded (2026-11-25) | |

## 6. Tests

FEBio 4.13.0 at `e4df3f8`; tolerances are in the tests.

- `test_material_interface.py`: every model through `conformance.check_model` (FEBio's closed forms
  from `tests/febio_closed_forms.py`, one pass against six actions, differences, objectivity, tape
  gradients in `p`, `F` and the axes, FP32), CUDA against CPU, and every parameter set of the suite
  at `986005f` for these types.
- `test_material_architecture.py` (mixtures, ranges, status, HGO, volumetric, STEP rule) and
  `test_material_binding.py`.
- `test_febio_agreement_material_point.py`, `test_prescribed_deformation.py`: the `mp_*` inputs at
  the point and through the run path.
- `test_viscoelastic.py`, `test_history_adjoint.py`, `test_prestrain.py`, `test_pressure_model.py`,
  `test_element_axes.py`, `test_local_axes.py`, `test_shell_materials.py`, `test_tangent_scale.py`.
- `test_material_element_consumer.py`, `test_material_warp_fem.py`: the 6x6 in use.
- Suite problems: [verification.md](verification.md).

## 7. Decision points

Decisions T1 to T13 answer questions 1 to 13 of section 8; T14 is section 4.2.

| Id | Question | Decision | Why | Decides |
| --- | --- | --- | --- | --- |
| T1 | When a material tree is composed | In Python before compilation, one kernel per tree | Warp cannot dispatch at run time | Steve |
| T2 | Geometry for fibers | One named field per fiber | Enough for the laws built | Steve |
| T3 | Integer, boolean, enumeration parameters | Fixed at build | They select code | Steve |
| T4 | Lee-Sacks ranges | c0, c1, c2, k >= 0 | Kept if the FEBio team agrees | Steve |
| T5 | HGO energy at k2 = 0 | The finite form | Same value, defined at zero | Steve |
| T6 | FEBio reference at a point | One hex8 under `prescribed deformation` | In use | Steve |
| T7 | A nonlinear chord material | A uniaxial law on `linear-truss` | C2, G5 of [trusses_and_springs.md](trusses_and_springs.md) | Steve, Jeff |
| T8 | The vessel wall | E3 of [elements.md](elements.md) | Both forms run | Jeff |
| T9 | What the MFEM exchange returns | Cauchy stress and full 6x6; secant open | | Ryan |
| T10 | Kernel grouping and shipping | One `module="unique"` per tree; open | | Warp team |
| T11 | Precision by domain | FP64 for the reference tier; mixed to plan for | Section 3.9 | Warp team |
| T12 | `warp.fem` for nonlinear solids | Dedicated kernels by default; `solids="warp.fem"` for hex8, tet4; open | Section 3.1 | Warp team |
| T13 | Shells | E2 of [elements.md](elements.md) | | Warp team |
| T14 | A tangent Newton and the adjoint do not share | Both: exact in the model, FEBio's term for Newton | Section 4.2; S2 of [sensitivity.md](sensitivity.md) | Steve, Jeff |

## 8. Questions for reviewers

Checked before asking against FEBio develop `552138d`, the suite `986005f`, Warp 1.19.0 or the
papers.

**Steve Maas**

1. Is one kernel per distinct material tree (section 5) an acceptable counterpart to FEBio's
   run-time composition?
2. Is one named field per fiber enough, apart from `mat_axis` as `FEElasticFiberMaterial::m_fiber`
   is, and what would continuous fiber distributions need?
3. Load controllers can drive integer and boolean parameters (`FEModel.cpp`); the suite drives only
   real ones. Does an option ever change in a run?
4. `FEIsotropicLeeSacks` declares no ranges; is non-negativity right, and is a Lee-Sacks suite
   problem welcome?
5. Worth making `FEHolzapfelUnconstrained`'s energy finite at k2 = 0?
6. Is `FEBCPrescribedDeformation` with logged F, stress and tangent the reference you recommend,
   and is `FEBioTest/FEMaterialTest` maintained?
7. `FEElasticTrussDomain::ElementStiffness` has `k = E`, the linear-truss expression commented out.
   One neo-Hookean element under full Newton took 172 iterations at area 1 and failed at 0.001,
   where `linear-truss` took 30; under BFGS the two areas gave displacements differing in the fourth
   digit. Is `elastic-truss` in progress, and what should its tangent be?

**Jeff Weiss**

8. The vessel of the published valve-frame model (Zelonis et al., Table 1) is uncoupled HGO at a
   bulk to shear ratio of 7.5, under the 100 you gave. Should it run coupled?

**Ryan Black**

9. Is the plugin's secant form needed from this side, and does its immersed domain read anything
   else from the point? (Its `tens4dmm` is stored by columns, ours by rows, same pair order.)

**Warp team**

10. One `module="unique"` kernel per tree or a named module per model; and is ahead-of-time
    compilation the deployment route?
11. `wp.Mesh` and `wp.Bvh` take FP32 points only; `wp.HashGrid` accepts FP64. For contact between FP64 bodies, is casting to
    FP32 for the queries intended?
12. Is storing point data indexed by `s.qp_index` the intended way to avoid evaluating a material
    per trial function in `warp.fem`?
13. The valves use quad4 shells 0.396 mm thick. `warp.fem` has `Quadmesh3D` and `Trimesh3D` but no
    shell with thickness; a `Quadmesh3D` with two `vec3d` fields and a hand-written rule through the
    thickness compiled and integrated in FP64. Shell kinematics in the integrand, or a planned shell
    element?

## 9. Ids that code and tests cite

| Id | What | Where |
| --- | --- | --- |
| AD1 | `pressure_model` from the input | Section 3.4; `tests/test_pressure_model.py` |
| AD2 | `<mat_axis type="local">` | Section 3.8; `tests/test_local_axes.py` |
| AF5 | The HGO fiber switch and the first iterates | Section 4.3; `tests/test_local_axes.py` |
