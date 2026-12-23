# Elements: solids, shells and the three-field domains

The solid and shell elements, how a part is sent to one, and FEBio's formulation each follows.
Code: `src/febio_warp/elements/` (`brick8.py`, `brick_domain.py`, `three_field_domain.py`,
`fem_domain.py`) and `select_domain` in `src/febio_warp/analysis/steps.py`. Trusses and springs
are in [trusses_and_springs.md](trusses_and_springs.md), beams in [beams.md](beams.md), the
materials in [materials.md](materials.md). The form and its rules are in
[README.md](README.md#the-form-of-a-note).

## 1. Summary

- **One domain, several elements.** `BrickDomain` is an isoparametric solid whose tables come
  from the element: hex8 (`FEHex8G8`), penta6 (`FEPenta6G6`), tet4 (`FETet4G1`). A quad4 shell runs
  as the hex8 of its two faces, a tri3 shell as their penta6.
- **The three-field domain** (`ThreeFieldDomain`), a subclass: one dilatation and one pressure per
  element, penalty or augmented Lagrangian, for `three-field-solid` (hex8, penta6) and
  `three-field-shell` (quad4, tri3). No new unknowns or pattern.
- **Selection follows `FESolidDomainFactory`**, defaults included (section 3).
- **`warp.fem`** is a second route for hex8 and tet4 (`solids="warp.fem"`), kept as the cross-check
  of the dedicated kernels (E6).
- **Refused:** an uncoupled material on `elastic-shell` (by name, or FEBio's tri3 default without
  a type), which FEBio runs with a pressure at each point that locks (E7); `three-field-shell` in a
  dynamic step; an uncoupled material on tet4; FEBio's `elastic-shell-eas` and `elastic-shell-ans`
  (E1, E8); `ut4-solid`, the four-point tet4 rule, pyra5 and the higher-order elements; gradients
  through the augmented Lagrangian.
- **Gradients:** the tape differentiates `update` and `residual` as written; each element's
  tangent is checked against differences of its residual, so `linearize(exact=True)` reuses it.

## 2. Elements built

| Element | FEBio domain | Here | Test |
| --- | --- | --- | --- |
| quad4 shell | `elastic-shell` | `BrickDomain`, hex8 tables of the two faces | `test_run_path.py`, `test_shell_closed_forms.py` |
| tri3 shell | `elastic-shell` | `BrickDomain`, penta6 tables of the two faces | `test_tri3_shell.py`, `test_shell_closed_forms.py` |
| hex8 | `elastic-solid` | `BrickDomain` (default) or `FemSolidDomain` | `test_run_path.py`, `test_run_path_fem.py` |
| penta6 | `elastic-solid` | `BrickDomain`, penta6 tables | `test_penta6.py` |
| tet4 | `elastic-solid` | `BrickDomain`, tet4 tables (default) or `FemSolidDomain` | `test_tet4_dedicated.py`, `test_tet4_mass.py` |
| hex8, penta6, uncoupled | `three-field-solid` | `ThreeFieldDomain` | `test_three_field.py` |
| quad4, tri3, uncoupled | `three-field-shell` | `ThreeFieldDomain(shell=True)`, static steps | `test_shell_materials.py` |
| Truss, spring | `linear-truss`, `discrete` | [trusses_and_springs.md](trusses_and_springs.md) | |
| Beam | `linear-beam` | [beams.md](beams.md) | |

## 3. Selection

```mermaid
flowchart LR
    kind{"Element block:<br/>line, shell<br/>or solid ?"}

    kind -- line --> lk["Truss, spring<br/>or beam"]

    kind -- shell --> sunc{"Uncoupled<br/>material ?"}
    sunc -- no --> sshape["elastic-shell:<br/>quad4 as hex8,<br/>tri3 as penta6"]
    sunc -- yes --> stype{"Domain type"}
    stype -- "three-field-shell,<br/>or none on quad4" --> tfs["Three-field shell<br/><i>static steps</i>"]
    stype -- "elastic-shell,<br/>or none on tri3" --> ref["Refused (E7)"]:::refused

    kind -- solid --> unc{"Uncoupled material<br/>on hex8 or penta6 ?"}
    unc -- yes --> tf["Three-field solid"]
    unc -- no --> shape{"Shape"}
    shape -- "hex8, tet4" --> h8["Brick domain (default)<br/>or warp.fem"]
    shape -- penta6 --> p6["Brick domain,<br/>wedge tables"]

    classDef refused stroke-dasharray: 5 5
```

`select_domain` (`analysis/steps.py`) mirrors `FESolidDomainFactory::CreateDomain` at `e4df3f8`.
Rigid parts go to [rigid_bodies.md](rigid_bodies.md)'s terms, line parts to a truss or beam; then
`is_three_field` decides, and the material is bound with `uncoupled` set to that answer, so an
uncoupled material on any other domain is refused by the binding.

**The two routes of hex8 and tet4.** `solids="dedicated"` (the default and FEBio's value) or
`"warp.fem"` (`analysis/choices.py`; [deviations.md](deviations.md), section 0). Both are FEBio's
formulation and give the same residual, tangent, stress and mass to round-off. Only the dedicated
route has a material's `tangent_scale`, material history and geometry at the integration points
(the prestrain constraints need it, and refuse the `warp.fem` route by name), and the strain
outputs (`Lagrange strain`, `principal Lagrange strain`, `right stretch`). penta6 and the shells
have only the dedicated route: `warp.fem` has no wedge and no thick shell.

## 4. The valve shell

The open mitral input declares `ShellDomain ... type="elastic-shell"` on quad4 with
`shell_normal_nodal` 1 and a thickness per element. FEBio's `FEElasticShellDomain` on
`FESSIShellDomain` at `e4df3f8` interpolates the position as
x(r, s, t) = sum_i M_i(r, s) [x_i - D_i (1 - t) / 2], with D_i = d0_i + u_i - su_i
(`FESSIShellDomain::CoBaseVectors`): linear through the thickness between the back face (t = -1)
and the front face (t = +1). That is the trilinear brick whose nodes 0 to 3 are the back face (the
node less its director, on the `shell displacement`) and nodes 4 to 7 the front face (on the
`displacement`), and `FEShellQuad4G8` has the points and order of `FEHex8G8` (`elements/brick8.py`
gives the derivation). So the shell is evaluated as that brick and only the node and entry maps
differ. The directors are FEBio's averages over the element corners (`shell_directors`).

- Pressure on either face: `loads/pressure.py` (`tests/test_run_path_pressure.py`).
- Mass: the consistent mass of the two faces ([dynamics.md](dynamics.md)).
- With alpha_f below 1, FEBio's shell stiffness takes the shape gradients at the end of the time
  step and the force at alpha_f: Newton gets FEBio's tangent, the adjoint the derivative
  (`BrickDomain.linearize`).
- Outputs: `stress`, the strain outputs, `relative volume` and `shell thickness` per corner.

FEBio's other quad4 shell domains, `elastic-shell-eas` and `elastic-shell-ans`, are not used by the
open mitral input and are refused by name (section 5; E1, E8).

## 5. What FEBio does for the device elements

From `FEBioMech/FESolidDomainFactory.cpp`, `FEBioXML/FEModelBuilder.cpp`,
`FECore/FEElementTraits.cpp`, `FEBioMech/FE3FieldElasticSolidDomain.cpp` and
`FEBioMech/FE3FieldElasticShellDomain.cpp` at `e4df3f8`.

| Item | FEBio |
| --- | --- |
| Shell rules | quad4: 8 points (2 x 2 in the surface, 2 through the thickness); tri3: 6 (3 in the surface, 2 through the thickness), `FEShellTri3G6` |
| penta6 | `FEPenta6G6`: points at (1/6, 1/6), (2/3, 1/6), (1/6, 2/3) on the two levels t = -+1/sqrt(3), weight 1/6: those of the tri3 shell |
| tet4 | `FETet4G1` by default: one point at the centroid, weight 1/6 |
| Three-field by default | On for hex8, penta6 and pyra5, off for tet4, and only with an uncoupled material. A format-3 domain can override it with `three_field` |
| Three-field element data | Per element: the dilatation, the pressure, and an augmented Lagrangian multiplier, off by default |

`Holzapfel-Gasser-Ogden` sets `pressure_model` 3 for itself, so its pressure is k (J - 1 / J) / 2,
not the default k ln J / J.

### Uncoupled materials on shells

| Item | FEBio |
| --- | --- |
| `elastic-shell` (`FEElasticShellDomain`) | No special case. `FEUncoupledMaterial::Stress` = `DevStress` + U'(J) 1 and `Tangent` = `DevTangent` + U'(J) (1 (x) 1 - 2 I4) + U''(J) J 1 (x) 1, with J the point's own det F |
| `three-field-shell` (`FE3FieldElasticShellDomain`) | As the three-field solid: eJ = v / V, one pressure U'(eJ) per element added to `DevStress` at each point, and a dilatational stiffness |
| No `type` on the `ShellDomain` | `CreateDomain` sends an uncoupled material to `three-field-shell` when the element spec has `m_bthree_field`. `FEModelBuilder` (610, 611) sets it from `m_b3field_shell || m_b3field_quad` on quad4 and `m_b3field_shell || m_b3field_tri` on tri3, with `m_b3field_shell` and `m_b3field_tri` false and `m_b3field_quad` true by default. The `use_three_field_*` switches of `Control` are read only by the readers for format 2.5 and earlier. So quad4 runs three-field and tri3 pointwise. A coupled material always gets `elastic-shell` |
| With a `type` | Format 4 (`FEBioMeshDomainsSection4::ParseShellDomainSection`, `CreateDomainExplicit`) creates the named class whatever the material |
| EAS and ANS | Neither has a three-field form: an uncoupled material runs pointwise on both |

The pointwise form locks as the bulk modulus grows; the three-field form does not. FEBio's own
runs show it on one element and on the 18 tri3 of the `sh_tri3_patch` sheet in Mooney-Rivlin under
a follower pressure: at k / mu = 16, the ratio of the patch materials here, the pointwise sheet
deflects 41 percent of the three-field one, and less as k grows, while the three-field sheet hardly
moves. `tests/test_shell_materials.py` holds this on the stored references
(`test_pointwise_form_locks_and_three_field_does_not`, `test_sheet_locks_at_the_patch_bulk_modulus`).
So a tri3 mesh and a quad4 mesh of the same patch with a near-incompressible uncoupled material run
on different formulations unless the input names one. Whether FEBio's tri3 default is deliberate is
question 34 of [open_questions.md](open_questions.md). What is built is E7.

### EAS and ANS shells

Read in `FEBioMech/FEElasticEASShellDomain.cpp` and `FEElasticANSShellDomain.cpp` at `e4df3f8`
(line numbers of that commit). Not built.

| Item | FEBio |
| --- | --- |
| Names | `elastic-shell-eas`, `elastic-shell-ans` (`FEBioMechModule.cpp` 637, 638), both on `FESSIShellDomain` |
| Asked for by | A format-4 `type` (suite `sh62`); the element types `q4eas`, `q4ans` (`FEModelBuilder.cpp` 502, 503); or `shell_formulation` 2 or 3 in `Control` (`FEBioControlSection3.cpp` 80 to 89) |
| Shapes | The factory gives either to any shell shape, but the assumed strains act on four nodes only (`if (el.Nodes() == 4)`, EAS file 1482 and 1645): on tri3 ANS is the compatible strain and EAS the enhancement alone. E1 is about quad4 |
| Settings | `secant_tangent` is stored (both files, 42, 43) and never read |
| Materials | Any solid material, at a Lagrange strain (`PK2Stress(mp, E)`, `MaterialTangent(mp, E)`): by default U from 1 + 2E by eigen-decomposition, `Stress` at F = U, pulled back (`FESolidMaterial.cpp` 70 to 139); `isotropic elastic` and neo-Hookean in closed form |
| Output | `stress` is F S(E~) F^T / J with the E~ of the last residual evaluation, which runs after `Update`: it lags one iterate, within the tolerance at convergence |
| Dynamics | The mass and inertial force are those of `elastic-shell` |

**ANS (both domains).** `CollocationStrainsANS` (EAS file 1475 to 1636) evaluates covariant strains
on the midsurface at eight points: E_13 at (0, -1) and (0, 1), E_23 at (-1, 0) and (1, 0), and E_33
at the corners. `EvaluateANS` (1640 to 1700) replaces the compatible E_13, E_23 and E_33 at each
point by their interpolations: Bathe and Dvorkin's MITC4 shear and Betsch and Stein's assumed
thickness strain. The membrane components stay compatible, and each assumed component is one value
through the thickness. `elastic-shell-ans` is this alone, with no extra unknowns.

**EAS (`elastic-shell-eas`).** ANS plus seven enhanced-strain parameters alpha per element:
E~ = E_ANS + (J_0 / J) T_0 M(r, s, t) alpha (`GenerateGMatrix`, 1206 to 1285), four columns for the
membrane and three that make the thickness strain linear in t, which the two-face kinematics lack.
The residual and stiffness are the static condensation of f_a = 0 at fixed alpha
(`ElementInternalForce` 217 to 308, `ElementStiffness` 604 to 674), and alpha is corrected after
each linear solve, alpha += -K_aa^-1 (f_a + K_ua^T du + K_wa^T dw) (`FESolidSolver2::Update`,
`UpdateEAS`), so f_a vanishes at convergence to the Newton tolerances. A line search calls `Update` once per trial (`FELineSearch.cpp` 90 to 195), so alpha_i sums every trial's correction while the displacements keep the last; the next iteration corrects it. The element keeps alpha, its
increment, f_a, K_aa^-1, K_ua and K_wa (`FEShellElement.h` 130 to 137).

**On the closed-form grid.** The quad4 cases of section 6, "Shells against closed forms", rerun in
FEBio 4.13.0 on both domains (`sh_cf_<problem>_quad4_<eas|ans>_<t>_<h>`). `tests/test_shell_eas_ans.py`
holds the ratio of each to its closed form on all three quad4 domains (`TABLE`) and these readings
on the data:

- EAS reaches Kirchhoff within 1 percent in bending at t = 0.1 and 0.3 on both meshes, where
  `elastic-shell` locks.
- ANS removes the locking and keeps the two-face factor (1 - 2v) / (1 - v)^2 = 0.816 at v = 0.3.
- The membrane is unaffected: the biaxial stretch is exact on all three, Hencky's membrane within
  2 percent.
- FEBio stops `sh_cf_hencky_mid_quad4_eas_t01_h10` in its first step with a negative Jacobian (no
  automatic time stepper in these inputs); it has no reference.
- FEBio takes the same iterations on all three, at several times the solve time of `elastic-shell`
  ([finding](../../findings/2026-12-04_eas-ans-shells-in-febio.md)).

## 6. Device elements as built

### penta6

The six-node wedge on `BrickDomain` with the `FEPenta6G6` tables. Nothing else differs from hex8:
update, internal force, the 36 stiffness blocks per element, consistent mass, outputs, gradients. A
coupled material runs as `elastic-solid`; an uncoupled one goes to the three-field domain.
`tests/test_penta6.py` holds one element against the closed form, the tangent, the mass, and FEBio
on `bk_penta6_block` and `bk_penta6_dynamic`. Both are loaded, not driven: a case whose loaded
components are all prescribed cannot show the size of the internal force.

### As built: tri3 shell

The tri3 shell is the wedge of its two faces: nodes 0 to 2 the back face, 3 to 5 the front face.
FEBio's thickness interpolation with M_i = (1 - r - s, r, s) gives the penta6 shape functions, and
`FEShellTri3G6` has the points and weight of `FEPenta6G6`, so nothing in the kernel is specific to
the shell (E4). `tests/test_tri3_shell.py` holds one element against the closed form and the
penta6 solid on the same nodes, the tangent, and FEBio on `sh_tri3_patch` (18 curved elements) and
`sh_tri3_dynamic`; `tests/test_shell_materials.py` the coupled patch materials on tri3 with their
gradients. A pressure on tri3 facets takes FEBio's three-point rule `FETri3G3`, and one surface may
hold quad4 and tri3 facets (`loads/pressure.py`; `tests/test_tri3_pressure.py`, with `bk_tet4_pressure`
on tet4 faces).

### Shells against closed forms

`references/small_problems/generate_shell_closed_forms.py` writes the `sh_cf_*` grid and states
each closed form, its source and its regime: biaxial stretch, a cantilever strip, a square plate
clamped and simply supported under pressure, and Hencky's membrane, on tri3 and quad4
`elastic-shell`, `isotropic elastic` (E = 10, v = 0.3), thickness 0.1, 0.3 and 1.0 mm, mesh edge 1.0
and 0.5 mm. A midsurface support is FEBio's `linear constraint` x = -sx (and y, z), parent on the
front face.

`tests/test_shell_closed_forms.py` holds every case to FEBio 4.13.0 (iterations, displacement and
stress at every state, to tolerances set by the thin shells' round-off), the biaxial stretch and
Hencky's membrane to the closed form, and the adjoint of the clamped tri3 plate in E, v and the
pressure. The bending ratios are held through FEBio, and on quad4 by `TABLE` of
`tests/test_shell_eas_ans.py`.

What the grid shows, on FEBio and here alike:

- **Both elements lock in bending** at h / t of 2 to 10, about equally, so the locking follows
  h / t, not the triangle.
- **Without locking**, a bent `elastic-shell` is (1 - 2v) / (1 - v)^2 = 0.816 of Kirchhoff at
  v = 0.3, because the two faces are joined by a straight line (`FESSIShellDomain`: x = r - D (1 - t)
  / 2), so the thickness strain is one value through the thickness and sigma_zz = lambda kappa z.
  The refined runs that show both, and the tri3 and Hencky-rim ratios no test asserts, are in
  [findings/2026-12-04_elastic-shell-bending-locking.md](../../findings/2026-12-04_elastic-shell-bending-locking.md).

Written the other way, sx = -x, FEBio by our reading does not carry a shell-displacement parent's
residual to the child, and converges slowly or not at all; here the parent is carried either way
([deviations.md](deviations.md), row 8k; [constraints.md](constraints.md), section 8; question 33
of [open_questions.md](open_questions.md)).

### Three-field solid and shell

`elements/three_field_domain.py`, a subclass of `BrickDomain`, so it takes the tables, internal
force, material and geometric stiffness, mass and outputs from it. Its `update` is two passes with
no host step: a kernel over elements for the dilatation eJ = v / V, the pressure ep = U'(eJ), the
reference volume and g_a, the integral of grad N_a over the current element (the derivative of its
volume with respect to node a); then a kernel over points for the material's deviatoric stress and
tangent at the point's own F, to which it adds ep 1 and ep (1 (x) 1 - 2 I4). `linearize` adds
FEBio's dilatational stiffness (U''(eJ) / V) g_a (x) g_b to blocks the domain already has, so the
pattern does not change (`UpdateElementStress`, `ElementMaterialStiffness`,
`ElementDilatationalStiffness`). The tape passes through both passes, the bulk modulus included.

- **Dynamic steps (solid).** With alpha_f below 1 FEBio evaluates the whole domain at
  alpha_f x + (1 - alpha_f) x_n, with alpha_f squared on the dilatational stiffness; at
  alpha_f = 1/2 it replaces the pressure by a difference quotient of U and keeps the stiffness, which
  is then not the derivative. Both are followed; the adjoint refuses the midpoint step.
- **Augmented Lagrangian.** With `laugon` 1 (`atol`, `minaug`, `maxaug`; FEBio's defaults 0.01, 0,
  0) each element carries a multiplier Lk: ep = Lk / eJ + U'(eJ), the stiffness gains -Lk / eJ^2,
  and `augment` makes FEBio's update Lk += k ln(eJ) until the multipliers' norm changes
  relatively by less than `atol` (`FE3FieldElasticSolidDomain::Augment`). Lk is history: committed with the step,
  restored on a retry and kept for a restart. Gradients through it are refused: Lk depends on every
  augmentation before.
- **The shell.** `ThreeFieldDomain(shell=True)` on the solid of the two faces. By our reading
  `FE3FieldElasticShellDomain` is the solid in a static step and differs where alpha_f is below 1
  (eJ at the end of the step, no alpha_f in the stiffness, U'(eJ) at the midpoint rule, the point
  velocity), which is not built: the coverage report refuses a `three-field-shell` part in a model
  with a dynamic step (`steps.three_field_shell_rows`). `laugon` 1 runs on a shell, noted in the
  coverage report as compared with FEBio on a hex8 block only.

`tests/test_three_field.py` holds one hex8 against the closed form, the tangent on distorted hex8
and penta6 (E5), FEBio on `bk_three_field_penalty`, `bk_three_field_wedges` and
`bk_hgo_three_field` (augmented Lagrangian, with a retried step), and gradients.
`tests/test_shell_materials.py` holds `three-field-shell` against FEBio on single elements and
sheets of both shapes in the six uncoupled patch materials, and its gradients.

### tet4 on the dedicated kernels

tet4 is the third set of tables of `BrickDomain`: FEBio's node order, the shape functions of
`FETet4` (1 - r - s - t, r, s, t) and the one point of `FETet4G1`. The kernels are those of hex8.

The mass follows FEBio: `FEElasticSolidDomain::MassMatrix` integrates N_a N_b at the element's own
points, so with one point every entry of a tet4 mass is density V / 16, not the V / 10 and V / 20
of the exact integral; the row sums and total agree. `consistent_mass` gives this with no special
case, and the `warp.fem` route the same.

`tests/test_tet4_dedicated.py` holds the two routes against each other, FEBio with its iterations
on `tet4_block`, `bk_tet4_pressure` and `bk_tet4_mass_damping`, `tangent_scale`, the tangent
against differences and the tape (`tools/check_tangent.py --solids` runs that check on any input),
the adjoint on both routes and the Lagrange strain. `tests/test_tet4_mass.py` holds the mass,
`tests/test_prestrain.py` the prestrain constraints on tet4. On `warp.fem`, Warp 1.19 and 1.20
build a wrong one-point rule for a tetrahedron (NVIDIA/warp#2459), so `fem_domain.py` gives
`FE_TET4G1` explicitly and `tests/test_run_path_fem.py` holds the size of the internal force
([run_path.md](run_path.md), section 5).

## 7. Decision points

| Id | Question | Decision | Decides |
| --- | --- | --- | --- |
| E1 | Quad shell formulation for valves and patches | `elastic-shell` only, as the open input uses. Reopened by the reading of section 5, "EAS and ANS shells"; whether to build is E8 | MJ (Steve, Jeff for the valve) |
| E2 | Where shells live | Dedicated kernels here; a shell element in `warp.fem` is question 13 of [materials.md](materials.md) | Warp team |
| E3 | The vessel wall | Uncoupled HGO on the three-field element for the reference tier; coupled HGO on standard elements for a faster tier is open (question 8 of [materials.md](materials.md)). Both run | Jeff |
| E4 | One wedge kernel for penta6 and the tri3 shell | Shared: both run on `BrickDomain` with the penta6 tables and match FEBio (section 6). Open for Steve to confirm | Steve |
| E5 | Is the three-field stiffness the derivative of its force? | Yes, checked against central differences on distorted hex8 and penta6, and symmetric; `linearize(exact=True)` reuses it (`tests/test_three_field.py`) | Closed |
| E6 | The default route of tet4 | The dedicated kernels, as hex8, with one argument `solids` for both shapes; `warp.fem` on request. The routes agree to round-off, so no result changes; the dedicated route has `tangent_scale`, history and geometry at the points, and the strain outputs, and assembles several times faster ([finding](../../findings/2026-12-02_tet4-routes-timing.md)) | MJ |
| E7 | Uncoupled materials on shells | (c) `three-field-shell`, with FEBio's names and its quad4 default, static steps only; an uncoupled material on `elastic-shell` (tri3 without a type among them) refused with a note that names `three-field-shell` (`compiled.SHELL_POINTWISE_NOTE`). (b), FEBio's pointwise form, was rejected because it locks on a mesh (section 5) | MJ, Steve |
| E8 | FEBio's EAS and ANS shells | Deferred until P2 of [patch_planning.md](patch_planning.md). Options: (a) EAS with ANS built first as its stage, (b) ANS only, (c) neither, `elastic-shell` with h at or below t, (d) both separately. If built, (a), as below | MJ |

**E8, if built.** Subclasses of `BrickDomain` on quad4, selected by `type`, `q4eas`, `q4ans` and
`shell_formulation`. ANS first, with a stage zero that reproduces `elastic-shell`; the force and
stiffness in FEBio's convective form. The material at a strain through the Cholesky factor of C~,
which is smooth where FEBio's eigen-decomposition is not (the reference state), with FEBio's
closed-form overrides ported. EAS's alpha solved by a local 7 x 7 Newton in `update`, so it is a
function of u and the iteration counts may differ from FEBio's (a deviation to list). The adjoint is
the transpose of the condensed tangent K_uu - K_ua K_aa^-1 K_au, exact if an E5-like check passes.
Tests from one element up, then the stored `sh_cf_*` quad4 references and suite `sh62`; dynamics
refused at first. FEBio's cost, the size estimate and the safeguards are in
[findings/2026-12-04_eas-ans-shells-in-febio.md](../../findings/2026-12-04_eas-ans-shells-in-febio.md).

## 8. Verification

FEBio test suite inputs first (commit `986005f`), then small inputs of `references/small_problems`
for what the suite lacks. A comparison is with FEBio 4.13.0 at `e4df3f8` unless its
test names FEBio develop.

| Element | Suite problems | Small inputs |
| --- | --- | --- |
| quad4 shell | `sh52`, `sh54` (one element), `sh02`, `sh05`, `sh06`, `sh56` (20 to 180 elements), `dy13`, `dy14` (dynamic) | `sh_lee_sacks_pressure`; `sh_cf_*`; `sh_cf_*_quad4_eas_*` and `*_ans_*` (FEBio references only, `tests/test_shell_eas_ans.py`) |
| tri3 shell | `sh65` (needs a `bearing load`) | `sh_tri3_patch`, `sh_tri3_dynamic`, `sh_tri3_pressure`, `sh_tri3_pressure_bottom`, `sh_mixed_pressure`, `sh_cf_*`, `sm_tri3_*`, `sm_patch_*` |
| Three-field shell | | `sm_*_three_*`, `sm_*_bend_three_*`, `sm_quad4_mooney_rivlin_default`, `sm_patch_*`; the pointwise `sm_*_elastic_*` references held to what section 5 says they show |
| Three-field solid | `ma34` (needs a rigid body) | `bk_three_field_penalty`, `bk_three_field_wedges`, `bk_hgo_three_field` |
| penta6 | `sh25` (with a rigid wall) | `bk_penta6_block`, `bk_penta6_dynamic` |
| tet4 | `te02`, `te03` use `ut4-solid` | `tet4_block`, `bk_tet4_pressure`, `bk_tet4_mass_damping`, the `ps_*tet4*` prestrain blocks |
| Trusses, springs | [trusses_and_springs.md](trusses_and_springs.md) | |

Also: `tests/test_shell_energy.py` (shell energy outputs), `tests/test_element_axes.py` (axes per
element), `tests/test_element_outputs.py` (point outputs).

## 9. Design shells

Kept in view so nothing above closes them off.

| Element | FEBio | Here |
| --- | --- | --- |
| Beam | `linear-beam` | Built, static and dynamic: [beams.md](beams.md) |
| Rigid part | `rigid-solid`, `rigid-shell` | Built: a rigid body fixed or moved by the input is geometry (`constraints/rigid_parts.py`); one with unknowns is a `RigidBodyPart` that carries only its mass ([rigid_bodies.md](rigid_bodies.md)) |
| pyra5, tet10, hex20 and other higher-order elements | Their domains | Not built; the coverage report refuses them |

## 10. Depends on

The choice between `warp.fem` and dedicated kernels ([run_path.md](run_path.md), section 5), and the
material layer for the uncoupled split and per-element axes ([materials.md](materials.md)).
