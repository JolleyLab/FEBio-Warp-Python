# Elements: what each path needs, and in what order

First template for discussion, November 26, 2026 (v0.2). Written as a design; the elements it orders are built since, as the dated status paragraphs below record. Nothing here is settled. Part of the set introduced in [remaining_areas.md](remaining_areas.md).

**Status, November 29, 2026.** The note itself is still a plan, but the elements of orders 0 to 3 of section 2 are on `main` (quad4 shell, truss, spring, hex8, tet4; `select_domain` in `analysis/steps.py`). Orders 4 to 6 (three-field solid, penta6, tri3 shell) and beams have no code, and the coverage report refuses them. Of rigid parts, one case is built: a rigid body fixed in all six components is read as geometry ([shape_enforcement.md](shape_enforcement.md)).

**Status, December 2, 2026.** Orders 4 to 6 and the beam are built since (section 6, as built). tet4 runs on the dedicated kernels by default, as hex8 does, with `warp.fem` kept as the second route and the cross-check (section 6, "As built: tet4 on the dedicated kernels"; decision E6).

**Scope.** The element types the first targets need beyond the run path template, how they are selected, and the order to build them. It addresses open items 3 and 4 of the [integration note](integration.md). Beams and rigid parts are kept as design shells.

## 1. Summary

- **Valve path: quad4 shells and trusses.** All of the lab's valve models in FEBio use quad4 shells, and the valve work stays on them. The quad4 shell exists in the run path. Chordae are trusses in current practice and springs in the open mitral input. The truss is therefore the first new element, and it is described in [trusses_and_springs.md](trusses_and_springs.md).
- **Device path: what the TPVR input uses.** tri3 shells (the two crimping tubes), penta6 (part of the vessel wall) and the three-field solid on hex8 and penta6 (uncoupled HGO). tet4 for the device runs on the dedicated kernels (since December 2, 2026; through `warp.fem` on request). These come after the valve path.
- **One wedge kernel could serve penta6 and the tri3 shell**, as one brick kernel already serves hex8 and the quad4 shell. FEBio gives the two the same six integration points and weights.
- **The three-field solid adds no unknowns and no matrix pattern.** Its pressure and dilatation are per-element values.
- **Selection follows FEBio's factory**, including its defaults.

## 2. Order of work

| Order | Element | Path | State | Note |
| --- | --- | --- | --- | --- |
| 0 | quad4 shell (`elastic-shell`) | Valve | Template in the run path, matches FEBio on single elements and small patches | Section 4 |
| 1 | Two-node truss (`linear-truss`), with FEBio's `linear truss` or a tension-only law | Valve | Draft domain, matches FEBio on small inputs and on suite `bt01` (static) and `dy16` (dynamic, with its mass) | [trusses_and_springs.md](trusses_and_springs.md) |
| 2 | Two-node spring (`discrete`) | Valve (open mitral input) | Draft domain with FEBio's three spring laws, matches FEBio on small inputs and on suite `di01`, `di02` | [trusses_and_springs.md](trusses_and_springs.md) |
| 3 | tet4, hex8 solids | Device | Template in the run path: hex8 and, since December 2, 2026, tet4 on the dedicated kernels by default; both through `warp.fem` on request (`solids="warp.fem"`) | Run path note; section 6 |
| 4 | Three-field solid on hex8 | Device (vessel) | Built in the penalty form, FEBio's default (November 30, 2026; section 6, as built). The augmented Lagrangian is refused | Section 5 |
| 5 | penta6 solid and three-field penta6 | Device (vessel) | penta6 with a coupled material is built (November 30, 2026; section 6, as built). Three-field penta6: built with the hex8 one | Section 5 |
| 6 | tri3 shell | Device (crimping tubes) | None | Section 5 |
| Later | Beam, rigid parts | Devices as beams; dilation model | The beam is built, static and dynamic (November 30, 2026; [beams.md](beams.md)). Rigid parts: design shell; a rigid body that is fixed, or moved by the input, is read as geometry | Section 9 |

## 3. Selection

```mermaid
flowchart LR
    kind{"Element block:<br/>line, shell<br/>or solid ?"}

    kind -- line --> lk{"Section"}
    lk -- "Mesh, truss<br/>material" --> tr["Truss domain<br/><i>draft, static<br/>and dynamic</i>"]
    lk -- "Discrete" --> sp["Spring domain<br/><i>draft</i>"]

    kind -- shell --> sshape{"Shape"}
    sshape -- quad4 --> q4["Brick kernel,<br/>8 points<br/><i>exists; the<br/>valve shell</i>"]
    sshape -- tri3 --> t3["Wedge kernel,<br/>6 points<br/><i>devices only</i>"]:::todo

    kind -- solid --> unc{"Uncoupled<br/>material<br/>on hex8 or<br/>penta6 ?"}
    unc -- yes --> tf["Three-field solid<br/>brick or wedge kernel,<br/>averaged dilatation"]:::todo
    unc -- no --> shape{"Shape"}
    shape -- hex8 --> h8["Brick kernel<br/>(default)<br/>or warp.fem<br/><i>both exist</i>"]
    shape -- tet4 --> t4["Brick kernel with<br/>the tet4 tables, 1 point<br/>(default)<br/>or warp.fem<br/><i>both exist</i>"]
    shape -- penta6 --> p6["Wedge kernel,<br/>6 points"]:::todo

    classDef todo stroke-dasharray: 5 5
```

## 4. The valve shell

The open mitral input declares `ShellDomain ... type="elastic-shell"` on quad4 elements with `shell_normal_nodal` 1 and a thickness per element. That is what the run path's brick kernel implements: eight nodes built from the front face and the directors, FEBio's eight integration points, two variables per node (`displacement`, `shell displacement`).

| Item | State |
| --- | --- |
| Single quad4 shell against FEBio | 2e-12 (run path note) |
| Curved patch of 9 shells against FEBio | 4e-12 |
| Pressure on the front and back face | Template, with an exact tangent on request |
| Nodal normals, thickness from element data | Read by the template |
| Mass and inertia | Consistent mass for hex8, quad4 shell and truss, as one number per stiffness block ([dynamics.md](dynamics.md)). For tet4, the mass FEBio's one-point rule gives: density V / 16 in every entry of an element, from the same function as hex8 with the tet4 tables on the dedicated kernels (`consistent_mass`), and summed into the blocks of the matrix `warp.fem` assembles on that route (`FemSolidDomain.mass_coefficients`; the same for hex8 on request) |
| Trusses and springs sharing leaflet nodes | Draft, static and dynamic: a quad4 patch held by truss chords matches FEBio to 4e-12 ([trusses_and_springs.md](trusses_and_springs.md)) |
| The linear solve at application size | Direct solves carry the open mitral input; iterative solves open. In [linear_solve.md](linear_solve.md) |

FEBio also has two other quad shell domains, `elastic-shell-eas` and `elastic-shell-ans`, selected by the element types `q4eas` and `q4ans` or the control setting `shell_formulation`. The open mitral input does not use them. They are decision E1.

## 5. What FEBio does for the device elements

From `FEBioMech/FESolidDomainFactory.cpp`, `FEBioXML/FEModelBuilder.cpp`, `FECore/FEElementTraits.cpp` and `FEBioMech/FE3FieldElasticSolidDomain` at `e4df3f8`.

| Item | FEBio |
| --- | --- |
| Shell elements | `quad4` defaults to 8 integration points (2x2 in the surface, 2 through the thickness); `tri3` defaults to 6 (3 in the surface, 2 through the thickness) |
| penta6 | 6 integration points at the same surface coordinates (1/6, 1/6), (2/3, 1/6), (1/6, 2/3), the same two levels, and the same weight 1/6 as the tri3 shell |
| Three-field by default | On for hex8, penta6 and pyra5; off for tet4. A domain can override it with `three_field` |
| When it applies | Only when the material is an uncoupled material. `Holzapfel-Gasser-Ogden` is one |
| Three-field element data | Per element: the average dilatation and the average pressure, plus an augmented Lagrangian multiplier that is off by default |

In TPVR file 3599 the vessel is hex8 and penta6 with `Holzapfel-Gasser-Ogden`. Its `SolidDomain` records give no type, so FEBio's defaults apply and both run as `three-field-solid`. The device is tet4 with `isotropic elastic`, a plain `elastic-solid`. The tubes are tri3 shells with `neo-Hookean`.

### Uncoupled materials on shells (read and built December 4, 2026)

Read at `e4df3f8` for step X4 of the patch work (Handoff X; its design note, `patch_planning.md`, is on its own branch). FEBio has two shell domains an uncoupled material can run on, and which one it gets depends on the element and on the input.

| Item | FEBio |
| --- | --- |
| `elastic-shell` (`FEElasticShellDomain`) | No special case for an uncoupled material. `UpdateElementStress` calls the material's `Stress`, and the stiffness its `SolidTangent`, at each integration point. For an uncoupled material those are `FEUncoupledMaterial::Stress` = `DevStress` + U'(J) 1 and `FEUncoupledMaterial::Tangent` = `DevTangent` + U'(J) (1 (x) 1 - 2 I4) + U''(J) J 1 (x) 1, with J the point's own det F. No average over the element |
| `three-field-shell` (`FE3FieldElasticShellDomain`) | As the three-field solid: the element's dilatation eJ = v / V, one pressure U'(eJ) per element (plus an augmented Lagrangian term, off by default) added to `DevStress` at each point, and a dilatational stiffness. Registered in `FEBioMechModule.cpp` |
| Which one, with no `type` on the `ShellDomain` | `FESolidDomainFactory::CreateDomain`: an uncoupled material on a shell goes to `three-field-shell` when the element spec has `m_bthree_field`, otherwise `elastic-shell`. `FEModelBuilder` sets that flag from `m_b3field_shell` (false) or `m_b3field_quad` (true) on quad4 and from `m_b3field_shell` or `m_b3field_tri` (false) on tri3. So by default quad4 runs three-field and tri3 runs the pointwise form. A coupled material always gets `elastic-shell` |
| With a `type` | Format 4 (`FEBioMeshDomainsSection4::ParseShellDomainSection`) creates the named class directly (`CreateDomainExplicit`), whatever the material. Every shell input of `references/small_problems` and the open mitral input write `type="elastic-shell"` |
| Other switches | `use_three_field_shell`, `use_three_field_quad` and `use_three_field_tri` in `Control` are read by `FEBioControlSection.cpp` (format 2.5 and earlier), not by `FEBioControlSection3` or `FEBioControlSection4`; the `three_field` attribute of a domain by `FEBioMeshSection.cpp` (format 3), not by `FEBioMeshDomainsSection4` |
| `elastic-shell-eas`, `elastic-shell-ans` | Read below, "EAS and ANS shells" (decision E1). Neither has a three-field form: an uncoupled material on either runs pointwise, as on `elastic-shell` |

So the guess of the patch handoff holds for `elastic-shell`, but not for a quad4 domain without a type.

**Run in FEBio 4.13.0 (`e4df3f8`, the pinned build), December 4, 2026.** Inputs from `references/small_problems/generate_shell_materials.py`, references in `references/small_problems/febio/sm_*.json`. One tri3 and one quad4 shell element, tipped out of the xy plane, clamped at one edge on both faces, the other nodes pulled in x on both faces with a small force in z, thickness 0.1.

- All six uncoupled materials a patch could use run on both elements with `type="elastic-shell"` and converge (`Mooney-Rivlin`, `Ogden`, `Veronda-Westmann`, `Holzapfel-Gasser-Ogden`, `trans iso Mooney-Rivlin`, `Fung orthotropic`; 30 to 55 iterations over ten steps).
- Without a type, the tri3 result is the same as with `type="elastic-shell"` to every logged digit (`sm_tri3_mooney_rivlin_default`), and the quad4 result is not (`sm_quad4_mooney_rivlin_default`, three-field): with Mooney-Rivlin, k = 5000 and c1 + c2 = 155 (k / mu about 16), the free nodes end at uz = -0.316 and +0.216 on `elastic-shell` and at -0.026 and -0.032 on `three-field-shell`; the element stress is (sx, sy, sz) = (175, 66, 55) against (137, 11, 6.7).
- The pointwise form locks as the bulk modulus grows. The same elements, held in x and bent by a force of 0.02 in z (`sm_<shape>_bend_<domain>_k<k>`), deflection of the free nodes:

| k (k / mu) | tri3 `elastic-shell` | tri3 `three-field-shell` | quad4 `elastic-shell` | quad4 `three-field-shell` |
| --- | --- | --- | --- | --- |
| 310 (1) | 1.240e-3 | 1.241e-3 | 1.228e-3, 1.534e-3 | 1.227e-3, 1.536e-3 |
| 5000 (16) | 1.192e-3 | 1.214e-3 | 1.163e-3, 1.467e-3 | 1.217e-3, 1.522e-3 |
| 500000 (1600) | 1.043e-3 | 1.209e-3 | 0.188e-3, 0.301e-3 | 1.215e-3, 1.520e-3 |

  At k = 500000 the quad4 on `elastic-shell` deflects about a fifth of what it does on `three-field-shell`, and its through-thickness stress sz is 3.0 against 0.09. The tri3 loses 14 percent. Neither domain is FEBio's default for the other shape, so a tri3 mesh and a quad4 mesh of the same patch with a near-incompressible uncoupled material run on different formulations unless the input names one.

Decision E7; built as described under "As built" below.

**On a mesh (December 4, 2026).** MJ chose option (b) of E7 on December 4 (build `elastic-shell` with the pointwise pressure, accepted for an explicit type and for the tri3 default, quad4 without a type still refused), on the condition that a first check on a mesh did not contradict it. It does. The 18 tri3 of the `sh_tri3_patch` sheet in Mooney-Rivlin (c1 + c2 = 155, small-strain mu 310) under a follower pressure of 0.3, on both domains (`sm_patch_mooney_rivlin_<elastic|three>_k<k>`), largest displacement:

| k (k / mu) | `elastic-shell` | `three-field-shell` | Ratio |
| --- | --- | --- | --- |
| 310 (1) | 0.1558 | 0.1747 | 0.89 |
| 5000 (16) | 0.0713 | 0.1737 | 0.41 |
| 50000 (160) | 0.0263 | 0.1728 | 0.15 |

At the k / mu of the patch materials here (about 16) the pointwise form deflects 41 percent of the three-field form on the mesh, against 2 to 4 percent lost on one element; the three-field form moves by 1.1 percent over the whole range. So the build of (b) alone was held and the question went back to MJ (`tests/test_shell_materials.py` holds these references). Not tried: a finer mesh and quad4 sheets.

The question this leaves for the FEBio developers, whether the tri3 default is deliberate, is question 34 of [open_questions.md](open_questions.md).

**As built (December 4, 2026; decision E7, (c)).** FEBio's `three-field-shell`, where FEBio runs it: a `ShellDomain` of tri3 or quad4 that names it, and a quad4 `ShellDomain` without a type (`compiled.shell_uncoupled_domain`, `steps.is_three_field`).

- It is the three-field solid's domain (`elements/three_field_domain.py`) on the solid a shell's two faces make, as `elastic-shell` is the brick domain on it: `ThreeFieldDomain(..., shell=True)` with the shell's X and entries (`analysis/steps.py`, `select_domain`), so the element dilatation eJ = v / V, the pressure U'(eJ), the deviatoric stress at each point plus that pressure, the dilatational stiffness and the exact `linearize` are the solid's. A reading of `FE3FieldElasticShellDomain` against `FE3FieldElasticSolidDomain` at `e4df3f8` found these the same in a static step, and four differences where alpha_f is below 1: eJ at the end of the step, no alpha_f in the stiffness, the pressure at the midpoint rule, and the velocity of a material point set only in a dynamic step. Those are not built, so the coverage report refuses a `three-field-shell` part in a model with a dynamic step (`steps.three_field_shell_rows`). `laugon` 1 is refused as on the solid.
- An uncoupled material on `elastic-shell`, by name or as FEBio's default for tri3 without a type, is refused, with a note that names `type="three-field-shell"` as the way to run it (`compiled.SHELL_POINTWISE_NOTE`). FEBio's pointwise form (option (b)) is not built.
- Compared with FEBio 4.13.0 (`e4df3f8`) on CPU (`tests/test_shell_materials.py`), largest difference over all states as a fraction of the largest value, in the order MJ set (basics first): one tri3 and one quad4 in Mooney-Rivlin at k / mu = 16, stretched (3e-13 and 3e-12) and under a small follower pressure (2e-11 or less; `sm_<shape>_three_<stretch|pressure>`); one quad4 without a type 4e-12; the bending series on `three-field-shell` for tri3 and quad4 at k / mu of 1, 16 and 1600, 6e-10 or less (the stress at 1600); the 18-tri3 sheet in Mooney-Rivlin at k / mu of 1, 16 and 160, the same sheet in each of the other five uncoupled patch materials at k / mu of about 16 (`sm_patch_<material>`), the sheet as 9 quad4 without a type (`sm_patch_quad4_mooney_rivlin`), and the tri3 sheet on a finer mesh, 6 x 6 cells cut into 72 tri3, at k / mu = 16 (`sm_patch_fine_mooney_rivlin_three`), 8e-12 or less. The finer sheet deflects 0.496 at most, against 0.174 for the 18 tri3: the coarse sheet is far from converged in the mesh, in FEBio as here.
- Gradients of a displacement in c1, c2 and k of Mooney-Rivlin and in the pressure, through the tri3 sheet at k / mu = 16 and through the quad4 sheet, agree with central differences to 1.9e-8 and 2.1e-9 relative; k on quad4 to 7.7e-7, where its derivative is a millionth of that of c1.
- Not built: `elastic-shell` with an uncoupled material; `three-field-shell` in a dynamic step; the EAS and ANS shells (E1). Meshes finer than 72 tri3 have not been compared.

### EAS and ANS shells (read and measured December 4, 2026)

Step 5 of the order MJ set for the patch work (shells against closed forms, `three-field-shell`, patch constraints, shell outputs, then these, then decision P2 of [patch_planning.md](patch_planning.md)). Read in `FEBioMech/FEElasticEASShellDomain.cpp` and `FEElasticANSShellDomain.cpp` at `e4df3f8`, with what they call; line numbers are of that commit. Nothing here is built.

**How an input asks for them.**

| Item | FEBio |
| --- | --- |
| Registered names | `elastic-shell-eas` (`FEElasticEASShellDomain`) and `elastic-shell-ans` (`FEElasticANSShellDomain`), `FEBioMechModule.cpp` 637 and 638. Both derive from `FESSIShellDomain`, as `elastic-shell` does |
| Asked for by | (1) `type="elastic-shell-eas"` or `"elastic-shell-ans"` on a format-4 `ShellDomain` (`FEBioMeshDomainsSection4::ParseShellDomainSection`, 260 to 277, `CreateDomainExplicit`); the suite's `sh62` does this. (2) The element types `q4eas` and `q4ans` (`FEModelBuilder.cpp` 502 and 503: quad4, `FE_SHELL_QUAD4G8`, and the default formulation). (3) `shell_formulation` 2 or 3 in `Control` (`FEBioControlSection3.cpp` 80 to 89, and the 2.5 reader) |
| Shapes | `FESolidDomainFactory::CreateDomain` (136 to 152) gives either one to quad4, tri3, quad8 and tri6 alike. The assumed strains are written for four nodes only (`CollocationStrainsANS` and `EvaluateANS` begin with `if (el.Nodes() == 4)`, EAS file 1482 and 1645, ANS file 1129 and 1292); on another shape they do nothing. The enhanced strain (`GenerateGMatrix`) has no test of the shape. So on tri3 `elastic-shell-ans` would be the compatible strain and `elastic-shell-eas` the enhancement alone; neither is measured here, and decision E1 is about quad4 |
| Integration | quad4 is `FE_SHELL_QUAD4G8`: 2 x 2 points in the surface, 2 through the thickness, as `elastic-shell` |
| Settings | `shell_thickness` (`FEShellDomainNew`), `shell_normal_nodal` (`FESSIShellDomain`), `secant_stress` and `secant_tangent` (EAS file 42 and 43, ANS file 42 and 43). `secant_tangent` is stored and not read by either domain: the stiffness always calls `MaterialTangent(mp, E)` |
| Materials | Any `FESolidMaterial`, coupled or uncoupled (the factory has no three-field branch for them). The stress and tangent are asked for at a given Lagrange strain: `PK2Stress(mp, E)` and `MaterialTangent(mp, E)`. The default (`FESolidMaterial.cpp` 70 to 139) builds U from C = 1 + 2E by an eigen-decomposition, puts F = U into the material point, calls `Stress` and `SolidTangent`, and pulls them back: S = J U^-1 sigma U^-1 and the material tangent J c pulled back through U^-1 (`tens4dmm::pp`). `isotropic elastic`, `neo-Hookean` (and its AD form) and the trace-free neo-Hookean override both functions with closed forms. An uncoupled material is therefore pointwise, as on `elastic-shell` (section 5 above) |
| Output | No variable of its own. The stress of a point (`UpdateElementStress`, EAS 1073 to 1170, identical in the ANS file) is sigma = F S(E~) F^T / J with F the compatible deformation gradient and E~ the assumed (and enhanced) strain `el.m_E[n]`; so the plot and log `stress` is FEBio's usual variable, with the stress of the modified strain. `el.m_E[n]` is written by the residual (`EvaluateEAS`, `ElementInternalForce`), which in `FESolidSolver2` runs after `Update`, so by this reading the stress stored at a converged state is that of the strain of the iterate before the last update; at convergence the difference is within the tolerance. Not measured |
| Dynamics | `ElementMassMatrix` and `ElementInertialForce` are those of `elastic-shell` but for names (compared line by line): the consistent mass of the two faces, unaffected by the assumed or enhanced strain. The kinematics are evaluated at alpha_f, and the energy-conserving stress correction at alpha_f = 0.5 is the same |

**ANS (both domains).** `CollocationStrainsANS` (EAS file 1475 to 1636; the same in the ANS file) evaluates covariant Green-Lagrange strains on the midsurface (t = 0) at eight points of the element: the transverse shears E_13 at A (0, -1) and C (0, 1) and E_23 at D (-1, 0) and B (1, 0), and the normal strain E_33 at the four corners. `EvaluateANS` (1640 to 1700) puts in place of the compatible E_13, E_23 and E_33 at each integration point their interpolations: E_13 linear in s between A and C, E_23 linear in r between D and B (Bathe and Dvorkin's MITC4 shear), E_33 bilinear from the corners (Betsch and Stein's assumed thickness strain). The membrane components E_11, E_22, E_12 stay compatible. The virtual strains (`hu`, `hw`, per node and face) are interpolated the same way, and the geometric stiffness uses the matching products of the collocation shape functions (EAS file 737 to 796). The assumed E_13, E_23 and E_33 are taken at t = 0, so each is one value through the thickness.

`elastic-shell-ans` is this alone: `ElementInternalForce` (ANS file 191 to 259) and `ElementStiffness` (556 on) evaluate S = `PK2Stress(mp, E_ANS)` and its tangent at each of the eight points. No extra unknowns.

**EAS (`elastic-shell-eas` only).** ANS as above (`bool ANS = true`, EAS file 631; the internal force calls it always, 241), plus an enhanced strain with seven parameters alpha per element (`m_nEAS = 7`, `Init`, 114). At each point E~ = E_ANS + E_alpha, with the covariant components of E_alpha = (J_0 / J) T_0 M(r, s, t) alpha (`GenerateGMatrix`, 1206 to 1285): T_0 maps components from the element centre's basis to the point's, J_0 / J is the ratio of Jacobians, and the seven columns of M are r E_rr, s E_ss, t E_tt, r t E_tt, s t E_tt, r E_rs and s E_rs. Four columns enhance the membrane (the incompatible modes of a bilinear quad in in-plane bending); three make the thickness strain linear in t and let it vary over the surface. The last three are what the two-face kinematics lack (section 6, "Shells against closed forms": one thickness strain through the thickness, so 0.816 of Kirchhoff at v = 0.3).

The element keeps (`FEShellElement.h` 132 to 137, serialized in `FEShellElement.cpp` 215 to 218): alpha, alpha_t (at the start of the step), alpha_i (the increment in the step), f_a = int G^T S (7), K_aa^-1 = (int G^T C G)^-1 (7 x 7), K_ua and K_wa = int h^T C G (3 x 7 per node and face), and the strain E~ at each point. `EvaluateEAS` (1363 to 1471) recomputes all of these, and is called by both the residual and the stiffness, so each evaluation leaves its own in the element.

Condensation. The residual of the element is the usual -int h^T S(E~) plus K_ua K_aa^-1 f_a (`ElementInternalForce`, 217 to 308), and the stiffness is the usual constitutive and geometric parts at E~ less K_ua K_aa^-1 K_au (`ElementStiffness`, 604 to 674): the static condensation of f_a = 0 at fixed alpha. Update in Newton (`FESolidSolver2::Update`, `FESolidSolver2.cpp` 739 and 740, before the kinematics): alpha = alpha_t + alpha_i - K_aa^-1 (f_a + K_ua^T du + K_wa^T dw), with du and dw the increments of the two faces from the linear solve, and alpha_i accumulates the same correction (`UpdateEAS`, 967 to 999; `UpdateIncrementsEAS`, 1003 to 1038). On convergence alpha_t += alpha_i (`FESolidSolver2.cpp` 1198), and `PreSolveUpdate` sets alpha_i to zero at the start of each step (168). f_a is not driven to zero on its own: it is the condensed Newton update that removes it, one step behind, so at a converged state f_a is as small as the Newton tolerances leave it. The K and f used in that update are those of the last evaluation, which in a line search or a quasi-Newton iteration is the last residual, not the last stiffness.

By the same reading, a line search calls `Update` once per trial (`FELineSearch::DoLineSearch`, `FECore/FELineSearch.cpp` 90 to 195) with the displacement increment of that trial measured from the start of the iteration, and `UpdateIncrementsEAS` subtracts each trial's correction from alpha_i in turn; so after a line search of more than one trial alpha_i holds the corrections of all of them, while the displacements hold only the last. The next iteration's f_a corrects it, so a converged state still has f_a near zero. Not measured; it matters only for matching FEBio iteration by iteration.

**Measured: the closed-form grid on the three quad4 domains (FEBio 4.13.0, `e4df3f8`, the pinned build).** The quad4 cases of the grid of section 6 ("Shells against closed forms") again with `type="elastic-shell-eas"` and `"elastic-shell-ans"`, the same mesh, loads and edges (`generate_shell_closed_forms.py`, `FORMULATIONS`; `sh_cf_<problem>_quad4_<eas|ans>_<t>_<h>`, 60 inputs, 59 references in `references/small_problems/febio/`). Ratio to the closed form (h = 1.0 / 0.5 mm); the `elastic-shell` column is from the references of section 6:

| Problem | t | `elastic-shell` | `elastic-shell-eas` | `elastic-shell-ans` |
| --- | --- | --- | --- | --- |
| Biaxial stretch, sigma_xx | all | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Cantilever | 0.1 | 0.028 / 0.100 | 0.998 / 0.999 | 0.814 / 0.816 |
| | 0.3 | 0.196 / 0.455 | 0.998 / 1.000 | 0.815 / 0.816 |
| | 1.0 | 0.641 / 0.769 | 1.005 / 1.007 | 0.822 / 0.823 |
| Clamped plate | 0.1 | 0.036 / 0.128 | 1.003 / 1.004 | 0.819 / 0.820 |
| | 0.3 | 0.242 / 0.514 | 1.006 / 1.007 | 0.822 / 0.823 |
| | 1.0 (thick) | 0.711 / 0.817 | 1.043 / 1.045 | 0.859 / 0.860 |
| Plate, midsurface pin | 0.1 | 0.054 / 0.180 | 1.000 / 1.001 | 0.816 / 0.817 |
| | 0.3 | 0.319 / 0.590 | 1.003 / 1.007 | 0.819 / 0.821 |
| | 1.0 | 0.740 / 0.821 | 1.037 / 1.045 | 0.845 / 0.850 |
| Hencky, midsurface pin | 0.1 | 1.016 / 1.012 | fails / 1.009 | 1.009 / 1.009 |
| | 0.3 | 1.017 / 1.013 | 1.011 / 1.011 | 1.011 / 1.011 |
| | 1.0 (no closed form; over the membrane value) | 1.005 / 1.005 | 1.009 / 1.009 | 1.005 / 1.005 |

Closed forms with shear, for the thick rows: cantilever 1.009 at t = 1 (Timoshenko), simple support 1.013 (Mindlin); at t = 0.1 and 0.3 both are 1.001 or less.

Readings.

- **EAS removes the bending locking at the patch's thickness.** At t = 0.1 and 0.3 the three bending problems are within 0.8 percent of Kirchhoff on both meshes, at h / t from 1.7 to 10, where `elastic-shell` gives 3 to 59 percent. There is no Poisson factor left: the thickness strain linear in t (columns 3 to 5 of `GenerateGMatrix`) is what the two-face kinematics lack.
- **ANS removes the locking but keeps the two-face factor.** 0.814 to 0.823 at t = 0.1 and 0.3, against (1 - 2 v) / (1 - v)^2 = 0.816: the same on the coarse and the fine mesh, so independent of h / t, and the 0.82 that `elastic-shell` reaches only at h well below t (0.820 at t = 1, h = 0.125, section 6). Its assumed E_33 is one value through the thickness, as `elastic-shell`'s.
- The membrane is unaffected: the biaxial stretch is exact on all three, and Hencky's membrane is within 1.1 percent at t = 0.1 and 0.3 on EAS and ANS, against 1.2 to 1.7 percent on `elastic-shell`.
- At t = 1 the plate with the midsurface pin is 2.4 to 3.2 percent above Mindlin's value on EAS and 2.1 to 2.8 percent above 0.816 times it on ANS: about the same on both, so it lies in the thick plate held at its midsurface edge rather than in the enhancement. The clamped plate has no thick-plate value here. Not looked into.
- **One failure.** `sh_cf_hencky_mid_quad4_eas_t01_h10` stops in its first step (0.05 of the load) with a negative Jacobian; there is no automatic time stepper in these inputs. The flat membrane resists the first pressure only by bending, so the first Newton step is far too long on every domain that is not locked (FEBio's displacement norm 7.4e5 here, 4.9e5 on ANS at the same mesh, 2.7e6 on EAS at h = 0.5); on this input alone a later iterate of that step inverts an element. The same input with 200 steps of 0.005 runs to the end in FEBio (621 iterations) and gives 1.009, as ANS does; that run is not stored.
- **Cost in FEBio.** The same number of iterations on all three (Hencky, t = 0.3: 84 or 85 at both mesh edges; 2 to 4 on the one-step cases). FEBio's solve time on that case, one thread: 0.7 s `elastic-shell`, 5.0 s EAS, 3.2 s ANS at h = 1.0; 4.6, 20.2 and 13.7 s at h = 0.5. That is FEBio's implementation; it says nothing of what one here would cost.

`tests/test_shell_eas_ans.py` holds the references (input hash, version), this table as data against them, the readings above on the data, and that FEBio-Warp refuses both domains by name (the coverage report: "not yet supported"). `tests/test_shell_closed_forms.py` runs FEBio-Warp on the `elastic-shell` cases only.

## 6. Proposed for the device elements

| Topic | Proposal | Why |
| --- | --- | --- |
| Wedge kernel | One six-node kernel with FEBio's six points, used for penta6 solids and, with the back face built from the directors, for tri3 shells | The run path does the same with eight nodes for hex8 and quad4 shells. To confirm on single elements |
| Why not `warp.fem` for penta6 | A dedicated kernel | `warp.fem` in Warp 1.19.0 has tetrahedral and hexahedral meshes and grids, and no wedge mesh |
| Three-field solid | Two passes inside `update`: first the element's average dilatation, then stress at each point from the deviatoric response at the point and the pressure from the average | A kernel over elements computes the average and a kernel over points reads it. No host step |
| Three-field tangent | The extra volumetric term couples nodes of the same element only | The block pattern of the domain is unchanged |
| Material interface | The uncoupled model supplies its deviatoric stress and tangent and its volumetric function separately | The uncoupled HGO of the material layer is written as this split and agrees with FEBio at a point |
| Per-element axes | The domain reads `mat_axis` element data into a per-element device array when it is built. Built November 30, 2026, as the geometry row of each element ([materials.md](materials.md), "Per-element material axes") | Open item 3 |
| Selection | `select_domain` mirrors `FESolidDomainFactory`, with FEBio's defaults for `three_field` | The same input then picks the same formulation as FEBio |

**As built: penta6 (November 30, 2026).** The dedicated kernel of the brick domain (`elements/brick_domain.py`) took its number of element nodes as the literal 8. It is now a constant of the kernels made for a domain, 8 or 6, and the domain takes its tables (shape values, shape derivatives, weights) from the element: `FEHex8G8` or `FEPenta6G6` (`elements/brick8.py`, `element_tables`). Nothing else differs between a hex8 and a penta6 part: update, internal force, stiffness blocks (36 per element for a wedge), consistent mass, strain and stress outputs, gradients. `select_domain` sends a penta6 part of a `SolidDomain` to it; an uncoupled material on penta6, which FEBio runs on the three-field domain, is refused by the material binding as it is on hex8. The hex8 and quad4 shell paths compute what they did (the comprehensive tier holds them).

Measured against FEBio 4.13.0 (`e4df3f8`), on CPU and on a Tesla P100 (`tests/test_penta6.py`): one element under a general homogeneous deformation has FEBio's neo-Hookean stress at its six points and nodal forces that balance and do the work of that stress (1e-13); the tangent equals central differences of the residual (1e-7) and is symmetric; the mass of a right prism is the product of the triangle's and the line's consistent masses. `bk_penta6_block` (static, every node above the base free, a nodal force and a body force): FEBio's 30 iterations, displacement to 2e-12 and stress to 4e-12 of the largest value. `bk_penta6_dynamic` (the same loads stepped on, mass damping, 100 steps): displacement, velocity and stress to 4e-9, FEBio converging each step to `dtol` 1e-7. Both inputs are loaded, not driven: a case whose loaded components are all prescribed cannot show the size of the internal force, which is how the tet4 fault of the same day went unseen.

**As built: tri3 shell (November 30, 2026).** The tri3 shell runs on the same kernel as the wedge of its two faces: nodes 0 to 2 of the wedge are the back face (position less the nodal director, on the `shell displacement`), nodes 3 to 5 the front face (on the `displacement`), as the quad4 shell is the brick of its two faces. FEBio interpolates a shell through its thickness between the two faces with the in-plane shape functions, which for tri3 gives the shape functions of penta6, and `FEShellTri3G6` has the points and the weight of `FEPenta6G6`; so nothing in the kernel is specific to the shell. This is decision E4 as option (a), on the evidence below; it stays Steve's to confirm. The directors are FEBio's averages over the element corners (`shell_directors`, which already took any number of corners), and the `shell thickness` output has three values per element.

Measured against FEBio 4.13.0 (`e4df3f8`), on CPU and on a Tesla P100 (`tests/test_tri3_shell.py`): one flat element under a general homogeneous deformation has FEBio's neo-Hookean stress at its six points, a volume of area times thickness times J, and nodal forces on both faces that balance and do the work of the stress; its tangent equals central differences of the residual (1e-7). `sh_tri3_patch` (a curved patch of 18 elements, one edge clamped, a nodal force and a body force, static): FEBio's 41 iterations, displacement to 1e-12 and stress to 9e-13 of the largest value. `sh_tri3_dynamic` (the same loads stepped on, mass damping, 100 steps): displacement, velocity and stress to 4e-8, FEBio converging each step to `dtol` 1e-7.

A pressure on tri3 facets was added on December 1, 2026 (`loads/pressure.py`, with FEBio's three-point rule `FETri3G3`; one surface may hold quad4 and tri3 facets). Measured against FEBio 4.13.0 (`e4df3f8`), on CPU and on a Quadro RTX 8000 (`tests/test_tri3_pressure.py`): the displacements and stresses of `sh_tri3_pressure` (the curved patch above with every facet loaded), `sh_tri3_pressure_bottom` (the back face, `shell_bottom`), `sh_mixed_pressure` (3 quad4 and 12 tri3 shells under one surface) and `bk_tet4_pressure` (two tri3 faces of a tet4 block) agree to 1e-9 of the largest value at every state. The cases above predate it, which is why they are loaded by a nodal force and a body force. Suite `sh65`, named as the larger check, cannot run yet for another reason: it has a `bearing load`.

**Measured: shells against closed forms (December 4, 2026, Handoff X1).** Eighty-four inputs of a grid written by `references/small_problems/generate_shell_closed_forms.py` (`sh_cf_*`): uniform biaxial stretch, a cantilever strip in cylindrical bending, a square plate clamped and simply supported under pressure, and Hencky's pressurised membrane, each on tri3 and quad4 `elastic-shell`, `isotropic elastic` (E = 10, v = 0.3), thickness 0.1, 0.3 and 1.0 mm, mesh edge 1.0 and 0.5 mm. The generator states each closed form, its source and the regime of each thickness; `shell_closed_forms.json` holds the values. A simple support and a membrane rim are held on the midsurface by FEBio's `linear constraint` boundary condition, x = -sx (and y, z) at each rim node with offset 0, the parent on the front face (the other way round FEBio drops the parent's residual: [constraints.md](constraints.md), section 8), so the midsurface stays at the mesh position and the edge is free to turn; Hencky's rim is also run pinned on the front face only and clamped (both faces held). Results, as ratio to the closed form (FEBio and FEBio-Warp give the same ratio wherever they agree):

| Problem | t = 0.1 (h 1.0 / 0.5) | t = 0.3 | t = 1.0 |
| --- | --- | --- | --- |
| Biaxial stretch, sigma_xx | 1 on both elements, to 1e-13 | 1 | 1 |
| Cantilever, tri3 | 0.031 / 0.106 | 0.212 / 0.467 | 0.656 / 0.772 |
| Cantilever, quad4 | 0.028 / 0.100 | 0.196 / 0.455 | 0.641 / 0.769 |
| Clamped plate, tri3 | 0.025 / 0.091 | 0.179 / 0.426 | 0.641 / 0.792 (thick) |
| Clamped plate, quad4 | 0.036 / 0.128 | 0.242 / 0.514 | 0.711 / 0.817 (thick) |
| Hencky, rim clamped, tri3 / quad4 | 0.979 / 0.993; 0.975 / 0.991 | 0.968 / 0.980; 0.965 / 0.979 | no closed form (w0 = 2 t) |
| Hencky, rim pinned on the front face, tri3 / quad4 | 0.994 / 0.991; 0.992 / 0.991 | 0.960 / 0.964; 0.958 / 0.963 | no closed form |
| Plate, midsurface pin, tri3 | 0.022 / 0.080 | 0.158 / 0.388 | 0.592 / 0.765 |
| Plate, midsurface pin, quad4 | 0.054 / 0.180 | 0.319 / 0.590 | 0.740 / 0.821 |
| Hencky, midsurface pin, tri3 / quad4 | 1.018 / 1.012; 1.016 / 1.012 | 1.019 / 1.014; 1.017 / 1.013 | no closed form |

Readings (the quad4 cases on FEBio's `elastic-shell-eas` and `elastic-shell-ans`, side by side with these, are in section 5, "EAS and ANS shells"). The biaxial stretch is exact on both elements. In bending both elements lock: at h / t of 2 to 10 the deflection is 3 to 50 percent of Kirchhoff's, and tri3 and quad4 lock about equally (cantilever at t = 0.1 refined to h = 0.125 in FEBio-Warp, not stored: 0.567 tri3, 0.564 quad4), so the locking follows h / t, not the triangle. Without locking a bent `elastic-shell` is still (1 - 2v) / (1 - v)^2 = 0.816 of Kirchhoff at v = 0.3, because the two faces are joined by a straight line (FESSIShellDomain at e4df3f8: x = r - D (1 - eta) / 2), so the thickness strain is one value through the thickness and sigma_zz = lambda kappa z in bending; measured on the t = 1 cantilever refined to h = 0.125: 0.820 at v = 0.3 and 0.997 at v = 0 (closed form with shear 1.009 and 1.006). In the membrane regime (Hencky, t = 0.1, w0 = 20 t) both elements are within 1 percent at h = 0.5 and within 0.5 percent of each other; the edge condition moves the result by 2 to 4 percent at t = 0.1 and 4 to 6 percent at t = 0.3 (midsurface pin the most flexible, front-face pin and clamp stiffer).

Against FEBio (4.13.0, `e4df3f8`), on CPU and on a Quadro RTX 8000 (`tests/test_shell_closed_forms.py`): every case of the grid takes FEBio's iterations and agrees to 5e-9 of the largest displacement and 3e-6 of the largest stress; FEBio-Warp's own CPU (SuperLU) and GPU (cuDSS) solutions differ by as much, the round-off of the thin shell's conditioning. With the pin written the other way round, sx = -x (`sh_cf_hencky_mid_sx_parent_tri3_t01_h10`), FEBio takes 267 iterations against 80 and ends 1.2e-2 of the largest displacement away, and on the plates at t = 0.1 and 0.3 it stopped at `max_refs`: by our reading it does not carry a shell-displacement parent's residual to the child ([constraints.md](constraints.md), section 8; [deviations.md](deviations.md), row 8k; question 33). FEBio-Warp carries it either way and is held on that input to FEBio's reference of the swapped form. The clamped plate on tri3 at t = 0.3 has the adjoint for E, v and the pressure (against central differences to 1e-5, the noise of the differences there).

**As built: three-field solid (November 30, 2026).** `elements/three_field_domain.py` is a subclass of the brick domain, so it takes the hex8 and penta6 tables, the internal force, the material and geometric stiffness, the mass and the outputs from it. Its `update` is the two passes proposed above: a kernel over the elements for the dilatation eJ = v / V, the pressure ep = U'(eJ), the reference volume and the vectors g_a (the integral of grad N_a over the current element, which is the derivative of its volume with respect to node a); then a kernel over the points for the material's deviatoric stress and tangent at the point's own deformation gradient, to which it adds ep 1 and ep (1 (x) 1 - 2 I4). `linearize` adds FEBio's dilatational stiffness, (U''(eJ) / V) g_a (x) g_b, to the blocks the domain already has. The bulk modulus is one of the material's parameters and the tape passes through both kernels. `select_domain` mirrors `FESolidDomainFactory`: a `SolidDomain` of hex8 or penta6 with an uncoupled material, with no type or the type `three-field-solid`, runs on it; tet4 does not.

The penalty form is FEBio's default. **The augmented Lagrangian (December 6, 2026).** With `laugon` 1 on the domain (and `atol`, `minaug`, `maxaug`, FEBio's defaults 0.01, 0, 0) each element carries a multiplier Lk, 0 at the start. Its pressure is ep = Lk h'(eJ) + U'(eJ) and its dilatational stiffness gains Lk h''(eJ), with FEBio's h = ln. The domain is one of the terms the Newton loop augments after a converged iteration (`augment`, FE3FieldElasticSolidDomain::Augment): L1 = Lk + k ln(eJ) over the elements, converged when the norm of the multipliers changes by less than `atol`, not before `minaug` and always at `maxaug` above 0; otherwise Lk = L1 and the iteration goes on. Lk is history: it is committed with the step, taken back at the start of every attempt of a time step and on a rollback, and kept in the restart record. At alpha_f = 1/2 FEBio's midpoint stress replaces the pressure by a difference quotient of U, which has no Lk, while the tangent keeps ep with Lk; that is followed. `bk_hgo_three_field` (the block of `bk_three_field_penalty` with `laugon` 1, `maxaug` 10) agrees with FEBio to 2e-12 with FEBio's 64 iterations, two augmentations in each of its ten steps. Gradients through it are refused: Lk depends on the solution of every augmentation before.

Decision E5, checked: the three parts together equal central differences of the residual to 1e-7 of the largest entry, on a distorted hex8 and a distorted penta6, and the matrix is symmetric. So `linearize(exact=True)` reuses the Newton tangent, as for the other solids.

Measured against FEBio 4.13.0 (`e4df3f8`), on CPU and on a Tesla P100 (`tests/test_three_field.py`). One hex8 under a general homogeneous deformation: eJ is det F, ep is U'(det F) and the mean stress at the eight points is ep; under a deformation that varies, the points differ in their own volume ratio and share the element's pressure. The three stored `mp_hgo_uncoupled_*` inputs, with the element put at FEBio's logged deformation gradients: stress to 1.3e-9 of the largest value, which is what twelve logged digits of F leave after the bulk modulus. `bk_three_field_penalty` (8 hex8, stretched 20 percent with the sides free, k = 100 against c = 0.00764): displacement, reaction force and stress to 8e-11, in FEBio's 47 iterations on CPU and 46 on the GPU. `bk_three_field_wedges` (16 penta6 under a nodal force and a body force, every node above the base free): displacement to 3e-12 and stress to 3e-11, in FEBio's 42 iterations. Gradients of a displacement in every material parameter, the bulk modulus among them, and in the loads agree with central differences to 1e-5 of the largest.

Note for a reader of FEBio: `Holzapfel-Gasser-Ogden` sets `pressure_model` 3 for itself, so its pressure is k (J - 1 / J) / 2, not the default k ln J / J.

**As built: tet4 on the dedicated kernels (December 2, 2026).** tet4 is the fourth set of tables of the brick domain (`elements/brick8.py`, `element_tables`): four nodes in FEBio's order, the shape functions of `FETet4` (1 - r - s - t, r, s, t) and the one point of `FETet4G1` (the centroid, weight 1/6). The kernels are unchanged: they already took the number of nodes and points from the tables. `select_domain` sends a tet4 part of a `SolidDomain` to the brick domain, and `solids="warp.fem"` gives the route it had until now, for tet4 as for hex8 (decision E6). What a tet4 part gains by this is what the dedicated kernels have and the `warp.fem` domain does not: the `tangent_scale` of a material, the Lagrange strain output, and one implementation to maintain for the gradients.

The mass follows FEBio: `FEElasticSolidDomain::MassMatrix` integrates N_a N_b over the element's own points, so with one point every entry of a tet4 mass matrix is density times V / 16 (not the V / 10 and V / 20 of the exact integral). `consistent_mass` gives this from the tables with no special case, and the `warp.fem` route gives the same.

Measured, on CPU and on a Quadro RTX 8000 (`tests/test_tet4_dedicated.py`, `tests/test_tet4_mass.py`):

- The two routes on a distorted tet4 mesh: residual, tangent and stress agree to 1e-13 of the largest value and the mass to 1e-14 (measured differences: tangent 1e-15, stress 4e-15, mass 2e-16).
- One element under a homogeneous deformation has the neo-Hookean stress and the nodal forces of the closed form; an inverted element stops the update as a negative Jacobian.
- Against FEBio 4.13.0 (`e4df3f8`), with FEBio's iterations at every step: `tet4_block` (3 at each of 10 steps), `bk_tet4_pressure` (4, 4, 5, 5, 5, 6, 6, 6, 6, 7) and `bk_tet4_mass_damping` (6 at each of 100 steps, with the `FEBIO_4_13` preset), displacements and stresses within the tolerances the tests had on the `warp.fem` route.
- `tangent_scale` on tet4: a Lee-Sacks tet4 block with `tangent_scale` 1.25 takes FEBio's 93 iterations (11, 11, 10, 10, 9, 9, 9, 8, 8, 8) against 40 without it. FEBio does not converge on this block with a scale of 2 or more.
- The tangent equals central differences of the residual to 1e-7 of the largest entry (measured 5e-11) and the tape's derivative to 1e-12 (`assembly.coloring.check_tangent`; `tools/check_tangent.py --solids` runs it on an input from the command line: on `bk_tet4_pressure` at its last state, with `--tape`, 4e-16 or less on both routes, CPU and GPU).
- The adjoint gradient of a displacement with respect to the material parameters equals central differences to 1e-6 (measured 3e-9) on both routes, and the two routes' gradients agree to 1e-9 (`sensitivity/check.py`).
- The Lagrange strain of one element equals the closed form to 1e-13.
- Prestrain on tet4 (`tests/test_prestrain.py`; [prestrain_constraints.md](prestrain_constraints.md)): three blocks of 72 tet4, each a stored hex8 prestrain block with every hex8 split into six. `ps_tet4_block_held` (a prestrain gradient ramped on, no constraint) on both routes: FEBio's 3 iterations at each of 10 steps, stress to 2e-12 of the largest value. `ps_gpa_tet4_block` (the `prestrain` constraint): FEBio's 13 iterations over 4 augmentations, stress to 2e-12. `ps_in_situ_constraint_tet4_block` (the `in-situ stretch` constraint): FEBio's 27 iterations over 8 augmentations, stress to 4e-12. The constraints need the geometry by integration point of the dedicated kernels; with `solids="warp.fem"` the build refuses a prestrain constraint by name, for hex8 as for tet4.

Timing, with `tools/measure_newton.py` (`input` nonlinear settings, `auto` linear solver, `--solids` naming the route). The input is `tet4_block` refined: n cubes a side over the unit cube, each split into six tet4 as the stored input splits its one cube; neo-Hookean, bottom fixed, top pulled 0.3 in 10 steps. Both routes take the same 30 iterations and 30 factorizations and end at the same displacement norm. Wall time is the middle of three runs; the parts are from a fourth run with `--timing`, over the whole run.

| Mesh | Device | Route | Wall (s) | Tangent assembly (s) | Residual (s) | Factorization (s) |
|---|---|---|---|---|---|---|
| n = 24: 15,625 nodes, 82,944 tet4 | GPU | dedicated | 11.5 | 0.08 | 0.05 | 12.0 |
| | GPU | `warp.fem` | 14.1 | 0.81 | 0.31 | 12.9 |
| | CPU | dedicated | 566 | 5.6 | 0.77 | 548 |
| | CPU | `warp.fem` | 588 | 33.8 | 4.1 | 545 |
| n = 40: 68,921 nodes, 384,000 tet4 | GPU | dedicated | 123 | 0.22 | 0.07 | 121 |
| | GPU | `warp.fem` | 127 | 3.0 | 0.83 | 121 |

Hardware and libraries: Intel Core i9-9940X with `OMP_NUM_THREADS=4`; one Quadro RTX 8000 (driver 580.82.07); Warp 1.19.0, cuDSS 0.8.0.10 through nvmath-python 1.0.1, CuPy 14.2.0, NumPy 2.5.5, SciPy 1.18.1. The dedicated kernels assemble the tangent 6 to 14 times faster than the `warp.fem` route and evaluate the residual 5 to 12 times faster, but on this input the factorization is nearly all of the run on both devices, so the whole run gains 3 to 20 percent. The timed run with `--timing` synchronizes the device after each part, which is why its factorization time can exceed the wall time of the untimed runs.

Not measured, or not built:

- n = 40 on CPU: the first run was stopped after more than an hour, all of it in the CPU factorization, which does not depend on the route.
- No tet4 input of the FEBio test suite runs yet (17 inputs have tet4; those of the solid module need the ut4 domain, rigid bodies, Mooney-Rivlin with tractions or mesh adaptors), so the comparison with FEBio is on the three stored inputs above.
- The Lagrange strain of tet4 is checked against the closed form, not against a FEBio plot file.
- The generator of the timed block is not in the repository.
- The four-point rule `FETet4G4` and the ut4 domain are not built; FEBio's default for tet4 is the one-point rule built here.

## 7. Decision points

| ID | Decision | Options | Proposed | For |
| --- | --- | --- | --- | --- |
| E1 | Quad shell formulation for valves and patches | (a) `elastic-shell` only, as the open input uses. (b) Also plan for `elastic-shell-eas` or `-ans` | (a) until December 4, 2026. Reopened as step 5 of the patch order: FEBio's EAS shell removes the bending locking at the patch's thickness, its ANS shell removes it but keeps the two-face factor 0.816 (section 5, "EAS and ANS shells"). Build plan and the question for MJ below | MJ (Steve, Jeff for the valve) |
| E2 | Where shells live | (a) Dedicated kernels here. (b) A shell element in `warp.fem` | (a), without waiting. Question 13 of the materials note asks the Warp team about (b) | Warp team |
| E3 | The vessel wall | (a) Uncoupled HGO on a three-field element, as the open TPVR input. (b) Coupled HGO on standard elements for the faster tier | (a) for the reference tier. (b) is question 8 to Jeff in the materials note | Jeff |
| E4 | One wedge kernel for penta6 and tri3 shell | (a) Shared. (b) Separate | (a), if single elements match FEBio. Built as (a): the penta6 solid and the tri3 shell both run on the brick kernel generalized to n nodes, and both match FEBio (section 6, as built). Open for Steve to confirm | Steve |
| E6 | The default route of tet4 (December 2, 2026) | (a) The dedicated kernels, as hex8, with `solids="warp.fem"` for the route until then. (b) `warp.fem` stays the default for tet4 and the dedicated kernels are asked for. (c) Two arguments, one per shape | (a), as built: one argument, `solids`, names the route of both shapes (`"dedicated"`, the default and FEBio's value, or `"warp.fem"`). Both routes are FEBio's formulation and agree to round-off, so no result changes; the dedicated route is the one with `tangent_scale`, material geometry at the integration point and the strain outputs, and the one material history at integration points will be on (stage 7 of the nitinol design note, `docs/design/nitinol.md` of pull request 94). Recorded in [deviations.md](deviations.md), section 0. For MJ to confirm | MJ |
| E7 | Uncoupled materials on shells (December 4, 2026) | (a) Keep them refused on shells; use the coupled forms. (b) Build `elastic-shell` with the pointwise pressure, as FEBio, locking included (`FEUncoupledMaterial::Stress`). (c) Build `three-field-shell`, on the three-field solid's passes, with FEBio's names and its quad4 default | Decided by MJ, December 4, 2026: (c). MJ first chose (b), on the condition that a check on a mesh did not contradict it; it did (section 5, "On a mesh"). `three-field-shell` is built for an explicit type and for quad4 without a type, static steps only; an uncoupled material on `elastic-shell`, tri3 without a type among them, stays refused with a note that names `three-field-shell` (section 5, "As built"). Whether FEBio's tri3 default is deliberate is question 34 of open_questions.md | MJ, Steve |
| E8 | FEBio's EAS and ANS shells (December 4, 2026) | (a) EAS, with ANS built first as its stage. (b) ANS only. (c) Neither: `elastic-shell` with h at or below t. (d) Both as separate domains | Deferred until P2 of [patch_planning.md](patch_planning.md) (MJ, December 4, 2026). MJ adopted an order from a review of this branch: energy outputs, then a FEBio-only sphere-cap comparison, then P2, and E8 after that. If built, option (a), as the plan below, with these points: ANS first, with a stage zero in which the new convective kernels with no assumed strain reproduce `elastic-shell`; EAS's seven parameters solved locally in `update` and differentiated by the implicit form (the inner iterations never taped), a failed 7 x 7 solve flagged, and the difference in iteration counts from FEBio listed as a deviation; the material at a strain by the Cholesky route, with FEBio's closed-form overrides for `isotropic elastic` and neo-Hookean ported directly, a C~ that is not positive definite flagged, and `viscoelastic` and prestrain checked at points before the route is trusted; the excess at t = 1 and the coarse thin EAS case that fails recorded as FEBio against the closed form, not as the port against FEBio | MJ |
| E5 | Three-field tangent for the adjoint | Whether FEBio's three-field stiffness is the exact derivative of its force has not been checked | Checked on one distorted hex8 and one distorted penta6: it is the exact derivative, to 1e-7 against central differences, and symmetric (section 6, as built) | Closed |

For gradients: every element here is a kernel over elements or points, so the tape differentiates `update` and `residual` as written. The check each new element owes is its tangent against finite differences of its own residual, which decides whether `linearize(exact=True)` can reuse the Newton tangent.

### E1: a build plan for the EAS and ANS shells (December 4, 2026; not started)

From the reading and the table of section 5, "EAS and ANS shells". quad4 only: FEBio applies the assumed strains to four-node elements alone, and only quad4 is measured.

**Where they sit.** The quad4 shell already runs as the brick of its two faces (`BrickDomain`, hex8 tables, `analysis/steps.py`, `select_domain`), and the brick's natural coordinates are the shell's (r, s in the surface, t through the thickness). Both domains would be subclasses of it, as `ThreeFieldDomain(shell=True)` is, selected by the `type` name and by `q4eas`, `q4ans` and `shell_formulation` 2 and 3 (the three ways FEBio has; the reader would need the element types and the `Control` tag).

- **ANS** adds no unknowns. `update` becomes two passes, as the three-field shell's: a kernel over elements for the eight collocation strains on the midsurface (covariant, from the current and reference base vectors at A to D and the corners), then a kernel over points that puts E_13, E_23, E_33 in place of the compatible ones and evaluates the material at the strain E~. The internal force and the stiffness are then written in FEBio's convective form (h^T S, h^T C h and the geometric term with the collocation products), not in the spatial form the brick uses today; a third family of kernels beside the brick's.
- **The material at a strain.** FEBio passes E~ and forms U from 1 + 2 E~ by an eigen-decomposition. Its derivative is undefined where two eigenvalues meet, the reference state among them, which the tape would differentiate. Proposed: any F~ with F~^T F~ = C~ gives the same S and material tangent for a material that depends on C alone (every hyperelastic one, with its axes in the reference configuration), and the Cholesky factor of C~ is smooth on all of it. To check at points against FEBio's U route before anything else.
- **EAS** is ANS plus seven parameters alpha per element, the condensed unknowns. Unlike the three-field pressure, alpha is not a function of the displacement in closed form: it is the root of f_a(u, alpha) = 0, element by element. Two ways:
  - (i) FEBio's: alpha is element state, corrected after each linear solve from the increment of the nodal values, alpha += -K_aa^-1 (f_a + K_ua^T du + K_wa^T dw), with the residual carrying K_ua K_aa^-1 f_a. The domain then needs the iterate's increment and the boundary of each step from the Newton loop (the history mechanism of `BrickDomain.commit` covers the step; the increment is new), and FEBio's line-search accumulation (section 5) to match FEBio iteration by iteration.
  - (ii) A local solve: `update` takes Newton steps on f_a = 0 in each element (7 x 7, a few steps, inside the point and element kernels), starting from the alpha of the last update. alpha is then a function of u, the residual is the condensed one with f_a = 0, and no hook in the Newton loop is needed. The converged state is FEBio's to the Newton tolerances; the iteration counts may differ from FEBio's, which the lab's comparisons have so far matched.
  Proposed: (ii), unless matching FEBio's iterations is wanted; then (i), at the cost of the line-search detail.
- **Per element**, on the device: alpha (and alpha at the start of the step, for (i)), K_aa^-1 (7 x 7), K_ua and K_wa (3 x 7 per node and face) and f_a: about 240 numbers for a quad4, plus the strain at its eight points; of the order of what the brick already keeps there (a stress and a tangent at each point).

**What the adjoint needs.** At a converged state the equations are R(u, alpha, p) = 0 and f_a(u, alpha, p) = 0. Eliminating alpha, the adjoint system is the transpose of the condensed tangent K_uu - K_ua K_aa^-1 K_au, which is the Newton tangent FEBio forms, provided FEBio's full EAS stiffness is the exact derivative of its residual and of f_a. That is an E5-like check, on one distorted element against central differences of the residual with alpha solved (for (ii), the residual as a function of u alone). The right-hand side for a parameter is dR/dp - K_ua K_aa^-1 df_a/dp at fixed u and alpha: the tape gives it if the condensed residual is written as a kernel over elements with K_ua K_aa^-1 read from the last update and held fixed. So the adjoint can be exact, as the three-field solid's `linearize` is, if the check passes. For an elastic material alpha carries no path: f_a = 0 fixes it from u at each converged state, so the step-to-step chain of a multi-step adjoint is that of `elastic-shell`. ANS alone needs nothing beyond the usual tangent check.

**Tests, from one element up**, each against FEBio 4.13.0 (`e4df3f8`) or a closed form:

1. Point: S and the material tangent at a given E~ by the Cholesky route against FEBio's U route, for `isotropic elastic`, neo-Hookean and one anisotropic patch material.
2. One flat quad4 under a homogeneous deformation (the membrane patch): ANS and EAS give the compatible stress, and alpha stays zero; then one element bent: the collocation strains and alpha against values from FEBio's log of the same input.
3. One distorted element: the tangent against central differences of the residual (with alpha solved), symmetric; the tape's derivative of the residual against differences.
4. The `sh_cf_*` quad4 grid on `-ans` and `-eas`: FEBio-Warp against the references stored here (iterations, displacement and stress at every state, the tolerances of `test_shell_closed_forms.py`), which also holds the closed-form table.
5. Suite `sh62` (EAS, quad4), if it passes the coverage report.
6. Gradients: one plate on each domain, the adjoint for E, v and the pressure against central differences.
7. Dynamics: refused at first, as the three-field shell; the mass is `elastic-shell`'s, so a dynamic step can follow once the static one matches.

**Size.** For scale, `brick_domain.py` is about 1050 lines and `three_field_domain.py` about 490. ANS: a subclass with the collocation and point passes, the convective force and stiffness and the Cholesky material route, about 700 to 900 lines with 400 of tests; one to two sessions. EAS on it: the G matrix, the per-element condensation and the alpha state, about 400 to 600 more with 300 of tests; two sessions, more for (i). An estimate, before any code.

**Decision E8 (for MJ): build EAS, ANS, both or neither.**

| Option | What it gives on the patch (t = 0.1 to 0.3, h = 0.5 to 1.0) | Cost |
| --- | --- | --- |
| (a) EAS, with ANS built first as its stage | Kirchhoff within 1 percent on every bending problem; membrane unchanged. ANS comes as the stage it is built on, so `-ans` is runnable too | Both estimates above |
| (b) ANS only | No locking, but 0.816 of Kirchhoff in bending at v = 0.3 (the two-face factor) | The ANS estimate |
| (c) Neither | `elastic-shell` at h at or below t: 0.82 of Kirchhoff, and a mesh 3 to 10 times finer in each direction than at h = 1.0 | None |
| (d) Both as separate domains without the staging | As (a) | More than (a) |

Proposed: (a), with (ii) for alpha, since the table shows EAS alone reaching the closed forms at the patch's thickness, and ANS is on the way to it at no extra cost. FEBio's default for quad4 stays `elastic-shell`, so nothing changes for an input that does not name these domains. Then P2 of [patch_planning.md](patch_planning.md), with X1's grid rerun over every shell formulation.

## 8. Verification

FEBio test suite first (commit `986005f`), then small inputs for what the suite lacks.

| Element | Suite problems | Gap, covered by a small input |
| --- | --- | --- |
| quad4 shell | `sh52` (one element, prescribed), `sh54` (one element, pressure), `sh02`, `sh06`, `sh05`, `sh56` (20 to 180 elements, nodal force or pressure), `dy13`, `dy14` (one element, dynamic) | Lee-Sacks on shells: the suite has no problem with that material. `sh_lee_sacks_pressure`. The closed-form grid on quad4 `elastic-shell-eas` and `elastic-shell-ans` (`sh_cf_*_quad4_eas_*`, `*_ans_*`, December 4, 2026): FEBio references only, neither domain is built (`tests/test_shell_eas_ans.py`) |
| Truss, spring | See [trusses_and_springs.md](trusses_and_springs.md) | |
| Three-field solid | `ma34` (uncoupled HGO, but with a rigid body) | `bk_three_field_penalty` (hex8) and `bk_three_field_wedges` (penta6), added November 30, 2026. `bk_hgo_three_field` (`laugon` 1, the augmented Lagrangian, December 6, 2026) |
| penta6 | `sh25` (mixed with hex8 and quad4, and a rigid wall) | `bk_penta6_block` and `bk_penta6_dynamic` (added November 30, 2026: 16 wedges under a nodal force and a body force, static and dynamic). |
| tri3 shell | `sh65` (23,268 elements, bearing load) | `sh_tri3_patch`, `sh_tri3_dynamic`, the tri3 pressure inputs (section 6), and the closed-form grid `sh_cf_*` on tri3 and quad4 (section 6, December 4, 2026). One tri3 element and the 18-element sheet of `sh_tri3_patch` with the coupled patch materials (isotropic Lee-Sacks, HGO unconstrained with a frame per element, Fung-ortho-compressible, Ogden unconstrained): `sm_tri3_*` and `sm_patch_*`, added December 4, 2026, to 6e-11 or better (`tests/test_shell_materials.py`). The uncoupled patch materials on `three-field-shell`: one element of each shape stretched, under a pressure and bent (`sm_*_three_*`, `sm_quad4_mooney_rivlin_default`, `sm_*_bend_three_*`), the tri3 sheet in all six and the quad4 sheet (`sm_patch_*`), to 6e-10 or better; on `elastic-shell` refused, and the stored references held to what section 5 says they show |
| tet4 | Among problems with neo-Hookean or isotropic elastic alone and no rigid bodies, only `te02` and `te03`, which use `ut4-solid`, a different formulation. Of the 17 inputs of the suite with tet4, 10 are in the solid module and none passes the coverage report (December 2, 2026: `ut4-solid`, rigid bodies, `Mooney-Rivlin` on tet4 with a traction, mesh adaptors) | `tet4_block`, `bk_tet4_pressure`, `bk_tet4_mass_damping` |

## 9. Design shells

Kept in view so nothing above closes them off. No implementation is proposed.

| Element | FEBio | What it would need here |
| --- | --- | --- |
| Beam | `linear-beam` domain with a beam material on section resultants | Built (November 30, 2026), static and dynamic: a `rotation` variable in the field table, and the rotation of the cross sections kept at the integration points and updated through the exponential map from the increment of every iterate. Its own note: [beams.md](beams.md) |
| Rigid part | `rigid-solid`, `rigid-shell` | Rigid body unknowns and a rule tying nodes to them. See [constraints.md](constraints.md). A body fixed in all six components needs neither and is built, as geometry with its nodes fixed (`constraints/rigid_parts.py`) |

## 10. Depends on

The choice between `warp.fem` and dedicated kernels (run path, section 5), and the material layer of pull request 2 for the uncoupled split and per-element axes.
