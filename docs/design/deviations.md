# Where this code differs from FEBio

For Steve Maas and Jeff Weiss. November 28, 2026. Nothing here is settled.

**The rule followed.** FEBio decides the inputs, the formulations, the names, the sign conventions, the defaults and the outputs. The internals are arranged for Warp: flat arrays on the device, one kernel per call, a fixed block pattern, and parameters as device arrays that carry gradients. Where the result of a run, or the path Newton takes to it, differs from FEBio's, it is listed here with the reason and, where there is one, the setting that gives FEBio's behavior back.

**Scope.** Trusses and springs, nodal loads, dynamics and mass damping, the linear solve, and contact in a run: the work of November 27 and 28. Differences in the material layer, the model and input and output are in their own notes ([materials.md](materials.md), [model.md](model.md)).

## 0. Defaults, and FEBio's value for each

Where this code has a form of its own beside FEBio's, one argument of `build_system` per area chooses between them, and FEBio's behavior is always one of its values. There is no switch for the whole package. `src/warp_febio/analysis/choices.py` is the one list; this table mirrors it.

| Area | Argument | Default | FEBio's value | Why the default is what it is | Rows below |
| --- | --- | --- | --- | --- | --- |
| Contact potential | `contact` | `"smooth"` | `"febio"` | The contact energy is smooth and its tangent exact, so gradients through closure are exact; fewer Newton iterations and less time; no facet crossings on the open mitral input; leaflet stresses as close to FEBio's as those of FEBio's form. A different model from FEBio's, chosen as the starting point on November 28 | 14a, 14c, 20a |
| Mass damping tangent | `damping_tangent` | `"exact"` | `"febio"` | One tangent for Newton and for the adjoint; the same solution in a quarter to a half of the iterations | 1 |
| Slide-line tangent | `slide_line_tangent` | `"exact"` | `"febio"` | The second derivative of the constraint's energy: one tangent for Newton and for the adjoint, and the same solution in fewer iterations (47 against 105 on the generated case) | 8a |
| Tension-only springs | `springs` | `"febio"` | `"febio"` | FEBio's law is the default: rounding the corner changes the model by a length only the user can choose (`springs="smooth"` with `spring_smoothing_length`) | 11, 14e |
| hex8 solids | `solids` | `"dedicated"` | `"dedicated"` | Both values follow FEBio's formulation | |

How it is made apparent:

- `build_system(model)` takes the defaults. `build_system(model, contact="febio")` takes FEBio's contact potential, and `build_system(model, **FEBIO)`, with `FEBIO` from `analysis/choices.py`, FEBio's value in every area.
- When a default that is not FEBio's applies to the model in hand (it has contact; it has mass damping in a dynamic step; it has a slide-line constraint), the coverage report of the system has a row that says so and names the argument that gives FEBio's behavior. A model without contact or damping has no such row.
- `python -m warp_febio run` prints the choices in use, one line per area, and takes `--contact`, `--damping-tangent`, `--slide-line-tangent`, `--springs`, `--solids` and `--febio`.
- Every comparison with FEBio in the tests and examples asks for FEBio's value by name.
- A default moves away from FEBio's value only with a measurement and a row in this note (`tests/test_choices.py` holds the list of the three that have).

## 1. Differences that change a result or the path to it

| # | Area | FEBio | Here | Why | To get FEBio's behavior | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Mass damping, Newton tangent | Stiffness C/dt per unit mass, which is not the derivative of the damping force, C gamma/(beta dt). The shell domain adds it with the opposite sign of the solid and truss domains | The derivative, for every domain | One tangent for Newton and for the adjoint. Same solution in far fewer iterations: 325 against 1400 on the shell reference case, 416 against 902 on the solid one | `System.damping_tangent = "febio"`: FEBio's form per domain. It reproduces FEBio's iteration counts (902 of 902; 1400 against 1397) | D4, [dynamics.md](dynamics.md) |
| 2 | Quasi-Newton | BFGS with `max_ups` updates between reformations of the stiffness | Full Newton every iteration | Not a choice: BFGS is not built yet. The line search is FEBio's, as written. Where FEBio runs full Newton (`max_ups` 0), iteration counts match exactly, also where its line search acts (suite `co62`, `mi06`, `mi24`, `sh54`, `sh56`, `sh58`). Where FEBio uses BFGS the counts differ, and with them the automatic step sizes; the solutions agree to FEBio's tolerance | None yet | L6, [linear_solve.md](linear_solve.md) |
| 3 | `tangent_scale` on `isotropic Lee-Sacks` | Multiplies `c0` in the tangent only, to make Newton more robust (10 in the open mitral input) | Not applied: the exact tangent is used, and the coverage report says so | It does not change what Newton converges to. The open mitral input, which sets it to 10, closes without it; it is kept in mind as a robustness option for harder closures | None yet | T14, [materials.md](materials.md) |
| 4 | Slope of a spring's point curve | A central difference (`PointCurve::derive`) | The exact slope of the active segment | An exact tangent, for Newton and for gradients. The two agree to about 1e-7 away from a knot | None | [trusses_and_springs.md](trusses_and_springs.md) |
| 5 | Contact potential, `w_tol` | The normal test is applied per element pair | Per point pair (the contact draft's search) | Not a choice: the element-pair form is not built. On the self-contact reference case the two give the same result to 4e-11. On the open mitral input, which now runs through closure, the contact area is within one percent of FEBio's and the leaflet stresses within half a percent in the median, over FEBio's run | None yet | [contact_in_run.md](contact_in_run.md) |
| 6 | Contact potential, step rule | None of this kind | A step is rejected and cut if a node moves farther than `R_out` in one iterate | Beyond `R_out` a point can pass through a surface unseen by the potential (the contact note) | Not needed where steps are small | [contact_in_run.md](contact_in_run.md) |
| 7 | Linear solver | Pardiso, skyline, FGMRES and others, chosen in the input | Warp's CG, BiCGSTAB or GMRES on the device; a dense or sparse LU on the host; optionally NVIDIA cuDSS on the device. FEBio's linear solver settings are reported as having no effect | What runs on a GPU. The methods agree with each other to 3e-13 on the shell patch | Not applicable | L2, [linear_solve.md](linear_solve.md) |
| 8 | A truss of zero length | Divides by the length | Writes a status code; the step is rejected | A kernel cannot throw | Not applicable | [trusses_and_springs.md](trusses_and_springs.md) |
| 8a | `slide-line`, Newton tangent | A stiffness that is the derivative of the force only inside a segment of a fixed line with no multiplier | The exact Hessian of the constraint energy, symmetric. Same converged solution; 47 iterations against 105 on the reference case, and convergence at a penalty where FEBio's iteration fails | An exact tangent, for Newton and for the adjoint | `build_system(model, slide_line_tangent="febio")`, which sets `SlideLine.tangent`; then FEBio's iteration counts are reproduced | F1 of [shape_enforcement.md](shape_enforcement.md) |
| 8b | `sliding-elastic`, Newton tangent | The stiffness of `FESlidingElasticInterface`, with its slip branch | The exact derivative of FEBio's force with the target facet held; not symmetric. Same converged solution; iteration counts differ (45 against 55 on the reference case) | An exact tangent, for Newton and for the adjoint | None: FEBio's stiffness is not transcribed | F2 |
| 8c | Candidate target facets of `sliding-elastic` | From an octree within the search radius | From a `wp.Mesh` hierarchy of the target, each candidate then tested in double precision as FEBio tests it; a facet counts if its ray parameter lies within the search radius on both sides | The search on the device; the same facets as trying every facet on the reference cases. The window is this draft's reading of FEBio's intent | None | F3 |

## 2. Additions that FEBio does not have

Each is marked in the code and, where it can appear in an input, in the coverage report ("not a FEBio material: FEBio-Warp only").

| # | Addition | What it is | Relation to FEBio | Decision |
| --- | --- | --- | --- | --- |
| 9 | Rest length as a parameter array, trusses and springs | The rest length of each element is a device array that defaults to the distance between the reference nodes | The default is FEBio's value, so forward results are unchanged. Changing it makes chord length a design variable without moving nodes | C3, [trusses_and_springs.md](trusses_and_springs.md) |
| 10 | `tension-only linear truss` | FEBio's `linear truss` with no stress in compression, active at a stretch of exactly 1 | Names, parameters and the rule at the slack point follow `tension-only linear spring`. Equal to `linear truss` when every chord is in tension | C1 |
| 11 | `smooth tension-only linear spring` | FEBio's `tension-only linear spring` with the corner rounded over a band `smoothing_length` around the slack length | Equal to FEBio's law outside the band and for a width of zero. Inside it the force differs by at most E w / 4. For optimization, where the corner makes gradients one-sided | C9 |
| 12 | Axial force of a truss as an output | The chord tension per element | FEBio writes `stress` and `truss stretch` and has no axial force variable | C8 |
| 13 | Chord force on a node set | The resultant force the chords exert on a set of nodes (a papillary tip), as a vector and as an objective | The sum FEBio's `discrete element force` gives over the springs at those nodes | [trusses_and_springs.md](trusses_and_springs.md) |
| 14 | Gradients | Adjoint gradients through one equilibrium solve, or through the steps of a dynamic run by a reverse sweep, also with self-contact (smooth tier) | FEBio has no adjoint. Checked against central differences of this code | [sensitivity.md](sensitivity.md) |
| 14a | A smooth tier of the contact potential (`contact="smooth"`) | No normal test `w_tol`; exclusion by neighbors and by reference distance; weights from the reference configuration | The default of a run since November 28 (section 0); FEBio's form with `contact="febio"`. The smooth tier follows the original formulation (Kamensky et al. 2018) where FEBio departs from it, so that the contact energy is smooth and its tangent exact, which gradients through closure need. On the open mitral input its leaflet stresses are as close to FEBio's as those of FEBio's form | K6, K7, [contact_in_run.md](contact_in_run.md) |
| 14b | Smooth measures of contact for objectives (`contact/objectives.py`) | The contact energy, the sum of the pair forces, and a soft contact area: each point counted by t^2 / (t_0^2 + t^2) of its contact traction t against a traction scale t_0 | FEBio's contact area is a sum of step functions of the state, with a zero derivative almost everywhere. The soft contact area tends to it as t_0 goes to zero (checked on the two small cases to 1e-9). Gradients only with the smooth tier | [contact_in_run.md](contact_in_run.md), piece 7 |
| 14c | Contact points by facet size, smooth contact tier only | A quad facet whose longest edge is more than twice `R_out` gets a regular sub-lattice of contact points at a spacing of at most `R_out`, in place of the 2 x 2 Gauss points | FEBio has the 2 x 2 rule or, with `integration_rule` `higher-order`, 4 x 4 on every facet. With 2 x 2 everywhere, facets of opposing leaflets pass through each other for a short time on the open mitral input; with points by size they do not, at a fifth more points and no more time. FEBio's form of the law keeps FEBio's rule | [contact_in_run.md](contact_in_run.md), piece 10 |
| 14d | A count of intersecting facet pairs per converged state | Each facet as one or two triangles, tested pair by pair in double precision | FEBio's `check_intersections` fails the step on an intersection. Here it is counted and reported, in both tiers, and does not act on the solution | [contact_in_run.md](contact_in_run.md), piece 10 |
| 14e | `springs="smooth"` at build time | Runs every tension-only spring of an input (FEBio's `tension-only linear spring`, and a `nonlinear spring` whose point curve is that law, as the chords of the valve inputs are) as row 11's smooth law, with a smoothing length that must be given | Off by default. Not FEBio's model: within the smoothing length of the slack length the force differs by at most E w / 4, and the coverage report of the system lists each set it changes with that bound. With a length of zero the run is the input's. For optimization, where the corner of FEBio's law makes gradients one-sided | C9, [trusses_and_springs.md](trusses_and_springs.md) |

## 3. Same result, different arrangement

These do not change a result. They are listed so that a reader of the code knows where the structure departs from FEBio's and why.

| # | Area | FEBio | Here | Why |
| --- | --- | --- | --- | --- |
| 15 | Velocity and acceleration | On the nodes | Arrays of the State, one 3-vector per entry, updated by one kernel | A step is a function from one State to the next, which an adjoint over steps replays (D2) |
| 16 | Mass | Assembled into the global matrix by each domain | One number per stiffness block, computed once; the inertial force and the mass in the tangent go through the blocks that are already there | No second matrix pattern. Consistent mass, as FEBio (D1) |
| 17 | Mass damping | A body force integrated by each domain's element code | C times the mass blocks of the part times the velocity | The same integral, with no element code of its own. Limited to a whole part for now |
| 18 | Springs | One domain per `discrete` entry | One term per spring law, holding every discrete set with that law; sets keep their FEBio names | One launch for the chordae of a valve (C7) |
| 19 | Rest length | From the reference node positions, with the code that computes the current length | Computed on the device by a kernel with the arithmetic of the update kernels | So that an undeformed element has a stretch of exactly 1 on every device, as in FEBio. From NumPy on the host, one tension-only element in twenty started slack on CUDA |
| 20 | Contact tangent | Added to the global matrix; the matrix profile is rebuilt with the pairs | A matrix of its own, added to the structural matrix before the solve | The structural pattern and its map stay fixed for the life of the system |
| 20a | Contact pair list | Active element pairs are found again at every update | With the smooth contact tier, a list of the pairs within `R_out` plus a margin (0.2 `R_out`), kept while no contact point has moved farther than half the margin | The pairs it adds are beyond `R_out` and contribute nothing, so results are identical (measured: the same iterations and the same end state on the open mitral input). The pattern of the contact tangent then stays over many iterates, which spares a direct solver its analysis. Not used with FEBio's form of the law |
| 21 | Loads written inside a step | Activated when the step starts | With one step, built as loads of the model | The same for one step. Activation by step is reserved for several |
| 22 | A failed integration point | Throws | A status code per point, read once per update | A kernel cannot throw |
| 23 | Mass and damping coefficients | Evaluated from the material and geometry whenever a matrix is built | Computed once on the host when the system is built | The mass is constant. It does not follow later changes of density or truss area, and carries no gradient yet |
| 23a | A rigid body fixed in all six components | Six unknowns of the body, all fixed | Geometry: its nodes are fixed, it has no term, no mass and no shell displacement. A rigid body that can move is refused by the coverage report | Needs no rigid solver |
| 24 | `discrete` entries | `type="spring"` (or none) and `type="wire"` | Only springs; a `wire` entry, or settings inside `discrete`, is refused by the coverage report | Not built |

## 4. Checked and the same as FEBio

Points a reviewer might expect to differ, and that were checked against the source at `e4df3f8` and against runs.

| Point | Check |
| --- | --- |
| Time integration parameters for `rhoi` -1, in [0, 1], and otherwise; the velocity and acceleration update; the start of a step | `FESolidSolver2::Init`, `PrepStep`, `UpdateKinematics`; `bk_mass_damping` to 6e-14 over 200 steps |
| Initial accelerations from M a = F when a load acts at time zero, for solids and for both faces of a shell | `InitAccelerations`; `bk_mass_damping`, and step 1 of suite `sh58` |
| Consistent mass of hex8, quad4 shell and truss; the inertial force on alpha_m a + (1 - alpha_m) a_n; the mass scaled by alpha_m / (beta dt^2) | The domains' `MassMatrix` and `InertialForces`; suite `dy16` and `dy07` reproduce FEBio's iteration counts exactly |
| Nodal reaction forces: from the internal forces at free components; at prescribed components also the inertial force and mass damping, which FEBio's domains assemble element by element; zero at fixed components. Contact forces are not counted (the self-contact reference agrees without them). Whether surface loads are counted at prescribed components is not yet checked | `FESolidSolver2::Residual`, `FEResidualVector::Assemble` |
| Default density of an elastic material: 1 | `FESolidMaterial` |
| Truss and spring force and stiffness; `tension-only linear spring` active at exactly the slack length; the guard for a spring of zero length | [trusses_and_springs.md](trusses_and_springs.md), section 4 |
| Sign of the residual, external minus internal, for every term including contact | The run path note |
| `sliding-elastic` with `tension` 1 against a fixed surface: integration points, ray projection onto tri3 and quad4 facets, the facet kept while the ray still meets it, gap, traction, nodal forces with the current area; either orientation of the two surfaces | `FESlidingElasticInterface.cpp`, `FENormalProjection.cpp`; `se_patch_to_target`, `_flipped` and `se_patch_to_quad_target` to 1e-10 in displacement and 7e-13 in gap |
| `slide-line` force; a prescribed value per node from a `NodeData` map; nodes that no element uses left out of the analysis; `SMOOTH STEP` load curves; `Lagrange strain` and the principal strains of the log | `sl_fixed_curve`, `sl_moving_curve`, `sl_smooth_step`, `sh_annulus_map`; [shape_enforcement.md](shape_enforcement.md), section 7 |
| Contact potential, which pairs are left out: elements that share a node, and pairs closer than `R0_min` in the reference configuration, whichever of the two surfaces of the interface each element is listed under. Until November 28 this code applied both only within one surface, which was wrong where an input names one set of facets as two surfaces (the public FINESSE inputs do); FEBio's normal test hid it in FEBio's form of the law, and the smooth form showed it | `FEContactPotential::BuildNeighborTable` and `Update`; the fold case written with two surface names gives the same run as with one, in both forms |

## 5. Questions these raise

1. Is the sign of the body force stiffness in `FEElasticShellDomain::ElementBodyForceStiffness` intended? It is opposite to `FEElasticSolidDomain::BodyForceStiffness` and `FELinearTrussDomain::BodyForceStiffness`, and with mass damping on shells it roughly doubles the iteration count (row 1).
2. Would the derivative of the mass damping force, C gamma/(beta dt), be welcome as FEBio's stiffness for it?
3. Would a tension-only truss, and an axial force plot variable for trusses, be of use in FEBio (rows 10 and 12)?
4. Is the per-element-pair form of `w_tol` essential to the contact potential's results on valve models, or a cost saving (row 5)?
5. With the normal test `w_tol`, about a fifth of the contact area of the open mitral input at closure comes from pairs between nearby points of the same leaflet, not from one leaflet meeting another ([contact_in_run.md](contact_in_run.md), section 6). FEBio's contact area agrees with the one computed here to one percent, so the same is presumably true there. Is that known, and is the contact area used as a measure of coaptation? Excluding pairs by reference distance (`R0_min`) removes it.
6. On the open mitral input, with the default 2 x 2 contact points per facet, a few facets of opposing leaflets pass through each other for a short time as the leaflets first meet, where the elements are about three times `R_out` across, and separate again; with the `higher-order` rule they do not ([contact_in_run.md](contact_in_run.md), section 6, measured with this code). Is that seen in FEBio on valve models, is `check_intersections` or the `higher-order` rule recommended for them, and is there a rule for `R_out` against element size?
