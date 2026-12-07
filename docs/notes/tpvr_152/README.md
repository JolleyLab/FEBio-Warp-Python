# TPVR inputs of project 152: three runs, and FEBio on the baseline

Runs of December 6, 2026, of the three TPVR inputs of FEBio model repository project 152, as published (no change to any input):

- `sensitivity_baseline_sim.feb`
- `pericardial_patch_location_1_stiffness_1.feb`
- `pericardial_patch_location_2_stiffness_1.feb`

FEBio-Warp ran with `--preset febio`, so with FEBio's form of edge-to-surface sliding contact (form B, #156), on one Tesla P100 (16 GB) per run, Warp 1.20.0. FEBio 4.13.0 at `e4df3f8`, with MKL Pardiso (`build-mkl`), ran the baseline on the CPU with 16 threads. The plot files, logs and the scripts that read them are kept locally, not in the repository.

## FEBio-Warp, the three inputs

The baseline ran on main with the pool fix of #158 (commit `54d9446` of its branch); the two patch inputs on main at `a25713b`. "Iterations" are equilibrium iterations; a failed attempt is a time step that did not converge and was tried again with a smaller step.

| Input | Step | Time steps | Iterations | Failed attempts |
| --- | --- | --- | --- | --- |
| baseline | 1 | 13 | 125 | 0 |
| | 2 | 100 | 568 | 0 |
| | 3 | 101 | 492 | 2: t = 2.68 and 2.67909, no convergence in 50 reformations; the step was cut to 0.00909, then 0.00818 |
| patch, location 1 | 1 | 13 | 116 | 0 |
| | 2 | 100 | 790 | 0 |
| | 3 | 100 | 418 | 0 |
| patch, location 2 | 1 | 13 | 124 | 0 |
| | 2 | 100 | 588 | 0 |
| | 3 | 100 | 411 | 0 |

| Input | Wall | Card peak (`nvidia-smi`, whole card) | Plot states | Log files |
| --- | --- | --- | --- | --- |
| baseline | 2,414 s | 7,301 MiB | 4 (`PLOT_STEP_FINAL`) | the two `node_data` files, one record each at t = 3 |
| patch, location 1 | 2,515 s | 7,245 MiB | 214 (`PLOT_MAJOR_ITRS`) | none (the input asks for none) |
| patch, location 2 | 2,090 s | 7,391 MiB | 214 | none |

An earlier run of the baseline (the same input and form) took 114 iterations in step 1, against 125 here: the run-to-run spread on the GPU is about 10 percent even in step 1. That run stopped in step 2 on the memory of CuPy's pool (below) and kept no plot file.

**Largest frame-node penetration.** Each node of the frame's beam edge is projected onto the facets of each contact surface it meets (the two shell tubes, and the vessel, whose surfaces `stent_distal` and `stent_proximal` are the same 6,183 facets); the number is the largest distance behind a facet, in the model's length unit. At t = 0 the uncrimped frame lies 12.49 inside the vessel before any contact is active; that value is left out below.

| Input | t = 1 (end of the crimp) | t = 2 | t = 3 |
| --- | --- | --- | --- |
| baseline | top tube 0.0786, bottom tube 0.0599 | bottom tube 0.0533, vessel 0.2022 | vessel 0.1986 |
| patch, location 1 | top tube 0.0838, bottom tube 0.0600 | bottom tube 0.0505, vessel 0.2235 | vessel 0.2108 |
| patch, location 2 | top tube 0.0812, bottom tube 0.0608 | bottom tube 0.0526, vessel 0.2156 | vessel 0.2094 |

The patch inputs plot every time step (214 states: time zero and 13 + 100 + 100 time steps). Over all states of a step the largest values are, for location 1: step 1 top tube 0.0838, bottom tube 0.0809; step 2 top tube 0.0973, bottom tube 0.0732, vessel 0.2236; step 3 bottom tube 0.0751, vessel 0.2243. For location 2: step 1 top tube 0.0812, bottom tube 0.0809; step 2 top tube 0.1030, bottom tube 0.0719, vessel 0.2157; step 3 bottom tube 0.0760, vessel 0.2156. In step 1 the frame lies inside the vessel (up to 13.18) while it is crimped, before contact with the vessel is active, as at t = 0.

## FEBio on the baseline

| Step | Time steps | Iterations | Failed attempts |
| --- | --- | --- | --- |
| 1 | 13 | 115 | 0 |
| 2 | 100 | 480 | 0 |
| 3 | 100 | 423 | 0 |

Wall 7,097 s (1:58:17), of which 3,116 s in the linear solver and 2,707 s in the model update; FEBio's log gives no wall time per step. Its "Nr of equations" is 189,693 in step 1; see below. The plot file has 4 states.

FEBio has no failed attempts, so its beam retry rule (#167) never acted; FEBio-Warp's two failed attempts in step 3 ran before #167.

## The baseline, FEBio-Warp against FEBio

Nodal displacement, FEBio-Warp minus FEBio, at the plot states. "Rel" is relative to FEBio's largest |u| of that part at that time. The two node sets are those of the input's `node_data` records, read from the plot files by node id.

| t | Part | Nodes | Largest \|u\| (FEBio) | Largest difference | Rel | RMS difference | Rel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | frame (beam nodes) | 12,904 | 24.87 | 0.262 | 1.05e-2 | 0.0998 | 4.0e-3 |
| 1 | vessel (solid nodes) | 31,425 | 0 | 0 | | 0 | |
| 2 | frame | 12,904 | 21.67 | 0.219 | 1.01e-2 | 0.0879 | 4.1e-3 |
| 2 | vessel | 31,425 | 3.551 | 0.0463 | 1.30e-2 | 0.0100 | 2.8e-3 |
| 2 | VesselNodesOfInterestTop | 5 | 2.175 | 0.0253 | 1.16e-2 | 0.0192 | 8.8e-3 |
| 2 | VesselNodesOfInterestBottom | 5 | 0.303 | 0.0056 | 1.86e-2 | 0.0055 | 1.8e-2 |
| 3 | frame | 12,904 | 11.76 | 0.198 | 1.69e-2 | 0.0975 | 8.3e-3 |
| 3 | vessel | 31,425 | 5.223 | 0.0542 | 1.04e-2 | 0.0113 | 2.2e-3 |
| 3 | VesselNodesOfInterestTop | 5 | 2.225 | 0.0307 | 1.38e-2 | 0.0219 | 9.9e-3 |
| 3 | VesselNodesOfInterestBottom | 5 | 5.215 | 0.0145 | 2.8e-3 | 0.0136 | 2.6e-3 |

The vessel does not move in step 1 in either code (both sets are zero at t = 1), and the shell tubes, whose motion is prescribed, agree exactly at every state.

| t | Surface | Largest frame-node penetration, FEBio-Warp | FEBio |
| --- | --- | --- | --- |
| 1 | top tube | 0.0786 | 0.0775 |
| 1 | bottom tube | 0.0599 | 0.0570 |
| 2 | bottom tube | 0.0533 | 0.0516 |
| 2 | vessel | 0.2022 | 0.1945 |
| 3 | vessel | 0.1986 | 0.1933 |

| Step | Iterations, FEBio | FEBio-Warp |
| --- | --- | --- |
| 1 | 115 | 125 (114 in the earlier run) |
| 2 | 480 | 568 |
| 3 | 423 | 492 |

**Reading.** The difference is there at t = 1, at the end of the crimp and before the release, at 1e-2 of the frame's largest displacement, stays at about that size to t = 2, and on the frame grows to 1.7e-2 (RMS 8.3e-3) by t = 3; FEBio-Warp's penetration is 1 to 5 percent deeper at every state, and its iteration counts in steps 2 and 3 are 16 to 18 percent higher, more than the spread between two of its own runs in step 1.

**A likely cause, not proven** (from the two logs and the plot files, nothing run for it):

- The first iteration at t = 0.1 is the same in both to 7 digits (residual 2.526943e+15, energy 3.172828e+09, displacement 1.383004e+04), so both start from the same residual and stiffness.
- From the second iteration the two linear solves differ at about 1e-4 (energy 2.602035e+05 here, 2.601670e+05 in FEBio), on a system whose first residual norm is 4e+20.
- At t = 0.169049 FEBio takes 14 iterations and FEBio-Warp 13, so the auto stepper (`opt_iter` 10) takes the next time step to t = 0.22818 in FEBio and 0.230224 here, and every later time differs. The crimp is dynamic and frictionless, so its end state depends on the path.
- Most of the frame's difference at t = 1 is a rigid spin of 0.0089 rad about the tube axis, a motion the frictionless tubes barely resist (RMS by direction: 0.088 circumferential, 0.044 radial, 0.014 axial). With the best rigid motion removed, the difference is 0.049 RMS and 0.19 at most (2e-3 and 8e-3), about the size of the penalty penetration.
- Time steps converge well inside their tolerances (in FEBio at t = 0.1 the last displacement norm is 0.027 against 3.1 required), so the tolerances alone do not set the size.

Two runs would decide it: both codes on one fixed time grid (no auto stepper); and two FEBio-Warp runs of the baseline compared at t = 1, which gives its own spread to judge the 1e-2 against.

## Equation count: FEBio's 189,693 against 178,893 unknowns here

The same system, counted two ways. FEBio numbers equations in `FESolver::InitEquations` (`FECore/FESolver.cpp`, lines 431 to 433 and 455 to 457 at `e4df3f8`): an open dof gets an equation, a fixed dof gets -1, and a prescribed dof gets `-neq - 2` and is still counted. So "Nr of equations" includes the prescribed dofs and not the fixed ones.

Counted from the input (93,986 nodes, of which 46,057 are in no element):

- Solid nodes: 31,425 x 3, less `Fix Vessel` 1,190 x 3: 90,705.
- Beam nodes: 12,904 x 6, less `ZeroRotation19` 9 x 3 and `Fix Stent Z` 9 (step 1): 77,388.
- Tri3 shell nodes of the two tubes: 3,600 x 6: 21,600.
- Sum: 189,693, FEBio's count in step 1; steps 2 and 3 release `Fix Stent Z`: 189,702, FEBio's count there.

Here the unknowns are the free dofs only: 189,693 less the 3,600 x 3 = 10,800 displacement dofs of the shell nodes that `normal displacement` prescribes, 178,893. The shell's other dofs (sx, sy, sz) stay free, as in FEBio.

## CuPy's pool and cuDSS

The first run of the baseline stopped in step 2 with a Warp allocation out of memory. The block pattern of the stiffness changes at almost every reformation with contact, so `"cudss"` makes a new analysis each time, and CuPy's default pool kept the blocks of the old ones: 11,939 MiB held with 432 MiB in use at the 234th reformation. #158 empties the pool of the solver's device when an analysis is replaced; with it the baseline peaked at 7,301 MiB on the card. The measurements are in [linear_solve.md](../../design/linear_solve.md#cupys-pool-and-a-pattern-that-changes-size).

## FEBio's `node_data` files record other nodes

FEBio's two `node_data` files of the baseline (`VesselNodesOfInterestTop` and `VesselNodesOfInterestBottom`) hold nodes other than the ones the sets name. The output section stores each node of the set by its position in the mesh plus 1 (`FEBioXML/FEBioOutputSection.cpp`, line 201; the same in `NodeDataRecord::SetItemList`, `FECore/NodeDataRecord.cpp`, line 88), and `NodeDataRecord::Evaluate` (`FECore/NodeDataRecord.cpp`, line 66) then looks that number up as a node id and prints it as one. The two agree only when the ids run from 1 to N; the ids of these inputs do not (up to 151,997). So the set's node 125720, the 67,709th node of the mesh, is written as node 67709, with that node's position; checked by matching the written positions to FEBio's plot file at t = 3 for all ten nodes. FEBio-Warp writes the nodes the sets name, so the two codes' files cannot be compared, and the comparison above takes these nodes from the plot files. Asked of the FEBio team as question 37 of [open_questions.md](../../design/open_questions.md).
