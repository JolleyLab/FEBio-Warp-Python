# What differs after a failed time step: the beam's point history

The diagnosis (December 6, 2026; branch `mattjolley/retry-state-diagnosis`, from main `f374adb`). The
diagnosis changed nothing in the package; what was built from it is in the last section. FEBio 4.13.0 at `e4df3f8`, MKL Pardiso (`build-mkl`), one thread; here CPU and a
P100 (`cuda:5`), Warp 1.20.0.

## The state

**FEBio does not put the beam's integration-point data back after a failed time step; we do.**

- FEBio writes the model to a memory stream before each time step and reads it back after a failure
  (`FEAnalysis::Solve`, `dmp`). `FEElasticBeamMaterialPoint` (`FEBioMech/FEElasticBeamMaterial.h`) has no
  `Serialize`, and neither has `FEElasticBeamDomain`; the base `FEMaterialPointData::Serialize` writes
  nothing of its own. So `m_Rt`, `m_Ri`, `m_k`, `m_kn`
  stay as the failed attempt left them, while the nodes, the solver's totals and the load return to the
  last converged state. Still so on `origin/develop` `a2a2bdacd` (December 3, 2026). The velocities and
  accelerations of the points are not written either, but `UpdateElement` computes them from the
  restored nodes before any use.
- The retried time step then starts with `FEElasticBeamMaterialPoint::Update` (`m_Rp = m_Rt`,
  `m_Ri` = identity): its R_p is the rotation the failed attempt ended with, and its curvature `m_kn`
  is that attempt's too.
- Here `BeamDomain.begin_time_step` (`elements/beam_domain.py`) takes R_p, R, k and kn from the last
  converged state, always.

Nothing else differs in the cases below: the step size (`Retry`), the forced reformation (`Rewind`,
`m_bforceReform`), the counters, the prescribed increments and `m_Fd` all match, since with the one
state changed every iterate matches.

## The cases

`make_case.py` writes them; `run_ours.py <case> <device> [keep]` runs one here and prints the iterates.
`keep` replaces, in that process only, `BeamDomain.begin_time_step` by FEBio's (`Rp = R`, `Ri` =
identity, nothing else touched) and `rollback` by nothing.

**`retry_beam_1.feb`, the smallest: one `linear-beam` element, two nodes, no contact.** A cantilever of
length 0.2, root held and clamped, a nodal load of -2 in z over t = 0 to 0.5 at the tip; static, full
Newton, `max_refs` 3, the time stepper of E7. Every attempt needs a fourth reformation at dt = 0.05, so
each time step fails once or twice. FEBio: 6 time steps, 6 retries, normal termination.

| | First attempt, t = 0.05, residual of iterates 1 to 3 | First retry, t = 0.0454545, iterate 1 | Times converged at |
| --- | --- | --- | --- |
| FEBio | 3.575424e-3, 6.179237e-10, 1.556198e-18 | 1.299735e-5 (initial 2.783497e-1) | 0.0409091, 0.0797521, 0.117092, 0.15334, 0.188793, 0.2 |
| Here, as the code is | the same | 2.444968e-3 | 0.0363636, 0.0612397, 0.085704, 0.10721, 0.129469, 0.152221, 0.175294, 0.2 |
| Here, `keep` | the same | 1.299735e-5 | FEBio's |

With `keep` every iterate printed agrees with FEBio's log in all seven digits, on CPU and `cuda:5`, and
the tip displacement in every state to all twelve digits FEBio logs.

What the kept history does to a converged state: the displacement is that of the clean solution (at
t = 0.2 the tip's uz is -0.0969364445699 in FEBio and with `keep`, -0.0969364445726 as the code is),
because the forces depend on the points' rotation and curvature, and the iteration finds the nodal
increments that give the right ones. The nodal rotation is what is wrong: the tip's rotation about y at
t = 0.2 is 0.6151 as the code is and -0.0297 with `keep`, since the points start the retried time step
already rotated and the nodes do not. (FEBio's nodal rotation was not read from its output; it is
implied by the iterates.) This is why E7's converged states agreed to 1e-13 while its retried iterates
did not.

**`retry_beam.feb`: E7's beam alone** (six elements, -0.07 in z on every free node, `max_refs` 5). FEBio
never recovers: the first attempt ends at a residual of 1.78e-4, the retry starts at 5.53 and all ten
retries fail (error termination). Here the tenth attempt (t = 0.00909) converges and the run goes on.
With `keep` the retried iterates are FEBio's (4.983834, 5.829864e-1, 2.727328e+1, ...).

**E7 itself** (`es_e7_slide_with_retries`, branch `mattjolley/edge-contact-febio-form`;
`compare_e7.py`, with that branch's `src`). As the code is: FEBio's times for 17 states, then 0.569906
against 0.567249. With `keep`: the first retried iterate is 1.566715e-4, FEBio's; all 31 states at
FEBio's times with its 27 retries, iterations [5, 3 x 9, 4 x 4, 5, 5, 5, 5, 5, 4, 1 x 10]; every record
within 3.8e-12 of FEBio's, on CPU and `cuda:5`. So the kept facet (decision E2) and the kept beam
history together are the whole of E7's difference.

## Not explained by this

The clip lead of Handoff T (`mc_clip_d`) has no beam: rigid bodies, revolute joints, locks, sticky
contact and the contact potential. It was not run here. One thing seen while reading, not tested:
`FEStickySurface::Data::Serialize` writes gap, (r, s), multiplier and traction, and not the element a
node is tied to, the same shape as E7's facet.

Not tested either: a failure inside a line search or by a negative Jacobian (FEBio's `m_Rt` and `m_k`
are then of the last trial, `m_Ri` and `m_kn` of the last iterate taken), and dynamics (the points'
velocities and accelerations are kept the same way).

## What was decided and built

MJ, December 6, 2026: FEBio's behavior is the default and ours stays as a choice. Built on this branch:
the choice `beam_retry` of `build_system` (`"febio"`, the default; `"restored"`), `--beam-retry` of the
runner, `BeamDomain.retry_history`; the stored case `bm_retry_one_element` (`retry_beam_1.feb` with the
plot variables, so FEBio's nodal rotation is read from its plot file: -0.0297 at t = 0.2, as here) and
`tests/test_beam_retries.py`; `docs/design/beams.md` (section 9), `docs/design/deviations.md` (section 0
and row 8l). `run_ours.py` and `compare_e7.py` patch a package that restores, so `keep` is what the
default now does; run them with main at `f374adb` to see the difference.

E7 came to main with form B (#156). With this default it is FEBio's run to the end, and
`TestRetries` of `tests/test_edge_to_surface_sliding.py` now compares all 31 states and FEBio's
iterations (read from a FEBio log of December 6, MKL Pardiso build at `e4df3f8`); `contact.md`
("A failed time step") says so. The question for the FEBio team is number 36 of
`docs/design/open_questions.md`.
