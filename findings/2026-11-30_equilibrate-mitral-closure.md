# Solving again on the open mitral closure: the dynamic method from a settled base

**Question.** After a small parameter change on the open mitral closure, does `equilibrate` reach
the settled state of the changed valve faster than a run from the start, and which method works?

**Answer.** The dynamic method, from a base brought to rest once, took 43 time steps and 133 Newton
iterations (`rest_tol` 1e-3) against 1,314 for a run from the start then settled, ending 0.014 mm
from that reference. The static method failed: its first Newton step moved a node 3.7 mm, refused
by the contact step limit `R_out` (0.5).

**Measured on.**

- Commit: not recorded; the note recording it was written at `f51615b`
- Inputs: the open mitral closure (FEBio model repository, project 134), smooth contact tier, full
  Newton, cuDSS; change: rest lengths of chord set `A1` (20 springs) +1 %. The run is 245 time steps
  and 814 iterations and is not at rest at its end time: letting it go on moves the valve a further
  0.6 to 0.9 mm, more than the 0.24 mm the change moves it
- Device: a Quadro RTX 8000 shared with other work (times compare within the measurement only)
- Versions: Warp and cuDSS not recorded

**What would change it.** A static method with step cutting or a ramp of the change; another input;
another contact tier or Newton strategy.

**Where it is used.** `equilibrate`'s methods and RS5 (`restart.md` RS5); the "not built" list of
`restart.md`, section 9 (a static `equilibrate` with step cutting).
