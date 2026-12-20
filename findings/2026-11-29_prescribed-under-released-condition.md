# A top-level prescribed condition under a released condition of a step: FEBio ends in error

**Question.** When a prescribed displacement acts at the top level and a condition of step 1 names
the same components, the end of step 1 opens them while the top-level condition still writes its
value at every update. Is there a FEBio result to follow?

**Answer.** No. FEBio 4.13.0 ends in error in step 2 on both variants tried: with a `zero
displacement` in step 1, after 5 time steps of step 2; with a second `prescribed displacement` in
step 1, at the first time step of step 2. The case is refused.

**Measured on.**

- Commit: not recorded (FEBio runs only)
- Inputs: suite input `ms03` (FEBio test suite at `986005f`) with its prescribed displacement moved
  to the top level, and step 1 declaring a `zero displacement`, or a `prescribed displacement` at
  twice the value, on x of the same face; not stored. The same input with nothing in step 1 ends
  normally, the face held at 0.1 through step 2
- Device: CPU
- Versions: FEBio 4.13.0 at `e4df3f8`, built without MKL (skyline) and with MKL Pardiso; the same in
  both

**What would change it.** A FEBio version that keeps the component prescribed, or that refuses the
input when it is read. By the source, the end of step 1 opens the components
(`FEFixedBC::Deactivate`, `FEPrescribedNodeSet::Deactivate`) while `FEPrescribedNodeSet::Update`,
called from `FESolidSolver2::UpdateKinematics`, still writes the prescribed value.

**Where it is used.** The refusal "prescribed condition under a released one" of the coverage report
(`model/activity.py`, `coverage_rows`; `steps.md` ST5 and section 9).
