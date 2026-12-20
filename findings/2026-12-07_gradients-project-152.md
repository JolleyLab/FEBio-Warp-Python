# Adjoint gradients of a whole device run: tolerance, and the check by differences

**Question.** Are reverse-sweep gradients of a whole device deployment right, and at what Newton
tolerance must the forward run converge for its States to serve an adjoint?

**Answer.** At the input's `dtol` and `etol` of 0.01 the States are not roots. At 1e-4 (free-row
residual at most 5.2e-5, 1.5 times the iterations) the gradients of the vessel's `c` and `k1` agree
with central differences of whole runs within 0.07 to 0.8 %. A patch modulus moves the outputs too
little for differences to resolve: one-sided slopes disagree by 15 to 45 %.

**Measured on.**

- Commit: not recorded
- Inputs: FEBio model repository project 152, the baseline and
  `pericardial_patch_location_1_stiffness_1.feb`, frame remeshed to 0.5 mm as the invariant beam,
  `--preset febio_warp`, time steppers removed (210 steps); outputs the sum of |u| over
  `VesselNodesOfInterestTop` and `VesselNodesOfInterestBottom`
- Device: GPUs shared with other work, models not recorded for every run (a Tesla P100 for one);
  the moved inputs did not repeat on the GPU
- Versions: not recorded

**What would change it.** A tighter tolerance for the patch's differences, or the same parameter
on a small input where differences converge with the step.

**Where it is used.** `--tol` and the fixed time grid of `sensitivity/sweep.py`
(`sensitivity.md`, section 15).
