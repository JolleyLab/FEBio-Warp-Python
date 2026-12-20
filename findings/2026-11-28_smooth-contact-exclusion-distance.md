# The reference-distance exclusion of the smooth contact form: 1.5 R_out

**Question.** Without FEBio's normal test `w_tol`, which pairs of one leaflet must the smooth form
of the contact potential leave out, and at what reference distance?

**Answer.** Pairs closer than 1.5 `R_out` in the reference configuration. At `R_out` (0.5, about
the mesh spacing) pairs within one leaflet still act; from 1.5 to 3 `R_out` (0.75 to 1.5) the run
does not change. Contact then starts when FEBio's does, and the leaflet stresses agree with FEBio as
well as with `w_tol`.

**Measured on.**

- Commit: not recorded; the note recording it was written at `1a352b7`
- Inputs: the open mitral closure (`P2Prolapse_Mitral.feb`, FEBio model repository project 134),
  `w_tol` 0 and `R0_min` 0.5, 0.75, 1.0, 1.5; full Newton, the `cudss` solve; compared with the
  stored FEBio 4.9.0 run up to its last time, 0.0135
- Device: a Quadro RTX 8000
- Versions: Warp and cuDSS not recorded

**Results.** With `w_tol` 0 and no exclusion, contact starts at time 0 and the contact area is
264 (FEBio: 89.7). With 1.5 to 3 `R_out`: contact starts at 0.00304 as in FEBio, the median stress
difference is 0.5 percent, and the contact area is 73.8 to 74.6. With `w_tol` 0.6 the run counts
268 active pairs closer than 0.75 in the reference, between points of one leaflet where it is
creased, which touch 17.5 of its 90.7; no active pair lies between 1 and 3, so the threshold is
not delicate on this mesh. The smooth form's lower contact area is those pairs, not a loss of
coaptation.

**What would change it.** A mesh whose spacing differs much from `R_out`, or leaflets that fold
onto themselves within 1.5 `R_out`: the rule ties the distance to `R_out` and not to the mesh.

**Where it is used.** `SMOOTH_EXCLUSION` in `contact/in_run.py`; `contact_in_run.md` K6.
