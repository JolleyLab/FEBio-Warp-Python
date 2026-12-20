# The facet of an edge node after a failed time step

**Question.** After a failed attempt, FEBio's `edge-to-surface sliding contact` reads back each edge
node's gap, normal and (r, s) but not its facet, a pointer its dump does not write. Should a retry
here restore the facet too, or keep the failed attempt's, as FEBio does?

**Answer.** Keep the failed attempt's facet and restore the rest. On E7 (`es_e7_slide_with_retries`),
restoring the facet follows FEBio's times and iterations only to t = 0.5045, the first retry of the
slide; keeping it follows them to t = 0.546, and to the end once the beam's points are kept as
FEBio keeps them. No option for the other rule.

**Measured on.**

- Commit: not recorded
- Inputs: `es_e7_slide_with_retries` (`references/small_problems/generate_edge_contact_febio.py`),
  FEBio's time stepper, `max_refs` 5, 27 retries
- Device: CPU
- Versions: FEBio 4.13.0 at `e4df3f8`, MKL Pardiso build

**What would change it.** FEBio writing the facet in `FEE2SSlidingContactPoint::Serialize`, or the FEBio
team saying that keeping it is not intended.

**Where it is used.** `contact.md` E2; `contact/edge_to_surface_sliding.py`;
`tests/test_edge_to_surface_sliding.py`, `TestRetries`.
