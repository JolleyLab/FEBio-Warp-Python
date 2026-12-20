# Beam settings that let the remeshed project 152 baseline run to the end

**Question.** With the frame of the model repository project 152 baseline remeshed to line2 at 0.5 mm
and run as the `invariant-beam`, which settings let the run reach its end, and how large a rotation
cap?

**Answer.** All three of: `edge_contact="closest"` with the rounded rim, the bracket line search where
the model has an edge-to-surface sliding contact, and the `invariant-beam`'s own cap of 1 rad on a node's rotation per iterate, which
`beams="invariant"` brings.
Then 213 time steps and 794 iterations to t = 3 with no failed time step (the cap acted 5 times, on
increments of 1.18 to 6.51 rad); at 0.25 mm, 214 and 759 with one failed time step.

**Measured on.**

- Commit: not recorded
- Inputs: the project 152 baseline, frame remeshed with `febio_warp.remesh` to 0.5 and 0.25 mm;
  `--preset febio_warp`
- Device: Tesla P100; the 0.5 mm run repeated on two of them, to 2.6e-12 of the largest displacement
- Versions: not recorded

**What was rejected.** FEBio's edge contact: Newton stalls with a wire node in a valley between two
vessel facets (t = 1.557), with either beam. The signed rim distance: frame points beside a tube's rim
held behind it, residuals to 1e77 in the crimp. A cap of 0.5 rad: it stalls the 45-degree bend of
`tests/test_invariant_beam.py` in three steps. The bracket in every model: in a clip's release it made
the path depend on rounding, so the preset keeps FEBio's search where there is no edge contact.

**Not explained.** Two runs of the input with a patch, with the same code: one stopped at t = 2.4, its
residual cycling with period three; the runs part at t = 0.9, where the cap acts.

**What would change it.** A hand-derived geometric stiffness, another contact form for the wire, or a
frame input that turns a node by more per load step.

**Where it is used.** `beams.md` BM6; `analysis/choices.py` (`edge_contact`, `line_search`, `beams`);
`ROTATION_CAP` in `elements/invariant_beam_domain.py`.
