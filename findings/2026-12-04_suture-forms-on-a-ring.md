# Three ways to hold a suture on a ring hold different things; with the start node pinned, the prescribed draw and the linear constraint agree

**Question.** A suture draws its end node E toward its start node S and holds it while a pressure
loads the ring. Do a prescribed draw of E, `linear constraint` boundary conditions
u_E = u_S + offset, and a relative `node distance` give the same result?

**Answer.** Not with S free. On the ring, after step 2: S to E is 3.403 (prescribed), 3.000 and
3.000; the force in the suture 463, 203 and 203 mN. With S pinned the prescribed and linear forms
agree to 1e-14 with the same iterations here and in FEBio 4.13.0; the node distance lets E turn
about S, up to 0.41 away.

**Measured on.**

- Commit: `7f9bcb8` (S free) and `1268b91` (S pinned, front-face parents)
- Inputs: `sh_two_step_suture_ring_prescribed`, `_linear`, `_distance`; the S-pinned run of the
  same ring was made once and not stored
- Device: CPU, and a Tesla P100 with cuDSS for the stored cases
- Versions: FEBio 4.13.0 at `e4df3f8`; Warp and cuDSS not recorded

Detail, S free (prescribed, linear, node distance): S to E after step 1 is 3.810, 3.000, 3.000; S
moves 1.523, 1.133, 1.133 in step 2 and E 0, 1.133, 1.133; the force in the suture after step 1 is
443, 198, 198 mN, taken as the residual at E of the same state on the model without the suture.
FEBio's results agree to the digits shown. The linear form and the node distance agree only
because the line from S to E barely turns here. The annulus polygon lengthens in every form
(2.7 to 3.3 percent): a closed polygon through pinned nodes can only shorten by straightening, so
the reduction of a suture is better reported as the span drawn in over the perimeter.

With S pinned and T (the annulus node past E) tied to E, and E's back face written as the parent of a `linear constraint`, FEBio 4.13.0 stopped the linear
form at t 0.7 and failed the node distance form in its first time step; written with front-face
parents, all agree.

**What would change it.** A larger draw, a dynamic step, or a change of FEBio's handling of a
shell-displacement parent.

**Where it is used.** `constraints.md`, section 10; the S-pinned equivalence cited by
`valve_workflow.md`, section 4.2.
