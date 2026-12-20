# The first iterates on HGO blocks follow the fiber switch at the reference state

**Question.** Why do some HGO blocks take one iteration more or less than FEBio in the first time
step, and differently on a CPU and a GPU, while every converged state agrees to 1e-12?

**Answer.** A family's stress and tangent are added where its strain E is at least zero
(`FEHolzapfelGasserOgden::DevTangent`, `if (E0 >= 0)`; `hgo_uncoupled.py` the same). The tangent
term does not vanish at E = 0, and at zero displacement in a distorted element E is about 1e-16 of
either sign, so each device's rounding picks the branch at each point. On
`bk_hgo_local_axes_triple` (64 points, two families) every family is on at 21 points on the CPU and
12 on a Tesla P100; the assembled K0 differs by 34 % of its largest entry. With the switch forced to
one side (`E >= -1e-10`, then `E >= 1e-10`; not kept) both devices give the same iterates, K0 to
3e-16. FEBio's first iterate (displacement norm 4.931e-4, residual 66.8) matches neither forced
branch: its own rounding gives a third mix. One undistorted hex8 has E = 0 exactly and agrees with
FEBio to every printed digit. Matching FEBio's branch at each point would need its arithmetic bit
for bit; left as it is.

**Measured on.**

- Commit: not recorded; reported in `4518b42`
- Inputs: `bk_hgo_local_axes_triple`, first time step, zero displacement; the other blocks of
  `tests/test_local_axes.py`
- Device: CPU and a Tesla P100
- Versions: FEBio 4.13.0 at `e4df3f8` (MKL Pardiso, one thread); Warp not recorded

**What would change it.** A smoothed or shifted switch in FEBio or here, or a GPU that rounds
otherwise.

**Where it is used.** The per-device first-step iteration counts of `tests/test_local_axes.py`
(`materials.md`, section 4.3, AF5); the same switch in `HGO unconstrained` on
`bk_hgo_element_axes`.
