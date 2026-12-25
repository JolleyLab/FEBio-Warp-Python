# The closest-point edge contact tangent in one reverse pass: 0.6 of the time of fifteen, the same matrix

**Question.** How should `edge-to-surface sliding` (`contact/edge_sliding.py`) evaluate its tangent:
one reverse pass for each of the 15 components of a pair's force, or all at once, and for which
points?

**Answer.** One pass over 15 copies of each point whose blocks are in the matrix: 1.31 s against
2.21 s for fifteen passes over every point, bit for bit the same matrix at all 459 builds. Leaving
out the points that do not press as well gave no further gain (1.56 s).

| Way | Matrix, all builds | Median build | Kept as |
| --- | --- | --- | --- |
| `"fifteen-pass"`: every point | 2.21 s | 4.9 ms | `EdgeSliding.tangent`, the reference of the tests |
| `"one-pass"`: points with a facet that are not far | 1.31 s | 2.9 ms | the default |
| The same, points that press only, zero blocks for the others | 1.56 s | 2.5 ms | dropped |

The three were timed on the same state at every build of one run, in rotating order. Of 25,898
points a mean of 10,438 had a facet, 8,015 were not far and 768 pressed.

- Not a run choice: with the same matrix only time and memory differ.
- `"fifteen-pass"` needs less memory, by array sizes about 2.5 kB a point against 10 kB (not
  measured): a reason to set it for an edge of very many points.
- The dropped way relies on the gaps of the last update being current: with stale ones it loses blocks
  without a word. To build it again, copy only the pressing points and leave zero blocks for the rest.
- Whole runs of this input cannot rank the ways: two runs of the same code differ (815 and 833
  iterations), also in both deterministic modes.

**Measured on.**

- Commit: the change of this record, on `ad0114e6`
- Inputs: project 152 of the FEBio model repository, `sensitivity_baseline_sim.feb`, its first step
  and 12 time steps of the second, `--preset febio_warp`, `--linear-preset fp64-lazy`
- Device: H100 PCIe
- Versions: Warp 1.20.1, cuDSS 1.0.0.35, nvmath-python 1.1.0

**What would change it.** An edge whose copies do not fit the GPU's memory; a hand-written
second derivative.

**Where it is used.** `EdgeSliding.tangent` and `TANGENTS`; `beams.md`, section 12.
