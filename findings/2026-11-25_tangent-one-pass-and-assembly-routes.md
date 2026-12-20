# The tangent in one pass, and three routes to assemble it

**Question.** Should a material model give its 6x6 spatial tangent in one pass with the stress, or
is the tangent action (c : d for one symmetric d) enough? And how do the routes to assemble a
tangent compare?

**Answer.** One pass. For HGO, stress plus six tangent actions took 191 ms per million points; one
pass that shares intermediates took 89 ms, with identical results. One level up, on a grid of 4,096
hex8 (32,768 points), FP64, all three routes agreeing to 1e-16:

| Route | HGO | Neo-Hookean |
| --- | --- | --- |
| `warp.fem` form that calls the tangent action | about 650 ms | about 450 ms |
| `warp.fem` form on stress and 6x6 stored once per point | 210 to 260 ms | 210 to 230 ms |
| Dedicated hexahedron kernel, then sparse build | 55 to 70 ms | 50 to 60 ms |

Evaluating the material is 6 to 10 ms of the second route. Reusing the sparsity map did not change
the first two. A first, plain version of the dedicated kernel took about 490 ms; the figure above
is after one rewrite of its inner loop. Timings vary by about 20 percent from run to run.

**Measured on.**

- Commit: not recorded; reported in `dfbafd7`, which moved the materials note to `docs/design`
- Inputs: a structured hex8 grid built by the comparison script, no input file
- Device: CPU, two cores; not repeated on a GPU
- Versions: Warp 1.19.0

**What would change it.** GPU timings, a later `warp.fem`, or a matrix-free solver that applies the
tangent without forming it.

**Where it is used.** `stress_and_tangent` on a model, with the action kept for matrix-free use
(`materials.md`, section 3.1); the dedicated element kernels as the default route (`materials.md
T12`, [assembly.md](../docs/design/assembly.md)).
