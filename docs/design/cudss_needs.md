# What a valve closure asks of cuDSS

For the cuDSS, nvmath-python and Warp teams. November 28, 2026. A summary of measurements and of what would help, written to be read on its own. The detail and the history are in [linear_solve.md](linear_solve.md) (section 6) and [sensitivity.md](sensitivity.md) (section 5). Nothing here is a complaint: cuDSS is what made these runs practical.

## 1. The workload

FEBio-Warp-Python reimplements formulations of the finite element code FEBio on Warp, for heart valve simulation with gradients. The case below is a public input (FEBio model repository, project 134): the closure of a mitral valve under pressure.

| | |
| --- | --- |
| Model | 7,200 quad4 shell elements, 100 chord springs, pressure, mass damping, leaflet self-contact by a pair potential; implicit dynamics, full Newton with a line search |
| Matrix | 44,646 unknowns in 3 x 3 blocks; about 2.4 million scalar entries without contact, more with it; double precision; handed over as scalar CSR on the device, built from a `warp.sparse` BSR matrix without leaving the GPU |
| Matrix type used | `GENERAL`. Newton's matrix is symmetric in this case; the matrix of the adjoint is not in general |
| Pattern | The structural part is fixed for the whole run. The contact part follows the pairs of points in contact and changes during the run. A margin on the pair list keeps it unchanged over many iterations ([linear_solve.md](linear_solve.md), section 6) |
| Forward run | 245 time steps, 814 Newton iterations, 915 linear solves, each with new values |
| Gradient | A reverse sweep over the 245 steps: one solve with the transpose of the tangent of each step. It gives the derivative of one output with respect to all 161 parameters |
| Optimization | Each step is one forward run and one reverse sweep |

Software: cuDSS 0.8.0 (`nvidia-cudss-cu12` 0.8.0.10) through nvmath-python 1.0.1 (`nvmath.sparse.advanced.DirectSolver`), CuPy 14.2.0, Warp 1.19.0, CUDA 12.9 libraries, one Quadro RTX 8000 (48 GB). The wrapper is `src/warp_febio/solvers/linear/cudss.py`: about 100 lines. It plans once per pattern (`plan()`), and for each solve writes the new values into the planned buffers and calls `factorize()` and `solve()`.

## 2. What was measured

Single runs, with a synchronization before and after each call, on the GPU above.

| Phase | Wall time | cuDSS analysis (`plan()` on a new pattern) | cuDSS factorization and solve | Everything else (assembly, contact search, materials, line search) |
| --- | --- | --- | --- | --- |
| Forward run | 67 s | 166 times, 18.9 s, 114 ms each | 915 times, 33.7 s, 37 ms each | 14 s |
| Reverse sweep | 29 s | 147 times, 15.0 s, 102 ms each | 245 times, 9.1 s, 37 ms each | 5 s |

So 80 percent of an optimization step is inside cuDSS, and more than a third of that is analysis of patterns that differ from the one before in a few blocks. One analysis costs as much as three factorizations.

For scale: the same forward run took 134 s before the contact code was changed to keep its pattern over iterations (401 analyses then), and with Warp's conjugate gradient and a diagonal preconditioner the model without contact took 380 s against 24 s with cuDSS. FEBio 4.13.0 with its skyline solver on the CPU of the same machine needs more than two hours for two thirds of this run (a build without Pardiso; that is not a comparison of codes).

## 3. What would help, in the order it would help us

1. **Reuse of an analysis when the pattern changes a little.** Two successive patterns of this run differ only in the blocks of the contact pairs that entered or left the list, a small part of some 260,000 blocks (how many, we have not counted). Is there a way to update the symbolic analysis, or to skip the reordering by passing the permutation of the previous pattern (a user permutation) and redoing only the symbolic factorization? What does the analysis cost split into here (reordering against symbolic factorization), and which reordering options would be worth trying for shell models? Our present workaround is a pattern that is a superset (blocks of pairs near contact kept as zeros), which trades analyses for fill: [linear_solve.md](linear_solve.md) has the table.
2. **The solve with the transpose on existing factors, through nvmath-python.** cuDSS 1.0 has the solve mode; nvmath-python 1.0.1 does not load cuDSS 1.0 or expose it. With it, where Newton's tangent is the exact one, the reverse sweep would need no transposed matrix, and its analysis count would be that of the forward run or less. Through a small `ctypes` wrapper it worked here on November 27 (6 ms at 108,000 unknowns), so this is a request about packaging and API, not about the solver.
3. **Refactorization.** Every Newton iteration factors a matrix with the pattern of the last one and new values. Does `DirectSolver.factorize()` after writing new values into the planned buffers use cuDSS's refactorization phase, and is there a faster path we are missing? 37 ms per factorization and solve at 44,646 unknowns is already good; it is the largest single item left.
4. **The symmetric type for Newton's matrix.** With `SYMMETRIC` and one triangle, what gain should we expect at this size, and how are indefinite matrices handled (pivoting, and whether the inertia can be read back)? The tangent can be indefinite near leaflet buckling and with slack chords. We have not tried it yet.
5. **Block input.** The matrix is 3 x 3 blocks throughout. We expand it to scalar CSR through a gather map built once per pattern. Would a BSR input save time in the analysis or the factorization?
6. **Several right-hand sides and factors kept across steps** are not needed now. A gradient of several outputs at once would use several right-hand sides per transpose solve.

Not asked for: multiple GPUs, single precision, or distributed memory. A model ten times this size is the next step up; we expect it to fit one GPU, from measurements on a shell-like matrix of 150,000 unknowns, and have not measured it.

## 4. Questions for the Warp team that came up beside these

They are in [linear_solve.md](linear_solve.md), section 6, items (a), (d) and (e): incremental assembly of a `BsrMatrix` or a sum of two fixed patterns through a map; double precision in `wp.Mesh` and `wp.Bvh` queries; and a step bound or continuous collision query that a solver other than Newton's could call.

## 5. To reproduce

The package has no dependency on cuDSS; it is used from a separate environment.

```bash
git clone https://github.com/JolleyLab/FEBio-Warp-Python && cd FEBio-Warp-Python
uv venv --python 3.12 cudss-env
uv pip install --python cudss-env/bin/python "nvmath-python[cu12]==1.0.1" "cupy-cuda12x==14.2.0" \
    "nvidia-cudss-cu12==0.8.0.10" "warp-lang==1.19.0" numpy scipy h5py
# The gradient: one closure and one reverse sweep, with the cuDSS counts of the table above.
PYTHONPATH=src cudss-env/bin/python examples/valve/closure_gradient.py cuda:0
# The same, then three steps of an optimization of the chord rest lengths (about 100 s each).
PYTHONPATH=src cudss-env/bin/python examples/valve/closure_gradient.py cuda:0 3
# The forward run compared with FEBio's stored results.
PYTHONPATH=src cudss-env/bin/python examples/valve/mitral_closure.py cuda:0 cudss smooth
```

`examples/valve/closure_gradient.py` prints, for each closure and each sweep, the number of analyses and of factorizations with their times. The input file and FEBio's results for it are in `references/febio/originals/cardiofem/valve_pressurization/`.

## 6. What the example shows

The output is the soft contact area of the closed valve, a smooth stand-in for the contact area that FEBio reports ([contact_in_run.md](contact_in_run.md), section 6). The reverse sweep gives its derivative with respect to the leaflet material, every chord's rest length and force curve, and the pressure. With the optional argument, gradient ascent on the 100 chord rest lengths then raises it: two steps took it from 66.6 to 72.0, each step being one closure (66 s) and one sweep (28 s). It is a check that the chain works on a public input, and is not a repair plan.
