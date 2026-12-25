"""Linear solve of the constrained block system.

FEBio counterpart: LinearSolver (Pardiso, skyline, FGMRES, ...) in NumCore.

Two forms of one call, so the choice of solver stays out of the Newton loop:
`solve(A, b, method)`, and the same in FEBio's two parts, `factor(A, method)`
followed by any number of `back_solve(b)` on what it returns (FEBio:
LinearSolver::Factor and LinearSolver::BackSolve). The second form is what a
quasi-Newton strategy needs, which solves many right-hand sides with the
factors of one tangent (solvers/nonlinear/newton.py). What is here
is what Warp 1.19 provides (warp.optim.linear: CG, BiCGSTAB, GMRES with a
diagonal preconditioner, all on the device), a sparse direct solve on the
host ("direct", and the same by the name "sparse": the sparse LU of SciPy)
and, where nvmath-python is installed, a sparse direct solve on the device
with NVIDIA cuDSS ("cudss", cudss.py). The interface does not assume
symmetry: the verification note records that the open device and dilation
models give a non-symmetric stiffness.

The default method is "auto": the direct solve that suits the device of the
matrix (`resolve`). On a CUDA device that is "cudss", which the "gpu" extra
of the package installs ("gpu-cu12" for the CUDA 12 libraries); on the CPU it is "direct". On a CUDA device without
cuDSS it is "direct" too, with a warning, once, that the solve is on one CPU
core and what to install: such a run is correct and slow (a valve model
that takes 2.5 minutes with cuDSS took 18). A method asked for by its name
is never replaced by another.

No method solves with a dense matrix. "direct" once did where SciPy was not
installed, without saying so, and a dense stiffness matrix of N unknowns
takes 8 N^2 bytes: 59 GB at 86,000 unknowns, before LAPACK's copy of it.
Without SciPy "direct" and "sparse" now stop with SolverUnavailable, which
says what to install or choose instead; `check_available` gives the same
answer before a model is built. `dense` remains for the tests, which compare
small matrices with it.
"""

from __future__ import annotations

import contextlib
import importlib.util
import time
import warnings

import numpy as np
import warp as wp
import warp.optim.linear

from ...assembly.system import SolveError

METHODS = ("auto", "cg", "bicgstab", "gmres", "direct", "sparse", "cudss", "cudss-padded", "cudss-reuse", "cudss-lazy")

#: Linear solvers added by name from outside the package (`register`): name -> factory.
_REGISTERED: dict = {}


def register(name: str, factory) -> None:
    """Add a linear solver by `name`, made by `factory`.

    FEBio counterpart: a LinearSolver class registered with the kernel by
    name (REGISTER_FECORE_CLASS with FELINEARSOLVER_ID, as NumCore.cpp
    registers "pardiso" and "fgmres", and as a plugin registers its own),
    then chosen by that name.

    `factory(A, columns)` factors the BSR matrix A (3x3 blocks) and returns
    a `Factors`: a subclass that implements `_back_solve(b)` and, where its
    library takes a matrix right-hand side, `_back_solve_many(B)`. A solver
    built on one of the cuDSS solvers of this package (cudss.py,
    cudss_reuse.py) returns `CudssFactors(solver, A, columns)`, which checks
    that the factors are still current and turns a numerical failure into
    SolveError. `columns` is `factor`'s bound on the right-hand sides of one
    call, which the factory may ignore. A numerical failure (a singular
    matrix) raises SolveError, so that the time stepper can cut the step.
    The factory is called for every matrix factored: the tangent, its
    transpose (the adjoint, sensitivity/adjoint.py) and the mass matrix.

    The name is then accepted by `factor`, `solve`, `check_available` (which
    then checks nothing: the factory's own imports are the caller's), by
    `run(linear_solver=...)`, the gradients (sensitivity/, through `factor` and
    `solve`) and the Newton strategies,
    which factor it once and back-solve (solvers/nonlinear/newton.py). It is
    always solved that way: `solve` is `factor` then `back_solve`. "auto"
    never resolves to it; `nonlinear="reuse"` refuses it (that strategy is
    "cudss-reuse" whatever the linear solver); analysis/static.py, which
    keeps its own list, does not take it. A run file or the command line
    reaches it only in a process that has imported the module that registers
    it.

    Two optional attributes of `factory` are read (`registered_precision`,
    `_drop_fallen_back_solvers`). `factor_dtype` ("float64" or "float32")
    and `refine` (steps of refinement, or "auto") declare the precision of
    its factors, which the run's log line names (a run's own
    `factor_dtype` and `refine` are choices of the cuDSS methods and do not
    reach a registered solver); without `factor_dtype` the line says the
    precision is the registered solver's own. `drop_fallen_back()` is called
    at the start of every run (`cudss_factors`): a solver that keeps its
    own solvers made with refine="auto" drops there those that fell back
    to FP64 factors (`fell_back`), as this package drops its own, so that
    the run starts on FP32 factors.

    Args:
        name: the solver's name.
        factory: callable (A, columns) -> Factors.

    Raises:
        ValueError: `name` is a name of `METHODS` or is already registered.
        TypeError: `factory` is not callable.
    """
    if name in METHODS or name in _REGISTERED:
        raise ValueError(f"linear solver {name!r} is already a method; registered: {sorted(_REGISTERED)}")
    if not callable(factory):
        raise TypeError("factory must be callable: factory(A, columns) -> Factors")
    _REGISTERED[name] = factory


def unregister(name: str) -> None:
    """Remove a solver added by `register` (for tests); a name that is not
    registered is ignored."""
    _REGISTERED.pop(name, None)


def methods() -> tuple:
    """Every name a linear solver may be asked for by.

    Returns:
        `METHODS`, then the names added by `register`, in the order added.
    """
    return METHODS + tuple(_REGISTERED)


def registered_precision(method: str) -> tuple | None:
    """The precision a registered solver declares for its factors: the
    attributes `factor_dtype` and `refine` of its factory (`register`).

    Returns:
        (factor_dtype, refine), refine as cudss.default_refine makes it of
        the precision where the factory declares none; None where `method`
        is not registered or its factory declares no `factor_dtype`.

    Raises:
        ValueError: the factory declares a `factor_dtype` that is not
            "float64" or "float32", or a `refine` that is not a count of
            steps (0 or more), "auto" or "stagnation".
    """
    from . import cudss

    factory = _REGISTERED.get(method)
    factor_dtype = getattr(factory, "factor_dtype", None)
    if factor_dtype is None:
        return None
    if factor_dtype not in cudss.FACTOR_DTYPES:
        raise ValueError(
            f"the registered linear solver {method!r} declares factor_dtype={factor_dtype!r}; "
            f"it is one of {', '.join(cudss.FACTOR_DTYPES)}"
        )
    refine = getattr(factory, "refine", None)
    if refine is None:
        refine = cudss.default_refine(factor_dtype)
    if refine not in cudss.REFINE_RULES and (isinstance(refine, bool) or not isinstance(refine, int) or refine < 0):
        raise ValueError(
            f'the registered linear solver {method!r} declares refine={refine!r}; it is a count of steps, "auto" or "stagnation"'
        )
    return factor_dtype, refine


def is_registered(method: str) -> bool:
    """Whether `method` was added by `register`.

    Returns:
        True for a name added by `register` and not removed since.
    """
    return method in _REGISTERED


#: How to install cuDSS, for the messages here and in cudss.py.
INSTALL_CUDSS = (
    'install the "gpu" extra of this package (pip install "febio_warp[gpu]", or uv sync --extra gpu; '
    '"gpu-cu12" in place of "gpu" for an older driver or card); '
    "docs/compatibility.md has the requirements"
)

#: Counters of `factor` and `back_solve`, for measurements: how many of each,
#: and the seconds spent in them. On a CUDA device the seconds include a wait
#: for the device, so that they are those of the work and not of its launch.
STATS = {"factorizations": 0, "back_solves": 0, "seconds_factor": 0.0, "seconds_back_solve": 0.0}


def reset_stats() -> None:
    for k, value in STATS.items():
        STATS[k] = 0 if isinstance(value, int) else 0.0


class SolverUnavailable(ImportError):
    """The linear solver asked for needs a package that is not installed."""


def _needs_scipy(method: str) -> SolverUnavailable:
    return SolverUnavailable(
        f'the "{method}" linear solver is the sparse LU of SciPy, which is not installed. '
        'Install SciPy (pip install scipy, or uv pip install scipy; the "warp" extra of this package '
        'includes it: pip install "febio_warp[warp]"), or choose another linear solver: "cudss" '
        "(NVIDIA cuDSS, a sparse direct solve on a CUDA device), or one of the iterative solvers "
        '"cg", "bicgstab" and "gmres". There is no dense solve to fall back on: a dense stiffness '
        "matrix of N unknowns takes 8 N^2 bytes."
    )


class SlowSolverWarning(UserWarning):
    """The default linear solver of a run on a CUDA device is on the CPU,
    because cuDSS is not installed."""


def cudss_installed() -> bool:
    """Whether nvmath-python and CuPy, through which cuDSS is reached, are
    installed. Looks for the packages without importing them."""
    return importlib.util.find_spec("nvmath") is not None and importlib.util.find_spec("cupy") is not None


_warned_slow = False


def resolve(method: str, device, warn: bool = True) -> str:
    """The method that "auto" stands for on `device`; any other name is
    returned as it is. "cudss" on a CUDA device where cuDSS is installed,
    "direct" (the sparse LU of SciPy on the host) otherwise. On a CUDA
    device without cuDSS a SlowSolverWarning says so, once per process."""
    global _warned_slow  # noqa: PLW0603
    if method != "auto":
        return method
    if not wp.get_device(device).is_cuda:
        return "direct"
    if cudss_installed():
        return "cudss"
    if warn and not _warned_slow:
        _warned_slow = True
        warnings.warn(
            f"the model is on {wp.get_device(device)} and cuDSS is not installed, so the linear solves of this run "
            "are done on one CPU core by SciPy's sparse LU, which is several times slower on models of "
            f"practical size. To solve on the GPU, {INSTALL_CUDSS}. To keep the CPU solve without this "
            'warning, ask for it by name: linear_solver="direct".',
            SlowSolverWarning,
            stacklevel=2,
        )
    return "direct"


def check_available(method: str, device=None) -> None:
    """Raise now if `method` cannot run in this environment, so that a caller
    can ask before it builds a model: ValueError for a name that is not a
    method, SolverUnavailable where "direct" or "sparse" has no SciPy,
    cudss.CudssUnavailable where a cuDSS method has no nvmath-python or CuPy.
    The iterative methods are Warp's and always there. `run` asks this when
    it starts (analysis/steps.py).

    "auto" is checked as the method it stands for on `device`. Without a
    device it passes if either of its two methods is installed. A cuDSS
    method on a device that is not a CUDA device (a run on the CPU, as a
    linear preset of cuDSS asks on a machine without a GPU) raises
    cudss.CudssUnavailable now, not at the first solve."""
    if method not in methods():
        raise ValueError(f"linear solver must be one of {methods()}")
    if method in _REGISTERED:
        return
    if method == "auto":
        if device is None and cudss_installed():
            return
        method = "direct" if device is None else resolve(method, device, warn=False)
    if method in ("direct", "sparse") and importlib.util.find_spec("scipy") is None:
        raise _needs_scipy(method)
    if method.startswith("cudss"):
        from . import cudss

        cudss.check_installed()
        if device is not None and not wp.get_device(device).is_cuda:
            raise cudss.CudssUnavailable(
                f'the "cudss" linear solvers run on a CUDA device; this run is on {wp.get_device(device)}. '
                'On the CPU: linear_solver "auto" or "direct" (the linear preset fp64)'
            )


def dense(A) -> np.ndarray:
    """Host dense copy of a BSR matrix with 3x3 blocks. For the tests, which
    compare small matrices and solves with it; no solver uses it."""
    n = A.nrow
    nnz = A.nnz_sync()
    offsets = A.offsets.numpy()[: n + 1]
    cols = A.columns.numpy()[:nnz]
    vals = A.values.numpy()[:nnz]  # (nnz, 3, 3)
    rows = np.repeat(np.arange(n), np.diff(offsets))
    K = np.zeros((n, 3, A.ncol, 3))
    np.add.at(K, (rows, slice(None), cols, slice(None)), vals)
    return K.reshape(3 * n, 3 * A.ncol)


def sparse_host_factor(A, method: str = "sparse"):
    """The sparse LU of A on the host (SciPy SuperLU): the direct solve on
    machines without cuDSS. Returns SciPy's factor object, whose `solve`
    takes and returns host arrays. `method` is the name the caller asked
    for, for the message where SciPy is not installed."""
    try:
        import scipy.sparse
        import scipy.sparse.linalg
    except ImportError as err:
        raise _needs_scipy(method) from err

    n = A.nrow
    nnz = A.nnz_sync()
    matrix = scipy.sparse.bsr_matrix(
        (A.values.numpy()[:nnz], A.columns.numpy()[:nnz], A.offsets.numpy()[: n + 1]), shape=(3 * n, 3 * A.ncol)
    ).tocsc()
    # The pattern of a tangent is symmetric (blocks couple node pairs both
    # ways), or nearly (the exact tangent of FEBio's edge-to-surface sliding
    # contact couples a facet node to the other end of a segment one way),
    # so the minimum degree ordering of A + A^T fits it. SuperLU's
    # default, COLAMD, is meant for unsymmetric patterns and gave four times
    # the fill on a valve model: 9.6 s against 0.73 s for one solve of the
    # open mitral input (44,646 unknowns), the same solution to 1e-14.
    return scipy.sparse.linalg.splu(matrix, permc_spec="MMD_AT_PLUS_A")


def sparse_host_solve(A, b: wp.array, method: str = "sparse") -> np.ndarray:
    """A x = b by the sparse LU on the host. Returns a host array."""
    return sparse_host_factor(A, method).solve(b.numpy().reshape(-1))


# ---------------------------------------------------------------------------
# factor, then back_solve


class Factors:
    """What `factor` returns: the factors of one matrix, or what stands in
    for them, with `back_solve(b)` for any number of right-hand sides.

    FEBio counterpart: a LinearSolver between Factor and the next Factor.
    `iterations` is the count of the last `back_solve`: 1 for a direct
    method, the Krylov iterations for an iterative one.
    """

    iterations = 1

    def back_solve(self, b: wp.array) -> wp.array:
        """x with A x = b, for the A that was factored; x and b are vec3d
        arrays on the device of A. Raises SolveError where the solve fails
        numerically."""
        t = time.perf_counter()
        x = self._back_solve(b)
        if b.device.is_cuda:
            wp.synchronize_device(b.device)
        STATS["back_solves"] += 1
        STATS["seconds_back_solve"] += time.perf_counter() - t
        return x

    def _back_solve(self, b: wp.array) -> wp.array:
        raise NotImplementedError

    def back_solve_many(self, B: wp.array) -> wp.array:
        """X with A X = B for several right-hand sides at once.

        B and X are two-dimensional vec3d arrays on the device of A, one
        right-hand side per row: shape (k, n_entries). A direct method does
        the k substitutions in one call where its library takes a matrix
        right-hand side (SciPy's SuperLU on the host; cuDSS, on the factors
        of the one solver that also serves `back_solve`); the other methods
        solve the rows one after the other, which gives the same answer.

        FEBio counterpart: none in LinearSolver, whose BackSolve takes one
        vector; Pardiso itself takes several (its `nrhs`).
        """
        if B.ndim != 2:
            raise ValueError("back_solve_many takes a two-dimensional array, one right-hand side per row")
        t = time.perf_counter()
        X = self._back_solve_many(B)
        if B.device.is_cuda:
            wp.synchronize_device(B.device)
        STATS["back_solves"] += B.shape[0]
        STATS["seconds_back_solve"] += time.perf_counter() - t
        return X

    def _back_solve_many(self, B: wp.array) -> wp.array:
        # Row by row: what a method without a matrix right-hand side does.
        X = wp.empty(B.shape, dtype=wp.vec3d, device=B.device)
        for j in range(B.shape[0]):
            wp.copy(X[j], self._back_solve(B[j].contiguous()))
        return X


class _HostFactors(Factors):
    """The sparse LU on the host (SciPy): "direct" and "sparse"."""

    def __init__(self, A, method: str):
        self.method = method
        try:
            self.lu = sparse_host_factor(A, method)
        except RuntimeError as err:  # SuperLU: exactly singular
            raise SolveError(f"the sparse direct solve failed: {err}") from err

    def _back_solve(self, b):
        x = self.lu.solve(b.numpy().reshape(-1))
        if not np.isfinite(x).all():
            raise SolveError("the sparse direct solve returned a non-finite solution")
        return wp.array(x.reshape(-1, 3), dtype=wp.vec3d, device=b.device)

    def _back_solve_many(self, B):
        # SuperLU takes a matrix right-hand side, one column each.
        k = B.shape[0]
        X = self.lu.solve(np.asfortranarray(B.numpy().reshape(k, -1).T))
        if not np.isfinite(X).all():
            raise SolveError("the sparse direct solve returned a non-finite solution")
        return wp.array(np.ascontiguousarray(X.T).reshape(k, -1, 3), dtype=wp.vec3d, device=B.device)


class _KrylovFactors(Factors):
    """An iterative method has no factors: it keeps a copy of the matrix and
    its preconditioner and solves each right-hand side with them, as FEBio's
    iterative solvers do in BackSolve."""

    def __init__(self, A, method: str, tol: float):
        # A copy: the system refills its matrix in place at the next tangent.
        self.A = warp.sparse.bsr_copy(A)
        self.A.nnz_sync()
        self.method, self.tol = method, tol
        self.M = warp.optim.linear.preconditioner(self.A, "diag")

    def _back_solve(self, b):
        x, self.iterations = _krylov(self.A, b, self.method, self.tol, self.M)
        return x


class CudssFactors(Factors):
    """Factors held by one of the cuDSS solvers (cudss.py, cudss_reuse.py).
    A solver holds the factors of one matrix at a time, per device and size
    of system, so these are valid until the next factorization there; a
    `back_solve` after that is refused."""

    def __init__(self, solver, A, columns: int = 0):
        from . import cudss

        self.solver, self.errors, self.columns = solver, cudss.CudssNumericalError, columns
        try:
            self.generation = solver.factor(A)
        except self.errors as err:
            raise SolveError(str(err)) from err

    def _back_solve(self, b):
        if self.solver.generation != self.generation:
            raise RuntimeError(
                "these cuDSS factors have been replaced by a later factorization on the same device and size of system"
            )
        try:
            return self.solver.back_solve(b)
        except self.errors as err:
            raise SolveError(str(err)) from err

    def _back_solve_many(self, B):
        if self.solver.generation != self.generation:
            raise RuntimeError(
                "these cuDSS factors have been replaced by a later factorization on the same device and size of system"
            )
        try:
            return self.solver.back_solve_many(B, self.columns)
        except self.errors as err:
            raise SolveError(str(err)) from err


#: The methods that `factor_dtype`, `refine`, `pivot` and `symmetric` of a
#: run apply to.
CUDSS_METHODS = ("cudss", "cudss-padded", "cudss-reuse", "cudss-lazy")


def check_cudss_factors(
    method: str,
    factor_dtype: str | None,
    refine: int | str | None,
    pivot: str | None = None,
    symmetric: bool | None = None,
    analysis_gate: float | None = None,
    pattern_pad: str | None = None,
    stagnation_fp64_after: int | None = None,
    nd_nlevels: int | None = None,
    constrained_rows: str | None = None,
) -> None:
    """Raise ValueError unless `factor_dtype` and `refine` (None: as
    cudss.resolve_factor_options makes them) are valid values
    (cudss.check_factor_options), `pivot` (None: cudss.pivot_in_force) is
    one of cudss.PIVOTS (cudss.check_pivot; with FP32 factors as well, for
    exploration only), and, where the factor options
    are not the default ("float64", 0) or the pivoting is not "AUTO",
    `method`, the method a run solves with, is one of the cuDSS methods:
    the other solvers have no factors of their own precision or pivoting.
    So with `symmetric` True (None: cudss.symmetric_in_force), the
    symmetric type, which is cuDSS's. The analysis gate and padding (None:
    not given) are "cudss-lazy"'s, and `stagnation_fp64_after` (None: not
    given) refine="stagnation"'s; `nd_nlevels` any cuDSS method's, and
    `constrained_rows` "leave_out" "cudss-lazy"'s (None: not given;
    cudss.check_lazy_options). Imports
    nothing beyond cudss.py, which needs no GPU package."""
    from . import cudss

    factor_dtype, refine = cudss.resolve_factor_options(factor_dtype, refine)
    cudss.check_factor_options(factor_dtype, refine)
    if (factor_dtype, refine) != ("float64", 0) and method not in CUDSS_METHODS:
        raise ValueError(
            f"factor_dtype={factor_dtype!r} and refine={refine} are choices of the cuDSS linear solvers "
            f"({', '.join(CUDSS_METHODS)}); the run solves with {method!r}"
        )
    pivot = cudss.pivot_in_force() if pivot is None else pivot
    cudss.check_pivot(pivot)
    if pivot != "AUTO" and method not in CUDSS_METHODS:
        raise ValueError(
            f"pivot={pivot!r} is a choice of the cuDSS linear solvers ({', '.join(CUDSS_METHODS)}); "
            f"the run solves with {method!r}"
        )
    symmetric = cudss.symmetric_in_force() if symmetric is None else symmetric
    cudss.check_symmetric(symmetric)
    if symmetric and method not in CUDSS_METHODS:
        raise ValueError(
            f"symmetric=True (LDL^T) is a choice of the cuDSS linear solvers ({', '.join(CUDSS_METHODS)}); "
            f"the run solves with {method!r}"
        )
    if nd_nlevels is not None and method not in CUDSS_METHODS:
        raise ValueError(
            f"nd_nlevels={nd_nlevels!r} is a choice of the cuDSS linear solvers ({', '.join(CUDSS_METHODS)}); "
            f"the run solves with {method!r}"
        )
    cudss.check_lazy_options(
        method, refine, analysis_gate, pattern_pad, stagnation_fp64_after, nd_nlevels, constrained_rows
    )


@contextlib.contextmanager
def cudss_factors(
    factor_dtype: str | None = None,
    refine: int | str | None = None,
    pivot: str | None = None,
    symmetric: bool | None = None,
    analysis_gate: float | None = None,
    pattern_pad: str | None = None,
    stagnation_fp64_after: int | None = None,
    nd_nlevels: int | None = None,
    constrained_rows: str | None = None,
):
    """The cuDSS solvers made in the block have factors of `factor_dtype`
    and `refine` steps of refinement, made with cuDSS's pivoting `pivot`
    (a name of cudss.PIVOTS), of the symmetric type (LDL^T) with
    `symmetric` True and GENERAL with False; None leaves a setting as it is
    in force (the enclosing block's, else cudss.FACTOR_DTYPE, cudss.REFINE,
    cudss.PIVOT and GENERAL), except a refinement not given with a precision given,
    which follows it (cudss.default_refine: 1 with "float32"). The choice
    and the run's record of refinement are a cudss.RunOptions held in a
    context variable for the block (cudss.current_run), not the module's
    settings: a run in another thread does not see them, and they end with
    the block. A solver is kept per setting (cudss.settings_key), so one
    made under another is not handed out in the block. The "cudss-lazy"
    solvers made in the block have the analysis gate `analysis_gate` and
    the padding `pattern_pad`, and refine="stagnation" moves a time step
    to FP64 factors after `stagnation_fp64_after` failed attempts; None
    leaves the gate and padding in force (cudss.gate_in_force) and the
    count at cudss.STAGNATION_FP64_AFTER. `nd_nlevels` is the levels of
    cuDSS's nested dissection and `constrained_rows` what "cudss-lazy" does
    with the identity rows; None leaves those in force
    (cudss.nd_nlevels_in_force, cudss.constrained_rows_in_force).
    Yields cudss.precision_label of the settings, the pivoting, type, gate,
    padding and count with them.

    The run's record of refinement starts anew and, at the end of the
    block, is copied into cudss.RUN_REFINEMENT, where the run's caller
    reads it. A solver kept from an earlier run that fell back from FP32 to
    FP64 factors (refine="auto"; its key still says FP32) is dropped at the
    start, so that the run starts on FP32 factors."""
    from . import cudss

    chosen = cudss.resolve_factor_options(factor_dtype, refine)
    cudss.check_factor_options(*chosen)
    pivot = cudss.pivot_in_force() if pivot is None else pivot
    cudss.check_pivot(pivot)
    symmetric = cudss.symmetric_in_force() if symmetric is None else symmetric
    cudss.check_symmetric(symmetric)
    gate, pad = cudss.gate_in_force()
    gate = gate if analysis_gate is None else analysis_gate
    pad = pad if pattern_pad is None else pattern_pad
    cudss.check_gate(gate, pad)
    if stagnation_fp64_after is not None:
        cudss.check_stagnation_fp64_after(stagnation_fp64_after)
    levels = cudss.nd_nlevels_in_force() if nd_nlevels is None else nd_nlevels
    if levels is not None:
        cudss.check_nd_nlevels(levels)
    rows = cudss.constrained_rows_in_force() if constrained_rows is None else constrained_rows
    cudss.check_constrained_rows(rows)
    _drop_fallen_back_solvers()
    run = cudss.RunOptions(*chosen, pivot, symmetric, gate, pad, stagnation_fp64_after, levels, rows)
    token = cudss._RUN.set(run)
    try:
        yield cudss.precision_label(*chosen, pivot, symmetric, gate, pad, stagnation_fp64_after, levels, rows)
    finally:
        run.active = False
        cudss._RUN.reset(token)
        cudss.RUN_REFINEMENT.update(run.refinement)


def _drop_fallen_back_solvers() -> None:
    """Drop every kept cuDSS solver that fell back to FP64 factors
    (`fell_back`; cudss.FactorOptions._fall_back), in cudss.py's cache and
    in cudss_reuse.py's where it is imported, except those of a run still
    in progress (cudss.RunOptions.active), and call the optional
    `drop_fallen_back()` of every registered factory (`register`), for the
    solvers it keeps itself."""
    import sys

    from . import cudss

    caches = [cudss._SOLVERS]
    reuse = sys.modules.get(__package__ + ".cudss_reuse")
    if reuse is not None:
        caches.append(reuse._SOLVERS)
    for solvers in caches:
        for solver in list(solvers.values()):
            run = getattr(solver, "run", None)
            if getattr(solver, "fell_back", False) and not (run is not None and run.active):
                cudss.discard(solver, solvers)
    for factory in list(_REGISTERED.values()):
        drop = getattr(factory, "drop_fallen_back", None)
        if callable(drop):
            drop()


def _drop_run_solvers(cudss, factor_dtype: str) -> None:
    """Drop the cuDSS solvers the run in progress made and keeps, in
    cudss.py's cache and cudss_reuse.py's, whose factors are of
    `factor_dtype`.

    Unlike `_drop_fallen_back_solvers`, no registered factory is asked to
    drop the solvers it keeps itself, because none can hold one of these:
    the caller acts only for a run whose own refine is "stagnation"
    (cudss.attempt_failed), and a run's factor_dtype and refine other than
    FP64's are refused unless it solves with one of CUDSS_METHODS
    (`check_cudss_factors`), so such a run never calls a registered
    factory."""
    import sys

    run = cudss.current_run()
    caches = [cudss._SOLVERS]
    reuse = sys.modules.get(__package__ + ".cudss_reuse")
    if reuse is not None:
        caches.append(reuse._SOLVERS)
    for solvers in caches:
        for solver in list(solvers.values()):
            if getattr(solver, "run", None) is run and getattr(solver, "factor_dtype", None) == factor_dtype:
                cudss.discard(solver, solvers)


def cudss_attempt_failed(reason: str, last_retry: bool = False) -> bool:
    """A time step attempt failed and is about to be retried (analysis/steps.py):
    with refine="stagnation" on FP32 factors, after the
    cudss.stagnation_fp64_after_in_force()-th failed attempt of that step, or where
    the retry is its last (`last_retry`), the retries of that step solve on
    FP64 factors (cudss.attempt_failed), and the FP32 solvers the run
    keeps are dropped, so that the retries make one FP64 solver per
    pattern, analysed once and kept until the step converges. Nothing where
    no cuDSS module was imported, or for any other setting.

    Returns:
        True where solvers were dropped: factors a Newton strategy keeps
        from them are refused from here on (CudssFactors), so the caller
        forces a reformation at the start of the retry.
    """
    import sys

    cudss = sys.modules.get(__package__ + ".cudss")
    if cudss is not None and cudss.attempt_failed(reason, last_retry):
        _drop_run_solvers(cudss, "float32")
        return True
    return False


def cudss_step_converged() -> bool:
    """A time step converged (analysis/steps.py): where its retries were on
    FP64 factors (cudss.step_converged), the FP64 solvers the run made for
    them are dropped, so that the next step solves on FP32 factors again.

    Returns:
        True where solvers were dropped: factors a Newton strategy keeps
        from them are refused from here on (CudssFactors), so the caller
        forces a reformation at the start of the next time step, which
        with reform_each_time_step 0 and max_ups above 0 would otherwise
        keep them.
    """
    import sys

    cudss = sys.modules.get(__package__ + ".cudss")
    if cudss is not None and cudss.step_converged():
        _drop_run_solvers(cudss, "float64")
        return True
    return False


def cudss_refinement_summary() -> str | None:
    """The line of a run's log on its refinement on FP32 factors
    (cudss.refinement_summary), or None: also where no cuDSS module was
    imported, so a run that used none imports nothing."""
    import sys

    cudss = sys.modules.get(__package__ + ".cudss")
    return None if cudss is None else cudss.refinement_summary()


def cudss_gate_summary() -> str | None:
    """The line of a run's log on the analysis gate of "cudss-lazy"
    (cudss.gate_summary), or None: also where no cuDSS module was
    imported."""
    import sys

    cudss = sys.modules.get(__package__ + ".cudss")
    return None if cudss is None else cudss.gate_summary()


def drop_cudss_solvers(device, n: int) -> None:
    """Drop every cuDSS solver kept for `device` and systems of `n` block
    rows (cudss.py and cudss_reuse.py), whatever their matching and mode,
    so that the next call plans anew; the solvers of other sizes and
    devices, and the counters, stay (`cudss.reset` drops them all).

    For a reference that starts its linear solver anew at a given point of a
    run, as a restart does (the GPU rule for a restart's reference,
    docs/design/restart.md, section 13). `solve_step` does not call it after a
    failed attempt: with cuDSS's matching off an analysis does not depend on
    the matrix it saw, and a failed factorization or solve drops its own
    solver (cudss.discard). Nothing is imported here that was not imported
    before, so a run that has used no cuDSS solver is untouched."""
    import sys

    device = wp.get_device(device)
    if not device.is_cuda:
        return
    cudss = sys.modules.get(__package__ + ".cudss")
    if cudss is None:
        return
    caches = [cudss._SOLVERS]
    reuse = sys.modules.get(__package__ + ".cudss_reuse")
    if reuse is not None:
        caches.append(reuse._SOLVERS)
    for solvers in caches:
        for key, solver in list(solvers.items()):
            if key[0] == device.alias and key[1] == n:
                cudss.discard(solver, solvers)


def factor(A, method: str = "auto", tol: float = 1e-13, columns: int = 0) -> Factors:
    """Factor A once, for `back_solve` on what is returned.

    FEBio counterpart: LinearSolver::Factor. The methods are those of
    `solve`; "auto" is the direct solve for the device of A (`resolve`); "direct" and "sparse" are both the sparse LU of SciPy on the
    host, and stop with SolverUnavailable where it is not installed. "cudss" analyses the pattern when it differs from the last one;
    "cudss-padded" and "cudss-reuse" factor on the pattern that only grows,
    "cudss-lazy" on the lazy pattern
    (cudss_reuse.py; the reuse of older factors by a Krylov solve belongs to
    `solve` and has no part here, where the caller decides when to factor).
    An iterative method keeps the matrix and solves in `back_solve`.

    columns: the most right-hand sides `back_solve_many` passes to one call
    of the solver, or 0 for all of them in one: a bound on the memory of the
    solve. Only the cuDSS methods read it. Their factors serve one vector
    and any number of columns alike (_cudss_backend.solve_columns), so a
    matrix right-hand side shares the analysis and factors of Newton's
    solves. The other methods take any number of rows whatever was said
    here.

    Raises SolveError if the factorization fails numerically (a singular
    matrix), so that the time stepper can cut the step.
    """
    if method not in methods():
        raise ValueError(f"linear solver must be one of {methods()}")
    method = resolve(method, A.values.device)
    t = time.perf_counter()
    if method in _REGISTERED:
        factors = _REGISTERED[method](A, columns)
        if not isinstance(factors, Factors):
            raise TypeError(f"the factory of linear solver {method!r} returned {type(factors).__name__}, not a Factors")
    elif method in ("direct", "sparse"):
        factors = _HostFactors(A, method)
    elif method == "cudss":
        from . import cudss

        factors = CudssFactors(cudss.solver_for(A), A, columns)
    elif method in ("cudss-padded", "cudss-reuse", "cudss-lazy"):
        from . import cudss_reuse

        factors = CudssFactors(cudss_reuse.solver_for(A, lazy=method == "cudss-lazy"), A, columns)
    else:
        factors = _KrylovFactors(A, method, tol)
    if A.values.device.is_cuda:
        wp.synchronize_device(A.values.device)
    STATS["factorizations"] += 1
    STATS["seconds_factor"] += time.perf_counter() - t
    return factors


def solve(A, b: wp.array, method: str = "auto", tol: float = 1e-13):
    """Solve A x = b. Returns (x, iterations); x and b are vec3d arrays.
    "auto", the default, is the direct solve for the device of A (`resolve`)."""
    if method not in methods():
        raise ValueError(f"linear solver must be one of {methods()}")
    method = resolve(method, A.values.device)
    if method in _REGISTERED:
        return factor(A, method).back_solve(b), 1
    n = b.shape[0]
    # A solve that fails numerically (a singular matrix, a non-finite result)
    # is a failed step: SolveError, so the time stepper can cut the step. A
    # method that is not installed is not: that error is passed on as it is
    # (SolverUnavailable, CudssUnavailable), and ends the run.
    if method in ("direct", "sparse"):
        # Sparse LU on the host (SciPy); the matrix makes one round trip.
        # There is no dense solve where SciPy is missing (see the module
        # text): sparse_host_solve then raises SolverUnavailable.
        try:
            x = sparse_host_solve(A, b, method)
        except RuntimeError as err:  # SuperLU: exactly singular
            raise SolveError(f"the sparse direct solve failed: {err}") from err
        if not np.isfinite(x).all():
            raise SolveError("the sparse direct solve returned a non-finite solution")
        return wp.array(x.reshape(n, 3), dtype=wp.vec3d, device=b.device), 1
    if method in ("cudss-padded", "cudss-reuse", "cudss-lazy"):
        # cuDSS on a pattern that only grows, optionally reusing factors
        # across solves, or on the lazy pattern (cudss_reuse.py, beside cudss.py).
        from . import cudss, cudss_reuse

        try:
            return cudss_reuse.solve(A, b, reuse=method == "cudss-reuse", lazy=method == "cudss-lazy"), 1
        except cudss.CudssNumericalError as err:
            raise SolveError(str(err)) from err
    if method == "cudss":
        # Sparse direct solve on the device (NVIDIA cuDSS, optional).
        from . import cudss

        try:
            return cudss.solve(A, b), 1
        except cudss.CudssNumericalError as err:
            raise SolveError(str(err)) from err
    return _krylov(A, b, method, tol, warp.optim.linear.preconditioner(A, "diag"))


def _krylov(A, b: wp.array, method: str, tol: float, M):
    """A x = b by one of Warp's Krylov solvers with preconditioner M."""
    n = b.shape[0]
    x = wp.zeros(n, dtype=wp.vec3d, device=b.device)
    bnorm = float(np.sqrt(wp.utils.array_inner(b, b)))
    if bnorm == 0.0:
        return x, 0
    solver = getattr(warp.optim.linear, method)
    iterations, error, atol = solver(
        A,
        b,
        x,
        tol=tol,
        maxiter=max(200, 60 * n),
        M=M,
        check_every=1,
        use_graph=False,
    )
    if not np.isfinite(error) or error > max(atol, 10 * tol * bnorm):
        raise SolveError(f"linear solver {method} stopped at residual {error:.3e} after {iterations} iterations")
    return x, int(iterations)
