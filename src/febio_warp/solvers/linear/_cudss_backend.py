"""The parts of nvmath-python's cuDSS solver that are not its documented
interface, in one place.

cudss.py and cudss_reuse.py reach cuDSS through nvmath-python's
`DirectSolver`. Two things they need are not in its documented interface
(nvmath-python 1.0.1 and 1.1.0):

- a solve with a right-hand side of another number of columns than the
  solver was made with. `DirectSolver` fixes the shape of the right-hand
  side when it is made and `reset_operands` refuses another shape. cuDSS's
  solve phase itself takes any number of columns on the factors at hand
  (cudssExecute with CUDSS_PHASE_SOLVE and dense matrices of k columns,
  https://docs.nvidia.com/cuda/cudss/), so `solve_columns` calls it directly;
- configuration parameters by cuDSS's own names: those nvmath-python has
  no option for, such as cuDSS's deterministic mode
  (CUDSS_CONFIG_DETERMINISTIC_MODE), and every setting a solver is made with
  (cudss.pin_settings), set and read back (`set_config`, `read_config`) in
  the type cuDSS gives for each.

Both use attributes of the `DirectSolver` object that nvmath-python keeps
for itself: `handle`, `config_ptr`, `data_ptr` and `a_ptr`. They are internal
to nvmath-python (1.0.1 and 1.1.0 alike) and may change with any release, which is why the
version is pinned exactly (pyproject.toml) and why this module is the only
one that reads them or imports `nvmath.bindings.cudss`: a change there is a
change in this file.

Measured here (December 2026, nvmath-python 1.0.1, cuDSS 0.8.0.10, Quadro RTX
8000): factors of a solver made for one vector solve 1, 8 and 256 columns
in one call to the accuracy of column-by-column solves
(tests/test_cudss_reuse.py).
"""

from __future__ import annotations

import numpy as np

#: float64 and float32 in CUDA's cudaDataType enum (library_types.h:
#: CUDA_R_64F = 1, CUDA_R_32F = 0).
CUDA_R_64F = 1
CUDA_R_32F = 0


def _bindings():
    import nvmath.bindings.cudss as bindings

    return bindings


def solve_columns(solver, B):
    """X with A X = B on the factors `solver` holds, for any number of columns.

    Args:
        solver: An nvmath-python `DirectSolver` that has been planned and
            factored; the shape of the right-hand side it was made with does
            not matter.
        B: CuPy array (n, k) on the solver's device, column-major
            (`cupy.asfortranarray`), of the precision of the solver's
            factors (float64, or float32 for FP32 factors); it is not
            changed.

    Returns:
        X, a new CuPy array (n, k), column-major. It is complete when this
        returns: the solve runs on CuPy's current stream, which is
        synchronized here.
    """
    import cupy as cp

    bindings = _bindings()
    n, k = B.shape
    if not B.flags.f_contiguous:
        raise ValueError("solve_columns takes a column-major right-hand side")
    X = cp.empty_like(B, order="F")
    stream = cp.cuda.get_current_stream()
    # CUDA_R_64F or CUDA_R_32F of CUDA's cudaDataType (library_types.h),
    # which cuDSS takes for the values. nvmath-python 1.0.1 named them
    # bindings.DataType.R_64F and R_32F; 1.1.0 has no such enum in its cuDSS
    # bindings, so the value itself is passed.
    if B.dtype == cp.float64:
        data_type = CUDA_R_64F
    elif B.dtype == cp.float32:
        data_type = CUDA_R_32F
    else:
        raise ValueError(f"solve_columns takes float64 or float32, not {B.dtype}")
    layout = bindings.Layout.COL_MAJOR
    mb = bindings.matrix_create_dn(n, k, n, B.data.ptr, data_type, layout)
    try:
        mx = bindings.matrix_create_dn(n, k, n, X.data.ptr, data_type, layout)
        try:
            bindings.set_stream(solver.handle, stream.ptr)
            bindings.execute(
                solver.handle, bindings.Phase.SOLVE, solver.config_ptr, solver.data_ptr, solver.a_ptr, mx, mb
            )
            stream.synchronize()
        finally:
            bindings.matrix_destroy(mx)
    finally:
        bindings.matrix_destroy(mb)
    return X


def set_config(solver, name: str, value) -> None:
    """Set cuDSS configuration parameter `name` (a name of
    `nvmath.bindings.cudss.ConfigParam`, such as "DETERMINISTIC_MODE") of an
    nvmath-python `DirectSolver`, in the type cuDSS gives for it
    (`get_config_param_dtype`). Parameters read by the analysis must be set
    before `plan`."""
    bindings = _bindings()
    param = bindings.ConfigParam[name]
    data = np.array([value], dtype=np.dtype(bindings.get_config_param_dtype(param)))
    bindings.config_set(solver.config_ptr, param, data.ctypes.data, data.nbytes)


def get_config(solver, name: str) -> int:
    """The int32 value of cuDSS configuration parameter `name` of an
    nvmath-python `DirectSolver` (for tests)."""
    bindings = _bindings()
    data, written = np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.uint64)
    bindings.config_get(
        solver.config_ptr, bindings.ConfigParam[name], data.ctypes.data, data.nbytes, written.ctypes.data
    )
    return int(data[0])


def read_config(solver) -> dict:
    """Every cuDSS configuration parameter of an nvmath-python `DirectSolver`
    by its name in `nvmath.bindings.cudss.ConfigParam`, in the type cuDSS
    gives for it; a list for a parameter of several values (DEVICE_INDICES).
    For the read-back test of the pinned settings."""
    bindings = _bindings()
    out = {}
    for name in [n for n in dir(bindings.ConfigParam) if n.isupper()]:
        param = bindings.ConfigParam[name]
        dtype = np.dtype(bindings.get_config_param_dtype(param))
        # A buffer of the parameter's own size: cuDSS refuses a larger one
        # for a single value (INVALID_VALUE, cuDSS 1.0.0); DEVICE_INDICES
        # holds one value per device.
        data = np.zeros(16 if name == "DEVICE_INDICES" else 1, dtype=dtype)
        written = np.zeros(1, dtype=np.uint64)
        bindings.config_get(solver.config_ptr, param, data.ctypes.data, data.nbytes, written.ctypes.data)
        values = data[: max(int(written[0]) // dtype.itemsize, 1)].tolist()
        out[name] = values[0] if len(values) == 1 else values
    return out
