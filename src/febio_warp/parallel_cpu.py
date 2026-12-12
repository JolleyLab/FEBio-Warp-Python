"""Element-parallel launches of Warp kernels on the CPU.

PROTOTYPE (December 2026, branch JeffWeissUT/mkl-host-solver). For
measurement and discussion; not part of the design yet.

Warp runs a CPU launch on one thread, and its CPU atomics are plain
read-add-writes, so a kernel that scatters into shared memory cannot be split
across threads. A kernel whose writes are all local to its element can: the
element range is cut into chunks, and each chunk is launched from a thread of
a pool on views of the arrays (rows e0:e1 of every per-element array, rows
e0*per:e1*per of every per-element-entry array). ctypes releases the GIL for
the call of the compiled kernel, so the chunks run at the same time.

Opt in with the environment variable FEBIO_WARP_CPU_THREADS (a count of
threads, >1). Without it, or on a CUDA device, `launch` is wp.launch.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import warp as wp

_pool: ThreadPoolExecutor | None = None


def threads() -> int:
    try:
        return max(1, int(os.environ.get("FEBIO_WARP_CPU_THREADS", "1")))
    except ValueError:
        return 1


def _executor(n: int) -> ThreadPoolExecutor:
    global _pool  # noqa: PLW0603
    if _pool is None or _pool._max_workers != n:  # noqa: SLF001
        _pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix="febio-warp-cpu")
    return _pool


def element_launch(kernel, dim, inputs, outputs, device, count: int, per: dict[int, int] | None = None):
    """wp.launch of a kernel whose first launch dimension is the element and
    whose writes are local to the element, split over FEBIO_WARP_CPU_THREADS
    threads on the CPU.

    Every array argument whose first extent is `count` is cut by element;
    one whose first extent is count * k (k from `per`, a map from that k to
    itself, or found from the extent) is cut in blocks of k entries per
    element. Other arguments (scalars, shared read-only arrays) pass whole.
    """
    n = threads()
    if n <= 1 or wp.get_device(device).is_cuda or count < 2 * n:
        wp.launch(kernel, dim=dim, inputs=inputs, outputs=outputs, device=device)
        return
    chunks = min(n * 4, count)
    bounds = [count * c // chunks for c in range(chunks + 1)]

    def cut(arg, e0, e1):
        if not isinstance(arg, wp.array) or arg.ndim == 0:
            return arg
        extent = arg.shape[0]
        if extent == count:
            return arg[e0:e1]
        if extent % count == 0 and (per is None or extent // count in per):
            k = extent // count
            return arg[e0 * k : e1 * k]
        return arg

    def run(c):
        e0, e1 = bounds[c], bounds[c + 1]
        sub_dim = (e1 - e0, *tuple(dim)[1:]) if isinstance(dim, tuple) else e1 - e0
        wp.launch(
            kernel,
            dim=sub_dim,
            inputs=[cut(a, e0, e1) for a in inputs],
            outputs=[cut(a, e0, e1) for a in outputs],
            device=device,
        )

    list(_executor(n).map(run, range(chunks)))
